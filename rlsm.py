from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .black_scholes import BlackScholesModel, MultiBlackScholesModel
from .heston import HestonModel, MultiHestonModel
from .lsm import ExposureSimulationResult
from .metrics import expected_positive_exposure, potential_future_exposure
from .products import EquityOptionContract, MaxOptionContract, OptionType


def _time_key(value: float) -> float:
    return round(float(value), 12)


def _build_index_map(values: np.ndarray) -> dict[float, int]:
    return {_time_key(v): i for i, v in enumerate(values)}


def _validate_timeline(values: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return values


def _payoff_max_torch(torch, spots, strike: float, option_type: OptionType):
    max_spot = spots.max(dim=-1).values
    if option_type == OptionType.CALL:
        return (max_spot - strike).clamp(min=0.0)
    return (strike - max_spot).clamp(min=0.0)


def _payoff_contract_torch(
    torch,
    spots,
    strike: float,
    option_type: OptionType,
    is_max: bool,
):
    if is_max:
        return _payoff_max_torch(torch, spots, strike, option_type)

    if spots.ndim >= 2:
        underlying = spots[..., 0]
        if underlying.ndim > 1 and underlying.shape[-1] == 1:
            underlying = underlying.squeeze(-1)
    else:
        underlying = spots

    if option_type == OptionType.CALL:
        return (underlying - strike).clamp(min=0.0)
    return (strike - underlying).clamp(min=0.0)


def _starts_out_of_the_money(
    initial_spot,
    strike: float,
    option_type: OptionType,
    is_max: bool,
) -> bool:
    initial_spot = np.asarray(initial_spot, dtype=float)
    reference_spot = float(np.max(initial_spot)) if is_max else float(initial_spot.reshape(-1)[0])
    tol = 1e-12
    if option_type == OptionType.CALL:
        return float(strike) > reference_spot + tol
    return float(strike) < reference_spot - tol


@dataclass(frozen=True)
class RLSMConfig:
    hidden_size: int = 20
    factors: tuple[float, ...] = (1.0, 1.0, 1.0)
    activation: str = "leaky_relu"
    dtype: str = "float64"
    device: str | None = None
    random_state: int | None = 12345
    train_eval_split: int = 2
    use_payoff_as_input: bool = False
    use_time_to_maturity_input: bool = False
    ridge_lambda: float = 0.0
    readout_standardize: bool = True
    ridge_normalize_by_samples: bool = True


def _resolve_activation_and_factors(torch, cfg: RLSMConfig):
    activation_name = str(cfg.activation).strip().lower()

    if activation_name == "leaky_relu":
        slope = float(cfg.factors[0]) / 2.0 if len(cfg.factors) > 0 else 0.5
        activation = torch.nn.LeakyReLU(slope)
        reservoir_factors = (
            tuple(float(v) for v in cfg.factors[1:])
            if len(cfg.factors) > 1
            else (1.0,)
        )
    elif activation_name == "tanh":
        activation = torch.nn.Tanh()
        reservoir_factors = (
            tuple(float(v) for v in cfg.factors)
            if len(cfg.factors) > 0
            else (1.0,)
        )
    elif activation_name == "relu":
        activation = torch.nn.ReLU()
        reservoir_factors = (
            tuple(float(v) for v in cfg.factors)
            if len(cfg.factors) > 0
            else (1.0,)
        )
    elif activation_name == "softplus":
        activation = torch.nn.Softplus()
        reservoir_factors = (
            tuple(float(v) for v in cfg.factors)
            if len(cfg.factors) > 0
            else (1.0,)
        )
    else:
        raise ValueError(
            "activation must be one of: 'leaky_relu', 'tanh', 'relu', 'softplus'"
        )

    if len(reservoir_factors) == 0:
        reservoir_factors = (1.0,)

    return activation, reservoir_factors


def _build_state_inputs(
    *,
    torch,
    spot,
    variance,
    payoff_all_times,
    time_to_maturity,
    strike: float,
    is_bs: bool,
    rlsm: RLSMConfig,
):
    if is_bs:
        state_inputs = torch.cat(
            [spot ** 1, payoff_all_times.unsqueeze(-1) ** 1, spot**2, payoff_all_times.unsqueeze(-1) ** 2, spot**3, payoff_all_times.unsqueeze(-1) ** 3],
            dim=2,
        )
    else:
        state_inputs = torch.cat(
            [spot**1, payoff_all_times.unsqueeze(-1) ** 1, variance**1, (spot * variance) ** 1, spot**2, payoff_all_times.unsqueeze(-1) ** 2, variance**2, (spot * variance) ** 2, spot**3, payoff_all_times.unsqueeze(-1) ** 3, variance**3, (spot * variance) ** 3],
            dim=2,
        )

    if rlsm.use_time_to_maturity_input:
        state_inputs = torch.cat([state_inputs, time_to_maturity], dim=2)

    return state_inputs


def run_rlsm_exposure_simulation(
    *,
    model: HestonModel
    | MultiHestonModel
    | BlackScholesModel
    | MultiBlackScholesModel,
    contract: EquityOptionContract | MaxOptionContract,
    exposure_timeline: np.ndarray,
    num_paths: int,
    num_steps: int = 1,
    pfe_quantile: float = 0.95,
    seed_paths: int = 42,
    rlsm: RLSMConfig = RLSMConfig(),
) -> ExposureSimulationResult:
    """Torch RLSM with pricing + exposure reconstruction."""

    if contract.option_type not in {OptionType.CALL, OptionType.PUT}:
        raise ValueError("Only call/put contracts are supported.")
    if num_paths <= 1:
        raise ValueError("num_paths must be > 1")
    if num_steps <= 0:
        raise ValueError("num_steps must be > 0")
    if rlsm.hidden_size <= 0:
        raise ValueError("hidden_size must be > 0")
    if rlsm.train_eval_split < 2:
        raise ValueError("train_eval_split must be >= 2")
    if rlsm.ridge_lambda < 0.0:
        raise ValueError("ridge_lambda must be >= 0")
    if not (0.0 < pfe_quantile < 1.0):
        raise ValueError("pfe_quantile must be in (0, 1)")

    exposure_timeline = _validate_timeline(exposure_timeline, "exposure_timeline")
    exercise_times = np.asarray(contract.exercise_times, dtype=float)

    simulation_timeline = np.unique(np.concatenate([exercise_times, exposure_timeline]))
    simulation_timeline.sort()

    sim_index = _build_index_map(simulation_timeline)
    ex_index_map = _build_index_map(exercise_times)

    for t in exposure_timeline:
        if _time_key(t) not in ex_index_map:
            raise ValueError(
                "This engine requires exposure_timeline to be a subset of exercise_times."
            )
    num_paths = 2 * int(num_paths)
    is_bs = isinstance(model, (BlackScholesModel, MultiBlackScholesModel))
    is_max = isinstance(contract, MaxOptionContract)
    
    if is_bs:
        spot_paths = model.simulate_paths(
            timeline=simulation_timeline,
            num_paths=num_paths,
            num_steps=num_steps,
            seed=seed_paths,
        )
        var_paths = None
    else:
        spot_paths, var_paths = model.simulate_paths(
            timeline=simulation_timeline,
            num_paths=num_paths,
            num_steps=num_steps,
            seed=seed_paths,
        )

    if spot_paths.ndim == 2:
        spot_paths = spot_paths[:, :, None]
        if var_paths is not None:
            var_paths = var_paths[:, :, None]

    starts_otm = _starts_out_of_the_money(
        initial_spot=spot_paths[0, 0, :],
        strike=float(contract.strike),
        option_type=contract.option_type,
        is_max=is_max,
    )

    torch = __import__("torch")
    from . import torch_random_networks

    if rlsm.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(rlsm.device)

    regression_dtype = (
        torch.float64 if rlsm.dtype.lower() in {"float64", "double"} else torch.float32
    )
    reservoir_input_dtype = torch.float32

    if rlsm.random_state is not None:
        torch.manual_seed(int(rlsm.random_state))

    activation, reservoir_factors = _resolve_activation_and_factors(torch, rlsm)

    strike = float(contract.strike)

    spot = torch.as_tensor(spot_paths, dtype=regression_dtype, device=device)
    variance = (
        None
        if var_paths is None
        else torch.as_tensor(var_paths, dtype=regression_dtype, device=device)
    )

    payoff_all_times = _payoff_contract_torch(
        torch,
        spot,
        strike,
        contract.option_type,
        is_max,
    )
    if payoff_all_times.ndim == 1:
        payoff_all_times = payoff_all_times.unsqueeze(-1)

    time_to_maturity = torch.as_tensor(
        float(contract.maturity) - simulation_timeline,
        dtype=regression_dtype,
        device=device,
    ).view(1, -1, 1)
    time_to_maturity = time_to_maturity.expand(spot.shape[0], -1, -1)
    safe_time_to_maturity = torch.clamp(
        time_to_maturity,
        min=torch.finfo(regression_dtype).eps,
    )
    state_inputs = _build_state_inputs(
        torch=torch,
        spot=spot,
        variance=variance,
        payoff_all_times=payoff_all_times,
        time_to_maturity=safe_time_to_maturity,
        strike=strike,
        is_bs=is_bs,
        rlsm=rlsm,
    )

    n_paths, n_times, state_size = state_inputs.shape

    reservoir = torch_random_networks.Reservoir2(
        hidden_size=rlsm.hidden_size,
        state_size=state_size,
        factors=tuple(float(v) for v in reservoir_factors),
        activation=activation,
    ).to(device=device)

    with torch.no_grad():
        flat_inputs = state_inputs.reshape(-1, state_size).to(dtype=reservoir_input_dtype)
        hidden = reservoir(flat_inputs).to(dtype=regression_dtype)
        hidden = hidden.reshape(n_paths, n_times, rlsm.hidden_size)

    split = int(num_paths / rlsm.train_eval_split)
    if split <= 0 or split >= num_paths:
        raise ValueError("Invalid train/test split size.")

    train_slice = slice(0, split)
    eval_slice = slice(split, num_paths)

    numeraire_ex = np.asarray(
        [float(model.numeraire(float(t))) for t in exercise_times],
        dtype=float,
    )
    numeraire_exp = np.asarray(
        [float(model.numeraire(float(t))) for t in exposure_timeline],
        dtype=float,
    )

    n_ex = exercise_times.size
    betas: list[tuple[torch.Tensor | None, float]] = [(None, 0.0) for _ in range(n_ex)]
    exposure_betas: list[tuple[torch.Tensor | None, float]] = [(None, 0.0) for _ in range(n_ex)]

    last_ex_idx = n_ex - 1
    last_t_idx = sim_index[_time_key(float(exercise_times[last_ex_idx]))]
    values = payoff_all_times[:, last_t_idx]

    def _fit_beta(features_train: "torch.Tensor", targets_train: "torch.Tensor"):
        if features_train.numel() == 0 or targets_train.numel() == 0:
            return None, 0.0

        mean_y_t = targets_train.mean()
        centered_y = targets_train - mean_y_t

        if rlsm.readout_standardize:
            mean_x = features_train.mean(dim=0)
            scale_x = features_train.std(dim=0, unbiased=False)
            scale_x = torch.where(
                scale_x > torch.finfo(regression_dtype).eps,
                scale_x,
                torch.ones_like(scale_x),
            )
            reg_mat = (features_train - mean_x) / scale_x
        else:
            mean_x = features_train.mean(dim=0)
            scale_x = torch.ones_like(mean_x)
            reg_mat = features_train - mean_x

        mean_y = float(mean_y_t.detach().cpu())
        sample_scale = 1.0 / float(features_train.shape[0]) if rlsm.ridge_normalize_by_samples else 1.0

        if rlsm.ridge_lambda > 0.0:
            gram = sample_scale * (reg_mat.T @ reg_mat)
            gram = gram + float(rlsm.ridge_lambda) * torch.eye(
                reg_mat.shape[1],
                dtype=regression_dtype,
                device=device,
            )
            rhs = sample_scale * (reg_mat.T @ centered_y)
            weights = torch.linalg.solve(gram, rhs)
        else:
            weights = torch.linalg.lstsq(
                reg_mat,
                centered_y.unsqueeze(1),
            ).solution.squeeze(1)

        beta_linear = weights / scale_x
        intercept = mean_y_t - (mean_x * beta_linear).sum()
        beta = torch.cat(
            [beta_linear, intercept.view(1)],
            dim=0,
        )

        return beta, mean_y

    eps = torch.finfo(regression_dtype).eps

    for ex_idx in range(n_ex - 2, 0, -1):
        t_idx = sim_index[_time_key(float(exercise_times[ex_idx]))]
        immediate = payoff_all_times[:, t_idx]
        disc = float(numeraire_ex[ex_idx] / numeraire_ex[ex_idx + 1])
        discounted_next = values * disc

        feats_all = hidden[:, t_idx, :]

        train_immediate = immediate[train_slice]
        if starts_otm:
            train_mask = train_immediate > eps
            pred_mask_all = immediate > eps
        else:
            train_mask = torch.ones_like(train_immediate, dtype=torch.bool)
            pred_mask_all = torch.ones_like(immediate, dtype=torch.bool)

        feats_train = feats_all[train_slice][train_mask]
        targets_train = discounted_next[train_slice][train_mask]

        beta, mean_y = _fit_beta(feats_train, targets_train)
        if starts_otm:
            exposure_beta, exposure_mean_y = _fit_beta(
                feats_all[train_slice],
                discounted_next[train_slice],
            )
        else:
            exposure_beta, exposure_mean_y = beta, mean_y

        continuation_all = torch.zeros_like(immediate)
        if pred_mask_all.any():
            if beta is None:
                continuation_all[pred_mask_all] = float(mean_y)
            else:
                continuation_all[pred_mask_all] = (
                    feats_all[pred_mask_all] @ beta[:-1] + beta[-1]
                )

        if starts_otm:
            exercise = (immediate > continuation_all) & (immediate > eps)
        else:
            exercise = immediate > continuation_all

        values = torch.where(exercise, immediate, discounted_next)
        betas[ex_idx] = (beta, mean_y)
        exposure_betas[ex_idx] = (exposure_beta, exposure_mean_y)

    payoff_0 = float(payoff_all_times[0, sim_index[_time_key(float(exercise_times[0]))]].detach().cpu())

    if n_ex >= 2:
        disc0 = float(numeraire_ex[0] / numeraire_ex[1])
        cont0_eval = values[eval_slice] * disc0
    else:
        disc0 = 1.0
        cont0_eval = values[eval_slice]

    price_t0 = max(payoff_0, float(cont0_eval.mean().detach().cpu()))
    if cont0_eval.shape[0] > 1:
        price_t0_error = float(
            cont0_eval.std(unbiased=True).detach().cpu()
            / np.sqrt(float(cont0_eval.shape[0]))
        )
    else:
        price_t0_error = 0.0

    exposure_eval_idx = torch.arange(num_paths, device=device)
    n_eval = int(exposure_eval_idx.shape[0])
    exposures_eval = torch.zeros(
        (n_eval, exposure_timeline.size),
        dtype=regression_dtype,
        device=device,
    )
    discounted_cashflows = torch.zeros(
        (n_eval,),
        dtype=regression_dtype,
        device=device,
    )
    alive = torch.ones((n_eval,), dtype=torch.bool, device=device)

    if _time_key(float(exposure_timeline[0])) == _time_key(float(exercise_times[0])):
        cont0_for_exposure = values * disc0
        exposures_eval[:, 0] = torch.maximum(
            torch.full_like(cont0_for_exposure, payoff_0),
            cont0_for_exposure,
        ) / float(numeraire_ex[0])

    ex_cursor = 1

    for exp_i, t_exp in enumerate(exposure_timeline):
        ex_idx_target = ex_index_map[_time_key(float(t_exp))]
        if ex_idx_target == 0:
            continue

        while ex_cursor <= ex_idx_target and ex_cursor < n_ex:
            sim_t_idx = sim_index[_time_key(float(exercise_times[ex_cursor]))]
            immediate_eval = payoff_all_times[exposure_eval_idx, sim_t_idx]

            if ex_cursor >= n_ex - 1:
                continuation_eval = torch.zeros_like(immediate_eval)
            else:
                feats_eval = hidden[exposure_eval_idx, sim_t_idx, :]
                beta, mean_y = exposure_betas[ex_cursor]
                continuation_eval = torch.zeros_like(immediate_eval)
                if beta is None:
                    continuation_eval[:] = float(mean_y)
                else:
                    continuation_eval = feats_eval @ beta[:-1] + beta[-1]

            if starts_otm:
                do_ex = alive & (immediate_eval > continuation_eval) & (immediate_eval > eps)
            else:
                do_ex = alive & (immediate_eval > continuation_eval)

            discounted_cashflows[do_ex] += (
                immediate_eval[do_ex] / float(numeraire_ex[ex_cursor])
            )
            alive[do_ex] = False
            ex_cursor += 1

        if ex_idx_target >= n_ex - 1:
            continuation_at_exp = torch.zeros((n_eval,), dtype=regression_dtype, device=device)
            immediate_at_exp = torch.zeros((n_eval,), dtype=regression_dtype, device=device)
        else:
            sim_t_idx = sim_index[_time_key(float(exercise_times[ex_idx_target]))]
            feats_eval = hidden[exposure_eval_idx, sim_t_idx, :]
            immediate_at_exp = payoff_all_times[exposure_eval_idx, sim_t_idx]

            beta, mean_y = exposure_betas[ex_idx_target]
            continuation_at_exp = torch.zeros((n_eval,), dtype=regression_dtype, device=device)
            if beta is None:
                continuation_at_exp[:] = float(mean_y)
            else:
                continuation_at_exp = feats_eval @ beta[:-1] + beta[-1]

        option_value_at_exp = torch.maximum(immediate_at_exp, continuation_at_exp)
        exposures_eval[:, exp_i] = torch.where(
            alive,
            option_value_at_exp / float(numeraire_exp[exp_i]),
            torch.zeros_like(option_value_at_exp),
        )

    exposures_np = exposures_eval.detach().cpu().numpy().astype(float, copy=False)
    ee, ee_error = expected_positive_exposure(exposures_np)
    pfe, pfe_error = potential_future_exposure(exposures_np, quantile=pfe_quantile)

    return ExposureSimulationResult(
        timeline=np.asarray(exposure_timeline, dtype=float),
        exposures=exposures_np,
        epe=ee,
        epe_error=ee_error,
        pfe=pfe,
        pfe_error=pfe_error,
        pfe_quantile=float(pfe_quantile),
        price_t0=float(price_t0),
        price_t0_error=float(price_t0_error),
        discounted_cashflows=discounted_cashflows.detach().cpu().numpy().astype(float, copy=False),
        product_regression_models=[None for _ in range(n_ex)],
        exposure_regression_models=[None for _ in range(exposure_timeline.size)],
    )
