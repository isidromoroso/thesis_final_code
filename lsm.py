from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .black_scholes import BlackScholesModel, MultiBlackScholesModel
from .products import (
    EquityOptionContract,
    MaxOptionContract,
)
from .heston import HestonModel, MultiHestonModel
from .metrics import expected_positive_exposure, potential_future_exposure
from .regression import (
    LeastSquaresRegressorBackend,
    RegressorBackend,
    basis_1d,
    spot_basis_nd,
    stochastic_volatility_basis,
)

_ZERO_MODEL = "__ZERO_MODEL__"


def _time_key(value: float) -> float:
    """Round time values for stable dictionary lookup."""
    return round(float(value), 12)


def _build_index_map(values: np.ndarray) -> dict[float, int]:
    """Build a map from rounded timeline values to indices."""
    return {_time_key(v): i for i, v in enumerate(values)}


def _validate_timeline(values: np.ndarray, name: str) -> np.ndarray:
    """Validate and normalize a timeline to 1D float ndarray."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return values


def _fit_state_models(
    design_matrix: np.ndarray,
    state_targets: np.ndarray,
    regressor_backend: RegressorBackend,
) -> list:
    """Fit regression model.

    Args:
        design_matrix: Features at current regression time.
        state_targets: Target continuation values per state
            (shape: ``num_paths x num_states``).
        regressor_backend: Regressor backend implementing fit/predict.

    Returns:
        List of fitted models.
    """
    num_states = state_targets.shape[1]
    models = []
    for state_idx in range(num_states):
        targets = state_targets[:, state_idx]
        if np.allclose(targets, 0.0, atol=1e-14):
            models.append(_ZERO_MODEL)
            continue
        model = regressor_backend.fit(design_matrix, targets)
        models.append(model)
    return models


def _predict_state_values(
    design_matrix: np.ndarray,
    state_models: list,
    regressor_backend: RegressorBackend,
) -> np.ndarray:
    """Predict continuation values for all states on all paths.

    Returns:
        Array of shape ``num_paths x num_states``.
    """
    num_paths = design_matrix.shape[0]
    num_states = len(state_models)
    predictions = np.zeros((num_paths, num_states), dtype=float)
    for state_idx, model in enumerate(state_models):
        if isinstance(model, str) and model == _ZERO_MODEL:
            predictions[:, state_idx] = 0.0
            continue
        predictions[:, state_idx] = regressor_backend.predict(model, design_matrix)
    return predictions


def _transform_design_if_supported(
    *,
    regressor_backend: RegressorBackend,
    design_matrix: np.ndarray,
    state_paths: dict[str, np.ndarray],
    time_idx: int,
) -> np.ndarray:
    """Apply optional backend-specific feature transformation."""
    transform = getattr(regressor_backend, "transform_design", None)
    if callable(transform):
        transformed = transform(
            design=np.asarray(design_matrix, dtype=float),
            state_paths=state_paths,
            time_idx=int(time_idx),
        )
        return np.asarray(transformed, dtype=float)
    return design_matrix


def _compute_normalized_cashflows(
    contract: EquityOptionContract | MaxOptionContract,
    exercise_time_index: int,
    state_transition_matrix: np.ndarray,
    immediate_values: np.ndarray,
    numeraire: float,
    product_regression_models: list[list | None],
    design_matrix: np.ndarray,
    regressor_backend: RegressorBackend,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one LSM exercise step for all branches."""
    num_paths, num_states = state_transition_matrix.shape

    immediate = immediate_values[:, None]
    immediate = np.repeat(immediate, num_states, axis=1)

    if exercise_time_index == contract.exercise_times.size - 1:
        # At last exercise date there is no continuation, only immediate payoff.
        continuation = np.zeros_like(immediate)
    else:
        # Read the regression models fitted at this exercise date.
        state_models = product_regression_models[exercise_time_index]
        if state_models is None:
            raise RuntimeError("Missing regression models for continuation evaluation.")
        full_state_continuation = _predict_state_values(
            design_matrix=design_matrix,
            state_models=state_models,
            regressor_backend=regressor_backend,
        )
        continuation = np.take_along_axis(full_state_continuation, state_transition_matrix, axis=1)

    # You can only exercise if exercise rights remain (>0).
    exercise_left = state_transition_matrix > 0
    should_exercise = (immediate > continuation) & exercise_left

    # Cashflows are normalized by numeraire.
    cashflows = immediate * should_exercise.astype(float) / float(numeraire)

    next_state = state_transition_matrix - should_exercise.astype(int)
    return next_state, cashflows


@dataclass(frozen=True)
class ExposureSimulationResult:
    """Container for exposure, pricing, and regression outputs."""

    timeline: np.ndarray
    exposures: np.ndarray
    epe: np.ndarray
    epe_error: np.ndarray
    pfe: np.ndarray
    pfe_error: np.ndarray
    pfe_quantile: float
    price_t0: float
    price_t0_error: float
    discounted_cashflows: np.ndarray
    product_regression_models: list[list | None]
    exposure_regression_models: list[list | None]


def _run_exposure_simulation_core(
    contract: EquityOptionContract | MaxOptionContract,
    exposure_timeline: np.ndarray,
    num_paths_mainsim: int,
    num_paths_presim: int,
    num_steps: int,
    pfe_quantile: float,
    seed_presim: int,
    seed_mainsim: int,
    simulate_state_paths,
    build_design_matrix,
    numeraire_fn,
    regressor_backend: RegressorBackend,
) -> ExposureSimulationResult:
    """Run full two-stage LSM simulation with model-specific callbacks."""

    exposure_timeline = _validate_timeline(exposure_timeline, "exposure_timeline")
    if num_paths_mainsim <= 0 or num_paths_presim <= 0:
        raise ValueError("num_paths_mainsim and num_paths_presim must be > 0")
    if num_steps <= 0:
        raise ValueError("num_steps must be > 0")
    if not (0.0 < pfe_quantile < 1.0):
        raise ValueError("pfe_quantile must be in (0, 1)")

    exercise_times = contract.exercise_times

    simulation_timeline = np.unique(np.concatenate([exercise_times, exposure_timeline]))
    simulation_timeline.sort()

    sim_index = _build_index_map(simulation_timeline)
    exercise_index = _build_index_map(exercise_times)
    exposure_index = _build_index_map(exposure_timeline)

    # 1) Pre-simulation (for regression training only)
    state_presim = simulate_state_paths(
        timeline=simulation_timeline,
        num_paths=num_paths_presim,
        num_steps=num_steps,
        seed=seed_presim,
    )

    # Single-right option setup:
    # state 1 => can still exercise
    # state 0 => already exercised
    num_states = 2

    # Store trained models by time and by state.
    product_regression_models = [None for _ in range(exercise_times.size)]
    exposure_regression_models = [None for _ in range(exposure_timeline.size)]

    # Regression runs over union(exercise_times, exposure_timeline), backwards.
    regression_timeline = np.unique(np.concatenate([exercise_times, exposure_timeline]))
    regression_timeline.sort()

    cf_cache = {exercise_times.size: np.zeros((num_paths_presim, num_states), dtype=float)}
    last_cf_index_computed = exercise_times.size

    # 2) Backward induction (train continuation models)
    for t_reg in regression_timeline[::-1]:
        product_time_index = int(np.searchsorted(exercise_times, t_reg, side="left"))
        if product_time_index >= exercise_times.size:
            continue

        # Determine the next exercise index after current regression date.
        if np.isclose(exercise_times[product_time_index], t_reg, atol=1e-12):
            next_index = product_time_index + 1
        else:
            next_index = product_time_index

        if next_index < last_cf_index_computed:
            state_transition_matrix = np.tile(
                np.arange(num_states, dtype=int),
                (num_paths_presim, 1),
            )
            step_value = np.zeros((num_paths_presim, num_states), dtype=float)

            for idx in range(next_index, last_cf_index_computed):
                t_ex = float(exercise_times[idx])
                time_idx = sim_index[_time_key(t_ex)]
                spot = state_presim["spot"][:, time_idx]
                immediate = contract.payoff(spot)
                design = build_design_matrix(state_presim, time_idx, contract)
                design = _transform_design_if_supported(
                    regressor_backend=regressor_backend,
                    design_matrix=design,
                    state_paths=state_presim,
                    time_idx=time_idx,
                )

                state_transition_matrix, cfs_matrix = _compute_normalized_cashflows(
                    contract=contract,
                    exercise_time_index=idx,
                    state_transition_matrix=state_transition_matrix,
                    immediate_values=immediate,
                    numeraire=numeraire_fn(t_ex),
                    product_regression_models=product_regression_models,
                    design_matrix=design,
                    regressor_backend=regressor_backend,
                )
                step_value += cfs_matrix

            tail_value = np.take_along_axis(
                cf_cache[last_cf_index_computed],
                state_transition_matrix,
                axis=1,
            )
            total_cfs = step_value + tail_value
            cf_cache[next_index] = total_cfs.copy()
            last_cf_index_computed = next_index
        else:
            total_cfs = cf_cache[next_index]

        # Train model at current regression time.
        reg_time_idx = sim_index[_time_key(float(t_reg))]
        design = build_design_matrix(state_presim, reg_time_idx, contract)
        design = _transform_design_if_supported(
            regressor_backend=regressor_backend,
            design_matrix=design,
            state_paths=state_presim,
            time_idx=reg_time_idx,
        )
        targets = numeraire_fn(float(t_reg)) * total_cfs
        fitted_models_product = _fit_state_models(
            design_matrix=design,
            state_targets=targets,
            regressor_backend=regressor_backend,
        )

        # Save fitted models both for product exercise dates and exposure dates.
        key = _time_key(t_reg)
        if key in exercise_index:
            product_regression_models[exercise_index[key]] = fitted_models_product
        if key in exposure_index:
            exposure_regression_models[exposure_index[key]] = fitted_models_product

    # 3) Main simulation (independent from pre-simulation)
    state_mainsim = simulate_state_paths(
        timeline=simulation_timeline,
        num_paths=num_paths_mainsim,
        num_steps=num_steps,
        seed=seed_mainsim,
    )

    # Initialize all paths as "not yet exercised".
    realized_state = np.ones((num_paths_mainsim, 1), dtype=int)
    discounted_cashflows = np.zeros(num_paths_mainsim, dtype=float)
    exposures = np.zeros((num_paths_mainsim, exposure_timeline.size), dtype=float)

    # 4) Forward valuation on exposure dates
    exercise_cursor = 0
    for exposure_i, t_exp in enumerate(exposure_timeline):
        # First, realize all exercise dates up to current exposure time.
        while (
            exercise_cursor < exercise_times.size
            and exercise_times[exercise_cursor] <= t_exp + 1e-12
        ):
            t_ex = float(exercise_times[exercise_cursor])
            ex_time_idx = sim_index[_time_key(t_ex)]
            spot = state_mainsim["spot"][:, ex_time_idx]
            immediate = contract.payoff(spot)
            design = build_design_matrix(state_mainsim, ex_time_idx, contract)
            design = _transform_design_if_supported(
                regressor_backend=regressor_backend,
                design_matrix=design,
                state_paths=state_mainsim,
                time_idx=ex_time_idx,
            )

            realized_state, new_cfs = _compute_normalized_cashflows(
                contract=contract,
                exercise_time_index=exercise_cursor,
                state_transition_matrix=realized_state,
                immediate_values=immediate,
                numeraire=numeraire_fn(t_ex),
                product_regression_models=product_regression_models,
                design_matrix=design,
                regressor_backend=regressor_backend,
            )
            discounted_cashflows += new_cfs[:, 0]
            exercise_cursor += 1

        # Second, compute exposure as continuation under current realized state.
        exp_time_idx = sim_index[_time_key(float(t_exp))]
        design = build_design_matrix(state_mainsim, exp_time_idx, contract)
        design = _transform_design_if_supported(
            regressor_backend=regressor_backend,
            design_matrix=design,
            state_paths=state_mainsim,
            time_idx=exp_time_idx,
        )
        state_models = exposure_regression_models[exposure_i]
        if state_models is None:
            # Exposure times beyond final exercise/maturity have zero continuation.
            exposures[:, exposure_i] = 0.0
            continue
        state_continuations = _predict_state_values(
            design_matrix=design,
            state_models=state_models,
            regressor_backend=regressor_backend,
        )
        continuation = state_continuations[np.arange(num_paths_mainsim), realized_state[:, 0]]
        exposures[:, exposure_i] = continuation / numeraire_fn(float(t_exp))

    # 5) Aggregate metrics and price
    epe, epe_error = expected_positive_exposure(exposures)
    pfe, pfe_error = potential_future_exposure(exposures, quantile=pfe_quantile)
    price_t0 = float(np.mean(discounted_cashflows))
    price_t0_error = float(
        np.std(discounted_cashflows, ddof=1) / np.sqrt(discounted_cashflows.shape[0])
    )

    return ExposureSimulationResult(
        timeline=exposure_timeline,
        exposures=exposures,
        epe=epe,
        epe_error=epe_error,
        pfe=pfe,
        pfe_error=pfe_error,
        pfe_quantile=float(pfe_quantile),
        price_t0=price_t0,
        price_t0_error=price_t0_error,
        discounted_cashflows=discounted_cashflows,
        product_regression_models=product_regression_models,
        exposure_regression_models=exposure_regression_models,
    )


def run_lsm_exposure_simulation(
    model: (
        BlackScholesModel
        | MultiBlackScholesModel
        | HestonModel
        | MultiHestonModel
    ),
    contract: EquityOptionContract | MaxOptionContract,
    exposure_timeline: np.ndarray,
    num_paths_mainsim: int,
    num_paths_presim: int,
    num_steps: int = 1,
    regression_degree: int = 2,
    basis_type: str = "power",
    pfe_quantile: float = 0.95,
    seed_presim: int = 42,
    seed_mainsim: int = 43,
    regressor_backend: RegressorBackend | None = None,
) -> ExposureSimulationResult:
    """Run LSM exposure simulation for Black-Scholes or Heston"""
    if regression_degree < 0:
        raise ValueError("regression_degree must be >= 0")
    if basis_type not in {"power", "laguerre"}:
        raise ValueError("basis_type must be 'power' or 'laguerre'")
    if regressor_backend is None:
        regressor_backend = LeastSquaresRegressorBackend()


    # Model-specific state simulation and feature construction
    if isinstance(model, (BlackScholesModel, MultiBlackScholesModel)):

        def simulate_state_paths(timeline, num_paths, num_steps, seed):
            return {
                "spot": model.simulate_paths(
                    timeline=timeline,
                    num_paths=num_paths,
                    num_steps=num_steps,
                    seed=seed,
                )
            }

        def build_design_matrix(state_paths, time_idx, option_contract):
            spot = state_paths["spot"][:, time_idx]
            if np.asarray(spot).ndim == 1:
                return basis_1d(spot, regression_degree, basis_type=basis_type)
            scaled_spot = np.asarray(spot, dtype=float) / option_contract.strike
            return spot_basis_nd(
                scaled_spot=scaled_spot,
                degree=regression_degree,
                basis_type=basis_type,
            )

        return _run_exposure_simulation_core(
            contract=contract,
            exposure_timeline=exposure_timeline,
            num_paths_mainsim=num_paths_mainsim,
            num_paths_presim=num_paths_presim,
            num_steps=num_steps,
            pfe_quantile=pfe_quantile,
            seed_presim=seed_presim,
            seed_mainsim=seed_mainsim,
            simulate_state_paths=simulate_state_paths,
            build_design_matrix=build_design_matrix,
            numeraire_fn=model.numeraire,
            regressor_backend=regressor_backend,
        )

    if isinstance(model, (HestonModel, MultiHestonModel)):
        variance_raw = getattr(model, "variance", 1.0)
        variance_arr = np.asarray(variance_raw, dtype=float)
        if variance_arr.ndim == 0:
            variance_ref = max(float(variance_arr), 1e-12)
        else:
            variance_ref = np.maximum(variance_arr.reshape(1, -1), 1e-12)

        def simulate_state_paths(timeline, num_paths, num_steps, seed):
            # Heston state has both spot and variance.
            spot_paths, variance_paths = model.simulate_paths(
                timeline=timeline,
                num_paths=num_paths,
                num_steps=num_steps,
                seed=seed,
            )
            return {"spot": spot_paths, "variance": variance_paths}

        def build_design_matrix(state_paths, time_idx, option_contract):
            # Normalize states for numerical stability in regression.
            spot = state_paths["spot"][:, time_idx]
            variance = state_paths["variance"][:, time_idx]
            scaled_spot = np.asarray(spot, dtype=float) / option_contract.strike
            scaled_variance = np.asarray(variance, dtype=float) / variance_ref
            return stochastic_volatility_basis(
                scaled_spot=scaled_spot,
                scaled_variance=scaled_variance,
                degree=regression_degree,
                basis_type=basis_type,
            )

        return _run_exposure_simulation_core(
            contract=contract,
            exposure_timeline=exposure_timeline,
            num_paths_mainsim=num_paths_mainsim,
            num_paths_presim=num_paths_presim,
            num_steps=num_steps,
            pfe_quantile=pfe_quantile,
            seed_presim=seed_presim,
            seed_mainsim=seed_mainsim,
            simulate_state_paths=simulate_state_paths,
            build_design_matrix=build_design_matrix,
            numeraire_fn=model.numeraire,
            regressor_backend=regressor_backend,
        )

    raise TypeError(
        "model must be BlackScholesModel, MultiBlackScholesModel, HestonModel, or MultiHestonModel"
    )

