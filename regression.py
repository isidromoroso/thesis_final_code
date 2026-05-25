from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.polynomial.laguerre import lagval


class RegressorBackend(ABC):

    @abstractmethod
    def fit(self, design: np.ndarray, targets: np.ndarray):
        """Fit a regression model and return a fitted model object."""

    @abstractmethod
    def predict(self, model, design: np.ndarray) -> np.ndarray:
        """Predict continuation values from a fitted model."""


class LeastSquaresRegressorBackend(RegressorBackend):

    def fit(self, design: np.ndarray, targets: np.ndarray):
        solution, _, _, _ = np.linalg.lstsq(design, targets, rcond=None)
        return solution

    def predict(self, model, design: np.ndarray) -> np.ndarray:
        return np.asarray(design @ model, dtype=float)

class RandomFeatureLiftMixin:

    def __init__(
        self,
        *args,
        lifted_dim: int = 0,
        lift_random_state: int = 2026,
        lift_activation: str = "tanh",
        **kwargs,
    ) -> None:
        self.lifted_dim = int(lifted_dim)
        self.lift_random_state = int(lift_random_state)
        self.lift_activation = str(lift_activation)
        self._lift_rng = np.random.default_rng(self.lift_random_state)
        self._lift_weights = None
        self._lift_bias = None
        self._lift_input_dim = None
        super().__init__(*args, **kwargs)

    def _lift_activate(self, values: np.ndarray) -> np.ndarray:
        if self.lift_activation == "relu":
            return np.maximum(values, 0.0)
        if self.lift_activation == "leaky_relu":
            return np.where(values > 0.0, values, 0.1 * values)
        return np.tanh(values)

    def _ensure_lift(self, input_dim: int) -> None:
        if self.lifted_dim <= 0:
            return
        if self._lift_weights is not None and self._lift_input_dim == input_dim:
            return
        scale = 1.0 / np.sqrt(max(input_dim, 1))
        self._lift_weights = self._lift_rng.standard_normal((input_dim, self.lifted_dim)) * scale
        self._lift_bias = self._lift_rng.standard_normal(self.lifted_dim)
        self._lift_input_dim = int(input_dim)

    def _lift_design(self, design: np.ndarray) -> np.ndarray:
        design = np.asarray(design, dtype=float)
        if self.lifted_dim <= 0:
            return design
        self._ensure_lift(design.shape[1])
        lifted = self._lift_activate(design @ self._lift_weights + self._lift_bias)
        return np.column_stack([design, lifted])

    def transform_design(
        self,
        *,
        design: np.ndarray,
        state_paths: dict[str, np.ndarray],
        time_idx: int,
    ) -> np.ndarray:
        del state_paths, time_idx
        return self._lift_design(design)


class FastRandomizedFeatureRegressorBackend(RegressorBackend):

    def __init__(
        self,
        hidden_size: int = 80,
        ridge_lambda: float = 1e-8,
        random_state: int = 12345,
        activation: str = "leaky_relu",
    ) -> None:
        if hidden_size <= 0:
            raise ValueError("hidden_size must be > 0")
        if ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be >= 0")
        self.hidden_size = int(hidden_size)
        self.ridge_lambda = float(ridge_lambda)
        self.random_state = int(random_state)
        self.activation = str(activation)
        self._rng = np.random.default_rng(self.random_state)
        self._weights = None
        self._bias = None
        self._input_dim = None

    def _activate(self, values: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(values, 0.0)
        if self.activation == "tanh":
            return np.tanh(values)
        return np.where(values > 0.0, values, 0.1 * values)

    def _ensure_projection(self, input_dim: int) -> None:
        if self._weights is not None and self._input_dim == input_dim:
            return
        scale = 1.0 / np.sqrt(max(input_dim, 1))
        self._weights = self._rng.standard_normal((input_dim, self.hidden_size)) * scale
        self._bias = self._rng.standard_normal(self.hidden_size)
        self._input_dim = int(input_dim)

    def _build_reg_input(self, design: np.ndarray) -> np.ndarray:
        design = np.asarray(design, dtype=float)
        self._ensure_projection(design.shape[1])
        hidden = self._activate(design @ self._weights + self._bias)
        return np.column_stack([hidden, np.ones((hidden.shape[0], 1), dtype=float)])

    def fit(self, design: np.ndarray, targets: np.ndarray):
        design = np.asarray(design, dtype=float)
        targets = np.asarray(targets, dtype=float).reshape(-1)
        reg_input = self._build_reg_input(design)
        if reg_input.shape[0] != targets.shape[0]:
            raise ValueError("design and targets must have same number of rows")

        gram = reg_input.T @ reg_input
        if self.ridge_lambda > 0.0:
            gram = gram + self.ridge_lambda * np.eye(gram.shape[0], dtype=float)
        rhs = reg_input.T @ targets
        beta = np.linalg.solve(gram, rhs)
        return beta

    def predict(self, model, design: np.ndarray) -> np.ndarray:
        beta = model
        design = np.asarray(design, dtype=float)
        self._ensure_projection(design.shape[1])
        hidden = self._activate(design @ self._weights + self._bias)
        reg_input = np.column_stack([hidden, np.ones((hidden.shape[0], 1), dtype=float)])
        return np.asarray(reg_input @ beta, dtype=float)


class RandomizedFeatureRegressorBackend(RegressorBackend):

    def __init__(
        self,
        hidden_size: int = 80,
        ridge_lambda: float = 1e-8,
        factors: tuple[float, ...] = (1.0,),
        random_state: int | None = 12345,
        activation: str = "leaky_relu",
        reinit_each_fit: bool = False,
    ) -> None:
        if hidden_size <= 0:
            raise ValueError("hidden_size must be > 0")
        if ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be >= 0")
        self.hidden_size = int(hidden_size)
        self.ridge_lambda = float(ridge_lambda)
        self.factors = tuple(float(v) for v in factors)
        self.activation = str(activation)
        self.random_state = random_state
        self.reinit_each_fit = bool(reinit_each_fit)
        self._fit_calls = 0
        self._reservoir = None
        self._reservoir_state_size = None

    def _build_activation(self):
        """Build Torch activation object."""
        try:
            import torch
        except Exception as exc: 
            raise RuntimeError("RandomizedFeatureRegressorBackend requires torch.") from exc

        activation = self.activation.lower()
        if activation == "tanh":
            return torch.nn.Tanh()
        if activation == "softplus":
            beta = self.factors[1] if len(self.factors) > 1 else 1.0
            return torch.nn.Softplus(beta=beta)
        if activation == "gelu":
            return torch.nn.GELU()
        if activation == "silu":
            return torch.nn.SiLU()
        if activation == "elu":
            alpha = self.factors[1] if len(self.factors) > 1 else 1.0
            return torch.nn.ELU(alpha=alpha)
        negative_slope = self.factors[0] / 2.0 if len(self.factors) > 0 else 0.5
        return torch.nn.LeakyReLU(negative_slope)

    def _get_or_init_reservoir(self, state_size: int):
        """Create reservoir once and reuse it across all fit/predict calls."""
        try:
            import torch
            from . import torch_random_networks
        except Exception as exc:  
            raise RuntimeError("RandomizedFeatureRegressorBackend requires local torch random networks.") from exc

        needs_init = self._reservoir is None or self._reservoir_state_size != state_size
        if needs_init:
            if self.random_state is not None:
                torch.manual_seed(int(self.random_state))
            self._reservoir = torch_random_networks.Reservoir2(
                hidden_size=self.hidden_size,
                state_size=state_size,
                factors=self.factors,
                activation=self._build_activation(),
            )
            self._reservoir_state_size = int(state_size)
        if self.reinit_each_fit:
            if self.random_state is not None:
                torch.manual_seed(int(self.random_state) + self._fit_calls)
            self._reservoir.init()
        return self._reservoir

    def fit(self, design: np.ndarray, targets: np.ndarray):
        design = np.asarray(design, dtype=float)
        targets = np.asarray(targets, dtype=float).reshape(-1)
        if design.shape[0] != targets.shape[0]:
            raise ValueError("design and targets must have the same number of rows")
        self._fit_calls += 1

        try:
            import torch
        except Exception as exc: 
            raise RuntimeError("RandomizedFeatureRegressorBackend requires torch.") from exc

        reservoir = self._get_or_init_reservoir(design.shape[1])
        x_torch = torch.from_numpy(design.astype(np.float32, copy=False))
        hidden = reservoir(x_torch).detach().cpu().numpy().astype(float, copy=False)
        reg_mat = np.column_stack([hidden, np.ones((hidden.shape[0], 1), dtype=float)])

        gram = reg_mat.T @ reg_mat
        if self.ridge_lambda > 0.0:
            gram = gram + self.ridge_lambda * np.eye(gram.shape[0], dtype=float)
        rhs = reg_mat.T @ targets
        beta = np.linalg.solve(gram, rhs)
        return reservoir, beta

    def predict(self, model, design: np.ndarray) -> np.ndarray:
        reservoir, beta = model
        design = np.asarray(design, dtype=float)
        try:
            import torch
        except Exception as exc: 
            raise RuntimeError("RandomizedFeatureRegressorBackend requires torch.") from exc

        x_torch = torch.from_numpy(design.astype(np.float32, copy=False))
        hidden = reservoir(x_torch).detach().cpu().numpy().astype(float, copy=False)
        reg_mat = np.column_stack([hidden, np.ones((hidden.shape[0], 1), dtype=float)])
        return np.asarray(reg_mat @ beta, dtype=float)


class TorchRandomizedFeatureRegressorBackend(RegressorBackend):

    def __init__(
        self,
        hidden_size: int = 80,
        ridge_lambda: float = 1e-8,
        factors: tuple[float, ...] = (1.0,),
        random_state: int | None = 12345,
        activation: str = "leaky_relu",
        reinit_each_fit: bool = False,
        device: str | None = None,
        dtype: str = "float64",
    ) -> None:
        if hidden_size <= 0:
            raise ValueError("hidden_size must be > 0")
        if ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be >= 0")
        self.hidden_size = int(hidden_size)
        self.ridge_lambda = float(ridge_lambda)
        self.factors = tuple(float(v) for v in factors)
        self.random_state = random_state
        self.activation = str(activation)
        self.reinit_each_fit = bool(reinit_each_fit)
        self.device = device
        self.dtype = str(dtype)
        self._fit_calls = 0
        self._reservoir = None
        self._reservoir_state_size = None
        self._torch_dtype = None
        self._torch_device = None

    def _resolve_torch_context(self):
        try:
            import torch
        except Exception as exc:
            raise RuntimeError("TorchRandomizedFeatureRegressorBackend requires torch.") from exc

        if self._torch_device is None:
            if self.device is None:
                self._torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self._torch_device = torch.device(self.device)
        if self._torch_dtype is None:
            self._torch_dtype = torch.float64 if self.dtype.lower() in {"float64", "double"} else torch.float32
        return torch

    def _build_activation(self, torch_module):
        activation = self.activation.lower()
        if activation == "tanh":
            return torch_module.nn.Tanh()
        if activation == "softplus":
            beta = self.factors[1] if len(self.factors) > 1 else 1.0
            return torch_module.nn.Softplus(beta=beta)
        if activation == "gelu":
            return torch_module.nn.GELU()
        if activation == "silu":
            return torch_module.nn.SiLU()
        if activation == "elu":
            alpha = self.factors[1] if len(self.factors) > 1 else 1.0
            return torch_module.nn.ELU(alpha=alpha)
        negative_slope = self.factors[0] / 2.0 if len(self.factors) > 0 else 0.5
        return torch_module.nn.LeakyReLU(negative_slope)

    def _get_or_init_reservoir(self, state_size: int):
        torch = self._resolve_torch_context()
        try:
            from . import torch_random_networks
        except Exception as exc: 
            raise RuntimeError("TorchRandomizedFeatureRegressorBackend requires local torch random networks.") from exc

        needs_init = self._reservoir is None or self._reservoir_state_size != state_size
        if needs_init:
            if self.random_state is not None:
                torch.manual_seed(int(self.random_state))
            self._reservoir = torch_random_networks.Reservoir2(
                hidden_size=self.hidden_size,
                state_size=state_size,
                factors=self.factors,
                activation=self._build_activation(torch),
            ).to(device=self._torch_device)
            self._reservoir_state_size = int(state_size)
        if self.reinit_each_fit:
            if self.random_state is not None:
                torch.manual_seed(int(self.random_state) + self._fit_calls)
            self._reservoir.init()
        return self._reservoir

    def _to_torch_2d(self, values: np.ndarray):
        torch = self._resolve_torch_context()
        return torch.as_tensor(values, dtype=self._torch_dtype, device=self._torch_device)

    def fit(self, design: np.ndarray, targets: np.ndarray):
        design = np.asarray(design, dtype=float)
        targets = np.asarray(targets, dtype=float).reshape(-1)
        if design.shape[0] != targets.shape[0]:
            raise ValueError("design and targets must have the same number of rows")
        self._fit_calls += 1

        torch = self._resolve_torch_context()
        reservoir = self._get_or_init_reservoir(design.shape[1])

        x_torch = self._to_torch_2d(design)
        y_torch = self._to_torch_2d(targets.reshape(-1, 1))

        with torch.no_grad():
            hidden = reservoir(x_torch.to(dtype=torch.float32)).to(dtype=self._torch_dtype)
            ones = torch.ones((hidden.shape[0], 1), dtype=self._torch_dtype, device=self._torch_device)
            reg_mat = torch.cat([hidden, ones], dim=1)
            if self.ridge_lambda > 0.0:
                # Stable ridge via augmented least squares:
                # argmin ||Ax-y||^2 + lambda||x||^2
                # == argmin ||[A; sqrt(lambda)I]x - [y; 0]||^2
                dim = reg_mat.shape[1]
                ridge_eye = torch.sqrt(torch.tensor(self.ridge_lambda, dtype=self._torch_dtype, device=self._torch_device))
                aug_A = torch.cat(
                    [
                        reg_mat,
                        ridge_eye * torch.eye(dim, dtype=self._torch_dtype, device=self._torch_device),
                    ],
                    dim=0,
                )
                aug_y = torch.cat(
                    [
                        y_torch,
                        torch.zeros((dim, 1), dtype=self._torch_dtype, device=self._torch_device),
                    ],
                    dim=0,
                )
                beta = torch.linalg.lstsq(aug_A, aug_y).solution.reshape(-1)
            else:
                beta = torch.linalg.lstsq(reg_mat, y_torch).solution.reshape(-1)

        if self.reinit_each_fit:
            state_dict = {
                key: value.detach().clone()
                for key, value in reservoir.state_dict().items()
            }
            return state_dict, beta.detach().clone()
        return beta

    def predict(self, model, design: np.ndarray) -> np.ndarray:
        design = np.asarray(design, dtype=float)
        torch = self._resolve_torch_context()
        reservoir = self._get_or_init_reservoir(design.shape[1])
        beta = model
        if (
            isinstance(model, tuple)
            and len(model) == 2
            and isinstance(model[0], dict)
        ):
            state_dict, beta = model
            reservoir.load_state_dict(state_dict, strict=True)

        with torch.no_grad():
            x_torch = self._to_torch_2d(design)
            hidden = reservoir(x_torch.to(dtype=torch.float32)).to(dtype=self._torch_dtype)
            ones = torch.ones((hidden.shape[0], 1), dtype=self._torch_dtype, device=self._torch_device)
            reg_mat = torch.cat([hidden, ones], dim=1)
            pred = reg_mat @ beta
        return pred.detach().cpu().numpy().astype(float, copy=False)


class NeuralNetworkRegressorBackend(RegressorBackend):
    """NLSM backend aligned with Torch implementation."""

    def __init__(
        self,
        hidden_size: int = 40,
        nb_iters: int = 20,
        batch_size: int = 2000,
        learning_rate_init: float = 1e-3,
        random_state: int | None = 12345,
        use_double_precision: bool = True,
        warm_start: bool = True,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.nb_iters = int(nb_iters)
        self.batch_size = int(batch_size)
        self.learning_rate_init = float(learning_rate_init)
        self.random_state = random_state
        self.use_double_precision = bool(use_double_precision)
        self.warm_start = bool(warm_start)
        self._network = None
        self._input_size = None
        self._fit_calls = 0

    def _build_network(self, input_size: int):
        try:
            import torch
            from . import torch_random_networks
        except Exception as exc: 
            raise RuntimeError("NeuralNetworkRegressorBackend requires torch and local torch random networks.") from exc

        if self.random_state is not None:
            torch.manual_seed(int(self.random_state) + self._fit_calls)

        network = torch_random_networks.NetworkNLSM(input_size, hidden_size=self.hidden_size)
        if self.use_double_precision:
            network = network.double()
        else:
            network = network.float()
        for module in network.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                module.bias.data.fill_(0.01)
        return network

    def fit(self, design: np.ndarray, targets: np.ndarray):
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
            import torch.utils.data as tdata
        except Exception as exc: 
            raise RuntimeError("NeuralNetworkRegressorBackend requires torch.") from exc

        design = np.asarray(design, dtype=float)
        targets = np.asarray(targets, dtype=float).reshape(-1)
        if design.shape[0] != targets.shape[0]:
            raise ValueError("design and targets must have the same number of rows")
        self._fit_calls += 1

        if (
            self._network is None
            or self._input_size != design.shape[1]
            or not self.warm_start
        ):
            self._network = self._build_network(design.shape[1])
            self._input_size = int(design.shape[1])

        dtype = torch.float64 if self.use_double_precision else torch.float32
        x = torch.from_numpy(design).to(dtype=dtype)
        y = torch.from_numpy(targets).to(dtype=dtype).view(-1, 1)

        optimizer = optim.Adam(self._network.parameters(), lr=self.learning_rate_init)
        self._network.train(True)
        for _ in range(self.nb_iters):
            sampler = tdata.BatchSampler(
                tdata.RandomSampler(range(len(x)), replacement=False),
                batch_size=self.batch_size,
                drop_last=False,
            )
            for batch in sampler:
                optimizer.zero_grad()
                pred = self._network(x[batch])
                loss = nn.MSELoss(reduction="mean")(pred, y[batch])
                loss.backward()
                optimizer.step()
        return self._network

    def predict(self, model, design: np.ndarray) -> np.ndarray:
        try:
            import torch
        except Exception as exc:
            raise RuntimeError("NeuralNetworkRegressorBackend requires torch.") from exc

        design = np.asarray(design, dtype=float)
        dtype = torch.float64 if self.use_double_precision else torch.float32
        x = torch.from_numpy(design).to(dtype=dtype)
        model.train(False)
        pred = model(x).view(design.shape[0]).detach().cpu().numpy()
        return np.asarray(pred, dtype=float)


def polynomial_basis_1d(values: np.ndarray, degree: int) -> np.ndarray:
    """Build a 1D polynomial basis matrix."""
    if degree < 0:
        raise ValueError("degree must be >= 0")
    values = np.asarray(values, dtype=float)
    return np.stack([values**k for k in range(degree + 1)], axis=1)


def laguerre_basis_1d(values: np.ndarray, degree: int) -> np.ndarray:
    """Build a 1D Laguerre basis matrix."""
    if degree < 0:
        raise ValueError("degree must be >= 0")
    values = np.asarray(values, dtype=float)
    values = np.maximum(values, 1e-8)

    columns = []
    for order in range(degree + 1):
        coeffs = np.zeros(order + 1)
        coeffs[-1] = 1.0
        columns.append(lagval(values, coeffs))
    return np.column_stack(columns)


def power_basis_sv(
    scaled_spot: np.ndarray,
    scaled_variance: np.ndarray,
    degree: int,
) -> np.ndarray:
    """Build the stochastic-volatility power basis."""
    if degree < 0:
        raise ValueError("degree must be >= 0")

    scaled_spot = np.asarray(scaled_spot, dtype=float)
    scaled_variance = np.asarray(scaled_variance, dtype=float)
    if scaled_spot.shape != scaled_variance.shape:
        raise ValueError("scaled_spot and scaled_variance must have the same shape")

    if scaled_spot.ndim == 1:
        s_basis = np.column_stack([scaled_spot**power for power in range(degree + 1)])
        if degree == 0:
            return s_basis
        v_basis = np.column_stack([scaled_variance**power for power in range(1, degree + 1)])
        return np.column_stack([s_basis, v_basis])

    if scaled_spot.ndim != 2:
        raise ValueError("scaled_spot/scaled_variance must be 1D or 2D")

    num_paths, num_assets = scaled_spot.shape
    columns = [np.ones(num_paths, dtype=float)]
    for power in range(1, degree + 1):
        columns.append(scaled_spot**power)
    for power in range(1, degree + 1):
        columns.append(scaled_variance**power)

    if degree >= 2:
        for i in range(num_assets):
            for j in range(i + 1, num_assets):
                columns.append(scaled_spot[:, i] * scaled_spot[:, j])
        for i in range(num_assets):
            for j in range(i + 1, num_assets):
                columns.append(scaled_variance[:, i] * scaled_variance[:, j])
        columns.append(scaled_spot * scaled_variance)

    return np.column_stack(columns)


def laguerre_basis_sv(
    scaled_spot: np.ndarray,
    scaled_variance: np.ndarray,
    degree: int,
) -> np.ndarray:
    """Build the stochastic-volatility Laguerre basis."""
    if degree < 0:
        raise ValueError("degree must be >= 0")

    scaled_spot = np.asarray(scaled_spot, dtype=float)
    scaled_variance = np.asarray(scaled_variance, dtype=float)
    if scaled_spot.shape != scaled_variance.shape:
        raise ValueError("scaled_spot and scaled_variance must have the same shape")

    scaled_spot = np.maximum(scaled_spot, 1e-8)
    scaled_variance = np.maximum(scaled_variance, 1e-8)

    if scaled_spot.ndim == 1:
        spot_basis = []
        for order in range(degree + 1):
            coeffs = np.zeros(order + 1)
            coeffs[-1] = 1.0
            spot_basis.append(lagval(scaled_spot, coeffs))
        if degree == 0:
            return np.column_stack(spot_basis)
        variance_basis = []
        for order in range(1, degree + 1):
            coeffs = np.zeros(order + 1)
            coeffs[-1] = 1.0
            variance_basis.append(lagval(scaled_variance, coeffs))
        return np.column_stack(spot_basis + variance_basis)

    if scaled_spot.ndim != 2:
        raise ValueError("scaled_spot/scaled_variance must be 1D or 2D")

    num_paths, num_assets = scaled_spot.shape
    columns = [np.ones(num_paths, dtype=float)]

    for order in range(1, degree + 1):
        coeffs = np.zeros(order + 1)
        coeffs[-1] = 1.0
        columns.append(lagval(scaled_spot, coeffs))
    for order in range(1, degree + 1):
        coeffs = np.zeros(order + 1)
        coeffs[-1] = 1.0
        columns.append(lagval(scaled_variance, coeffs))

    if degree >= 2:
        l1_spot = lagval(scaled_spot, np.array([0.0, 1.0]))
        l1_var = lagval(scaled_variance, np.array([0.0, 1.0]))
        for i in range(num_assets):
            for j in range(i + 1, num_assets):
                columns.append(l1_spot[:, i] * l1_spot[:, j])
        for i in range(num_assets):
            for j in range(i + 1, num_assets):
                columns.append(l1_var[:, i] * l1_var[:, j])
        columns.append(l1_spot * l1_var)

    return np.column_stack(columns)


def basis_1d(values: np.ndarray, degree: int, basis_type: str) -> np.ndarray:
    """Build 1D basis with selected type."""
    if basis_type == "power":
        return polynomial_basis_1d(values, degree)
    if basis_type == "laguerre":
        return laguerre_basis_1d(values, degree)
    raise ValueError("basis_type must be 'power' or 'laguerre'")


def stochastic_volatility_basis(
    scaled_spot: np.ndarray,
    scaled_variance: np.ndarray,
    degree: int,
    basis_type: str,
) -> np.ndarray:
    """Build stochastic-volatility basis with selected type."""
    if basis_type == "power":
        return power_basis_sv(scaled_spot, scaled_variance, degree)
    if basis_type == "laguerre":
        return laguerre_basis_sv(scaled_spot, scaled_variance, degree)
    raise ValueError("basis_type must be 'power' or 'laguerre'")


def spot_basis_nd(scaled_spot: np.ndarray, degree: int, basis_type: str) -> np.ndarray:
    """Build multi-asset basis for spot-only models."""
    scaled_spot = np.asarray(scaled_spot, dtype=float)
    if scaled_spot.ndim == 1:
        return basis_1d(scaled_spot, degree, basis_type)
    if scaled_spot.ndim != 2:
        raise ValueError("scaled_spot must be 1D or 2D")

    num_paths, num_assets = scaled_spot.shape
    columns = [np.ones(num_paths, dtype=float)]

    if basis_type == "power":
        for order in range(1, degree + 1):
            columns.append(scaled_spot**order)
    elif basis_type == "laguerre":
        for order in range(1, degree + 1):
            coeffs = np.zeros(order + 1)
            coeffs[-1] = 1.0
            columns.append(lagval(scaled_spot, coeffs))
    else:
        raise ValueError("basis_type must be 'power' or 'laguerre'")

    if degree >= 2:
        if basis_type == "power":
            first = scaled_spot
        else:
            first = lagval(scaled_spot, np.array([0.0, 1.0]))
        for i in range(num_assets):
            for j in range(i + 1, num_assets):
                columns.append(first[:, i] * first[:, j])

    return np.column_stack(columns)
