from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HestonModel:
    """Heston model using the Euler discretization."""

    spot: float
    rate: float
    volatility: float  # vol-of-vol
    mean: float  # long-run variance (theta)
    speed: float  # mean reversion speed (kappa)
    correlation: float
    dividend_yield: float = 0.0
    calibration_time: float = 0.0

    def __post_init__(self) -> None:
        if abs(self.correlation) > 1.0:
            raise ValueError("correlation must be in [-1, 1]")

    @property
    def variance(self) -> float:
        """Expose initial variance for LSM scaling."""
        return float(self.mean)

    def numeraire(self, time: float) -> float:
        """Return deterministic numeraire ``N(t)=exp(r(t-t0))``."""
        return float(np.exp(self.rate * (float(time) - self.calibration_time)))

    def simulate_paths(
        self,
        timeline: np.ndarray,
        num_paths: int,
        num_steps: int = 1,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate spot and variance paths using Euler steps."""
        timeline = np.asarray(timeline, dtype=float)
        if timeline.ndim != 1 or timeline.size == 0:
            raise ValueError("timeline must be a non-empty 1D array")
        if np.any(np.diff(timeline) < 0.0):
            raise ValueError("timeline must be sorted ascending")
        if num_paths <= 0:
            raise ValueError("num_paths must be > 0")
        if num_steps <= 0:
            raise ValueError("num_steps must be > 0")

        rng = np.random.default_rng(seed)
        spot_paths = np.empty((num_paths, timeline.size), dtype=float)
        variance_paths = np.empty((num_paths, timeline.size), dtype=float)

        spot_state = np.full(num_paths, float(self.spot), dtype=float)
        var_state = np.full(num_paths, float(self.mean), dtype=float)
        spot_paths[:, 0] = spot_state
        variance_paths[:, 0] = var_state

        drift = float(self.rate - self.dividend_yield)
        corr = float(self.correlation)
        sqrt_one_minus = np.sqrt(max(1.0 - corr * corr, 0.0))

        for k in range(1, timeline.size):
            dt_total = float(timeline[k]) - float(timeline[k - 1])
            if dt_total < 0.0:
                raise ValueError("timeline cannot move backwards in time")
            if dt_total == 0.0:
                spot_paths[:, k] = spot_state
                variance_paths[:, k] = var_state
                continue

            dt = dt_total / float(num_steps)
            sqrt_dt = np.sqrt(dt)

            for _ in range(num_steps):
                z1 = rng.standard_normal(num_paths)
                z2 = rng.standard_normal(num_paths)
                z_var = corr * z1 + sqrt_one_minus * z2

                v_prev = np.maximum(var_state, 0.0)

                var_state = (
                    var_state
                    + (-self.speed * (v_prev - self.mean)) * dt
                    + self.volatility * np.sqrt(v_prev) * sqrt_dt * z_var
                )

                v_for_spot = np.maximum(var_state, 0.0)
                spot_state = (
                    spot_state
                    + drift * spot_state * dt
                    + np.sqrt(v_for_spot) * spot_state * sqrt_dt * z1
                )

            spot_paths[:, k] = spot_state
            variance_paths[:, k] = var_state

        return spot_paths, variance_paths


@dataclass(frozen=True)
class MultiHestonModel:
    """Multi-asset Heston model (independent assets)."""

    num_assets: int
    spot: float | np.ndarray
    rate: float
    volatility: float | np.ndarray
    mean: float | np.ndarray
    speed: float | np.ndarray
    correlation: float | np.ndarray
    dividend_yield: float | np.ndarray = 0.0
    calibration_time: float = 0.0

    def _broadcast_param(self, value, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            return np.full(self.num_assets, float(arr), dtype=float)
        if arr.shape == (self.num_assets,):
            return arr.astype(float, copy=False)
        raise ValueError(f"{name} must be scalar or shape ({self.num_assets},)")

    @property
    def variance(self) -> np.ndarray:
        return self._broadcast_param(self.mean, "mean")

    def numeraire(self, time: float) -> float:
        """Return deterministic numeraire ``N(t)=exp(r(t-t0))``."""
        return float(np.exp(self.rate * (float(time) - self.calibration_time)))

    def simulate_paths(
        self,
        timeline: np.ndarray,
        num_paths: int,
        num_steps: int = 1,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate spot and variance paths (Euler)."""
        timeline = np.asarray(timeline, dtype=float)
        if timeline.ndim != 1 or timeline.size == 0:
            raise ValueError("timeline must be a non-empty 1D array")
        if np.any(np.diff(timeline) < 0.0):
            raise ValueError("timeline must be sorted ascending")
        if num_paths <= 0:
            raise ValueError("num_paths must be > 0")
        if num_steps <= 0:
            raise ValueError("num_steps must be > 0")
        if self.num_assets <= 0:
            raise ValueError("num_assets must be > 0")

        spot0 = self._broadcast_param(self.spot, "spot")
        vol = self._broadcast_param(self.volatility, "volatility")
        mean = self._broadcast_param(self.mean, "mean")
        speed = self._broadcast_param(self.speed, "speed")
        corr = self._broadcast_param(self.correlation, "correlation")
        q = self._broadcast_param(self.dividend_yield, "dividend_yield")

        if np.any(np.abs(corr) > 1.0):
            raise ValueError("all correlation values must be in [-1, 1]")

        rng = np.random.default_rng(seed)
        spot_paths = np.empty((num_paths, timeline.size, self.num_assets), dtype=float)
        variance_paths = np.empty((num_paths, timeline.size, self.num_assets), dtype=float)

        spot_state = np.repeat(spot0[None, :], num_paths, axis=0)
        var_state = np.repeat(mean[None, :], num_paths, axis=0)
        spot_paths[:, 0, :] = spot_state
        variance_paths[:, 0, :] = var_state

        drift = float(self.rate)
        corr_row = corr[None, :]
        sqrt_one_minus = np.sqrt(np.maximum(1.0 - corr_row * corr_row, 0.0))

        for k in range(1, timeline.size):
            dt_total = float(timeline[k]) - float(timeline[k - 1])
            if dt_total < 0.0:
                raise ValueError("timeline cannot move backwards in time")
            if dt_total == 0.0:
                spot_paths[:, k, :] = spot_state
                variance_paths[:, k, :] = var_state
                continue

            dt = dt_total / float(num_steps)
            sqrt_dt = np.sqrt(dt)
            q_row = q[None, :]
            mean_row = mean[None, :]
            speed_row = speed[None, :]
            vol_row = vol[None, :]

            for _ in range(num_steps):
                z1 = rng.standard_normal((num_paths, self.num_assets))
                z2 = rng.standard_normal((num_paths, self.num_assets))
                z_var = corr_row * z1 + sqrt_one_minus * z2

                v_prev = np.maximum(var_state, 0.0)
                var_state = (
                    var_state
                    + (-speed_row * (v_prev - mean_row)) * dt
                    + vol_row * np.sqrt(v_prev) * sqrt_dt * z_var
                )

                v_for_spot = np.maximum(var_state, 0.0)
                spot_state = (
                    spot_state
                    + (drift - q_row) * spot_state * dt
                    + np.sqrt(v_for_spot) * spot_state * sqrt_dt * z1
                )

            spot_paths[:, k, :] = spot_state
            variance_paths[:, k, :] = var_state

        return spot_paths, variance_paths

