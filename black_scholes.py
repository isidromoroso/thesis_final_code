from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlackScholesModel:
    """Single-asset Black-Scholes model with exact lognormal stepping."""

    spot: float
    rate: float
    sigma: float
    calibration_time: float = 0.0

    def numeraire(self, time: float) -> float:
        """Return deterministic numeraire ``N(t)=exp(r(t-t0))``."""
        return float(np.exp(self.rate * (float(time) - self.calibration_time)))

    def simulate_paths(
        self,
        timeline: np.ndarray,
        num_paths: int,
        num_steps: int = 1,
        seed: int | None = None,
    ) -> np.ndarray:
        """Simulate spot paths on a timeline.

        Args:
            timeline: Simulation times (ascending).
            num_paths: Number of Monte Carlo paths.
            num_steps: Sub-steps between timeline points.
            seed: Random seed for reproducibility.

        Returns:
            Array with shape ``(num_paths, len(timeline))``.
        """
        # Convert and validate user input once at function boundary.
        timeline = np.asarray(timeline, dtype=float)
        if timeline.ndim != 1 or timeline.size == 0:
            raise ValueError("timeline must be a non-empty 1D array")
        if np.any(np.diff(timeline) < 0.0):
            raise ValueError("timeline must be sorted ascending")
        if num_paths <= 0:
            raise ValueError("num_paths must be > 0")
        if num_steps <= 0:
            raise ValueError("num_steps must be > 0")

        # Use local RNG to keep simulation reproducible and side-effect free.
        rng = np.random.default_rng(seed)
        paths = np.empty((num_paths, timeline.size), dtype=float)
        state = np.full(num_paths, float(self.spot), dtype=float)
        t_prev = float(self.calibration_time)

        for idx, t_now in enumerate(timeline):
            dt_total = float(t_now) - t_prev
            if dt_total < 0.0:
                raise ValueError("timeline cannot move backwards in time")

            if dt_total > 0.0:
                dt = dt_total / float(num_steps)
                drift = (self.rate - 0.5 * self.sigma * self.sigma) * dt
                vol_step = self.sigma * np.sqrt(dt)

                # Exact lognormal evolution under Black-Scholes.
                for _ in range(num_steps):
                    z = rng.standard_normal(num_paths)
                    state = state * np.exp(drift + vol_step * z)
                    t_prev += dt

            # Store simulated state at requested timeline index.
            paths[:, idx] = state

        return paths


@dataclass(frozen=True)
class MultiBlackScholesModel:
    """Multi-asset Black-Scholes model with independent assets.

    Cross-asset correlation is zero in this simplified variant.
    """

    num_assets: int
    spot: float | np.ndarray
    rate: float
    sigma: float | np.ndarray
    dividend_yield: float | np.ndarray = 0.0
    calibration_time: float = 0.0

    def _broadcast_param(self, value, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            return np.full(self.num_assets, float(arr), dtype=float)
        if arr.shape == (self.num_assets,):
            return arr.astype(float, copy=False)
        raise ValueError(f"{name} must be scalar or shape ({self.num_assets},)")

    def numeraire(self, time: float) -> float:
        """Return deterministic numeraire ``N(t)=exp(r(t-t0))``."""
        return float(np.exp(self.rate * (float(time) - self.calibration_time)))

    def simulate_paths(
        self,
        timeline: np.ndarray,
        num_paths: int,
        num_steps: int = 1,
        seed: int | None = None,
    ) -> np.ndarray:
        """Simulate multi-asset spot paths.

        Returns:
            Array with shape ``(num_paths, len(timeline), num_assets)``.
        """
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
        sigma = self._broadcast_param(self.sigma, "sigma")
        q = self._broadcast_param(self.dividend_yield, "dividend_yield")

        rng = np.random.default_rng(seed)
        paths = np.empty((num_paths, timeline.size, self.num_assets), dtype=float)
        state = np.repeat(spot0[None, :], num_paths, axis=0)
        t_prev = float(self.calibration_time)

        sigma_row = sigma[None, :]
        q_row = q[None, :]

        for idx, t_now in enumerate(timeline):
            dt_total = float(t_now) - t_prev
            if dt_total < 0.0:
                raise ValueError("timeline cannot move backwards in time")

            if dt_total > 0.0:
                dt = dt_total / float(num_steps)
                drift = (self.rate - q_row - 0.5 * sigma_row * sigma_row) * dt
                vol_step = sigma_row * np.sqrt(dt)
                for _ in range(num_steps):
                    z = rng.standard_normal((num_paths, self.num_assets))
                    state = state * np.exp(drift + vol_step * z)
                    t_prev += dt

            paths[:, idx, :] = state

        return paths

