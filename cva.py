from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PiecewiseConstantHazardCurve:
    """Piecewise-constant hazard curve over increasing maturities."""

    maturities: np.ndarray
    hazard_rates: np.ndarray

    def __post_init__(self) -> None:
        """Normalize arrays and validate hazard-curve input."""
        maturities = np.asarray(self.maturities, dtype=float)
        hazard_rates = np.asarray(self.hazard_rates, dtype=float)
        if maturities.ndim != 1 or hazard_rates.ndim != 1:
            raise ValueError("maturities and hazard_rates must be 1D arrays")
        if maturities.size == 0 or hazard_rates.size == 0:
            raise ValueError("maturities and hazard_rates cannot be empty")
        if maturities.size != hazard_rates.size:
            raise ValueError("maturities and hazard_rates must have the same length")
        if np.any(np.diff(maturities) <= 0.0):
            raise ValueError("maturities must be strictly increasing")
        if np.any(hazard_rates < 0.0):
            raise ValueError("hazard_rates must be non-negative")

        object.__setattr__(self, "maturities", maturities)
        object.__setattr__(self, "hazard_rates", hazard_rates)

    def integrated_hazard(self, t: float) -> float:
        """Compute integrated hazard ``H(t)=int_0^t lambda(u)du``."""
        t = float(max(t, 0.0))
        acc = 0.0
        previous = 0.0

        for maturity, hazard in zip(self.maturities, self.hazard_rates):
            # Integrate piecewise-constant segment by segment.
            if t <= maturity:
                acc += hazard * (t - previous)
                return acc
            acc += hazard * (maturity - previous)
            previous = maturity

        acc += self.hazard_rates[-1] * (t - self.maturities[-1])
        return acc

    def survival_probability(self, t1: float, t2: float | None = None) -> float:
        """Return survival probability ``S(0,t1)`` or ``S(t1,t2)``."""
        if t2 is None:
            return float(np.exp(-self.integrated_hazard(t1)))
        return float(np.exp(-(self.integrated_hazard(t2) - self.integrated_hazard(t1))))


def compute_cva(
    exposures: np.ndarray,
    timeline: np.ndarray,
    hazard_curve: PiecewiseConstantHazardCurve,
    recovery_rate: float,
) -> tuple[float, float, np.ndarray]:
    """Compute unilateral CVA from discounted exposure paths.

    Args:
        exposures: Pathwise discounted exposures, shape ``(num_paths, num_times)``.
        timeline: Exposure times corresponding to ``exposures`` columns.
        hazard_curve: Deterministic hazard curve.
        recovery_rate: Counterparty recovery rate in ``[0, 1]``.

    Returns:
        Tuple ``(cva, cva_error, pathwise_cva)``.
    """
    exposures = np.asarray(exposures, dtype=float)
    timeline = np.asarray(timeline, dtype=float)
    if exposures.ndim != 2:
        raise ValueError("exposures must be a 2D array [num_paths, num_times]")
    if timeline.ndim != 1:
        raise ValueError("timeline must be a 1D array")
    if exposures.shape[1] != timeline.size:
        raise ValueError("timeline length must match exposure time dimension")
    if timeline.size < 2:
        raise ValueError("timeline must include at least two points for CVA")
    if not (0.0 <= recovery_rate <= 1.0):
        raise ValueError("recovery_rate must be in [0, 1]")

    positive = np.maximum(exposures, 0.0)
    # S(0, t_k)
    survival = np.array(
        [hazard_curve.survival_probability(t) for t in timeline[:-1]],
        dtype=float,
    )
    # S(t_k, t_{k+1})
    conditional_survival = np.array(
        [
            hazard_curve.survival_probability(timeline[k], timeline[k + 1])
            for k in range(timeline.size - 1)
        ],
        dtype=float,
    )
    # q_k = S(0, t_k) * (1 - S(t_k, t_{k+1}))
    default_prob = survival * (1.0 - conditional_survival)

    # Rectangle rule on each interval [t_k, t_{k+1}] with exposure at t_k.
    pathwise = np.sum(positive[:, :-1] * default_prob[None, :], axis=1)
    pathwise *= (1.0 - float(recovery_rate))

    cva = float(pathwise.mean())
    error = float(pathwise.std(ddof=1) / np.sqrt(pathwise.shape[0]))
    return cva, error, pathwise

