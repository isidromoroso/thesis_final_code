from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class OptionType(str, Enum):
    """Option direction."""

    CALL = "call"
    PUT = "put"


def build_american_exercise_times(maturity: float, num_exercise_dates: int) -> np.ndarray:
    """Build evenly spaced American-style exercise dates.

    Args:
        maturity: Final maturity.
        num_exercise_dates: Number of possible exercise dates.

    Returns:
        1D array of exercise dates.
    """
    if num_exercise_dates < 1:
        raise ValueError("num_exercise_dates must be >= 1")
    if maturity <= 0.0:
        raise ValueError("maturity must be > 0")
    if num_exercise_dates == 1:
        return np.array([float(maturity)], dtype=float)

def _validate_strictly_increasing(values: np.ndarray, name: str) -> None:
    """Validate that a timeline is strictly increasing."""
    if values.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    if values.size == 0:
        raise ValueError(f"{name} cannot be empty")
    if np.any(np.diff(values) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")

@dataclass(frozen=True)
class EquityOptionContract:
    """Equity option contract used by the simplified AMC engine."""

    strike: float
    option_type: OptionType
    exercise_times: np.ndarray

    def __post_init__(self) -> None:
        """Normalize and validate inputs."""
        # Convert to numpy array once so downstream code can rely on ndarray ops.
        exercise_times = np.asarray(self.exercise_times, dtype=float)
        _validate_strictly_increasing(exercise_times, "exercise_times")
        if self.strike <= 0.0:
            raise ValueError("strike must be > 0")
        object.__setattr__(self, "exercise_times", exercise_times)

    @classmethod
    def american(
        cls,
        strike: float,
        maturity: float,
        num_exercise_dates: int,
        option_type: OptionType,
    ) -> "EquityOptionContract":
        """Create an American option with evenly spaced exercise dates."""
        return cls(
            strike=float(strike),
            option_type=option_type,
            exercise_times=build_american_exercise_times(
                maturity=float(maturity),
                num_exercise_dates=int(num_exercise_dates),
            ),
        )

    @classmethod
    def bermudan(
        cls,
        strike: float,
        exercise_times: np.ndarray,
        option_type: OptionType,
    ) -> "EquityOptionContract":
        """Create a Bermudan option with user-supplied exercise dates."""
        return cls(
            strike=float(strike),
            option_type=option_type,
            exercise_times=np.asarray(exercise_times, dtype=float),
        )

    @property
    def maturity(self) -> float:
        """Return final exercise date."""
        return float(self.exercise_times[-1])

    def payoff(self, spot: np.ndarray) -> np.ndarray:
        """Evaluate intrinsic payoff on a vector of spot values."""
        spot = np.asarray(spot, dtype=float)
        if self.option_type == OptionType.CALL:
            # Call payoff: max(S-K, 0)
            return np.maximum(spot - self.strike, 0.0)
        # Put payoff: max(K-S, 0)
        return np.maximum(self.strike - spot, 0.0)

@dataclass(frozen=True)
class MaxOptionContract:
    """Multi-asset max option contract for American/Bermudan exercise."""

    strike: float
    option_type: OptionType
    exercise_times: np.ndarray

    def __post_init__(self) -> None:
        exercise_times = np.asarray(self.exercise_times, dtype=float)
        _validate_strictly_increasing(exercise_times, "exercise_times")
        if self.strike <= 0.0:
            raise ValueError("strike must be > 0")
        object.__setattr__(self, "exercise_times", exercise_times)

    @classmethod
    def american(
        cls,
        strike: float,
        maturity: float,
        num_exercise_dates: int,
        option_type: OptionType,
    ) -> "MaxOptionContract":
        """Create an American max option with evenly spaced exercise dates."""
        return cls(
            strike=float(strike),
            option_type=option_type,
            exercise_times=build_american_exercise_times(
                maturity=float(maturity),
                num_exercise_dates=int(num_exercise_dates),
            ),
        )

    @classmethod
    def bermudan(
        cls,
        strike: float,
        exercise_times: np.ndarray,
        option_type: OptionType,
    ) -> "MaxOptionContract":
        """Create a Bermudan max option with user-supplied exercise dates."""
        return cls(
            strike=float(strike),
            option_type=option_type,
            exercise_times=np.asarray(exercise_times, dtype=float),
        )

    @property
    def maturity(self) -> float:
        """Return final exercise date."""
        return float(self.exercise_times[-1])

    def payoff(self, spot: np.ndarray) -> np.ndarray:
        """Evaluate intrinsic payoff on max underlying across assets."""
        spot = np.asarray(spot, dtype=float)
        if spot.ndim == 0:
            max_spot = spot.reshape(1)
        elif spot.ndim == 1:
            max_spot = spot
        else:
            max_spot = np.max(spot, axis=-1)

        if self.option_type == OptionType.CALL:
            return np.maximum(max_spot - self.strike, 0.0)
        return np.maximum(self.strike - max_spot, 0.0)



