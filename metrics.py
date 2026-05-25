from __future__ import annotations

import numpy as np


def mc_mean_and_error(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Monte Carlo mean and standard error along the path axis.

    Args:
        values: Array shaped ``(num_paths, num_times)``.

    Returns:
        Tuple ``(mean, error)`` with shape ``(num_times,)`` each.
    """
    # Axis 0 is path axis by construction in this project.
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0)
    sigma = values.std(axis=0, ddof=1)
    error = sigma / np.sqrt(values.shape[0])
    return mean, error


def expected_positive_exposure(exposures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute EPE profile and Monte Carlo error."""
    # Exposure metrics use positive part only.
    positive = np.maximum(np.asarray(exposures, dtype=float), 0.0)
    return mc_mean_and_error(positive)


def potential_future_exposure(
    exposures: np.ndarray,
    quantile: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PFE profile and a finite-difference quantile error estimate.

    Args:
        exposures: Array ``(num_paths, num_times)``.
        quantile: Quantile level (e.g. ``0.95``).

    Returns:
        Tuple ``(pfe, error)`` with shape ``(num_times,)`` each.
    """
    exposures = np.asarray(exposures, dtype=float)
    if exposures.ndim != 2:
        raise ValueError("exposures must be 2D with shape (num_paths, num_times)")
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be inside (0, 1)")

    num_paths = exposures.shape[0]
    q_index = int(np.ceil(quantile * num_paths)) - 1
    q_index = int(np.clip(q_index, 0, num_paths - 1))

    pfe = np.empty(exposures.shape[1], dtype=float)
    error = np.zeros(exposures.shape[1], dtype=float)

    # Sort each time column independently to extract quantiles.
    sorted_vals = np.sort(exposures, axis=0)
    pfe[:] = sorted_vals[q_index, :]

    # Quantile error using local finite-difference density proxy.
    if 0 < q_index < num_paths - 1:
        left = sorted_vals[q_index - 1, :]
        right = sorted_vals[q_index + 1, :]
        same_neighbors = (left == pfe) & (right == pfe)
        density = np.maximum((right - left) / 2.0, 1e-6)
        error = np.sqrt(quantile * (1.0 - quantile) / (num_paths * density * density))
        error[same_neighbors] = 0.0

    return pfe, error

