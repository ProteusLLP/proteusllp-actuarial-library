"""Empirical and fitted mean excess functions."""

from __future__ import annotations

import typing as t

import numpy as np

if t.TYPE_CHECKING:
    from ..distributions import DistributionBase


def empirical_mean_excess(
    observations: t.Sequence[float] | np.ndarray,
    threshold: float | np.ndarray,
) -> float | np.ndarray:
    """Empirical mean excess for uncensored observations, with strict exceedances.

    Sort once and accumulate tail excesses using positive adjacent spacings.
    Evaluation takes O(n log n + m log n) time and O(n + m) storage for n
    observations and m thresholds. No exceedances (or nonfinite thresholds)
    produce NaN. Threshold order and shape are preserved.

    Args:
        observations: Uncensored observations used to calculate empirical excesses.
        threshold: One or more attachment levels; exceedances are strictly above each level.

    Returns:
        Mean excess above each threshold, as a scalar or an array matching the threshold shape.
        Values are NaN for nonfinite thresholds or thresholds with no strict exceedances.

    Raises:
        ValueError: If observations are empty, nonfinite or not one-dimensional.
    """
    x = np.asarray(observations, dtype=float)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("observations must be a nonempty finite one-dimensional array")
    x = np.sort(x)
    ds = np.asarray(threshold, dtype=float)
    result = np.full(ds.shape, np.nan, dtype=float)
    indices = np.searchsorted(x, ds, side="right")
    valid = np.isfinite(ds) & (indices < x.size)
    i = indices[valid]
    # A sum of positive spacings avoids cancellation of sum(x) - n*d.
    counts = np.arange(x.size - 1, 0, -1, dtype=float)
    # Recurrence in mean units would avoid overflow but requires a Python
    # loop; divide each spacing by n first to protect the cumulative sum.
    areas = np.empty(x.size, dtype=float)
    areas[-1] = 0.0
    fractions = counts / x.size
    with np.errstate(over="ignore"):
        spacing = np.diff(x)
        weighted = spacing * fractions
        overflow = np.isinf(spacing)
        weighted[overflow] = x[1:][overflow] * fractions[overflow] - x[:-1][overflow] * fractions[overflow]
        areas[:-1] = np.cumsum(weighted[::-1])[::-1]
    result[valid] = x[i] - ds[valid] + areas[i] / ((x.size - i) / x.size)
    return float(result) if result.ndim == 0 else result


def mean_excess(distribution: DistributionBase, threshold: float | np.ndarray) -> float | np.ndarray:
    """Calculate E[X - d | X > d] at the supplied thresholds.

    Args:
        distribution: A PAL severity distribution with fixed, scalar parameters.
        threshold: One or more attachment levels d.

    Returns:
        Mean residual loss for each threshold. Infinite means produce infinity,
        and thresholds beyond a finite upper endpoint return NaN.

    Notes:
        Vectorised analytical expressions are used where available. Other
        severity families use a conditional survival integral with reuse
        across nearby decreasing thresholds. This function uses the CPU, without sampling.
    """
    from .._mean_excess import severity_mean_excess

    return severity_mean_excess(distribution, threshold)
