"""Higham's diagonal weighted Frobenius nearest-correlation projection.

For positive row/column weights w, solve

    min ||diag(sqrt(w)) @ (C - A) @ diag(sqrt(w))||_F**2

over symmetric correlation matrices C. A congruence transformation converts
the weighted problem to ordinary Frobenius projection with a prescribed,
non-unit diagonal. This runs on PAL's configured NumPy or CuPy backend.
"""

from __future__ import annotations

import typing as t

from ._anderson_correlation import higham_projection
from ._maths import xp


def _row_weights(weights: t.Any, size: int) -> t.Any:
    """Validate and normalise a positive vector of row/column weights.

    Args:
        weights: Weights applied to the correlation repair objective.
        size: Number of rows and columns in the correlation matrix.

    Returns:
        A positive backend weight vector normalised to have mean one.

    Raises:
        ValueError: If the vector has the wrong shape or contains nonfinite or
            nonpositive weights.
    """
    vector = xp.asarray(weights, dtype=xp.float64)
    if vector.ndim != 1 or vector.shape != (size,):
        raise ValueError("weights must be a one-dimensional vector of length n.")
    if not bool(xp.all(xp.isfinite(vector))) or not bool(xp.all(vector > 0)):
        raise ValueError("weights must be finite and strictly positive.")
    # Multiplying all weights by a constant does not change the minimiser.
    # Normalise before constructing the congruence matrix.
    largest = xp.max(vector)
    # Scale only when the sum in mean could overflow. Keeping ordinary
    # vectors unscaled retains representable subnormal weights.
    divisor = xp.where(largest > xp.finfo(xp.float64).max / size, largest, 1.0)
    scaled = vector / divisor
    return scaled / xp.mean(scaled)


def weighted_nearest_correlation(
    matrix: t.Any,
    weights: t.Any,
    *,
    pattern: t.Sequence[tuple[int, int]] | None = None,
    minimum_eigenvalue: float = 0.0,
    tolerance: float = 1e-10,
    max_iterations: int = 10000,
    anderson_depth: int = 3,
) -> t.Any:
    """Compute Higham's nearest correlation matrix in a diagonal weighted norm.

    A positive weight vector w defines the quadratic objective
    sum_ij w_i*w_j*(C_ij - A_ij)**2. The weights argument must be a
    strictly positive vector of length n. Each weight rescales one row
    and its corresponding column through D = diag(sqrt(w)); an
    elementwise n-by-n matrix is not accepted.

    Fixed correlations in pattern are preserved symmetrically, and
    minimum_eigenvalue imposes C >= minimum_eigenvalue * I. Dykstra's
    correction yields convergence towards the weighted Frobenius minimiser.

    Args:
        matrix: Matrix to validate, complete or use in the correlation calculation.
        weights: Weights applied to the correlation repair objective.
        pattern: Optional pattern of fixed, missing or weighted matrix entries.
        minimum_eigenvalue: Minimum permissible eigenvalue of the repaired correlation matrix.
        tolerance: Numerical tolerance used to assess convergence.
        max_iterations: Maximum number of PSD projections, including rejected trials.
        anderson_depth: Anderson history length; zero disables acceleration.

    Returns:
        The repaired symmetric correlation matrix on the active backend.

    Notes:
        The underlying solver raises RuntimeError if it fails to converge within max_iterations.
    """
    source = xp.asarray(matrix, dtype=xp.float64)
    n = source.shape[0]
    weight = _row_weights(weights, n)
    if n == 1:
        return xp.ones((1, 1), dtype=xp.float64)
    source = (source + source.T) * 0.5
    index = xp.arange(n)
    source[index, index] = 1.0
    if float(xp.linalg.eigvalsh(source)[0].item()) >= minimum_eigenvalue:
        return source.copy()

    return higham_projection(
        source,
        pattern=pattern,
        minimum_eigenvalue=minimum_eigenvalue,
        tolerance=tolerance,
        max_iterations=max_iterations,
        anderson_depth=anderson_depth,
        weight=weight,
    )
