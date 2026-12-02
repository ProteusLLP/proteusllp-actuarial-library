"""Tail helpers shared by the closed-form mean excess formulas."""

from __future__ import annotations

import typing as t

import numpy as np

if t.TYPE_CHECKING:
    pass


def _tail_fraction_pair(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a tail continued fraction and its divided difference.

    The denominator of each fraction is linear in its argument.
    Backward recurrence propagates the divided difference analytically,
    including when both arguments round to the same value. Doubling the
    depth provides a convergence check; unresolved entries return NaN.

    Args:
        x: First positive argument of the continued fraction.
        y: Second positive argument of the continued fraction.
        alpha: Gamma shape; None selects the normal Mills ratio fraction.

    Returns:
        The fraction at x, the fraction at y, and their divided difference,
        with NaN for unresolved entries.
    """
    # Normal Mills: 1/R(x) = x + C(x).
    # Upper gamma: x**alpha * exp(-x) / Gamma(alpha,x) = x+1-alpha+C(x).
    if not x.size:
        return np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    previous = None
    converged = np.zeros(x.shape, dtype=bool)
    for depth in (8, 16, 32, 64, 128, 256, 512, 1024):
        cx = np.zeros_like(x)
        cy = np.zeros_like(y)
        difference = np.zeros_like(x)
        for n in range(depth, 0, -1):
            numerator = n if alpha is None else n * (alpha - n)
            offset = 0 if alpha is None else 2 * n + 1 - alpha
            dx = x + offset + cx
            dy = y + offset + cy
            cx = numerator / dx
            cy = numerator / dy
            difference = -(cx / dy) * (1 + difference)
        current = (cx, cy, difference)
        if previous is not None:
            converged = np.ones(x.shape, dtype=bool)
            for value, old in zip(current, previous, strict=True):
                converged &= np.abs(value - old) <= 4e-15 * np.maximum(np.abs(value), 1e-300)
            if np.all(converged):
                return current
        previous = current
    return (np.where(converged, cx, np.nan), np.where(converged, cy, np.nan), np.where(converged, difference, np.nan))


def _positive_log_excess(log_x: np.ndarray, log_ratio: np.ndarray) -> np.ndarray:
    """Compute x*expm1(log_ratio) without intermediate overflow.

    Args:
        log_x: Logarithm of the positive attachment.
        log_ratio: Logarithm of the conditional mean divided by the attachment.

    Returns:
        Array of excess values in the original loss units.
    """
    return np.exp(log_x + log_ratio + np.log(-np.expm1(-log_ratio)))


def _repair_tail(ds: np.ndarray, out: np.ndarray, fallback: t.Callable[[float], float]) -> np.ndarray:
    """Evaluate only unresolved entries with a more robust scalar expression.

    Args:
        ds: Attachment levels, in the original loss units.
        out: Partially evaluated result array, updated where a fallback is needed.
        fallback: Scalar evaluator for unresolved attachment values.

    Returns:
        The updated output array, with NaN where the scalar fallback fails.
    """
    for i in np.flatnonzero(np.isnan(out) | (out <= 0)):
        try:
            out[i] = fallback(float(ds[i]))
        except ArithmeticError:
            # The generic conditional-survival fallback may still succeed.
            out[i] = np.nan
    return out
