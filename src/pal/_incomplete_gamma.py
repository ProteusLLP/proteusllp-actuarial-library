"""Scaled upper incomplete Gamma for nonpositive shape arguments."""

from __future__ import annotations

import numpy as np
from scipy import special


def _upper_gamma_fraction(s: float, z: np.ndarray) -> np.ndarray:
    """Evaluate Gamma(s,z) / (z**s * exp(-z)) by the upper-Gamma fraction.

    Args:
        s: Nonpositive shape.
        z: Nonnegative finite Gamma coordinates. The fraction is used at
            z >= 1, or for sufficiently negative s even at small z.

    Returns:
        Scaled upper incomplete Gamma, or NaN for unresolved entries.
    """
    b = z + 1 - s
    tiny = 1e-300
    c = np.full_like(z, 1 / tiny)
    d = 1 / b
    h = d.copy()
    converged = np.zeros(z.shape, dtype=bool)
    for n in range(1, 513):
        a = n * (s - n)
        b = b + 2
        d = 1 / np.maximum(b + a * d, tiny)
        c = np.maximum(b + a / c, tiny)
        delta = c * d
        h *= delta
        converged = np.abs(delta - 1) <= 4e-15
        if np.all(converged):
            break
    return np.where(converged & (h > 0), h, np.nan)


def _upper_gamma_small(s: float, log_z: np.ndarray) -> np.ndarray:
    """Evaluate Gamma(s,z)/z**s for small z using a scaled downward recurrence.

    Args:
        s: Shape in (-20, 0].
        log_z: Finite nonpositive logarithms of Gamma coordinates.

    Returns:
        Array of scaled upper incomplete Gamma values.

    Notes:
        Start at a shape in (-1, 0]. Expand exp(-t) on [z, 1],
        integrating each term exactly, and add Gamma(base, 1).
        The expm1 expressions remain continuous when a power tends to
        zero, including arbitrarily close to negative integer shapes.
        The scaled recurrence never forms z**s, which may overflow.
    """
    steps = int(np.floor(-s))
    base = s + steps
    z = np.exp(log_z)
    tail = special.exp1(1.0) if base == 0 else np.exp(-1) * _upper_gamma_fraction(base, np.array([1.0]))[0]
    scale = np.exp(-base * log_z)
    result = scale * tail
    coefficient = 1.0
    for n in range(32):
        q = base + n
        if q < 0:
            term = np.exp(n * log_z) * (-np.expm1(-q * log_z)) / (-q)
        elif q > 0:
            term = scale * (-np.expm1(q * log_z)) / q
        else:
            term = scale * (-log_z)
        result += coefficient * term
        coefficient /= -(n + 1)
    exp_minus_z = np.exp(-z)
    for j in range(1, steps + 1):
        result = (exp_minus_z - z * result) / (j - base)
    return result


def _log_scaled_upper_gamma(s: float, log_z: np.ndarray) -> np.ndarray:
    """Return log(Gamma(s,z)/z**s) for nonpositive s and positive z.

    Args:
        s: Nonpositive upper incomplete Gamma shape.
        log_z: Logarithms of positive Gamma coordinates, including
            coordinates that would underflow when exponentiated.

    Returns:
        Log scaled upper incomplete Gamma, with NaN marking unresolved
        entries for the caller's independent numerical fallback.
    """
    result = np.full_like(log_z, np.nan)
    z = np.exp(log_z)
    if s == 0:
        # E1(z) = -EulerGamma - log(z) + O(z) at small z.
        small = log_z < -36
        result[small] = np.log(-np.euler_gamma - log_z[small])
        middle = ~small & (z < 500)
        result[middle] = np.log(special.exp1(z[middle]))
        fraction = ~(small | middle) & (z < 1e300)
    else:
        small = (log_z < 0) & np.isfinite(log_z) & (s > -20)
        if np.any(small):
            result[small] = np.log(_upper_gamma_small(s, log_z[small]))
        fraction = ~small & np.isfinite(log_z) & (z < 1e300)
    if np.any(fraction):
        result[fraction] = np.log(_upper_gamma_fraction(s, z[fraction])) - z[fraction]
    result[z >= 1e300] = -np.inf
    return result
