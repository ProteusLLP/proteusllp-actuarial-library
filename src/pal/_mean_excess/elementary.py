"""Mean excess formulas for Pareto, GPD, exponential, Weibull and GEV severities."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import special

from ..fitting.likelihood import _gamma_logsf

if t.TYPE_CHECKING:
    pass


def _pareto_excess(ds: np.ndarray, shape: float, scale: float) -> np.ndarray:
    """Evaluate Pareto residual life.

    Args:
        ds: Attachment levels, in the original loss units.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.

    Returns:
        Pareto mean excess, including attachments below the scale.
    """
    return np.maximum(scale - ds, 0) + np.maximum(ds, scale) / (shape - 1)


def _gpd_excess(ds: np.ndarray, shape: float, scale: float, loc: float) -> np.ndarray:
    """Evaluate GPD residual life.

    Args:
        ds: Attachment levels, in the original loss units.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Generalised Pareto mean excess at each attachment.
    """
    base = np.maximum(ds, loc)
    return base - ds + (scale + shape * (base - loc)) / (1 - shape)


def _exponential_excess(ds: np.ndarray, scale: float, loc: float) -> np.ndarray:
    """Evaluate exponential residual life.

    Args:
        ds: Attachment levels, in the original loss units.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Exponential mean excess, including attachments below location.
    """
    return np.maximum(loc - ds, 0) + scale


def _weibull_excess(ds: np.ndarray, shape: float, scale: float, loc: float) -> np.ndarray:
    """Evaluate the incomplete-gamma survival integral.

    Args:
        ds: Attachment levels, in the original loss units.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Weibull mean excess at each attachment.

    Raises:
        ArithmeticError: If a Weibull attachment exceeds the numerical range.
    """
    a = 1 / shape
    if shape == 1:
        return scale + np.maximum(loc - ds, 0)
    z = np.power(np.maximum(ds - loc, 0) / scale, shape)
    log_value = np.log(scale) + special.gammaln(1 + a) + np.log(special.gammaincc(a, z)) + z
    out = np.exp(log_value)
    far = z > 1e7
    out[far] = np.exp(np.log(scale / shape) + (a - 1) * np.log(z[far]) + np.log1p((a - 1) / z[far]))
    out = np.where(ds <= loc, loc + scale * np.exp(special.gammaln(1 + a)) - ds, out)
    unresolved = ~np.isfinite(out) | (out <= 0)
    if np.any(unresolved):
        tail_z = z[unresolved]
        if np.any(~np.isfinite(tail_z)):
            raise ArithmeticError("Weibull attachment exceeds numeric range")
        log_tail = np.log(scale) + special.gammaln(1 + a) + _gamma_logsf(a, tail_z) + tail_z
        out[unresolved] = np.exp(log_tail)
    return out


def _gev_small_tail(shape: float, y: np.ndarray) -> np.ndarray:
    """Evaluate the normalized survival integral as a convergent small-y series.

    Args:
        shape: GEV tail shape parameter.
        y: Small positive negative-log-CDF coordinate.

    Returns:
        Ratio of the small-y survival integral series to the survival factor.
    """
    # Integral from 0 to y of (1-exp(-t))*t**(-shape-1), divided by
    # y**(1-shape). Cancel the factor y before forming the survival ratio.
    series = 1 / (1 - shape) + y * (
        -1 / (2 * (2 - shape)) + y * (1 / (6 * (3 - shape)) + y * (-1 / (24 * (4 - shape))))
    )
    sf_factor = np.ones_like(y)
    nonzero = y > 0
    sf_factor[nonzero] = -np.expm1(-y[nonzero]) / y[nonzero]
    return series / sf_factor


def _gev_excess(ds: np.ndarray, shape: float, loc: float, scale: float) -> np.ndarray:
    """Evaluate GEV residual life, including the Gumbel and endpoint limits.

    Args:
        ds: Attachment levels, in the original loss units.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        loc: Location shift applied to the unshifted distribution.
        scale: Positive distribution scale, in loss units.

    Returns:
        GEV mean excess at each attachment, with NaN for unresolved entries.
    """
    xi = shape
    out = np.full(ds.shape, np.nan, dtype=float)
    z = (ds - loc) / scale
    if xi == 0:
        y = np.exp(-z)
        small = y < 1e-4
        out[small] = scale * _gev_small_tail(0, y[small])
        central = ~small & np.isfinite(y)
        yc = y[central]
        out[central] = scale * (np.euler_gamma + np.log(yc) + special.exp1(yc)) / (-np.expm1(-yc))
        out[np.isposinf(y)] = scale * np.euler_gamma + loc - ds[np.isposinf(y)]
        return out

    base = 1 + xi * z
    log_base = np.log1p(xi * z)
    if xi < 0:
        near_endpoint = base < 0.5
        base[near_endpoint] = (-xi / scale) * ((loc - scale / xi) - ds[near_endpoint])
        log_base[near_endpoint] = np.log(base[near_endpoint])
    inside = base > 0
    y = np.exp(-log_base / xi)
    small = inside & (y < 1e-4)
    out[small] = scale * base[small] * _gev_small_tail(xi, y[small])
    # The central formula subtracts close quantities for xi near zero.
    # Retain conditional integration for this narrow parameter region.
    if abs(xi) >= 1e-5:
        central = inside & ~small
        yc = y[central]
        log_ratio = (
            special.gammaln(1 - xi) + np.log(special.gammainc(1 - xi, yc)) - np.log(-np.expm1(-yc)) - log_base[central]
        )
        excess = scale * base[central] / xi * np.expm1(log_ratio)
        out[central] = np.where(abs(log_ratio) > 1e-7, excess, np.nan)
    if xi > 0:
        out[~inside] = loc + scale * np.expm1(special.gammaln(1 - xi)) / xi - ds[~inside]
    return out
