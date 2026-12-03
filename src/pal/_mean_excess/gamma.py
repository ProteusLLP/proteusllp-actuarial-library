"""Mean excess formulas for gamma and log-gamma severities."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import integrate, special

from ..fitting.likelihood import _gamma_logsf

if t.TYPE_CHECKING:
    pass
from ._common import _positive_log_excess, _repair_tail, _tail_fraction_pair


def _gamma_far_excess(alpha: float, z: np.ndarray) -> np.ndarray:
    """Cancel the attachment analytically using the upper-gamma fraction.

    Args:
        alpha: Gamma shape parameter.
        z: Attachments divided by the gamma scale.

    Returns:
        Dimensionless Gamma mean excess from the continued-fraction correction.
    """
    correction, _, _ = _tail_fraction_pair(z, z, alpha)
    return 1 + correction


def _gamma_tail_excess(alpha: float, theta: float, d: float) -> float:
    """Integrate conditional gamma survival when the moment ratio is ill-conditioned.

    Args:
        alpha: Gamma shape parameter.
        theta: Gamma scale parameter.
        d: Single positive attachment.

    Returns:
        Scalar Gamma mean excess in the original loss units.

    Raises:
        ArithmeticError: If conditional survival integration fails to converge.
    """
    z = d / theta
    if z > alpha + 1:
        candidate = float(_gamma_far_excess(alpha, np.array([z]))[0])
        if np.isfinite(candidate) and candidate > 0:
            return theta * candidate
    log_survival = float(_gamma_logsf(alpha, z))
    log_next_survival = float(_gamma_logsf(alpha + 1.0, z))
    excess = alpha * np.exp(log_next_survival - log_survival) - z
    if np.isfinite(excess) and excess > 1e-5 * max(1.0, z):
        return float(theta * excess)
    integral, error = integrate.quad(
        lambda u: np.exp(float(_gamma_logsf(alpha, z + u)) - log_survival),
        0.0,
        np.inf,
        epsabs=1e-11,
        epsrel=1e-10,
        limit=300,
    )
    if not np.isfinite(integral) or integral <= 0 or error > 1e-7 * integral:
        raise ArithmeticError("Gamma conditional survival integration did not converge")
    return float(theta * integral)


def _gamma_excess(ds: np.ndarray, alpha: float, theta: float, loc: float = 0.0) -> np.ndarray:
    """Evaluate shifted Gamma residual life using the incomplete-gamma moment ratio.

    Args:
        ds: Attachment levels, in the original loss units.
        alpha: First shape parameter of the gamma or beta family.
        theta: Positive gamma scale parameter.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Shifted Gamma mean excess at each attachment.
    """
    x = ds - loc
    if alpha == 1:
        return theta - np.minimum(x, 0)
    z = np.maximum(x, 0) / theta
    sf = special.gammaincc(alpha, z)
    excess = alpha * special.gammaincc(alpha + 1, z) / sf - z
    out = np.where((sf > 1e-280) & (excess > 1e-5 * np.maximum(1, z)), theta * excess, np.nan)
    far = z > max(500.0, 2 * alpha)
    if np.any(far):
        out[far] = theta * _gamma_far_excess(alpha, z[far])
    out = np.where(x <= 0, alpha * theta - x, out)
    return _repair_tail(x, out, lambda d: _gamma_tail_excess(alpha, theta, d))


def _loggamma_fraction_excess(alpha: float, beta: float, d: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Evaluate the divided difference of the upper-gamma fraction in a batch.

    Args:
        alpha: First shape parameter of the gamma or beta family.
        beta: Second shape or gamma scale parameter, according to the family.
        d: Attachment or policy limit in loss units.
        z: Dimensionless transformed loss coordinate.

    Returns:
        Log-gamma mean excess computed from the divided difference.
    """
    y = (1 - beta) * z
    _, correction, difference = _tail_fraction_pair(z, y, alpha)
    return d * (np.log(d) * (1 + difference) / (y + 1 - alpha + correction))


def _loggamma_tail_excess(alpha: float, beta: float, d: float) -> float:
    """Evaluate the remaining log-gamma moment ratios in log space.

    Args:
        alpha: First shape parameter of the gamma or beta family.
        beta: Second shape or gamma scale parameter, according to the family.
        d: Attachment or policy limit in loss units.

    Returns:
        Scalar log-gamma mean excess in original loss units.

    Raises:
        ArithmeticError: If the conditional moment ratio loses numerical precision.
    """
    z = np.log(d) / beta
    rate = 1 - beta
    log_num = -alpha * np.log1p(-beta) + float(_gamma_logsf(alpha, z * rate))
    log_den = float(_gamma_logsf(alpha, z))
    log_ratio = log_num - log_den - np.log(d)
    if log_ratio <= 0:
        raise ArithmeticError("LogGamma conditional moment lost numerical precision")
    return float(np.exp(np.log(d) + log_ratio + np.log(-np.expm1(-log_ratio))))


def _loggamma_excess(ds: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Evaluate the log-gamma moment ratio with stable endpoint and tail handling.

    Args:
        ds: Attachment levels, in the original loss units.
        alpha: First shape parameter of the gamma or beta family.
        beta: Second shape or gamma scale parameter, according to the family.

    Returns:
        Log-gamma mean excess at each attachment, including below its lower endpoint.
    """
    x = np.maximum(ds, 1)
    if alpha == 1:
        return x * (beta / (1 - beta)) + np.maximum(1 - ds, 0)
    log_x = np.log(x)
    z = log_x / beta
    log_ratio = -alpha * np.log1p(-beta) + np.log(special.gammaincc(alpha, z * (1 - beta)))
    log_ratio -= np.log(special.gammaincc(alpha, z)) + log_x
    out = np.where(log_ratio > 1e-5, _positive_log_excess(log_x, log_ratio), np.nan)
    out += np.maximum(1 - ds, 0)
    out = np.where(ds <= 1, np.expm1(-alpha * np.log1p(-beta)) + (1 - ds), out)
    # The conditional exponential moment is D(z)/D((1-beta)*z),
    # where D is the upper-gamma fraction denominator. Its divided
    # difference avoids rounding away beta*z for small beta.
    tail = np.isnan(out) & ((1 - beta) * z > max(1.0, alpha + 1))
    if np.any(tail):
        out[tail] = _loggamma_fraction_excess(alpha, beta, ds[tail], z[tail])
    return _repair_tail(ds, out, lambda d: _loggamma_tail_excess(alpha, beta, d))


def _transformed_gamma_excess(ds: np.ndarray, alpha: float, theta: float, tau: float, loc: float = 0.0) -> np.ndarray:
    """Evaluate the transformed Gamma conditional excess using incomplete gamma ratios.

    Args:
        ds: Attachment levels.
        alpha: Underlying Gamma shape.
        theta: Positive scale.
        tau: Positive transformation power.
        loc: Lower support endpoint.

    Returns:
        Transformed Gamma mean excess at each attachment.
    """
    if tau == 1:
        return _gamma_excess(ds, alpha, theta, loc)
    x = ds - loc
    r = 1 / tau
    log_mean = np.log(theta) + special.gammaln(alpha + r) - special.gammaln(alpha)
    log_x = np.log(np.maximum(x, 0))
    log_z = tau * (log_x - np.log(theta))
    z = np.exp(log_z)
    log_ratio = log_mean + np.log(special.gammaincc(alpha + r, z))
    log_ratio -= np.log(special.gammaincc(alpha, z)) + log_x
    out = np.where(log_ratio > 1e-5, _positive_log_excess(log_x, log_ratio), np.nan)
    # For a far-tail attachment use the two upper-gamma fraction denominators.
    # The leading z terms cancel analytically, even if their difference rounds to zero.
    far = (z > max(500.0, 2 * (alpha + r))) & np.isfinite(z)
    if np.any(far):
        zz = z[far]
        c0, _, _ = _tail_fraction_pair(zz, zz, alpha)
        c1, _, _ = _tail_fraction_pair(zz, zz, alpha + r)
        difference = r + c0 - c1
        out[far] = np.exp(log_x[far] + np.log(difference) - np.log(zz + 1 - alpha - r + c1))
    # For a coordinate beyond floating-point range, the leading asymptotic
    # excess is x / (tau*z); evaluate that expression in log coordinates.
    overflow = np.isposinf(z) & (x > 0)
    out[overflow] = np.exp(log_x[overflow] - log_z[overflow] - np.log(tau))
    return np.where(x <= 0, np.exp(log_mean) - x, out)
