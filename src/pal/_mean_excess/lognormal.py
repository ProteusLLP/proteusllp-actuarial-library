"""Mean excess formulas for log-normal severities."""

from __future__ import annotations

import typing as t
from decimal import Decimal, localcontext
from functools import lru_cache

import numpy as np
from scipy import integrate, special

if t.TYPE_CHECKING:
    pass
from ._common import _positive_log_excess, _tail_fraction_pair


@lru_cache(maxsize=64)
def _lognormal_center(mu: float) -> tuple[float, float]:
    """Return a rounded median and the correction to its logarithm.

    Args:
        mu: Mean of log loss, used to compute the high-precision centring correction.

    Returns:
        Rounded median and the correction to its logarithm.
    """
    center = float(np.exp(mu))
    # One compensated constant per log-location, not per threshold.
    with localcontext() as context:
        context.prec = 50
        correction = float(Decimal.from_float(center).ln() - Decimal.from_float(mu))
    return center, correction


def _lognormal_coordinate(ds: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Resolve log(d)-mu accurately when the distribution is very concentrated.

    Args:
        ds: Positive loss thresholds.
        mu: Mean of log loss.
        sigma: Standard deviation of log loss.

    Returns:
        Standardised log-attachment coordinates.
    """
    z = (np.log(ds) - mu) / sigma
    if sigma < 1e-4 and -700 < mu < 700:
        center, correction = _lognormal_center(mu)
        near = (ds >= 0.5 * center) & (ds <= 1.5 * center)
        z[near] = (np.log1p((ds[near] - center) / center) + correction) / sigma
    return z


def _lognormal_fraction_excess(z: np.ndarray, sigma: float) -> np.ndarray:
    """Evaluate the Mills-ratio difference without subtracting close arguments.

    Args:
        z: Dimensionless transformed loss coordinate.
        sigma: Positive dispersion parameter; log-scale for LogNormal.

    Returns:
        Mean excess relative to the attachment, from the Mills-ratio difference.
    """
    y = z - sigma
    _, correction, difference = _tail_fraction_pair(z, y)
    return sigma * (1 + difference) / (y + correction)


def _lognormal_series_excess(z: np.ndarray, sigma: float) -> np.ndarray:
    """Expand exp(sigma*u)-1 in conditional normal moments.

    Used only for small sigma and moderate z, where the moment recurrence
    is stable and the series converges in a few terms.

    Args:
        z: Dimensionless transformed loss coordinate.
        sigma: Positive dispersion parameter; log-scale for LogNormal.

    Returns:
        Relative mean excess from the moment series, or NaN for unresolved entries.
    """
    mills = np.sqrt(np.pi / 2) * special.erfcx(z / np.sqrt(2))
    previous = np.ones_like(z)
    moment = 1 / mills - z
    coefficient = sigma
    total = coefficient * moment
    converged = np.zeros(z.shape, dtype=bool)
    for n in range(2, 33):
        following = (n - 1) * previous - z * moment
        coefficient *= sigma / n
        term = coefficient * following
        total += term
        converged = np.abs(term) <= 2e-15 * total
        if np.all(converged):
            break
        previous, moment = moment, following
    return np.where(converged, total, np.nan)


def _lognormal_narrow_excess(ds: np.ndarray, z: np.ndarray, sigma: float) -> np.ndarray:
    """Use a moment series near the mean and a continued fraction in the tail.

    Args:
        ds: Attachment levels, in the original loss units.
        z: Dimensionless transformed loss coordinate.
        sigma: Positive dispersion parameter; log-scale for LogNormal.

    Returns:
        Mean excess in original loss units for narrow log-normal distributions.
    """
    result = np.empty_like(z)
    tail = z - sigma >= 4
    result[tail] = _lognormal_fraction_excess(z[tail], sigma)
    result[~tail] = _lognormal_series_excess(z[~tail], sigma)
    return ds * result


def _lognormal_tail_excess(sigma: float, d: float, z: float) -> float:
    """Integrate a conditional normal density when two moments nearly cancel.

    Args:
        sigma: Positive dispersion parameter; log-scale for LogNormal.
        d: Attachment or policy limit in loss units.
        z: Dimensionless transformed loss coordinate.

    Returns:
        Scalar log-normal mean excess in the original loss units.

    Raises:
        ArithmeticError: If conditional moment integration fails to converge.
    """
    width = 1 / max(1.0, z)

    def density(t: float) -> float:
        """Evaluate the rescaled density integrand.

        Args:
            t: Dimensionless integration coordinate.

        Returns:
            Rescaled unnormalised conditional normal density.
        """
        u = width * t
        return float(np.exp(-z * u - 0.5 * u**2))

    def excess_density(t: float) -> float:
        """Evaluate the conditional excess density integrand.

        Args:
            t: Dimensionless integration coordinate.

        Returns:
            Rescaled conditional normal density multiplied by the relative excess.
        """
        # expm1 resolves arbitrarily small conditional excesses.
        u = width * t
        tilt = sigma * u
        return float(np.exp(-z * u - 0.5 * u**2 + tilt) * (-np.expm1(-tilt)))

    denominator, den_error = integrate.quad(density, 0, np.inf, epsabs=0, epsrel=1e-10)
    numerator, num_error = integrate.quad(excess_density, 0, np.inf, epsabs=0, epsrel=1e-10)
    if denominator <= 0 or numerator <= 0 or den_error > 1e-7 * denominator or num_error > 1e-7 * numerator:
        raise ArithmeticError("LogNormal conditional moment integration did not converge")
    return float(d * (numerator / denominator))


def _lognormal_excess(ds: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Evaluate the normal-tail moment ratio with a cancellation-safe fallback.

    Args:
        ds: Attachment levels, in the original loss units.
        mu: Distribution location or mean parameter, under PAL's parameterisation.
        sigma: Positive dispersion parameter; log-scale for LogNormal.

    Returns:
        Log-normal mean excess at each attachment.
    """
    log_x = np.log(ds)
    z = _lognormal_coordinate(ds, mu, sigma)
    log_ratio = sigma * (0.5 * sigma - z) + special.log_ndtr(sigma - z) - special.log_ndtr(-z)
    hi = z >= sigma
    den = special.erfcx(z[hi] / np.sqrt(2.0))
    relative = (special.erfcx((z[hi] - sigma) / np.sqrt(2.0)) - den) / den
    log_ratio[hi] = np.log1p(relative)
    out = _positive_log_excess(log_x, log_ratio)
    out = np.where((log_ratio > 1e-5) | (z < -8), out, np.nan)
    if sigma < 1e-4:
        narrow = (ds > 0) & (z >= -12) & np.isfinite(z)
        out[narrow] = _lognormal_narrow_excess(ds[narrow], z[narrow], sigma)
    out = np.where(ds <= 0, np.exp(mu + 0.5 * sigma**2) - ds, out)
    unresolved = (np.isnan(out) | (out <= 0)) & (z - sigma >= 4)
    if np.any(unresolved):
        out[unresolved] = ds[unresolved] * _lognormal_fraction_excess(z[unresolved], sigma)
    for i in np.flatnonzero(np.isnan(out) | (out <= 0)):
        try:
            out[i] = _lognormal_tail_excess(sigma, float(ds[i]), float(z[i]))
        except ArithmeticError:
            out[i] = np.nan
    return out
