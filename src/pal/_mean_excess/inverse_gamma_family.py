"""Mean excess formulas for inverse gamma, inverse Weibull and inverse Gaussian severities."""

from __future__ import annotations

import typing as t
from functools import lru_cache

import numpy as np
from scipy import special

from .._gig import _gig_log_moments
from .._severity_probability import (
    _inverse_gaussian_log_tails,
)

if t.TYPE_CHECKING:
    pass
from ._common import _positive_log_excess, _tail_fraction_pair


@lru_cache(maxsize=1)
def _laguerre_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Cache the fixed quadrature rules used in conditional tail calculations.

    Args:
        order: Number of nodes in the quadrature rule.

    Returns:
        Gauss-Laguerre quadrature nodes and weights.
    """
    return special.roots_laguerre(order)


def _inverse_generalized_gamma_excess(x: np.ndarray, a: float, b: float, power: float) -> np.ndarray:
    """Evaluate the shared inverse-gamma and inverse-Weibull moment ratio.

    Args:
        x: Location-adjusted attachments.
        a: Shape of the underlying gamma variable.
        b: Positive scale of the inverse loss transformation.
        power: Power of the inverse transformation.

    Returns:
        Mean excess at the supplied loss coordinates relative to location.
    """
    k = 1 / power
    z = np.power(b / x, power)
    log_mean = np.log(b) + special.gammaln(a - k) - special.gammaln(a)
    lr = log_mean + np.log(special.gammainc(a - k, z)) - np.log(special.gammainc(a, z)) - np.log(x)
    # P(a,z) = z**a / Gamma(a+1) * 1F1(a;a+1;-z).
    # Cancel powers analytically for small z (even if z underflows).
    far = (x > 0) & (z < 1e-4)
    lr[far] = (
        -np.log1p(-k / a)
        + np.log(special.hyp1f1(a - k, a - k + 1, -z[far]))
        - np.log(special.hyp1f1(a, a + 1, -z[far]))
    )
    out = np.where(lr > 1e-8, _positive_log_excess(np.log(x), lr), np.nan)
    out = np.where(x <= 0, np.exp(log_mean) - x, out)
    return out


def _inverse_gamma_excess(ds: np.ndarray, alpha: float, theta: float, loc: float) -> np.ndarray:
    """Use inverse generalized gamma with power one.

    Args:
        ds: Attachment levels, in the original loss units.
        alpha: First shape parameter of the gamma or beta family.
        theta: Positive gamma scale parameter.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Inverse Gamma mean excess at each attachment.
    """
    return _inverse_generalized_gamma_excess(ds - loc, alpha, theta, 1.0)


def _inverse_transformed_gamma_excess(ds: np.ndarray, alpha: float, theta: float, tau: float, loc: float) -> np.ndarray:
    """Use the shared inverse-generalized-Gamma conditional moment ratio.

    Args:
        ds: Attachment levels.
        alpha: Underlying Gamma shape.
        theta: Positive scale.
        tau: Positive inverse transformation power.
        loc: Location shift.

    Returns:
        Inverse transformed Gamma mean excess at each attachment.
    """
    return _inverse_generalized_gamma_excess(ds - loc, alpha, theta, tau)


def _inverse_weibull_excess(ds: np.ndarray, shape: float, scale: float, loc: float) -> np.ndarray:
    """Use inverse generalized gamma with gamma shape one.

    Args:
        ds: Attachment levels, in the original loss units.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Inverse Weibull mean excess at each attachment.
    """
    return _inverse_generalized_gamma_excess(ds - loc, 1.0, scale, shape)


def _inverse_gaussian_fraction(
    mu: float,
    x: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    gap: np.ndarray,
) -> np.ndarray:
    """Cancel the attachment in the ratio of normal Mills functions.

    Args:
        mu: Inverse-Gaussian mean.
        x: Positive loss thresholds.
        a: First standardized normal-tail coordinate.
        b: Second standardized normal-tail coordinate.
        gap: Difference between the two normal-tail coordinates, computed before rounding.

    Returns:
        Inverse Gaussian mean excess from the Mills-ratio expression.
    """
    ca = np.empty_like(a)
    cb = np.empty_like(b)
    difference = np.empty_like(a)
    tail = a >= 4
    cb[tail], ca[tail], difference[tail] = _tail_fraction_pair(b[tail], a[tail])
    central = ~tail
    # Here a*b>20, so b is well into the positive tail and the gap
    # is large enough for direct subtraction of the Mills corrections.
    ac = a[central]
    bc = b[central]
    ca[central] = np.sqrt(2 / np.pi) / special.erfcx(ac / np.sqrt(2)) - ac
    cb[central] = _tail_fraction_pair(bc, bc)[0]
    difference[central] = (cb[central] - ca[central]) / gap[central]
    return (mu * ((ca + cb) / gap) - x * difference) / (1 + difference)


def _normal_tail_difference(
    a: np.ndarray, b: np.ndarray, gap: np.ndarray, log_a: np.ndarray, log_b: np.ndarray
) -> np.ndarray:
    """Resolve two exponentially tilted normal probabilities without cancellation.

    Args:
        a: First standardized normal-tail coordinate.
        b: Second standardized normal-tail coordinate.
        gap: Difference between the two normal-tail coordinates, computed before rounding.
        log_a: Logarithm of the first normal tail probability.
        log_b: Logarithm of the exponentially tilted second normal tail probability.

    Returns:
        Array of differences of the tilted normal tail probabilities.
    """
    out = log_a + np.log(-np.expm1(np.minimum(log_b - log_a, 0)))
    # The ordinary expression is adequate unless the logarithms are close
    # or both tails are too far out for their difference to be represented.
    repair = (log_a - log_b < 1e-5) | ~np.isfinite(out)
    far = repair & (a >= 4) & np.isfinite(a) & np.isfinite(b) & (gap > 0)
    if np.any(far):
        ca, cb, difference = _tail_fraction_pair(a[far], b[far])
        out[far] = (
            -0.5 * a[far] ** 2
            - 0.5 * np.log(2 * np.pi)
            + np.log(gap[far])
            + np.log1p(difference)
            - np.log(a[far] + ca)
            - np.log(b[far] + cb)
        )
    near = repair & (a < 4) & (a > -1) & (gap < 1e-4) & (gap > 0)
    if np.any(near):
        points = a[near, None] + gap[near, None] * np.array([0.0, 0.5, 1.0])
        mills = np.sqrt(np.pi / 2) * special.erfcx(points / np.sqrt(2))
        derivative = 1 - points * mills
        average = (derivative[:, 0] + 4 * derivative[:, 1] + derivative[:, 2]) / 6
        out[near] = -0.5 * a[near] ** 2 - 0.5 * np.log(2 * np.pi) + np.log(gap[near]) + np.log(average)
    return out


def _inverse_gaussian_excess(ds: np.ndarray, mu: float, lambda_: float) -> np.ndarray:
    """Evaluate inverse Gaussian residual life via normal tail moments.

    Args:
        ds: Attachment levels, in the original loss units.
        mu: Distribution location or mean parameter, under PAL's parameterisation.
        lambda_: Positive inverse-Gaussian shape parameter.

    Returns:
        Inverse Gaussian mean excess at each attachment.
    """
    lam = lambda_
    out = np.full(ds.shape, np.nan, dtype=float)
    x = ds[ds > 0]
    normal_a, normal_b, root, log_a, log_b = _inverse_gaussian_log_tails(x, mu, lam)
    # A+B and A-B are the first moment / mu and survival.
    log_sf = _normal_tail_difference(normal_a, normal_b, 2 * root, log_a, log_b)
    log_moment = np.log(mu) + np.logaddexp(log_a, log_b)
    lr = log_moment - log_sf - np.log(x)
    values = np.where((lr > 1e-5) & (log_a - log_b > 1e-5), _positive_log_excess(np.log(x), lr), np.nan)
    # Express both normal tails as inverse Mills ratios. Cancelling
    # the attachment before evaluation leaves only small positive terms.
    rate = lam / (2 * mu**2) * ((x - mu) / x) * (1 + mu / x)
    far = (x > mu) & (rate * x > 10)
    if np.any(far):
        values[far] = _inverse_gaussian_fraction(mu, x[far], normal_a[far], normal_b[far], 2 * root[far])
    out[ds > 0] = values
    out[ds <= 0] = mu - ds[ds <= 0]
    return out


def _gig_excess(ds: np.ndarray, p: float, chi: float, psi: float, loc: float) -> np.ndarray:
    """Use shared GIG truncated moments, retaining scaled deep-tail evaluation.

    Args:
        ds: Attachment levels, in the original loss units.
        p: GIG index controlling the power of loss in the density.
        chi: Positive inverse-loss coefficient.
        psi: Positive loss coefficient.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        GIG mean excess at each attachment, using scaled evaluation in deep tails.
    """
    x = ds - loc
    if p == -0.5:
        return _inverse_gaussian_excess(x, np.sqrt(chi / psi), chi)
    out = np.full(ds.shape, np.nan)
    scale = np.sqrt(chi) / np.sqrt(psi)
    b = np.sqrt(chi) * np.sqrt(psi)
    log_mean = np.log(scale) + np.log(special.kve(p + 1, b)) - np.log(special.kve(p, b))
    out[x <= 0] = np.exp(log_mean) - x[x <= 0]
    width = 2 / psi
    far = x > max(2 * scale, 10 * width * max(1, abs(p - 1)))
    central = (x > 0) & ~far
    if np.any(central):
        xc = x[central]
        _, log_sf, _, log_moment_sf = _gig_log_moments(xc, p, chi, psi)
        log_ratio = log_moment_sf - log_sf - np.log(xc)
        out[central] = np.where(log_ratio > 1e-6, _positive_log_excess(np.log(xc), log_ratio), np.nan)
    if np.any(far):
        nodes, weights = _laguerre_rule(32)
        u = width * nodes
        ratio = u / x[far, None]
        correction = (p - 1) * np.log1p(ratio) + chi / (2 * x[far, None]) * ratio / (1 + ratio)
        density = weights * np.exp(correction)
        out[far] = np.sum(density * u, axis=1) / np.sum(density, axis=1)
    return out
