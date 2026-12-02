"""Mean excess formulas for Burr, generalised beta prime and related severities."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import special

from ..fitting.gb2 import _gb2_log_regularized_beta

if t.TYPE_CHECKING:
    pass
from ._common import _positive_log_excess, _repair_tail


def _burr_excess(ds: np.ndarray, power: float, shape: float, scale: float, loc: float) -> np.ndarray:
    """Evaluate Burr XII residual life via the complementary incomplete beta.

    Args:
        ds: Attachment levels, in the original loss units.
        power: Power parameter controlling the distribution's loss transformation.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Burr XII mean excess at each attachment, in original loss units.
    """
    x = ds - loc
    if power == 1:
        return np.maximum(-x, 0) + (scale + np.maximum(x, 0)) / (shape - 1)
    a, b = shape - 1 / power, 1 / power
    log_w = -np.logaddexp(0, power * (np.log(x) - np.log(scale)))
    w = np.exp(log_w)
    log_value = np.log(scale / power) + special.betaln(a, b) + np.log(special.betainc(a, b, w)) - shape * log_w
    far = (w < 1e-12) & (abs(b - 1) * w < 1e-12)
    log_value[far] = np.log(scale / power) - np.log(a) - b * log_w[far]
    out = np.exp(log_value)
    mean = scale * np.exp(special.betaln(a, b + 1) + np.log(shape))
    out = np.where(x <= 0, mean - x, out)
    unresolved = ~np.isfinite(out) | (out <= 0)
    if np.any(unresolved):
        for i in np.flatnonzero(unresolved):
            try:
                tail_log_w = log_w[i]
                log_beta = special.betaln(a, b) + _gb2_log_regularized_beta(a, b, np.asarray(tail_log_w))
                out[i] = np.exp(np.log(scale / power) + log_beta - shape * tail_log_w)
            except ArithmeticError:
                out[i] = np.nan
    return out


def _loglogistic_excess(ds: np.ndarray, shape: float, scale: float, loc: float) -> np.ndarray:
    """Use Burr XII with second shape equal to one.

    Args:
        ds: Attachment levels, in the original loss units.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Log-logistic mean excess at each attachment.
    """
    return _burr_excess(ds, shape, 1.0, scale, loc)


def _paralogistic_excess(ds: np.ndarray, shape: float, scale: float, loc: float) -> np.ndarray:
    """Use Burr XII with equal shape parameters.

    Args:
        ds: Attachment levels, in the original loss units.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Paralogistic mean excess at each attachment.
    """
    return _burr_excess(ds, shape, shape, scale, loc)


def _beta_fraction_coefficients(
    j: int,
    q: float,
    p: float,
    shift: float,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return paired incomplete-beta fraction coefficients and divided difference.

    Args:
        j: Index of the continued-fraction coefficient.
        q: Upper-tail beta shape.
        p: Lower-tail beta shape.
        shift: Reciprocal of the GB2 power, representing the first-moment shift.
        z: Complementary beta coordinate.

    Returns:
        The two continued-fraction corrections and their divided difference.
    """
    total = q + p
    shifted_q = q - shift
    if j == 0:
        return -total * z / (q + 1), -total * z / (shifted_q + 1), total * z / (q + 1) / (shifted_q + 1)
    m = (j + 1) // 2
    if j % 2:
        h, i = q + 2 * m - 1, q + 2 * m
        numerator = m * (p - m) * z
        shifted = m * (p + shift - m) * z
        delta = -m * z
    else:
        h, i = q + 2 * m, q + 2 * m + 1
        numerator = -(q + m) * (total + m) * z
        shifted = -(shifted_q + m) * (total + m) * z
        delta = -(total + m) * z
    c = numerator / h / i
    d = shifted / (h - shift) / (i - shift)
    difference = delta / h / i - d * (1 / h + (h - shift) / h / i)
    return c, d, difference


def _beta_prime_tail_excess(x: np.ndarray, log_power: np.ndarray, a: float, p: float, q: float) -> np.ndarray:
    """Cancel beta normalisers, endpoint powers and attachment analytically.

    The unregularized incomplete beta is the endpoint powers divided
    by the shape parameter and the continued-fraction denominator.
    The first moment shifts the two shape parameters in opposite
    directions; the paired recurrence avoids subtracting close fractions.

    Args:
        x: Positive location-adjusted attachments.
        log_power: Logarithm of the powered loss-to-scale ratio.
        a: Positive power parameter.
        p: Lower-tail beta shape.
        q: Upper-tail beta shape.

    Returns:
        Mean excess at the supplied positive losses, with NaN for unresolved entries.
    """
    z = special.expit(-log_power)
    shift = 1 / a
    previous = None
    converged = np.zeros(x.shape, dtype=bool)
    for depth in (8, 16, 32, 64, 128, 256, 512, 1024):
        original = np.ones_like(x)
        shifted = np.ones_like(x)
        difference = np.zeros_like(x)
        for j in range(depth, -1, -1):
            c, d, delta = _beta_fraction_coefficients(j, q, p, shift, z)
            difference = (delta - (d / shifted) * difference) / original
            original = 1 + c / original
            shifted = 1 + d / shifted
        current = (original, shifted, difference)
        if previous is not None:
            converged = np.ones(x.shape, dtype=bool)
            for value, old in zip(current, previous, strict=True):
                converged &= np.abs(value - old) <= 4e-15 * np.maximum(np.abs(value), 1e-300)
            if np.all(converged):
                break
        previous = current
    relative = shift * (difference + original / (q - shift)) / shifted
    return np.where(converged & (relative > 0), x * relative, np.nan)


def _beta_prime_fraction_mask(log_power: np.ndarray, a: float, p: float, q: float) -> np.ndarray:
    """Select upper tails with a well-conditioned incomplete-beta fraction.

    Args:
        log_power: Logarithm of the powered, scaled loss.
        a: Positive power parameter.
        p: Lower-tail beta shape.
        q: Upper-tail beta shape.

    Returns:
        Boolean mask identifying entries suitable for the continued fraction.
    """
    z = special.expit(-log_power)
    w = special.expit(log_power)
    rate = a * (q * w - p * z)
    curvature = a**2 * (p + q) * w * z
    return (rate > 2) & (curvature < 0.1 * (rate - 1) ** 2)


def _beta_prime_excess(x: np.ndarray, a: float, b: float, p: float, q: float) -> np.ndarray:
    """Evaluate the shared GB2 and inverse-Burr truncated first moment.

    Args:
        x: Location-adjusted attachments.
        a: Positive power of the scaled loss.
        b: Positive loss scale.
        p: Lower-tail beta shape parameter.
        q: Upper-tail beta shape parameter.

    Returns:
        Mean excess at each loss coordinate relative to location.
    """
    out = np.full(x.shape, np.nan, dtype=float)
    log_mean = np.log(b) + special.betaln(p + 1 / a, q - 1 / a) - special.betaln(p, q)
    positive = x > 0
    xp = x[positive]
    log_power = a * (np.log(xp) - np.log(b))
    eligible = _beta_prime_fraction_mask(log_power, a, p, q)
    use_fraction = eligible & (max(p, q) >= 100 or a * q >= 100)
    values = np.full_like(xp, np.nan)
    if np.any(use_fraction):
        values[use_fraction] = _beta_prime_tail_excess(xp[use_fraction], log_power[use_fraction], a, p, q)
    regular = ~use_fraction | ~np.isfinite(values)
    x_regular = xp[regular]
    log_power = log_power[regular]
    log_z = -np.logaddexp(0, log_power)
    z = np.exp(log_z)
    complement = np.exp(-np.logaddexp(0, -log_power))
    # Use the hypergeometric ratio in the far tail, cancelling z**q.
    far = log_z < np.log(1e-6)
    log_ratio = np.full(z.shape, np.nan)
    h0 = special.hyp2f1(q, 1 - p, q + 1, z[far])
    tail_shape = q - 1 / a
    h1 = special.hyp2f1(tail_shape, 1 - p - 1 / a, tail_shape + 1, z[far])
    log_ratio[far] = -np.log1p(-1 / (a * q)) - np.log1p(-z[far]) / a + np.log(h1) - np.log(h0)
    central = ~far
    # Evaluate from whichever endpoint is better resolved.
    survival_coordinate, cdf_coordinate = z[central], complement[central]
    numerator = np.where(
        survival_coordinate < 0.5,
        special.betainc(tail_shape, p + 1 / a, survival_coordinate),
        special.betaincc(p + 1 / a, tail_shape, cdf_coordinate),
    )
    denominator = np.where(
        survival_coordinate < 0.5,
        special.betainc(q, p, survival_coordinate),
        special.betaincc(p, q, cdf_coordinate),
    )
    if q == 1:
        denominator = -np.expm1(-p * np.logaddexp(0, -log_power[central]))
    log_ratio[central] = log_mean + np.log(numerator) - np.log(denominator) - np.log(x_regular[central])
    values[regular] = np.where(log_ratio > 1e-8, _positive_log_excess(np.log(x_regular), log_ratio), np.nan)
    # A nonfinite ratio may be intermediate underflow rather than infinite mean.
    repair = ~np.isfinite(values) & eligible & regular
    if np.any(repair):
        lp = a * (np.log(xp[repair]) - np.log(b))
        values[repair] = _beta_prime_tail_excess(xp[repair], lp, a, p, q)
    values[~np.isfinite(values)] = np.nan
    out[positive] = values
    out[~positive] = np.exp(log_mean) - x[~positive]
    return out


def _gb2_tail_excess(pars: dict[str, float], attachment: float) -> float:
    """GB2 mean residual life from complementary incomplete beta moments.

    Args:
        pars: Distribution parameter values in the family's natural coordinates.
        attachment: Loss threshold defining the conditional excess.

    Returns:
        Scalar GB2 mean excess, or infinity for a divergent first moment.

    Raises:
        ArithmeticError: If the incomplete-beta tail ratio is invalid or fails to converge.
    """
    a, b, p, q = (pars[name] for name in ("a", "b", "p", "q"))
    if a * q <= 1:
        return np.inf
    if attachment <= 0.0:
        mean = b * np.exp(special.betaln(p + 1 / a, q - 1 / a) - special.betaln(p, q))
        return float(mean - attachment)

    log_ratio = a * (np.log(attachment) - np.log(b))
    log_z = float(-np.logaddexp(0.0, log_ratio))
    z = float(np.exp(log_z))
    if log_z < np.log(1e-6):
        # Exact incomplete-beta identity:
        # B_z(A,B) = z**A/A * 2F1(A, 1-B; A+1; z).
        # Taking the ratio of the two beta moments cancels the tiny
        # probabilities, the beta normalisers and z**(q-1/a).
        tail_shape = q - 1.0 / a
        h_survival = float(special.hyp2f1(q, 1.0 - p, q + 1.0, z))
        h_moment = float(special.hyp2f1(tail_shape, 1.0 - p - 1.0 / a, tail_shape + 1.0, z))
        if not (np.isfinite(h_survival) and np.isfinite(h_moment)):
            raise ArithmeticError("GB2 incomplete-beta tail ratio did not converge")
        if h_survival <= 0.0 or h_moment <= 0.0:
            raise ArithmeticError("GB2 incomplete-beta tail ratio is invalid")
        log_conditional_ratio = -np.log1p(-1.0 / (a * q)) - np.log1p(-z) / a + np.log(h_moment) - np.log(h_survival)
    else:
        log_survival = float(_gb2_log_regularized_beta(q, p, np.asarray(log_z)))
        log_moment = float(_gb2_log_regularized_beta(q - 1.0 / a, p + 1.0 / a, np.asarray(log_z)))
        log_conditional_ratio = (
            np.log(b)
            + special.betaln(p + 1.0 / a, q - 1.0 / a)
            - special.betaln(p, q)
            + log_moment
            - log_survival
            - np.log(attachment)
        )
    # Computing E[X|X>d]/d - 1 using expm1 avoids cancellation when
    # the mean residual life is small compared with attachment.
    return float(attachment * np.expm1(log_conditional_ratio))


def _gb2_excess(ds: np.ndarray, a: float, b: float, p: float, q: float) -> np.ndarray:
    """Evaluate GB2 residual life, retaining the log-beta fallback.

    Args:
        ds: Loss attachments.
        a: Positive power parameter.
        b: Positive loss scale.
        p: Lower-tail beta shape.
        q: Upper-tail beta shape.

    Returns:
        GB2 mean excess at each attachment, with numerical fallback where needed.
    """
    out = _beta_prime_excess(ds, a, b, p, q)
    pars = {"a": a, "b": b, "p": p, "q": q}
    return _repair_tail(ds, out, lambda d: _gb2_tail_excess(pars, d))


def _inverse_burr_excess(ds: np.ndarray, power: float, shape: float, scale: float, loc: float) -> np.ndarray:
    """Use GB2 with second beta shape equal to one.

    Args:
        ds: Attachment levels, in the original loss units.
        power: Power parameter controlling the distribution's loss transformation.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Inverse Burr mean excess at each attachment.
    """
    return _beta_prime_excess(ds - loc, power, scale, shape, 1.0)


def _inverse_paralogistic_excess(ds: np.ndarray, shape: float, scale: float, loc: float) -> np.ndarray:
    """Use inverse Burr with equal shape parameters.

    Args:
        ds: Attachment levels, in the original loss units.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.

    Returns:
        Inverse paralogistic mean excess at each attachment.
    """
    return _inverse_burr_excess(ds, shape, shape, scale, loc)
