"""Mean excess functions for the remaining distribution families."""

from __future__ import annotations

import datetime as dt
import typing as t

import numpy as np
from scipy import integrate, special, stats

if t.TYPE_CHECKING:
    from ..distributions import DistributionBase
from ._common import _continuous_families, _discrete_families


def _count_tail_excess(
    k: float,
    d: float,
    ratio: t.Callable[[float], float],
) -> float:
    """Sum conditional count probabilities relative to the first exceedance.

    The first mass is scaled to one, so neither tail probability nor PMF
    need be representable. Only invoked when the ordinary moment ratio fails.

    Args:
        k: Floor of the attachment; the first strictly exceeding count is k plus one.
        d: Attachment in count units.
        ratio: Function giving the ratio of successive count probabilities.

    Returns:
        Conditional mean excess above d, using probabilities relative to the first
        strictly exceeding count.

    Raises:
        ArithmeticError: If the first exceedance cannot be represented distinctly, a
            probability ratio is negative or nonfinite, or the tail sum does not converge.
    """
    first = k + 1
    if first <= k:
        raise ArithmeticError("Count threshold exceeds integer precision")
    mass = 1.0
    total = 1.0
    moment = 0.0
    for j in range(1, 100001):
        r = ratio(first + j - 1)
        if r < 0 or not np.isfinite(r):
            raise ArithmeticError("Invalid count tail probability ratio")
        mass *= r
        total += mass
        moment += j * mass
        if mass == 0 or (r < 1 and mass * (j + 1 / (1 - r)) / (1 - r) < 1e-13 * total):
            return first - d + moment / total
    raise ArithmeticError("Count conditional moment did not converge")


def _mbbefd_excess(g: float, b: float, d: np.ndarray) -> np.ndarray:
    """Evaluate residual life using the remaining interval, not 1 minus LEV.

    Args:
        g: MBBEFD inverse probability of a total loss.
        b: MBBEFD shape parameter b in natural coordinates.
        d: Attachment or policy limit in loss units.

    Returns:
        MBBEFD conditional mean excess with the same shape as d; attachments at or above
        the upper endpoint of one produce NaN.

    Raises:
        ValueError: If g or b is nonfinite, g is below one, or b is negative.
    """
    if not np.isfinite(g) or not np.isfinite(b) or g < 1 or b < 0:
        raise ValueError("Invalid MBBEFD parameters")
    out = np.full(d.shape, np.nan)
    valid = d < 1
    x = np.maximum(d[valid], 0)
    gap = 1 - x
    if g == 1 or b == 0:
        out[valid] = 1 - d[valid]
        return out
    if b == 1:
        r = (g - 1) * gap / (1 + (g - 1) * x)
        factor = np.ones_like(r)
        nonzero = r != 0
        factor[nonzero] = np.log1p(r[nonzero]) / r[nonzero]
        out[valid] = gap * factor - np.minimum(d[valid], 0)
        return out
    log_b = np.log(b)
    # Compute 1/S(x) as a sum of non-negative terms.
    if b > 1:
        h = -np.expm1(-x * log_b) / (-np.expm1(-log_b))
    else:
        h = np.exp(gap * log_b) * (-np.expm1(x * log_b)) / (-np.expm1(log_b))
    inv_sf = 1 + (g - 1) * h
    delta = np.expm1(gap * log_b)
    log_gb = np.log(g) + log_b
    # q is the relative change of the LEV logarithm's argument.
    coefficient = (g - 1 / b) / (1 - 1 / b) if b > 1 else (1 - g * b) / (1 - b)
    q = coefficient * (delta / inv_sf)
    factor = np.ones_like(q)
    nonzero = q != 0
    safe = nonzero & (q > -0.5)
    factor[safe] = np.log1p(q[safe]) / q[safe]
    # When q is close to -1, use the directly evaluated log ratio.
    near = q <= -0.5
    factor[near] = (log_gb - x[near] * log_b - np.log(inv_sf[near])) / q[near]
    value = delta / log_b * factor
    huge = np.isposinf(q)
    value[huge] = (log_gb - x[huge] * log_b - np.log(inv_sf[huge])) / log_b * (inv_sf[huge] / coefficient)
    out[valid] = value - np.minimum(d[valid], 0)
    return out


def _student_t_excess(nu: float, mu: float, sigma: float, d: np.ndarray) -> np.ndarray:
    """Evaluate Student t moments, cancelling small beta-tail probabilities.

    Args:
        nu: Degrees of freedom of Student's t distribution.
        mu: Location of the Student's t distribution.
        sigma: Positive scale of the Student's t distribution.
        d: Attachment or policy limit in loss units.

    Returns:
        Conditional mean excess in loss units for each attachment, or infinity when
        nu is at most one and the conditional mean diverges.
    """
    if nu <= 1:
        return np.full(d.shape, np.inf)
    z = (d - mu) / sigma
    out = np.empty(z.shape)
    # The hypergeometric representation cancels the small t**(nu/2)
    # common to density and survival, even if both would underflow.
    far = z > max(10.0, np.sqrt(100 * nu))
    z_far = z[far]
    t_beta = (np.sqrt(nu) / z_far) ** 2
    t_beta /= 1 + t_beta
    correction = special.hyp2f1(nu / 2, 0.5, nu / 2 + 1, t_beta)
    log_ratio = -np.log1p(-1 / nu) - 0.5 * np.log1p(-t_beta) - np.log(correction)
    out[far] = (d[far] - mu) * np.expm1(log_ratio)
    central = ~far
    zc = z[central]
    residual = np.exp(stats.t.logpdf(zc, nu) - stats.t.logsf(zc, nu))
    out[central] = sigma * ((nu + zc * zc) / (nu - 1) * residual - zc)
    return out


def _ncx2_tail_excess(df: float, nonc: float, d: float) -> float:
    """Integrate a conditional noncentral chi-square density on tail-width units.

    Args:
        df: Degrees of freedom of the noncentral chi-squared distribution.
        nonc: Noncentrality parameter of the noncentral chi-squared distribution.
        d: Attachment or policy limit in loss units.

    Returns:
        Conditional mean excess above d, obtained from the ratio of tail-density integrals.

    Raises:
        ArithmeticError: If the integrated moments are nonfinite, nonpositive or fail
            the relative integration-error checks.
    """
    rv = stats.ncx2(df, nonc)
    order = df / 2 - 1
    root = np.sqrt(nonc) * np.sqrt(d)
    bessel = special.ive(order, root)
    log_pdf = rv.logpdf(d)
    width = 2 / max(0.1, 1 - np.sqrt(nonc / d) - max(df / 2 - 1, 0) * 2 / d)

    def density(t: float) -> float:
        """Evaluate the rescaled density integrand.

        Args:
            t: Dimensionless integration coordinate.

        Returns:
            Density at d plus width times t relative to the density at d, evaluated through
            stable Bessel ratios or the corresponding tail approximation.
        """
        u = width * t
        log_ratio = np.log1p(u / d)
        root_delta = root * np.expm1(0.5 * log_ratio)
        shifted = special.ive(order, root + root_delta)
        if bessel > 0 and shifted > 0:
            log_value = -u / 2 + (df / 4 - 0.5) * log_ratio + root_delta + np.log(shifted / bessel)
        elif root > max(1e8, 100 * order**2):
            # Large-argument scaled Bessel ratio is (1+u/d)**(-1/4).
            log_value = -u / 2 + (df / 4 - 0.75) * log_ratio + root_delta
        else:
            log_value = rv.logpdf(d + u) - log_pdf
        return float(np.exp(log_value))

    denominator, den_error = integrate.quad(density, 0, np.inf, epsabs=0, epsrel=1e-9)
    numerator, num_error = integrate.quad(lambda t: t * density(t), 0, np.inf, epsabs=0, epsrel=1e-9)
    if (
        not np.isfinite(denominator + numerator)
        or denominator <= 0
        or numerator <= 0
        or den_error > 1e-7 * denominator
        or num_error > 1e-7 * numerator
    ):
        raise ArithmeticError("Noncentral chi-square conditional moment integration did not converge")
    return float(width * numerator / denominator)


def _ncx2_excess(df: float, nonc: float, d: np.ndarray) -> np.ndarray:
    """Evaluate shifted noncentral chi-square moments, recovering deep tails.

    Args:
        df: Degrees of freedom of the noncentral chi-squared distribution.
        nonc: Noncentrality parameter of the noncentral chi-squared distribution.
        d: Attachment or policy limit in loss units.

    Returns:
        Noncentral chi-square conditional mean excess with the same shape as d, using
        conditional tail integration where ordinary survival/moment ratios lose accuracy.
    """
    if nonc == 0:
        from .._mean_excess.gamma import _gamma_excess

        return _gamma_excess(d, df / 2, 2.0)
    rv = stats.ncx2(df, nonc)
    # Poisson mixture: x f_df,nc = df f_df+2,nc + nc f_df+4,nc.
    sf = rv.sf(d)
    moment = df * stats.ncx2.sf(d, df + 2, nonc) + nonc * stats.ncx2.sf(d, df + 4, nonc)
    out = moment / sf - d
    out[d <= 0] = df + nonc - d[d <= 0]
    bad = (d > 0) & ((sf < 1e-280) | (out <= 1e-5 * np.maximum(d, 1)) | ~np.isfinite(out))
    for i in np.flatnonzero(bad):
        out[i] = _ncx2_tail_excess(df, nonc, float(d[i]))
    return out


def mean_excess_remaining(
    distribution: DistributionBase,
    threshold: float | np.ndarray,
) -> float | np.ndarray:
    """Compute conditional mean residual life for supported numeric families.

    Returns NaN when an attachment is at or above a finite upper endpoint.
    Numeric support is required; dates and categories do not have a loss
    magnitude interpretation.

    Args:
        distribution: PAL distribution instance with fixed scalar parameters.
        threshold: One or more attachment levels; exceedances are strictly above each level.

    Returns:
        Conditional mean excess for each threshold, as a scalar or an array matching the
        threshold shape. Nonfinite thresholds and thresholds at or above a finite upper
        endpoint produce NaN; a divergent conditional mean produces infinity.

    Raises:
        ValueError: If the family has no supported numeric mean excess or a parameter is stochastic.
        TypeError: If the distribution has date-valued parameters.
    """
    from .. import distributions as _distributions

    family = type(distribution)
    allowed = _continuous_families() | _discrete_families() | {_distributions.MBBEFD, _distributions.Uniform}
    if family not in allowed:
        raise ValueError(f"No numeric mean excess for {family.__name__}")
    from ..stochastic_scalar import StochasticScalar

    pars: dict[str, float] = {}
    for name, value in distribution._params.items():
        if isinstance(value, StochasticScalar):
            raise ValueError("mean excess requires scalar parameters")
        if isinstance(value, (dt.date, np.datetime64)):
            raise TypeError("mean excess is not defined for date-valued distributions")
        pars[name] = float(value)
    ds = np.asarray(threshold, dtype=float)
    result = np.full(ds.shape, np.nan, dtype=float)

    valid = np.isfinite(ds)
    d = ds[valid]
    out = np.full(d.shape, np.nan, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        if family is _distributions.MBBEFD:
            out = _mbbefd_excess(pars["g"], pars["b"], d)
        elif family is _distributions.Uniform:
            a, b = pars["a"], pars["b"]
            out = np.where(d < a, 0.5 * (a - d) + 0.5 * (b - d), np.where(d < b, 0.5 * (b - d), np.nan))
        elif family is _distributions.Beta:
            a, b, scale, loc = pars["alpha"], pars["beta"], pars["scale"], pars["loc"]
            u = (d - loc) / scale
            w = (loc + scale - d) / scale
            pos = (u >= 0) & (w > 0)
            # Use the complementary variable Y=1-X. E[X-u|X>u]
            # equals w minus the conditional lower-tail mean of Y.
            sf = special.betainc(b, a, w[pos])
            ratio = b / (a + b) * special.betainc(b + 1, a, w[pos]) / sf / w[pos]
            excess = w[pos] * (1 - ratio)
            if a == 1:
                excess = w[pos] / (b + 1)
            # B_w(b,a) = w**b/b * 2F1(b,1-a;b+1;w).
            # The ratio cancels the tiny w**b and normalizing factors.
            bad = ((~np.isfinite(excess)) | (excess <= 1e-7 * w[pos])) & (a != 1)
            wb = w[pos][bad]
            h0 = special.hyp2f1(b, 1 - a, b + 1, wb)
            h1 = special.hyp2f1(b + 1, 1 - a, b + 2, wb)
            excess[bad] = wb * (1 - b / (b + 1) * h1 / h0)
            out[pos] = scale * excess
            out[u < 0] = loc - d[u < 0] + scale * a / (a + b)
        elif family is _distributions.Normal:
            mu, sigma = pars["mu"], pars["sigma"]
            z = (d - mu) / sigma
            low = z < 0
            out[low] = sigma * (np.exp(stats.norm.logpdf(z[low]) - special.log_ndtr(-z[low])) - z[low])
            central = (z >= 0) & (z < 30)
            out[central] = sigma * (np.sqrt(2 / np.pi) / special.erfcx(z[central] / np.sqrt(2)) - z[central])
            # Inverse Mills ratio minus z: asymptotic expansion in 1/z.
            far = z >= 30
            inv = 1 / z[far]
            q = inv**2
            out[far] = sigma * inv * (1 + q * (-2 + q * (10 + q * (-74 + q * (706 - 8162 * q)))))
        elif family is _distributions.Logistic:
            mu, sigma = pars["mu"], pars["sigma"]
            z = (d - mu) / sigma
            out = np.where(z > 35, sigma, sigma * np.logaddexp(0, -z) / special.expit(-z))
        elif family is _distributions.StudentsT:
            out = _student_t_excess(pars["nu"], pars["mu"], pars["sigma"], d)
        elif family is _distributions.NonCentralChiSquared:
            out = _ncx2_excess(pars["df"], pars["nonc"], d)
        elif family is _distributions.Geometric:
            p = pars["p"]
            mean = (1 - p) / p
            # Memorylessness, including fractional attachments and deep tails.
            out = np.where(d < 0, mean - d, mean + (1 - (d - np.floor(d))))
            if p == 1:
                out[d >= 0] = np.nan
        else:
            # Counts: truncated first moment divided by strict survival.
            k = np.floor(d)
            if family is _distributions.Poisson:
                lam = pars["mean"]
                sf = stats.poisson.sf(k, lam)
                moment = lam * stats.poisson.sf(k - 1, lam)
                upper = np.inf if lam > 0 else 0.0

                def ratio_fn(j: float) -> float:
                    """Return the ratio of consecutive count probabilities.

                    Args:
                        j: Count at which to evaluate the ratio of the next mass to the current mass.

                    Returns:
                        Poisson mass at j plus one divided by its mass at j.
                    """
                    return lam / (j + 1)

            elif family in (_distributions.Binomial, _distributions.Bernoulli):
                n = 1 if family is _distributions.Bernoulli else int(pars["n"])
                p = pars["p"]
                sf = stats.binom.sf(k, n, p)
                moment = n * p * stats.binom.sf(k - 1, n - 1, p) if n > 0 else np.zeros_like(d)
                upper = float(n) if p > 0 else 0.0

                def ratio_fn(j: float) -> float:
                    """Return the ratio of consecutive count probabilities.

                    Args:
                        j: Count at which to evaluate the ratio of the next mass to the current mass.

                    Returns:
                        Binomial mass at j plus one divided by its mass at j, with zero at the upper endpoint
                        or for the degenerate success probability of one.
                    """
                    return (n - j) / (j + 1) * p / (1 - p) if j < n and p < 1 else 0.0

            elif family is _distributions.NegBinomial:
                n, p = pars["n"], pars["p"]
                sf = stats.nbinom.sf(k, n, p)
                moment = n * (1 - p) / p * stats.nbinom.sf(k - 1, n + 1, p)
                upper = np.inf if p < 1 else 0.0

                def ratio_fn(j: float) -> float:
                    """Return the ratio of consecutive count probabilities.

                    Args:
                        j: Count at which to evaluate the ratio of the next mass to the current mass.

                    Returns:
                        Negative Binomial mass at j plus one divided by its mass at j.
                    """
                    return (j + n) / (j + 1) * (1 - p)

            else:
                good, bad, draws = int(pars["ngood"]), int(pars["nbad"]), int(pars["n"])
                population = good + bad
                sf = stats.hypergeom.sf(k, population, good, draws)
                moment = (
                    draws * good / population * stats.hypergeom.sf(k - 1, population - 1, good - 1, draws - 1)
                    if good > 0 and draws > 0
                    else np.zeros_like(d)
                )
                upper = float(min(good, draws))

                def ratio_fn(j: float) -> float:
                    """Return the ratio of consecutive count probabilities.

                    Args:
                        j: Count at which to evaluate the ratio of the next mass to the current mass.

                    Returns:
                        HyperGeometric mass at j plus one divided by its mass at j, with zero at the
                        upper endpoint of the count support.
                    """
                    return (good - j) * (draws - j) / ((j + 1) * (bad - draws + j + 1)) if j < upper else 0.0

            out = np.where(sf > 0, moment / sf - d, np.nan)
            # Only recover tails with nonzero mathematical probability.
            unresolved = (d < upper) & ((sf < 1e-280) | (out < 1e-6 * np.maximum(1, np.abs(d))))
            for i in np.flatnonzero(unresolved & (k >= 0)):
                out[i] = _count_tail_excess(float(k[i]), float(d[i]), ratio_fn)
    result[valid] = out
    return float(result) if result.ndim == 0 else result
