"""Likelihood evaluation for regular PAL fitted-distribution uncertainty.

This module follows the fitted families' original likelihood conventions and
handles frequency weights, censoring, and truncation. It is not a separate
fitting engine: the point estimates always come from the existing MLE fitters.
"""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import stats

from .fitting.families import _frozen_distribution, _other_families, _supported_families
from .fitting.gb2 import _gb2_terms
from .fitting.likelihood import _gamma_logsf, _log_likelihood, _transformed_gamma_loglik
from .fitting_remaining._common import _continuous_families, _discrete_families

# Start the endpoint expansion above 4096 so its first, third and fifth
# derivative corrections suffice at double precision for any remaining range.
_NEGATIVE_BINOMIAL_RECURRENCE_CUTOFF = 4096


def _negative_binomial_tail_sum(size: float, counts: np.ndarray) -> np.ndarray:
    """Sum count curvature beyond the shared cutoff with bounded endpoint work.

    Args:
        size: Positive fitted negative-binomial size.
        counts: Integer observations greater than the recurrence cutoff.

    Returns:
        Sums of (k/size)/(1+k/size)^2 from the recurrence cutoff to count minus one.
    """
    start = size + _NEGATIVE_BINOMIAL_RECURRENCE_CUTOFF
    ratio = (counts - _NEGATIVE_BINOMIAL_RECURRENCE_CUTOFF) / start
    log_ratio = np.log1p(ratio)
    remainder = log_ratio - ratio / (1 + ratio)
    small = ratio < 0.125
    # log(1+r)-r/(1+r) starts at r^2/2. Its direct subtraction loses
    # relative accuracy when fitted size greatly exceeds the observations.
    coefficients = [(-1.0) ** j * (j - 1) / j for j in range(2, 22)]
    remainder[small] = ratio[small] ** 2 * np.polynomial.polynomial.polyval(ratio[small], coefficients)
    u = size / start
    integral = size * (remainder + (_NEGATIVE_BINOMIAL_RECURRENCE_CUTOFF / start) * ratio / (1 + ratio))
    differences = [-np.expm1(-j * log_ratio) for j in range(1, 8)]
    d1, d2, d3, d4, d5, d6, d7 = differences
    return (
        integral
        + u / 2 * (d1 - u * d2)
        + u / start / 12 * (d2 - 2 * u * d3)
        - u * (1 / start) ** 3 / 120 * (d4 - 4 * u * d5)
        + u * (1 / start) ** 5 / 252 * (d6 - 6 * u * d7)
    )


def _negative_binomial_information(parameters: dict[str, t.Any], x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Evaluate observed information in log-size and logit-probability coordinates.

    Args:
        parameters: Fitted negative-binomial size n and success probability p.
        x: Observed nonnegative integer counts.
        w: Integer frequency weights for the observed counts.

    Returns:
        Exact transformed likelihood Hessian, including the score term from the
        log-size transformation at the numerically fitted point.
    """
    size, probability = float(parameters["n"]), float(parameters["p"])
    total = float(np.sum(w))
    count_sum = float(np.dot(w, x))
    # n^2*(trigamma(n)-trigamma(n+x)) - n*(digamma(n+x)-digamma(n))
    # equals -sum((k/n)/(1+k/n)^2, k=0..x-1). Evaluate the bounded
    # recurrence, then use a cancellation-resistant integral and endpoint
    # corrections instead of subtracting nearly equal special-function values.
    cutoff = min(int(np.max(x)), _NEGATIVE_BINOMIAL_RECURRENCE_CUTOFF)
    offsets = np.arange(cutoff) / size
    cumulative = np.concatenate(([0.0], np.cumsum(offsets / (1 + offsets) ** 2)))
    small = x <= cutoff
    curvature = np.empty(x.shape, dtype=float)
    curvature[small] = -cumulative[x[small].astype(int)]
    if np.any(~small):
        curvature[~small] = -cumulative[-1] - _negative_binomial_tail_sum(size, x[~small])
    size_curvature = float(np.dot(w, curvature)) - size * total * np.log(probability)
    cross = -total * size * (1 - probability)
    return np.array(
        [
            [size_curvature, cross],
            [cross, probability * (1 - probability) * (total * size + count_sum)],
        ]
    )


def _parameter_names(family: type[t.Any], parameters: dict[str, t.Any], threshold: float) -> tuple[str, ...]:
    """Choose identifiable continuous parameters, excluding known constants.

    Args:
        family: PAL distribution class selecting the likelihood parameterisation.
        parameters: Distribution parameter names or values used for the transformation.
        threshold: Left-truncation threshold used in the conditional likelihood.

    Returns:
        Identifiable estimated parameter names in the order used for joint uncertainty,
        excluding fixed support and experiment parameters.

    Raises:
        ValueError: If the fit requires nonregular, simplex-constrained or integer inference,
            a required support endpoint is not fixed, or a fitted parameter is at an
            unsupported boundary for the Gaussian approximation.
        NotImplementedError: If no asymptotic-uncertainty implementation is available for the family.
    """
    from . import distributions as d

    if family is d.Uniform:
        raise ValueError("Uniform endpoint estimators are nonregular; no Gaussian inverse-Hessian approximation exists")
    if family is d.HyperGeometric:
        raise ValueError("HyperGeometric fitting estimates an integer count; Gaussian Hessian uncertainty is invalid")
    if family is d.Categorical:
        raise ValueError("Categorical probabilities require simplex-constrained uncertainty")
    if family is d.Pareto:
        if threshold <= 0 or not np.isclose(parameters["scale"], threshold, rtol=0, atol=1e-12):
            raise ValueError("Pareto uncertainty requires a known scale/lower endpoint (positive threshold)")
        return ("shape",)
    if family is d.GPD:
        if not np.isclose(parameters["loc"], threshold, rtol=0, atol=1e-12):
            raise ValueError("Three-parameter GPD with free location is nonregular")
        if parameters["shape"] <= -0.5:
            raise ValueError("Usual asymptotic GPD inference requires shape > -0.5")
        return ("shape", "scale")
    if family is d.Beta:
        return ("alpha", "beta")
    if family in (d.Binomial, d.Bernoulli):
        return ("p",)
    if family is d.NegBinomial:
        # n is an estimated continuous size for PAL's negative-binomial MLE.
        # The fixed binomial trial count n is not estimated.
        return ("n", "p")
    if family is d.MBBEFD and parameters["g"] <= 1.0:
        raise ValueError("MBBEFD fitted g=1 is a nonregular boundary")
    if family is d.NonCentralChiSquared and parameters["nonc"] <= 0.0:
        raise ValueError("Noncentral chi-squared fitted noncentrality is at the boundary")
    if family is d.Gumbel:
        return ("scale", "loc")
    if family is d.GEV:
        if parameters["shape"] <= -0.5:
            raise ValueError("Usual asymptotic GEV inference requires shape > -0.5")
        return ("shape", "scale", "loc")
    if family in (*_supported_families(), *_other_families(), *_continuous_families(), *_discrete_families(), d.MBBEFD):
        return tuple(name for name in parameters if name not in ("loc", "n", "n_draws", "ngood", "nbad"))
    raise NotImplementedError(f"Asymptotic uncertainty unavailable for {family.__name__}")


def _transform_types(family: type[t.Any], names: tuple[str, ...]) -> tuple[str, ...]:
    """Resolve the parameter transformation types for the distribution family.

    Args:
        family: PAL distribution class selecting the likelihood parameterisation.
        names: Ordered names of the parameters to transform.

    Returns:
        Coordinate kinds aligned with names: linear, log, logit, shiftlog for g above one,
        or lowerlog for an extreme-value shape above minus one half.
    """
    from . import distributions as d

    real = {"mu"} if family in (d.Normal, d.Logistic, d.LogNormal, d.StudentsT) else set()
    # Shape > -1/2 is the regular likelihood region for the GPD/GEV.
    # Sample this region via a smooth bijection rather than truncating
    # independently sampled parameter components.
    lower_bounded = {"shape"} if family in (d.GPD, d.GEV) else set()
    if family is d.GeneralizedInverseGaussian:
        real.add("p")
    if family in (d.GEV, d.Gumbel):
        real.add("loc")
    probability = {"p"} if family in (d.Binomial, d.Bernoulli, d.Geometric, d.NegBinomial) else set()
    return tuple(
        "logit"
        if name in probability
        else "shiftlog"
        if family is d.MBBEFD and name == "g"
        else "lowerlog"
        if name in lower_bounded
        else "linear"
        if name in real
        else "log"
        for name in names
    )


def _mbbefd_log_likelihood(pars: dict[str, float], x: np.ndarray, w: np.ndarray) -> float:
    """Exact mixed density/atom likelihood, including limiting cases.

    Args:
        pars: Distribution parameters in natural coordinates.
        x: Observed losses at which the log-likelihood is evaluated.
        w: Observation weights aligned with the sample.

    Returns:
        Weighted log-likelihood of the mixed interior-density and total-loss-atom model,
        or negative infinity for inadmissible parameters, losses or interior densities.
    """
    g, b = pars["g"], pars["b"]
    if g <= 1 or b <= 0 or np.any((x <= 0) | (x > 1)):
        return -np.inf
    interior = x[x < 1]
    inner_weights = w[x < 1]
    atom_weight = float(np.sum(w[x == 1]))
    logb = float(np.log(b))
    if abs(logb) < 1e-7:
        density = (g - 1) / (1 + (g - 1) * interior) ** 2
    elif abs(g * b - 1) < 1e-7:
        density = -logb * np.exp(logb * interior)
    else:
        bx = np.exp(logb * interior)
        denominator = (g - 1) * b + (1 - g * b) * bx
        density = -(1 - b) * (g - 1) * logb * b * bx / denominator**2
    if np.any(density <= 0) or not np.all(np.isfinite(density)):
        return -np.inf
    return float(np.dot(inner_weights, np.log(density)) - atom_weight * np.log(g))


def _loglik(
    family: type[t.Any],
    params: dict[str, float],
    x: np.ndarray,
    c: np.ndarray,
    w: np.ndarray,
    threshold: float,
    threshold_specified: bool,
) -> float:
    """Re-evaluate the same conditional likelihood used for the fitted MLE.

    Args:
        family: PAL distribution class selecting the likelihood parameterisation.
        params: Natural distribution parameters at which to evaluate the likelihood.
        x: Observed values at which the log-likelihood is evaluated.
        c: Right-censoring flags aligned with the observations.
        w: Observation weights aligned with the sample.
        threshold: Left-truncation threshold used in the conditional likelihood.
        threshold_specified: Whether a left-truncation threshold was supplied.

    Returns:
        The fitted family's weighted log-likelihood, using its censoring conventions and
        conditioning on the reporting threshold where applicable.

    Raises:
        ValueError: If the family has no likelihood implementation here or requires discrete
            HyperGeometric information rather than a continuous Hessian.
    """
    from . import distributions as d

    if family in _supported_families():
        return _log_likelihood(family, params, x, c, w, threshold)
    if family in _other_families():
        if family is d.GeneralizedBetaPrime:
            density, survival = _gb2_terms(x, params)
            truncation = float(_gb2_terms(np.array([threshold]), params)[1][0]) if threshold > 0 else 0.0
            terms = np.where(c, survival, density) - truncation
            value = float(np.dot(w, terms))
            return value if np.isfinite(value) else -np.inf
        if family in (d.TransformedGamma, d.InverseTransformedGamma):
            return _transformed_gamma_loglik(params, x, c, w, threshold, inverse=family is d.InverseTransformedGamma)
        if family is d.LogGamma:
            alpha, beta = params["alpha"], params["beta"]
            lx = np.log(x)
            base = float(_gamma_logsf(alpha, np.log(threshold) / beta)) if threshold > 1 else 0.0
            terms = (
                np.where(
                    c,
                    _gamma_logsf(alpha, lx / beta),
                    stats.gamma.logpdf(lx, a=alpha, scale=beta) - lx,
                )
                - base
            )
            value = float(np.dot(w, terms))
            return value if np.isfinite(value) else -np.inf
        rv = _frozen_distribution(family, params)
        base = float(rv.logsf(threshold)) if threshold > 0 else 0.0
        terms = np.where(c, rv.logsf(x), rv.logpdf(x)) - base
    elif family in _continuous_families():
        if family is d.Beta:
            rv = stats.beta(params["alpha"], params["beta"], loc=params["loc"], scale=params["scale"])
        elif family is d.Normal:
            rv = stats.norm(loc=params["mu"], scale=params["sigma"])
        elif family is d.Logistic:
            rv = stats.logistic(loc=params["mu"], scale=params["sigma"])
        elif family is d.StudentsT:
            rv = stats.t(df=params["nu"], loc=params["mu"], scale=params["sigma"])
        else:
            rv = stats.ncx2(df=params["df"], nc=params["nonc"])
        base = float(rv.logsf(threshold)) if threshold_specified else 0.0
        terms = np.where(c, rv.logsf(x), rv.logpdf(x)) - base
    elif family in _discrete_families():
        if family is d.Poisson:
            rv = stats.poisson(params["mean"])
        elif family is d.Geometric:
            rv = stats.geom(params["p"], loc=-1)
        elif family in (d.Binomial, d.Bernoulli):
            rv = stats.binom(1 if family is d.Bernoulli else params["n"], params["p"])
        elif family is d.NegBinomial:
            rv = stats.nbinom(params["n"], params["p"])
        else:
            raise ValueError("Integer HyperGeometric information requires a discrete method")
        terms = rv.logpmf(x)
    elif family is d.MBBEFD:
        return _mbbefd_log_likelihood(params, x, w)
    else:
        raise ValueError(f"No likelihood implementation for {family.__name__}")

    value = float(np.dot(w, terms))
    return value if np.isfinite(value) else -np.inf
