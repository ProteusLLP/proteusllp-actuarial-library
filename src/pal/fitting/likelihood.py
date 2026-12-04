"""Observation preparation and log-likelihood evaluation."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import special, stats

from .._severity_probability import _log_gamma_lower_probability

if t.TYPE_CHECKING:
    from ..distributions import DistributionBase


def _gamma_log_survival_underflow(shape: float, z: float) -> float:
    """Evaluate log Q(shape, z) after the ordinary gamma survival underflows.

    The upper incomplete-gamma continued fraction converges in this regime.
    The computation stays on the CPU because fitting is deterministic and
    does not depend on PAL's simulation backend.

    Args:
        shape: Gamma shape parameter.
        z: Unit-scale threshold beyond the ordinary survival underflow point.

    Returns:
        Logarithm of the unit-scale Gamma survival probability at z.

    Raises:
        ArithmeticError: If z is nonfinite or outside the continuation regime, the continued
            fraction does not converge, or its value is nonfinite or nonpositive.
    """
    if not np.isfinite(z) or z <= shape + 1.0:
        raise ArithmeticError("Gamma survival continuation requires z > shape + 1")
    tiny = 1e-300
    b = z + 1.0 - shape
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10001):
        an = -float(i) * (float(i) - shape)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    else:
        raise ArithmeticError("Gamma survival continued fraction did not converge")
    if not np.isfinite(h) or h <= 0.0:
        raise ArithmeticError("Invalid Gamma survival continued fraction")
    return float(shape * np.log(z) - z - special.gammaln(shape) + np.log(h))


def _gamma_logsf(shape: float, z: float | np.ndarray) -> float | np.ndarray:
    """Stable log survival of a unit-scale Gamma, including underflowed tails.

    Args:
        shape: Gamma shape parameter.
        z: Unit-scale gamma evaluation points.

    Returns:
        Log survival probabilities as a scalar or an array matching the shape of z,
        with continued-fraction evaluation where the ordinary survival underflows.
    """
    values = np.asarray(z, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        result = np.asarray(np.log(special.gammaincc(shape, values)))
    underflow = np.isneginf(result) & np.isfinite(values) & (values > shape + 1.0)
    if np.any(underflow):
        result = result.copy()
        for index in np.ndindex(values.shape):
            if underflow[index]:
                result[index] = _gamma_log_survival_underflow(shape, float(values[index]))
    return float(result) if result.ndim == 0 else result


def _prepare(
    observations: t.Sequence[float] | np.ndarray,
    threshold: float,
    censored: t.Sequence[bool] | np.ndarray | None,
    weights: t.Sequence[float] | np.ndarray | None,
    *,
    allow_any_real: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and align loss observations, censoring flags and weights.

    Args:
        observations: Observed losses before weight filtering.
        threshold: Left-truncation threshold.
        censored: Indicators of right-censoring.
        weights: Nonnegative observation weights.
        allow_any_real: Allow signed observations for families with real-valued support.

    Returns:
        Validated observations, censoring flags and weights after zero-weight filtering.

    Raises:
        ValueError: If observations, threshold, censoring or weights are invalid or misaligned,
            a retained observation violates the truncation threshold, no weight is positive,
            or no uncensored observation remains after zero-weight filtering.
    """
    x = np.asarray(observations, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("observations must be a nonempty one-dimensional array")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")
    if not np.all(np.isfinite(x)) or (not allow_any_real and np.any(x <= 0)):
        raise ValueError("observations must be finite and strictly positive")
    if censored is None:
        c = np.zeros(x.size, dtype=bool)
    else:
        c = np.asarray(censored, dtype=bool)
        if c.shape != x.shape:
            raise ValueError("censored must match observations")
    if weights is None:
        w = np.ones(x.size, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != x.shape or not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("weights must be finite, non-negative and match observations")
    keep = w > 0
    if not np.any(keep):
        raise ValueError("at least one observation must have positive weight")
    x, c, w = x[keep], c[keep], w[keep]
    if threshold > 0 and (np.any(x < threshold) or np.any((x == threshold) & ~c)):
        raise ValueError("observations must exceed threshold unless censored at threshold")
    if not np.any(~c):
        raise ValueError("at least one uncensored observation is required for fitting")
    return x, c, w


def _log_likelihood(
    family: type[DistributionBase],
    parameters: dict[str, float],
    x: np.ndarray,
    c: np.ndarray,
    w: np.ndarray,
    threshold: float,
) -> float:
    """Return a conditional right-censored, left-truncated log-likelihood.

    Args:
        family: PAL distribution class selecting the mathematical parameterisation.
        parameters: Distribution parameters in their natural coordinates.
        x: Recorded observations, including censoring limits, after input validation.
        c: Right-censoring indicators aligned with the observations.
        w: Observation weights aligned with the observations.
        threshold: Left-truncation threshold used in the conditional likelihood.

    Returns:
        Weighted conditional log-likelihood, or negative infinity for invalid parameters
        or a nonfinite likelihood.

    Raises:
        ValueError: If the family is not supported by the core likelihood evaluator.
    """
    from .. import distributions as _distributions

    if family is _distributions.Pareto:
        shape, scale = parameters["shape"], parameters["scale"]
        # An observation censored below the scale carries no information: the
        # survival function is one there. Only uncensored values must exceed it.
        if shape <= 0 or scale <= 0 or np.any((x < scale) & ~c):
            return -np.inf
        log_pdf = np.log(shape) + shape * np.log(scale) - (shape + 1) * np.log(x)
        log_sf = np.minimum(0.0, shape * (np.log(scale) - np.log(x)))
        log_sf_threshold = min(0.0, shape * (np.log(scale) - np.log(threshold))) if threshold > 0 else 0.0
    elif family is _distributions.LogNormal:
        mu, sigma = parameters["mu"], parameters["sigma"]
        if sigma <= 0:
            return -np.inf
        z = (np.log(x) - mu) / sigma
        log_pdf = stats.norm.logpdf(z) - np.log(x) - np.log(sigma)
        log_sf = stats.norm.logsf(z)
        log_sf_threshold = float(stats.norm.logsf((np.log(threshold) - mu) / sigma)) if threshold > 0 else 0.0
    elif family is _distributions.Gamma:
        alpha, theta = parameters["alpha"], parameters["theta"]
        if alpha <= 0 or theta <= 0:
            return -np.inf
        log_pdf = stats.gamma.logpdf(x, a=alpha, scale=theta)
        log_sf = _gamma_logsf(alpha, x / theta)
        log_sf_threshold = float(_gamma_logsf(alpha, threshold / theta)) if threshold > 0 else 0.0
    elif family is _distributions.GPD:
        shape, scale, loc = parameters["shape"], parameters["scale"], parameters["loc"]
        if scale <= 0 or np.any(x < loc):
            return -np.inf
        log_pdf = stats.genpareto.logpdf(x, c=shape, loc=loc, scale=scale)
        log_sf = stats.genpareto.logsf(x, c=shape, loc=loc, scale=scale)
        # As for the other families, no threshold means an unconditional fit.
        # Conditioning a free-location GPD on X > 0 would make the location
        # unidentifiable: near shape zero, loc can then drift without limit.
        log_sf_threshold = (
            float(stats.genpareto.logsf(threshold, c=shape, loc=loc, scale=scale)) if threshold > 0 else 0.0
        )
    else:
        raise ValueError(f"Unsupported fitting family: {family.__name__}")
    terms = np.where(c, log_sf, log_pdf) - log_sf_threshold
    ll = float(np.sum(w * terms))
    return ll if np.isfinite(ll) else -np.inf


def _transformed_gamma_loglik(
    params: dict[str, float],
    x: np.ndarray,
    censored: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    *,
    inverse: bool = False,
) -> float:
    """Evaluate the transformed or inverse transformed Gamma conditional log-likelihood.

    Args:
        params: Natural distribution parameters, with location fixed at zero.
        x: Recorded losses or censoring limits.
        censored: Right-censoring flags.
        weights: Nonnegative observation weights.
        threshold: Left-truncation threshold.
        inverse: Whether the underlying Gamma variable is raised to a negative power.

    Returns:
        Weighted conditional log-likelihood for the selected power transformation, or
        negative infinity for invalid shape/scale parameters or a nonfinite likelihood.
    """
    alpha, theta, tau = (params[name] for name in ("alpha", "theta", "tau"))
    if not all(np.isfinite(v) and v > 0 for v in (alpha, theta, tau)):
        return -np.inf
    with np.errstate(all="ignore"):
        log_x = np.log(x)
        power = -tau if inverse else tau
        log_z = power * (log_x - np.log(theta))
        z = np.exp(log_z)
        terms = np.empty_like(x)
        observed = ~censored
        terms[observed] = np.log(tau) - log_x[observed] + alpha * log_z[observed] - z[observed] - special.gammaln(alpha)
        if inverse:
            if np.any(censored):
                terms[censored] = _log_gamma_lower_probability(alpha, log_z[censored])
            base = (
                float(_log_gamma_lower_probability(alpha, np.array([power * (np.log(threshold) - np.log(theta))]))[0])
                if threshold > 0
                else 0.0
            )
        else:
            if np.any(censored):
                terms[censored] = _gamma_logsf(alpha, z[censored])
            base = (
                float(_gamma_logsf(alpha, np.exp(power * (np.log(threshold) - np.log(theta)))))
                if threshold > 0
                else 0.0
            )
        value = float(np.dot(weights, terms - base))
    return value if np.isfinite(value) else -np.inf
