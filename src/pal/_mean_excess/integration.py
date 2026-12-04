"""Numerical integration of conditional tails when no closed form resolves."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import integrate, special

from .. import distributions as dist
from .._severity_probability import (
    _inverse_gaussian_log_tails,
    _log_beta_probability,
    _log_gamma_lower_probability,
    _log_softplus,
    _log_survival_from_log_hazard,
)
from ..fitting.likelihood import _gamma_logsf

if t.TYPE_CHECKING:
    from ..distributions import DistributionBase
from .inverse_gamma_family import _normal_tail_difference


def _gamma_logsf_coordinate(alpha: float, log_z: np.ndarray) -> np.ndarray:
    """Gamma log survival including a positive argument below float underflow.

    Args:
        alpha: Gamma shape parameter.
        log_z: Logarithms of attachments divided by gamma scale.

    Returns:
        Log Gamma survival probabilities at the supplied log coordinates.
    """
    out = np.asarray(_gamma_logsf(alpha, np.exp(log_z)))
    small = log_z < -36
    out[small] = np.log(-np.expm1(_log_gamma_lower_probability(alpha, log_z[small])))
    return out


def _positive_log_survival_array(
    family: type[DistributionBase], p: dict[str, float], log_x: np.ndarray
) -> np.ndarray | None:
    """Vectorized log survival in positive coordinates relative to location.

    Args:
        family: PAL distribution class selecting the mathematical parameterisation.
        p: Distribution parameter values in their natural coordinates.
        log_x: Logarithm of the positive, location-adjusted loss.

    Returns:
        Log survival array for a supported family, otherwise None.
    """
    if family is dist.Pareto:
        return np.minimum(0.0, -p["shape"] * (log_x - np.log(p["scale"])))
    if family in (dist.Burr, dist.LogLogistic, dist.Paralogistic):
        power = p["power"] if family is dist.Burr else p["shape"]
        shape = 1.0 if family is dist.LogLogistic else p["shape"]
        return -np.exp(np.log(shape) + _log_softplus(power * (log_x - np.log(p["scale"])), np))
    if family in (dist.InverseBurr, dist.InverseParalogistic):
        power = p["power"] if family is dist.InverseBurr else p["shape"]
        log_u = power * (np.log(p["scale"]) - log_x)
        return _log_survival_from_log_hazard(np.log(p["shape"]) + _log_softplus(log_u, np), np)
    if family in (dist.InverseGamma, dist.InverseTransformedGamma):
        log_z = p.get("tau", 1.0) * (np.log(p["theta"]) - log_x)
        return _log_gamma_lower_probability(p["alpha"], log_z)
    if family in (dist.InverseWeibull, dist.InverseExponential):
        log_z = p.get("shape", 1.0) * (np.log(p["scale"]) - log_x)
        return _log_survival_from_log_hazard(log_z, np)
    if family is dist.GeneralizedBetaPrime:
        power = p["a"] * (log_x - np.log(p["b"]))
        return _log_beta_probability(p["q"], p["p"], -np.logaddexp(0, power), -np.logaddexp(0, -power))
    if family is dist.LogGamma:
        return np.asarray(_gamma_logsf(p["alpha"], np.maximum(0.0, log_x) / p["beta"]))
    if family is dist.LogNormal:
        return special.log_ndtr((p["mu"] - log_x) / p["sigma"])
    if family is dist.Gamma:
        return _gamma_logsf_coordinate(p["alpha"], log_x - np.log(p["theta"]))
    if family is dist.TransformedGamma:
        return _gamma_logsf_coordinate(p["alpha"], p["tau"] * (log_x - np.log(p["theta"])))
    if family is dist.Weibull:
        return -np.exp(p["shape"] * (log_x - np.log(p["scale"])))
    if family is dist.Exponential:
        return -np.exp(log_x - np.log(p["scale"]))
    if family is dist.InverseGaussian:
        x = np.exp(log_x.ravel())
        a, b, root, log_a, log_b = _inverse_gaussian_log_tails(x, p["mu"], p["lambda_"])
        value = _normal_tail_difference(a, b, 2 * root, log_a, log_b)
        value[x == 0] = 0
        return value.reshape(log_x.shape)
    if family is dist.GPD and p["shape"] > 0:
        log_ratio = log_x - np.log(p["scale"])
        log_product = np.log(p["shape"]) + log_ratio
        return np.where(log_product < -36, -np.exp(log_ratio), -np.logaddexp(0, log_product) / p["shape"])
    return None


def _positive_log_survival(family: type[DistributionBase], pars: dict[str, float], log_x: float) -> float | None:
    """Scalar adapter for the shared log-survival kernels.

    Args:
        family: PAL distribution class selecting the mathematical parameterisation.
        pars: Distribution parameter values in the family's natural coordinates.
        log_x: Logarithm of the positive, location-adjusted loss.

    Returns:
        Scalar log survival for a supported family, otherwise None.
    """
    value = _positive_log_survival_array(family, pars, np.asarray(log_x))
    return None if value is None else float(value)


def _log_survival(family: type[DistributionBase], pars: dict[str, float], frozen: t.Any, x: float) -> float:
    """Prefer cancellation-free family formulas to generic survival calculations.

    Args:
        family: PAL distribution class selecting the mathematical parameterisation.
        pars: Distribution parameter values in the family's natural coordinates.
        frozen: Frozen reference distribution supplying probability or density evaluations.
        x: Loss values at which to evaluate the calculation.

    Returns:
        Log survival probability at x.
    """
    shifted = x - pars.get("loc", 0.0)
    if shifted > 0:
        value = _positive_log_survival(family, pars, float(np.log(shifted)))
        if value is not None:
            return value
    if family in (dist.GeneralizedBetaPrime, dist.LogGamma):
        return 0.0
    return float(frozen.logsf(x))


def _integrate_log_interval(
    family: type[DistributionBase],
    pars: dict[str, float],
    frozen: t.Any,
    start: float,
    stop: float,
    width: float,
    log_start_sf: float,
) -> float:
    """Integrate conditional survival in log-increment coordinates.

    Scaling the increment handles concentrated distributions. Its logarithm
    converts polynomial tails to exponentially decaying integrands.

    Args:
        family: PAL distribution class selecting the mathematical parameterisation.
        pars: Distribution parameter values in the family's natural coordinates.
        frozen: Frozen reference distribution supplying probability or density evaluations.
        start: Lower endpoint of the integration interval.
        stop: Upper endpoint of the integration interval; may be infinite.
        width: Local loss scale used to normalise integration increments.
        log_start_sf: Log survival probability at the lower integration endpoint.

    Returns:
        Conditional survival integral over the interval, normalised at start.

    Raises:
        ArithmeticError: If conditional survival quadrature fails to converge.
    """
    if stop == start:
        return 0.0
    location = pars.get("loc", 0.0)
    shifted = start - location
    log_width = float(np.log(width))
    log_start = float(np.log(shifted)) if shifted > 0 else -np.inf
    limit = float(np.logaddexp(0, np.log(stop - start) - log_width)) if np.isfinite(stop) else np.inf

    def integrand(u: float) -> float:
        """Evaluate the rescaled conditional integrand.

        Args:
            u: Probability for an inverse CDF or dimensionless integration coordinate.

        Returns:
            Rescaled conditional survival integrand including the Jacobian.
        """
        if u == 0:
            return 1.0
        log_increment = log_width + u + np.log(-np.expm1(-u))
        if shifted >= 0:
            log_x = float(np.logaddexp(log_start, log_increment))
            log_sf = _positive_log_survival(family, pars, log_x)
        else:
            log_sf = None
        if log_sf is None:
            if log_increment > 709:
                return 0.0
            x = start + float(np.exp(log_increment))
            log_sf = _log_survival(family, pars, frozen, x)
        return float(np.exp(u + log_sf - log_start_sf))

    if limit == 0:
        return 0.0
    # Integrate the local interval first, then longer logarithmic gaps.
    # An infinite-interval transform is appropriate for heavy tails;
    # a huge finite interval can otherwise miss a narrow boundary layer.
    split = min(1.0, limit)
    area, error = integrate.quad(integrand, 0.0, split, epsabs=0, epsrel=1e-10, limit=300)
    if split < limit:
        rest, rest_error = integrate.quad(integrand, split, limit, epsabs=0, epsrel=1e-10, limit=300)
        area += rest
        error += rest_error
    if not np.isfinite(area) or area < 0 or not np.isfinite(error) or error > 1e-7 * area:
        raise ArithmeticError(f"Mean excess integration did not converge for {family.__name__} at {start}")
    return width * area


def _integrate_unresolved(
    family: type[DistributionBase],
    pars: dict[str, float],
    frozen: t.Any,
    lower: float,
    upper: float,
    levels: np.ndarray,
    values: np.ndarray,
) -> None:
    """Integrate unresolved thresholds backwards, reusing conditional tail areas.

    Args:
        family: PAL distribution class selecting the mathematical parameterisation.
        pars: Distribution parameter values in the family's natural coordinates.
        frozen: Frozen reference distribution supplying probability or density evaluations.
        lower: Lower endpoint of the distribution's support.
        upper: Upper endpoint of the distribution's support.
        levels: Sorted distinct attachment levels.
        values: Mean excess results, updated in place for unresolved attachments.

    Raises:
        ArithmeticError: If numerical integration of an unresolved attachment fails.
    """
    previous_start: float | None = None
    previous_excess = 0.0
    previous_log_sf = 0.0
    unresolved = np.flatnonzero(~np.isfinite(values))
    if unresolved.size == 0:
        return
    for index in range(min(levels.size - 1, int(unresolved[-1]) + 1), int(unresolved[0]) - 1, -1):
        d = float(levels[index])
        if np.isfinite(values[index]):
            # A stable analytical value is also an exact recursion anchor.
            if d >= lower:
                log_sf = _log_survival(family, pars, frozen, d)
                if np.isfinite(log_sf):
                    previous_start, previous_excess, previous_log_sf = d, float(values[index]), log_sf
            continue
        # Scale by the local inverse hazard. Integrating in units of tail
        # width prevents quadrature missing a narrow tail at a high threshold.
        start = max(float(d), float(lower))
        if previous_start == start:
            values[index] = start - d + previous_excess
            continue
        log_start_sf = _log_survival(family, pars, frozen, start)
        if not np.isfinite(log_start_sf):
            # Do not let one unresolved probability invalidate other attachments.
            values[index] = np.nan
            continue
        log_start_pdf = float(frozen.logpdf(start)) if frozen is not None else np.nan
        tail_probability = float(np.exp(log_start_sf))
        # The conditional median gives a representative tail width even if
        # the density at the attachment is vanishingly small.
        local_scale = np.nan
        if frozen is not None and tail_probability > 0:
            median = float(frozen.isf(tail_probability * 0.5))
            local_scale = median - start
        if not np.isfinite(local_scale) or local_scale <= 0:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                local_scale = float(np.exp(log_start_sf - log_start_pdf))
        if not np.isfinite(local_scale) or local_scale <= 0:
            local_scale = max(abs(start - pars.get("loc", 0.0)) * 0.1, 1.0)
        remaining = upper - start
        limit = remaining / local_scale if np.isfinite(remaining) else np.inf

        # Reuse the integrated tail at the preceding (higher) attachment.
        # Work with conditional survival ratios, not tiny unconditional areas.
        reuse = previous_start is not None and 0 <= (previous_start - start) / local_scale <= 100
        if family is dist.GeneralizedInverseGaussian and frozen is not None:
            # SciPy's GIG survival may suffer cancellation in the far tail.
            # Integrate the conditional density instead, avoiding noisy S(x).
            def scaled_excess_density(
                u: float,
                start: float = start,
                local_scale: float = local_scale,
                log_start_sf: float = log_start_sf,
            ) -> float:
                """Evaluate the conditional excess density in scaled coordinates.

                Args:
                    u: Probability for an inverse CDF or dimensionless integration coordinate.
                    start: Lower endpoint of the integration interval.
                    local_scale: Local tail scale used to normalise integration increments.
                    log_start_sf: Log survival probability at the lower integration endpoint.

                Returns:
                    Scaled excess times the conditional density at the transformed loss.
                """
                x = start + local_scale * u
                return float(u * np.exp(float(frozen.logpdf(x)) - log_start_sf))

            interval = (previous_start - start) / local_scale if reuse and previous_start is not None else limit
            area, error = integrate.quad(scaled_excess_density, 0.0, interval, epsrel=1e-9, limit=300)
            excess = local_scale**2 * area
            if reuse and previous_start is not None:
                excess += np.exp(previous_log_sf - log_start_sf) * (previous_excess + previous_start - start)
            if not np.isfinite(area) or area < 0 or not np.isfinite(error) or error > 1e-7 * area:
                raise ArithmeticError(f"Mean excess integration did not converge for {family.__name__} at {d}")
        else:
            stop = previous_start if reuse and previous_start is not None else upper
            excess = _integrate_log_interval(family, pars, frozen, start, stop, local_scale, log_start_sf)
            if reuse and previous_start is not None:
                excess += np.exp(previous_log_sf - log_start_sf) * previous_excess

        values[index] = (start - d) + excess
        previous_start, previous_excess, previous_log_sf = start, float(excess), log_start_sf
