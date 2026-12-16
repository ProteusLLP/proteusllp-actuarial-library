"""Resolution of the PAL distribution classes that fitting supports."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import stats

from .._severity_probability import _burr_terms, _inverse_weibull_terms, _StableSeverityReference

if t.TYPE_CHECKING:
    from ..distributions import DistributionBase


def _supported_families() -> tuple[type[DistributionBase], ...]:
    """Resolve PAL class identities lazily to avoid circular imports.

    Returns:
        Severity family classes handled by the core likelihood evaluator.
    """
    from .. import distributions as _distributions

    return (
        _distributions.Pareto,
        _distributions.LogNormal,
        _distributions.Gamma,
        _distributions.GPD,
    )


# The additional severity families use PAL's established zero-location
# parameterisations. Location is fixed at zero unless GPD has its location
# fixed at the truncation threshold.
def _other_families() -> tuple[type[DistributionBase], ...]:
    """Return the other supported severity distribution classes.

    Returns:
        Additional severity family classes handled by family-specific numerical estimators.
    """
    from .. import distributions as _distributions

    return (
        _distributions.Weibull,
        _distributions.TransformedGamma,
        _distributions.InverseTransformedGamma,
        _distributions.Burr,
        _distributions.LogLogistic,
        _distributions.InverseGaussian,
        _distributions.Paralogistic,
        _distributions.InverseBurr,
        _distributions.InverseGamma,
        _distributions.InverseWeibull,
        _distributions.LogGamma,
        _distributions.Exponential,
        _distributions.InverseExponential,
        _distributions.InverseParalogistic,
        _distributions.GeneralizedBetaPrime,
        _distributions.GeneralizedInverseGaussian,
        _distributions.GEV,
        _distributions.Gumbel,
    )


def _frozen_distribution(family: type[DistributionBase], params: dict[str, float]) -> t.Any:
    """Build an independent SciPy reference distribution for inference.

    Args:
        family: PAL distribution class selecting the mathematical parameterisation.
        params: Distribution parameter values in the family's natural coordinates.

    Returns:
        A fixed-parameter reference with density and survival methods matching the PAL family.

    Raises:
        ValueError: If the family has no reference implementation in this resolver.
    """
    from .. import distributions as _distributions

    p = params
    if family is _distributions.Pareto:
        return stats.pareto(b=p["shape"], scale=p["scale"])
    if family is _distributions.GPD:
        return stats.genpareto(c=p["shape"], loc=p["loc"], scale=p["scale"])
    if family is _distributions.LogNormal:
        return stats.lognorm(s=p["sigma"], scale=np.exp(p["mu"]))
    if family is _distributions.Gamma:
        return stats.gamma(a=p["alpha"], scale=p["theta"], loc=p.get("loc", 0.0))
    if family in (_distributions.TransformedGamma, _distributions.InverseTransformedGamma):
        power = -p["tau"] if family is _distributions.InverseTransformedGamma else p["tau"]
        return stats.gengamma(a=p["alpha"], c=power, scale=p["theta"], loc=p["loc"])
    if family is _distributions.Weibull:
        return stats.weibull_min(c=p["shape"], scale=p["scale"], loc=p["loc"])
    if family is _distributions.Burr:
        return _StableSeverityReference(
            stats.burr12(c=p["power"], d=p["shape"], scale=p["scale"], loc=p["loc"]),
            lambda x: _burr_terms(x, p["power"], p["shape"], p["scale"], p["loc"]),
        )
    if family is _distributions.LogLogistic:
        return _StableSeverityReference(
            stats.fisk(c=p["shape"], scale=p["scale"], loc=p["loc"]),
            lambda x: _burr_terms(x, p["shape"], 1.0, p["scale"], p["loc"]),
        )
    if family is _distributions.InverseGaussian:
        return stats.invgauss(mu=p["mu"] / p["lambda_"], scale=p["lambda_"])
    if family is _distributions.Paralogistic:
        return _StableSeverityReference(
            stats.burr12(c=p["shape"], d=p["shape"], scale=p["scale"], loc=p["loc"]),
            lambda x: _burr_terms(x, p["shape"], p["shape"], p["scale"], p["loc"]),
        )
    if family is _distributions.InverseBurr:
        return _StableSeverityReference(
            stats.burr(c=p["power"], d=p["shape"], scale=p["scale"], loc=p["loc"]),
            lambda x: _burr_terms(x, p["power"], p["shape"], p["scale"], p["loc"], inverse=True),
        )
    if family is _distributions.InverseGamma:
        return stats.invgamma(a=p["alpha"], scale=p["theta"], loc=p["loc"])
    if family is _distributions.InverseWeibull:
        return _StableSeverityReference(
            stats.invweibull(c=p["shape"], scale=p["scale"], loc=p["loc"]),
            lambda x: _inverse_weibull_terms(x, p["shape"], p["scale"], p["loc"]),
        )
    if family is _distributions.Exponential:
        return stats.expon(scale=p["scale"], loc=p["loc"])
    if family is _distributions.InverseExponential:
        return _StableSeverityReference(
            stats.invweibull(c=1.0, scale=p["scale"], loc=p["loc"]),
            lambda x: _inverse_weibull_terms(x, 1.0, p["scale"], p["loc"]),
        )
    if family is _distributions.InverseParalogistic:
        return _StableSeverityReference(
            stats.burr(c=p["shape"], d=p["shape"], scale=p["scale"], loc=p["loc"]),
            lambda x: _burr_terms(x, p["shape"], p["shape"], p["scale"], p["loc"], inverse=True),
        )
    if family is _distributions.GeneralizedInverseGaussian:
        return stats.geninvgauss(
            p=p["p"], b=np.sqrt(p["chi"] * p["psi"]), scale=np.sqrt(p["chi"] / p["psi"]), loc=p["loc"]
        )
    if family is _distributions.Gumbel:
        return stats.gumbel_r(loc=p["loc"], scale=p["scale"])
    if family is _distributions.GEV:
        return stats.genextreme(c=-p["shape"], loc=p["loc"], scale=p["scale"])
    raise ValueError(f"Unsupported severity family: {family.__name__}")
