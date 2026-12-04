"""Dispatch from a severity family to its closed-form or numerical mean excess."""

from __future__ import annotations

import typing as t

import numpy as np

from .. import distributions as dist
from ..fitting.families import _frozen_distribution, _other_families, _supported_families
from ..stochastic_scalar import StochasticScalar

if t.TYPE_CHECKING:
    from ..distributions import DistributionBase
from .beta_family import (
    _burr_excess,
    _gb2_excess,
    _inverse_burr_excess,
    _inverse_paralogistic_excess,
    _loglogistic_excess,
    _paralogistic_excess,
)
from .elementary import _exponential_excess, _gev_excess, _gpd_excess, _pareto_excess, _weibull_excess
from .gamma import _gamma_excess, _loggamma_excess, _transformed_gamma_excess
from .integration import _integrate_unresolved
from .inverse_gamma_family import (
    _gig_excess,
    _inverse_gamma_excess,
    _inverse_gaussian_excess,
    _inverse_transformed_gamma_excess,
    _inverse_weibull_excess,
)
from .lognormal import _lognormal_excess


def _closed_form(family: type[DistributionBase], pars: dict[str, float], ds: np.ndarray) -> np.ndarray:
    """Select the vectorised formula by distribution family.

    Args:
        family: PAL distribution class selecting the mathematical parameterisation.
        pars: Distribution parameter values in the family's natural coordinates.
        ds: Attachment levels, in the original loss units.

    Returns:
        Array of positive finite analytical mean excess values, with NaN for
        unsupported or unresolved entries.
    """
    formulas: dict[type[DistributionBase], t.Callable[..., np.ndarray]] = {
        dist.Pareto: _pareto_excess,
        dist.GPD: _gpd_excess,
        dist.Exponential: _exponential_excess,
        dist.Gamma: _gamma_excess,
        dist.TransformedGamma: _transformed_gamma_excess,
        dist.LogNormal: _lognormal_excess,
        dist.Weibull: _weibull_excess,
        dist.Burr: _burr_excess,
        dist.LogLogistic: _loglogistic_excess,
        dist.Paralogistic: _paralogistic_excess,
        dist.GeneralizedBetaPrime: _gb2_excess,
        dist.InverseBurr: _inverse_burr_excess,
        dist.InverseParalogistic: _inverse_paralogistic_excess,
        dist.InverseGamma: _inverse_gamma_excess,
        dist.InverseTransformedGamma: _inverse_transformed_gamma_excess,
        dist.InverseWeibull: _inverse_weibull_excess,
        dist.InverseGaussian: _inverse_gaussian_excess,
        dist.GEV: _gev_excess,
        dist.GeneralizedInverseGaussian: _gig_excess,
        dist.LogGamma: _loggamma_excess,
    }
    formula = formulas.get(family)
    if formula is None:
        return np.full(ds.shape, np.nan, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        out = formula(ds, **pars)
    return np.where(np.isfinite(out) & (out > 0), out, np.nan)


def severity_mean_excess(distribution: DistributionBase, threshold: float | np.ndarray) -> float | np.ndarray:
    """Calculate E[X - d | X > d] at the supplied thresholds.

    Args:
        distribution: A PAL severity distribution with fixed, scalar parameters.
        threshold: One or more attachment levels d.

    Returns:
        Mean residual loss for each threshold. Infinite means produce infinity,
        and thresholds beyond a finite upper endpoint return NaN.

    Raises:
        ValueError: If the distribution family is unsupported or its parameters
            are stochastic.

    Notes:
        Vectorised analytical expressions are used where available. Other
        severity families use a conditional survival integral with reuse
        across nearby decreasing thresholds. This function uses the CPU, without sampling.
    """
    family = type(distribution)
    if family not in (*_supported_families(), *_other_families()):
        raise ValueError(f"No mean excess implementation for {family.__name__}")
    params = distribution._params
    pars: dict[str, float] = {}
    for key, value in params.items():
        if isinstance(value, StochasticScalar):
            raise ValueError("mean excess requires scalar distribution parameters")
        pars[key] = float(value)
    if family is dist.Gumbel:
        family = dist.GEV
        pars["shape"] = 0.0
    frozen = None if family in (dist.LogGamma, dist.GeneralizedBetaPrime) else _frozen_distribution(family, pars)
    inputs = np.asarray(threshold, dtype=float)
    result = np.full(inputs.shape, np.nan, dtype=float)
    inf_mean = (
        (family is dist.GEV and pars["shape"] >= 1.0)
        or (family is dist.GeneralizedBetaPrime and pars["a"] * pars["q"] <= 1.0)
        or (family is dist.LogGamma and pars["beta"] >= 1.0)
        or (family is dist.Pareto and pars["shape"] <= 1.0)
        or (family is dist.GPD and pars["shape"] >= 1.0)
        or (family is dist.Burr and pars["power"] * pars["shape"] <= 1.0)
        or (family is dist.LogLogistic and pars["shape"] <= 1.0)
        or (family is dist.Paralogistic and pars["shape"] <= 1.0)
        or (family is dist.InverseBurr and pars["power"] <= 1.0)
        or (family is dist.InverseGamma and pars["alpha"] <= 1.0)
        or (family is dist.InverseTransformedGamma and pars["alpha"] * pars["tau"] <= 1.0)
        or (family is dist.InverseWeibull and pars["shape"] <= 1.0)
        or family is dist.InverseExponential
        or (family is dist.InverseParalogistic and pars["shape"] <= 1.0)
    )
    if family is dist.GeneralizedBetaPrime:
        lower, upper = 0.0, np.inf
    else:
        lower, upper = (1.0, np.inf) if frozen is None else frozen.support()
    valid = np.isfinite(inputs) & (inputs < upper)
    if inf_mean:
        result[valid] = np.inf
        return float(result) if result.ndim == 0 else result
    # Work only on distinct, valid thresholds, preserving input order on return.
    levels, inverse = np.unique(inputs[valid], return_inverse=True)
    values = _closed_form(family, pars, levels)
    _integrate_unresolved(family, pars, frozen, lower, upper, levels, values)
    result[valid] = values[inverse]
    return float(result) if result.ndim == 0 else result
