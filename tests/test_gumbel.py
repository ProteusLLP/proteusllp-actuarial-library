"""Regression tests for the named extreme-value distributions."""

import numpy as np
import pytest
from scipy import integrate, stats

from pal import distributions as d
from pal.fitting import UncertaintyMethod, fit_distribution, mean_excess
from pal.maths import asnumpy
from pal.stochastic_scalar import StochasticScalar


def test_frechet_alias() -> None:
    """Use the identical inverse Weibull parameterisation and fit."""
    assert d.Frechet is d.InverseWeibull
    assert d.AVAILABLE_CONTINUOUS_DISTRIBUTIONS["frechet"] is d.InverseWeibull
    assert d.Frechet(5, 2, 1).cdf(3) == pytest.approx(np.exp(-1))


def test_gumbel_probabilities_and_moments() -> None:
    """Compare maximum-type Gumbel probabilities and moments with SciPy."""
    law = d.Gumbel(3, -4)
    ref = stats.gumbel_r(loc=-4, scale=3)
    for u in (0.0001, 0.1, 0.5, 0.9, 0.999999):
        assert law.invcdf(u) == pytest.approx(ref.ppf(u))
        assert law.cdf(ref.ppf(u)) == pytest.approx(u)
    assert law.invcdf(0) == -np.inf
    assert law.invcdf(1) == np.inf
    assert law.mean() == pytest.approx(ref.mean())
    assert law.variance() == pytest.approx(ref.var())
    assert law.sd() == pytest.approx(ref.std())
    assert law.skewness() == pytest.approx(ref.stats(moments="s"))
    assert law.kurtosis() == pytest.approx(ref.stats(moments="k") + 3)
    assert d.AVAILABLE_CONTINUOUS_DISTRIBUTIONS["gumbel"] is d.Gumbel


def test_gumbel_lev_and_excess() -> None:
    """Match signed capped-loss/excess integrals and the shared GEV path."""
    law = d.Gumbel(2, -3)
    gev = d.GEV(0, 2, -3)
    limits = np.array([10.0, -9.0, -3.0, 0.0])
    np.testing.assert_allclose(law.lev(limits), gev.lev(limits))
    np.testing.assert_allclose(law.mean_excess(limits), gev.mean_excess(limits))
    np.testing.assert_allclose(mean_excess(law, limits), gev.mean_excess(limits))
    reference = stats.gumbel_r(loc=-3, scale=2)
    lev = [limit - integrate.quad(reference.cdf, -np.inf, limit, epsabs=1e-11, epsrel=1e-11)[0] for limit in limits]
    excess = [
        integrate.quad(reference.sf, limit, np.inf, epsabs=1e-11, epsrel=1e-11)[0] / reference.sf(limit)
        for limit in limits
    ]
    np.testing.assert_allclose(law.lev(limits), lev, rtol=2e-10, atol=1e-11)
    np.testing.assert_allclose(law.mean_excess(limits), excess, rtol=2e-10)


def test_gumbel_fit_and_uncertainty() -> None:
    """Estimate two free parameters, including negative location and uncertainty."""
    observed = stats.gumbel_r.ppf(np.linspace(0.005, 0.995, 199), loc=-4, scale=3)
    fitted = d.Gumbel.fit(observed, uncertainty_method=UncertaintyMethod.ASYMPTOTIC)
    loc, scale = stats.gumbel_r.fit(observed)
    assert fitted.converged
    assert fitted.n_parameters == 2
    assert fitted.parameters == pytest.approx({"loc": loc, "scale": scale}, rel=1e-5)
    assert fitted.aic == pytest.approx(4 - 2 * fitted.log_likelihood)
    assert fitted.aicc == pytest.approx(fitted.aic + 12 / (len(observed) - 3))
    assert fitted.uncertainty is not None
    assert fitted.uncertainty.parameter_names == ("scale", "loc")
    uncertain = fitted.uncertainty.sample_distribution(128)
    draws = uncertain.generate(128)
    assert isinstance(uncertain, d.Gumbel)
    for p in uncertain._params.values():
        assert isinstance(p, StochasticScalar)
        assert p.coupled_variable_group is draws.coupled_variable_group
    assert np.all(np.isfinite(asnumpy(draws.values)))
    conditional_mean = uncertain.mean()
    assert isinstance(conditional_mean, StochasticScalar)
    assert conditional_mean.coupled_variable_group is draws.coupled_variable_group


def test_gumbel_truncated_censored_fit() -> None:
    """Evaluate the weighted conditional likelihood with right censoring."""
    ref = stats.gumbel_r(loc=8, scale=2)
    threshold = 5.0
    sample = ref.ppf(ref.cdf(threshold) + ref.sf(threshold) * np.linspace(0.005, 0.995, 199))
    censored = sample >= 12
    observed = np.minimum(sample, 12)
    weights = np.where(censored, 2.0, 1.0)
    result = fit_distribution(
        d.Gumbel,
        observed,
        threshold=threshold,
        censored=censored,
        weights=weights,
        initial_parameters={"scale": 2.0, "loc": 8.0},
    )
    fitted = stats.gumbel_r(**result.parameters)
    expected = np.dot(
        weights, np.where(censored, fitted.logsf(observed), fitted.logpdf(observed)) - fitted.logsf(threshold)
    )
    assert result.converged
    assert result.n_parameters == 2
    assert result.log_likelihood == pytest.approx(expected)
