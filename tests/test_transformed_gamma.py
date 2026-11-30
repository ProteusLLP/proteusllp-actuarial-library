"""Tests for the transformed Gamma distribution."""

import numpy as np
import pytest
from scipy import special, stats

from pal._maths import asnumpy
from pal.distributions import ContinuousDistributionGenerator, TransformedGamma
from pal.stochastic_scalar import StochasticScalar


@pytest.mark.parametrize(("alpha", "theta", "tau", "loc"), [(2.5, 3.0, 0.7, 2.0), (1.0, 3.0, 2.0, 0.0),
                                                            (2.5, 3.0, 1.0, 0.0)])
def test_transformed_gamma_probability_and_moments(alpha: float, theta: float, tau: float, loc: float) -> None:
    """Check the generalized Gamma parameterization and its special cases."""
    distribution = TransformedGamma(alpha, theta, tau, loc)
    reference = stats.gengamma(alpha, tau, loc=loc, scale=theta)
    for u in (0.001, 0.2, 0.5, 0.95, 0.999):
        x = distribution.invcdf(u)
        assert x == pytest.approx(reference.ppf(u))
        assert distribution.cdf(x) == pytest.approx(u)
    assert distribution.cdf(loc - 1) == 0
    assert distribution.invcdf(0.0) == loc
    mean, var, skew, excess = reference.stats(moments="mvsk")
    assert distribution.mean() == pytest.approx(mean)
    assert distribution.variance() == pytest.approx(var)
    assert distribution.skewness() == pytest.approx(skew)
    assert distribution.kurtosis() == pytest.approx(excess + 3)


def test_transformed_gamma_limited_and_excess() -> None:
    """Compare both truncated moments to independent integration."""
    distribution = TransformedGamma(2.3, 4.0, 0.8, 1.0)
    reference = stats.gengamma(2.3, 0.8, scale=4.0, loc=1.0)
    limits = np.array([25.0, 0.0, 2.0, 10.0, 25.0])
    lev = [reference.expect(lambda x: min(x, limit)) for limit in limits]
    excess = [reference.expect(lambda x: x - limit, lb=limit, conditional=True) for limit in limits]
    np.testing.assert_allclose(distribution.lev(limits), lev, rtol=2e-7)
    np.testing.assert_allclose(distribution.mean_excess(limits), excess, rtol=2e-7)
    tail = TransformedGamma(2.3, 1.0, 2.0)
    assert tail.mean_excess(1e8) == pytest.approx(0.5e-8, rel=1e-8)


def test_transformed_gamma_stochastic_parameters() -> None:
    """Preserve simulation axes and stochastic parameter coupling."""
    alpha = StochasticScalar([1.0, 2.0, 3.0])
    distribution = TransformedGamma(alpha, 2.0, 0.7)
    result = distribution.invcdf(0.7)
    assert isinstance(result, StochasticScalar)
    np.testing.assert_allclose(asnumpy(result.values), stats.gengamma.ppf(0.7, [1, 2, 3], 0.7, scale=2))
    assert result.coupled_variable_group is alpha.coupled_variable_group
    samples = distribution.generate(3)
    assert samples.coupled_variable_group is alpha.coupled_variable_group
    assert ContinuousDistributionGenerator("transformedgamma", [2, 3, 1]).mean() == pytest.approx(6)
    with pytest.raises(ValueError, match="tau"):
        TransformedGamma(2, 3, 0)


def test_transformed_gamma_censored_fit() -> None:
    """Check a weighted, truncated and right-censored likelihood against SciPy."""
    # Deterministic quantile sample avoids noisy convergence tests.
    reference = stats.gengamma(2.0, 0.8, scale=3.0)
    threshold, cap = 1.0, 30.0
    u = reference.cdf(threshold) + (1 - reference.cdf(threshold)) * (np.arange(500) + 0.5) / 500
    losses = reference.ppf(u)
    censored = losses > cap
    observed = np.minimum(losses, cap)
    weights = np.where(np.arange(500) % 2 == 0, 2.0, 1.0)
    fit = TransformedGamma.fit(observed, threshold=threshold, censored=censored, weights=weights)
    p = fit.parameters
    rv = stats.gengamma(p["alpha"], p["tau"], scale=p["theta"])
    expected = np.dot(weights, np.where(censored, rv.logsf(observed), rv.logpdf(observed)) - rv.logsf(threshold))
    assert fit.converged
    assert fit.n_parameters == 3
    assert fit.log_likelihood == pytest.approx(expected)
    true_ll = np.dot(
        weights, np.where(censored, reference.logsf(observed), reference.logpdf(observed)) - reference.logsf(threshold)
    )
    assert fit.log_likelihood >= true_ll - 1e-5
    assert fit.distribution.mean() == pytest.approx(
        p["theta"] * np.exp(special.gammaln(p["alpha"] + 1 / p["tau"]) - special.gammaln(p["alpha"]))
    )
