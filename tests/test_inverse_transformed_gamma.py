"""Tests for inverse transformed Gamma severity distributions."""

import math

import numpy as np
import pytest
from scipy import integrate, special, stats

from pal._maths import asnumpy
from pal.distributions import ContinuousDistributionGenerator, InverseTransformedGamma
from pal.stochastic_scalar import StochasticScalar


@pytest.mark.parametrize(
    ("alpha", "theta", "tau", "loc"),
    [(3.5, 3.0, 1.7, 2.0), (1.0, 3.0, 5.0, 0.0), (6.0, 3.0, 1.0, 0.0)],
)
def test_probabilities_and_moments(alpha: float, theta: float, tau: float, loc: float) -> None:
    """Compare quantiles, probabilities and moments to the generalized Gamma reference."""
    distribution = InverseTransformedGamma(alpha, theta, tau, loc)
    reference = stats.gengamma(alpha, -tau, loc=loc, scale=theta)
    for u in (0.001, 0.2, 0.5, 0.95, 0.999):
        x = distribution.invcdf(u)
        assert x == pytest.approx(reference.ppf(u))
        assert distribution.cdf(x) == pytest.approx(u)
    assert distribution.cdf(loc - 1) == 0
    assert distribution.cdf(loc) == 0
    assert distribution.invcdf(0.0) == loc
    assert math.isinf(distribution.invcdf(1.0))
    mean, variance, skew, excess = reference.stats(moments="mvsk")
    assert distribution.mean() == pytest.approx(mean)
    assert distribution.variance() == pytest.approx(variance)
    assert distribution.sd() == pytest.approx(math.sqrt(variance))
    assert distribution.skewness() == pytest.approx(skew)
    assert distribution.kurtosis() == pytest.approx(excess + 3)


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.75, 3.0])
def test_limited_and_excess(alpha: float) -> None:
    """Check LEV for finite and infinite means, including the exact boundary."""
    theta, tau, loc = 4.0, 2.0, 1.0
    distribution = InverseTransformedGamma(alpha, theta, tau, loc)
    reference = stats.gengamma(alpha, -tau, loc=loc, scale=theta)
    limits = np.array([100.0, 0.0, 2.0, 10.0, 100.0])
    expected = [
        limit if limit <= loc else loc + integrate.quad(reference.sf, loc, limit, epsabs=1e-10)[0]
        for limit in limits
    ]
    np.testing.assert_allclose(distribution.lev(limits), expected, rtol=2e-8)
    if alpha * tau <= 1:
        assert math.isinf(distribution.mean())
        assert math.isnan(distribution.variance())
        assert np.all(np.isposinf(distribution.mean_excess(limits)))
    else:
        mean = theta * np.exp(special.gammaln(alpha - 1 / tau) - special.gammaln(alpha))
        expected_excess = []
        for limit in limits:
            x = limit - loc
            if x <= 0:
                expected_excess.append(mean - x)
            else:
                z = (theta / x) ** tau
                expected_excess.append(mean * special.gammainc(alpha - 1 / tau, z) / special.gammainc(alpha, z) - x)
        np.testing.assert_allclose(distribution.mean_excess(limits), expected_excess, rtol=1e-8)
        assert distribution.mean_excess(1e100) == pytest.approx(1e100 / (alpha * tau - 1), rel=1e-10)


def test_moment_boundaries_and_coupling() -> None:
    """Check strict existence conditions and scenario-specific moments."""
    alpha = StochasticScalar([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    distribution = InverseTransformedGamma(alpha, 2, 2)
    mean = distribution.mean()
    assert isinstance(mean, StochasticScalar)
    assert np.isposinf(asnumpy(mean.values)[0])
    assert mean.coupled_variable_group is alpha.coupled_variable_group
    variance = distribution.variance()
    assert isinstance(variance, StochasticScalar)
    assert np.isnan(asnumpy(variance.values)[0])
    assert np.all(np.isposinf(asnumpy(variance.values)[1:3]))
    assert math.isnan(InverseTransformedGamma(1.5, 2, 2).skewness())
    assert math.isnan(InverseTransformedGamma(2, 2, 2).kurtosis())
    quantile = distribution.invcdf(0.7)
    assert isinstance(quantile, StochasticScalar)
    np.testing.assert_allclose(
        asnumpy(quantile.values), stats.gengamma.ppf(0.7, asnumpy(alpha.values), -2, scale=2)
    )
    assert quantile.coupled_variable_group is alpha.coupled_variable_group
    assert distribution.generate(6).coupled_variable_group is alpha.coupled_variable_group
    with pytest.raises(ValueError, match="tau"):
        InverseTransformedGamma(2, 3, 0)
    assert ContinuousDistributionGenerator("inversetransformedgamma", [3, 2, 1]).mean() == pytest.approx(1)


def test_censored_weighted_fit() -> None:
    """Compare weighted truncated/censored likelihood to SciPy."""
    reference = stats.gengamma(2.5, -1.4, scale=3.0)
    threshold, cap = 0.6, 9.0
    u = reference.cdf(threshold) + (1 - reference.cdf(threshold)) * (np.arange(600) + 0.5) / 600
    losses = reference.ppf(u)
    censored = losses > cap
    observed = np.minimum(losses, cap)
    weights = np.where(np.arange(600) % 2 == 0, 2.0, 1.0)
    fit = InverseTransformedGamma.fit(observed, threshold=threshold, censored=censored, weights=weights)
    p = fit.parameters
    rv = stats.gengamma(p["alpha"], -p["tau"], scale=p["theta"])
    expected = np.dot(weights, np.where(censored, rv.logsf(observed), rv.logpdf(observed)) - rv.logsf(threshold))
    assert fit.converged
    assert fit.n_parameters == 3
    assert fit.log_likelihood == pytest.approx(expected)
    true_ll = np.dot(
        weights, np.where(censored, reference.logsf(observed), reference.logpdf(observed)) - reference.logsf(threshold)
    )
    assert fit.log_likelihood >= true_ll - 1e-5
