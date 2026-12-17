"""Regression tests for the zero-based geometric count distribution."""

from decimal import ROUND_CEILING, Decimal, localcontext

import numpy as np
import pytest
from scipy import stats

from pal import StochasticScalar
from pal._maths import xp
from pal.distributions import DiscreteDistributionGenerator, Geometric
from pal.fitting import UncertaintyMethod
from pal.qmc import RandomizedQMCGenerator
from tests._assertions import assert_allclose, assert_array_equal, host_values


def _decimal_quantile(p: float, u: float) -> int:
    """Invert the defining survival inequality using the supplied binary floats."""
    with localcontext() as context:
        context.prec = 100
        log_q = (1 - Decimal.from_float(p)).ln()
        tail = 1 - Decimal.from_float(u)
        count = max(int((tail.ln() / log_q).to_integral_value(rounding=ROUND_CEILING)) - 1, 0)
        assert count * log_q > tail.ln() >= (count + 1) * log_q
        return count


@pytest.mark.parametrize("p", [1e-9, 0.01, 0.2, 0.5, 0.99])
def test_geometric_probability_functions(p: float) -> None:
    dist = Geometric(p)
    ref = stats.geom(p, loc=-1)
    counts = [-1.0, -0.1, 0, 0.5, 1, 5, 20, 1e5]
    probs = [1e-12, 1e-8, 0.01, 0.1, 0.5, 0.9, 0.99, 1 - 1e-10]
    assert_allclose(dist.cdf(StochasticScalar(counts)), ref.cdf(counts), rtol=1e-10, atol=1e-15)
    # SciPy's PPF also loses a count in some small-p upper tails.
    expected = [_decimal_quantile(p, u) for u in probs]
    assert_array_equal(dist.invcdf(StochasticScalar(probs)), expected)
    assert dist.invcdf(0) == 0
    assert np.isinf(float(dist.invcdf(1)))
    assert np.isnan(float(dist.invcdf(-0.1)))
    assert np.isnan(float(dist.invcdf(1.1)))


def test_geometric_quantile_at_jumps_and_coupling() -> None:
    p = StochasticScalar([0.1, 0.2, 0.3, 0.5])
    x = StochasticScalar([0, 2, 5, 10])
    dist = Geometric(p)
    u = dist.cdf(x)
    assert isinstance(u, StochasticScalar)
    result = dist.invcdf(u)
    assert isinstance(result, StochasticScalar)
    assert isinstance(result.values, xp.ndarray)
    assert_array_equal(result, x)
    assert result.coupled_variable_group is p.coupled_variable_group
    assert result.coupled_variable_group is x.coupled_variable_group
    assert result.coupled_variable_group is u.coupled_variable_group


def test_geometric_moments_and_limited_expectation() -> None:
    p = 0.3
    dist = Geometric(p)
    ref = stats.geom(p, loc=-1)
    mean, variance, skew, excess_kurtosis = ref.stats(moments="mvsk")
    assert dist.mean() == pytest.approx(mean)
    assert dist.variance() == pytest.approx(variance)
    assert dist.sd() == pytest.approx(np.sqrt(variance))
    assert dist.skewness() == pytest.approx(skew)
    assert dist.kurtosis() == pytest.approx(excess_kurtosis + 3)
    limits = np.array([2.5, 0.0, -1.0, 5.0, 0.25])
    counts = np.arange(1000)
    expected = np.sum(np.minimum(counts[:, None], limits) * ref.pmf(counts)[:, None], axis=0)
    assert_allclose(dist.lev(limits), expected, atol=1e-12)
    assert_allclose(dist.mean_excess(np.array([-1.0, 0.0, 2.5, 1e6])), [1 / p, 1 / p, 1 / p - 0.5, 1 / p])


def test_geometric_fit_with_weights_and_uncertainty() -> None:
    observations = np.array([0, 1, 2, 4, 8])
    weights = np.array([2, 3, 4, 5, 6])
    fitted = Geometric.fit(observations, weights=weights, uncertainty_method=UncertaintyMethod.ASYMPTOTIC)
    p = 1 / (1 + np.average(observations, weights=weights))
    assert fitted.parameters["p"] == pytest.approx(p)
    assert fitted.log_likelihood == pytest.approx(np.dot(weights, stats.geom.logpmf(observations, p, loc=-1)))
    uncertainty = fitted.uncertainty
    assert uncertainty is not None
    assert uncertainty.covariance[0, 0] == pytest.approx(p**2 * (1 - p) / np.sum(weights), rel=1e-5)
    assert Geometric.fit([0, 0, 0]).parameters["p"] == 1
    with pytest.raises(ValueError):
        Geometric.fit([0, -1, 2])
    with pytest.raises(ValueError):
        Geometric.fit([0, 0.5, 2])


def test_geometric_degenerate_and_named_distribution() -> None:
    dist = Geometric(1)
    assert dist.cdf(-1) == 0
    assert dist.cdf(0) == 1
    assert dist.invcdf(1) == 0
    assert dist.mean() == 0
    assert dist.variance() == 0
    assert np.isnan(float(dist.skewness()))
    assert np.isnan(float(dist.kurtosis()))
    assert np.isnan(float(dist.mean_excess(0)))
    assert dist.lev(2) == 0
    assert DiscreteDistributionGenerator("geometric", [0.25]).mean() == pytest.approx(3)


@pytest.mark.parametrize("rqmc", [False, True])
def test_geometric_generation(rqmc: bool) -> None:
    n = 8192
    rng = RandomizedQMCGenerator(42, 32) if rqmc else np.random.default_rng(42)
    samples = Geometric(0.25).generate(n, rng)
    assert isinstance(samples.values, xp.ndarray)
    values = host_values(samples)
    assert np.all(values >= 0)
    assert np.all(values == np.floor(values))
    assert np.mean(values) == pytest.approx(3, abs=0.2)
    assert np.var(values) == pytest.approx(12, abs=1.5)
    p = StochasticScalar(np.full(4, 0.25))
    result = Geometric(p).generate(4, rng)
    assert result.coupled_variable_group is p.coupled_variable_group


@pytest.mark.parametrize("p", [1e-9, 1e-6, 0.01, 0.2, 0.5, 0.99])
@pytest.mark.parametrize("u", [0.999999, 1 - 1e-10, np.nextafter(1.0, 0.0)])
def test_geometric_upper_tail_decimal_reference(p: float, u: float) -> None:
    """Quantiles retain counts when rounded CDFs no longer separate the tail."""
    expected = _decimal_quantile(p, u)
    assert Geometric(p).invcdf(u) == expected
    probability = StochasticScalar([u, u])
    parameter = StochasticScalar([p, p])
    result = Geometric(parameter).invcdf(probability)
    assert_array_equal(result, [expected, expected])
    assert isinstance(result.values, xp.ndarray)
    assert result.coupled_variable_group is parameter.coupled_variable_group
    assert result.coupled_variable_group is probability.coupled_variable_group
