"""Population moment tests for PAL numeric distributions."""

import math

import numpy as np
import pytest
from scipy import stats

from pal import distributions as d
from pal._maths import asnumpy
from pal.stochastic_scalar import StochasticScalar


@pytest.mark.parametrize(
    ("distribution", "reference"),
    [
        (d.Normal(2, 3), stats.norm(2, 3)),
        (d.Logistic(2, 3), stats.logistic(2, 3)),
        (d.LogNormal(1, 0.7), stats.lognorm(0.7, scale=math.e)),
        (d.StudentsT(8, 2, 3), stats.t(8, loc=2, scale=3)),
        (d.Gamma(2, 3, 4), stats.gamma(2, loc=4, scale=3)),
        (d.InverseGamma(7, 3, 4), stats.invgamma(7, loc=4, scale=3)),
        (d.Exponential(3, 4), stats.expon(loc=4, scale=3)),
        (d.InverseGaussian(2, 3), stats.invgauss(2 / 3, scale=3)),
        (d.GeneralizedInverseGaussian(2, 3, 4, 5), stats.geninvgauss(2, math.sqrt(12), loc=5, scale=math.sqrt(3 / 4))),
        (d.NonCentralChiSquared(3, 4), stats.ncx2(3, 4)),
        (d.Beta(2, 3, 4, 5), stats.beta(2, 3, loc=5, scale=4)),
        (d.Uniform(2, 5), stats.uniform(2, 3)),
        (d.Burr(3, 4, 2, 1), stats.burr12(3, 4, loc=1, scale=2)),
        (d.InverseBurr(8, 4, 2, 1), stats.burr(8, 4, loc=1, scale=2)),
        (d.Paralogistic(5, 2, 1), stats.burr12(5, 5, loc=1, scale=2)),
        (d.InverseParalogistic(7, 2, 1), stats.burr(7, 7, loc=1, scale=2)),
        (d.LogLogistic(7, 2, 1), stats.fisk(7, loc=1, scale=2)),
        (d.GeneralizedBetaPrime(1, 2, 3, 7), stats.betaprime(3, 7, scale=2)),
        (d.Pareto(7, 2), stats.pareto(7, scale=2)),
        (d.Weibull(2, 3, 4), stats.weibull_min(2, loc=4, scale=3)),
        (d.InverseWeibull(7, 3, 4), stats.invweibull(7, loc=4, scale=3)),
        (d.GPD(0.1, 3, 4), stats.genpareto(0.1, loc=4, scale=3)),
        (d.GEV(0.1, 3, 4), stats.genextreme(-0.1, loc=4, scale=3)),
        (d.GEV(0, 3, 4), stats.gumbel_r(loc=4, scale=3)),
        (d.Poisson(3), stats.poisson(3)),
        (d.Binomial(10, 0.3), stats.binom(10, 0.3)),
        (d.Bernoulli(0.3), stats.bernoulli(0.3)),
        (d.NegBinomial(5, 0.3), stats.nbinom(5, 0.3)),
        (d.HyperGeometric(8, 7, 5), stats.hypergeom(15, 8, 5)),
    ],
)
def test_moments_against_scipy(distribution: d.DistributionBase, reference: object) -> None:
    """Match reference moments for all five methods."""
    mean, variance, skew, excess = reference.stats(moments="mvsk")  # type: ignore[attr-defined]
    assert distribution.mean() == pytest.approx(mean, rel=1e-6)
    assert distribution.variance() == pytest.approx(variance, rel=1e-6)
    assert distribution.sd() == pytest.approx(math.sqrt(variance), rel=1e-6)
    assert distribution.skewness() == pytest.approx(skew, abs=1e-6)
    assert distribution.kurtosis() == pytest.approx(excess + 3, rel=1e-6)


def test_loggamma_and_tail_existence() -> None:
    """Test transformed gamma and strict heavy-tail boundaries."""
    assert d.LogGamma(2, 0.1).mean() == pytest.approx(0.9**-2)
    assert d.LogGamma(2, 0.1).variance() == pytest.approx(0.8**-2 - 0.9**-4)
    assert math.isinf(d.InverseExponential(1).mean())
    assert math.isnan(d.InverseExponential(1).variance())
    assert math.isinf(d.GPD(0.5, 1, 0).variance())
    assert math.isnan(d.GPD(0.25, 1, 0).kurtosis())
    assert math.isnan(d.StudentsT(1).mean())
    assert math.isinf(d.StudentsT(2).sd())
    assert math.isnan(d.Burr(2, 2, 1, 0).kurtosis())
    assert math.isnan(d.GeneralizedBetaPrime(1, 1, 2, 3).skewness())


@pytest.mark.parametrize("distribution", [d.Poisson(0), d.Binomial(5, 1), d.Uniform(2, 2), d.MBBEFD(1, 2)])
def test_constant(distribution: d.DistributionBase) -> None:
    """Constant distributions have zero variance and no standardized moments."""
    assert distribution.variance() == 0
    assert distribution.sd() == 0
    assert math.isnan(distribution.skewness())
    assert math.isnan(distribution.kurtosis())


def test_mbbefd_and_small_hypergeometric() -> None:
    """Check the mixed MBBEFD atom and small discrete populations."""
    from scipy.integrate import quad

    distribution = d.MBBEFD(5, 1)
    mean = distribution.mean()
    raw = [
        quad(lambda x, k=k: (x - mean) ** k * 4 / (1 + 4 * x) ** 2, 0, 1)[0] + (1 - mean) ** k / 5 for k in (2, 3, 4)
    ]
    assert distribution.variance() == pytest.approx(raw[0])
    assert distribution.skewness() == pytest.approx(raw[1] / raw[0] ** 1.5)
    assert distribution.kurtosis() == pytest.approx(raw[2] / raw[0] ** 2)
    assert d.HyperGeometric(1, 2, 1).kurtosis() == pytest.approx(d.Bernoulli(1 / 3).kurtosis())


def test_mixture_and_selected_models() -> None:
    """Include between-family variance and conditional model selection."""
    mixture = d.WeightedDistribution([d.Normal(-2, 1), d.Normal(2, 1), d.InverseExponential(1)], [1, 1, 0])
    assert mixture.mean() == pytest.approx(0)
    assert mixture.variance() == pytest.approx(5)
    assert mixture.skewness() == pytest.approx(0)
    assert mixture.kurtosis() == pytest.approx(43 / 25)
    selected = StochasticScalar([0, 1, 0])
    conditional = d.WeightedDistribution([d.Normal(-2, 1), d.Normal(2, 3)], [1, 1], model_indices=selected)
    result = conditional.variance()
    assert isinstance(result, StochasticScalar)
    np.testing.assert_allclose(asnumpy(result.values), [1, 9, 1])
    assert result.coupled_variable_group is selected.coupled_variable_group


def test_stochastic_parameters_and_generator() -> None:
    """Keep scenario-wise results coupled, including constant standardized moments."""
    shape = StochasticScalar([2.0, 4.0, 8.0])
    distribution = d.Gamma(shape, 2)
    for value, expected in [
        (distribution.mean(), [4, 8, 16]),
        (distribution.variance(), [8, 16, 32]),
        (distribution.sd(), np.sqrt([8, 16, 32])),
        (distribution.skewness(), 2 / np.sqrt([2, 4, 8])),
        (distribution.kurtosis(), [6, 4.5, 3.75]),
    ]:
        assert isinstance(value, StochasticScalar)
        np.testing.assert_allclose(asnumpy(value.values), expected)
        assert value.coupled_variable_group is shape.coupled_variable_group
    assert d.ContinuousDistributionGenerator("gamma", [2, 3]).variance() == 18
    with pytest.raises(TypeError, match="numeric"):
        d.Categorical(["a", "b"]).mean()


@pytest.mark.parametrize(
    ("distribution", "reference"),
    [
        (
            d.TransformedGamma(1, 1, 1e6),
            [0.99999942278532415, 1.6449297637827162e-12, -1.1395411328045157, 5.3999710824642746],
        ),
        (
            d.InverseTransformedGamma(1, 1, 1e6),
            [1.000000577216654, 1.6449383699371734e-12, 1.1395530660293411, 5.4000289178409575],
        ),
        (d.Weibull(1e6, 1), [0.99999942278532415, 1.6449297637827162e-12, -1.1395411328045157, 5.3999710824642746]),
        (d.InverseWeibull(1e6, 1), [1.000000577216654, 1.6449383699371734e-12, 1.1395530660293411, 5.4000289178409575]),
        (d.LogGamma(2, 1e-8), [1.0000000200000003, 2.0000001200000045e-16, 1.414213626012707, 6.0000003600000195]),
        (
            d.GeneralizedBetaPrime(1, 1, 1e8, 1e8),
            [1.0000000100000001, 2.0000000700000018e-8, 0.00042426407684365673, 3.0000003300000155],
        ),
    ],
)
def test_concentrated_positive_moments(distribution, reference) -> None:
    """Compare central moments to 90-digit independent Gamma/Beta evaluations."""
    # References use direct arbitrary-precision raw Gamma/Beta moments and
    # centralize at 90 digits, independently of the production power series.
    actual = [getattr(distribution, method)() for method in ("mean", "variance", "skewness", "kurtosis")]
    np.testing.assert_allclose(actual, reference, rtol=2e-13, atol=0)


@pytest.mark.parametrize(
    ("factory", "boundary"),
    [
        (lambda x: d.Weibull(x, 1), 100.0),
        (lambda x: d.InverseWeibull(x, 1), 100.0),
        (lambda x: d.LogGamma(2, x), 0.01),
        (lambda x: d.GeneralizedBetaPrime(1, 1, x, x), 32.0),
    ],
)
def test_concentrated_moment_switch_is_continuous(factory, boundary) -> None:
    """The accurate series joins the regular formulas within their rounding error."""
    below = factory(np.nextafter(boundary, 0))
    above = factory(np.nextafter(boundary, np.inf))
    for method in ("mean", "variance", "skewness", "kurtosis"):
        assert getattr(below, method)() == pytest.approx(getattr(above, method)(), rel=1e-6)


def test_concentrated_moments_keep_mixed_stochastic_parameters_coupled() -> None:
    """Regular and narrow parameter values remain aligned in the same result."""
    shape = StochasticScalar([2.0, 1e6, 4.0])
    distribution = d.Weibull(shape, 3, 7)
    for method in ("mean", "variance", "skewness", "kurtosis"):
        result = getattr(distribution, method)()
        assert result.coupled_variable_group is shape.coupled_variable_group
        expected = [getattr(d.Weibull(value, 3, 7), method)() for value in (2, 1e6, 4)]
        np.testing.assert_allclose(asnumpy(result.values), expected, rtol=2e-13)


@pytest.mark.parametrize(
    ("distribution", "reference"),
    [
        (d.Burr(1e6, 2, 1, 0), [0.99999900000164493, 2.2898615539807067e-12, -0.57717719412412502, 4.3326582040121161]),
        (
            d.InverseBurr(1e6, 2, 1, 0),
            [1.0000010000016449, 2.2898747134532416e-12, 0.57719081108847666, 4.3326928184103203],
        ),
        (
            d.Paralogistic(1e6, 1, 0),
            [0.99998560737867437, 1.6448853132949630e-12, -1.1395400936612075, 5.3999681644356204],
        ),
        (
            d.InverseParalogistic(1e6, 1, 0),
            [1.0000143928301211, 1.6449848219195875e-12, 1.1395520268875449, 5.4000259997718376],
        ),
        (
            d.LogLogistic(1e6, 1, 0),
            [1.0000000000016449, 3.2898681337202640e-12, 8.7062369483845311e-6, 4.2000000001867893],
        ),
    ],
)
def test_concentrated_burr_family_moments(distribution, reference) -> None:
    """Compare narrow Burr specializations to 100-digit direct Beta moments."""
    # Form raw moments B(p+r/a,q-r/a)/B(p,q) and centralize at 100 digits.
    # This reference does not use the production log-moment expansion.
    actual = [getattr(distribution, method)() for method in ("mean", "variance", "skewness", "kurtosis")]
    np.testing.assert_allclose(actual, reference, rtol=2e-12, atol=0)
    assert distribution.sd() == pytest.approx(math.sqrt(reference[1]), rel=2e-12)


@pytest.mark.parametrize(
    "factory",
    [
        lambda x: d.Burr(x, 2, 1, 0),
        lambda x: d.InverseBurr(x, 2, 1, 0),
        lambda x: d.Paralogistic(x, 1, 0),
        lambda x: d.InverseParalogistic(x, 1, 0),
        lambda x: d.LogLogistic(x, 1, 0),
    ],
)
def test_burr_moment_switch_is_continuous(factory) -> None:
    """The series preserves the regular-formula boundary in each specialization."""
    below = factory(np.nextafter(32.0, 0))
    above = factory(np.nextafter(32.0, np.inf))
    for method in ("mean", "variance", "skewness", "kurtosis"):
        assert getattr(below, method)() == pytest.approx(getattr(above, method)(), rel=1e-6)


def test_burr_moments_keep_regular_and_concentrated_scenarios_aligned() -> None:
    """Keep a mixed parameter vector on its original stochastic coupling group."""
    power = StochasticScalar([5.0, 1e6, 7.0])
    distribution = d.Burr(power, 2, 3, 4)
    variance = distribution.variance()
    assert variance.coupled_variable_group is power.coupled_variable_group
    expected = [stats.burr12.var(5, 2, scale=3), 9 * 2.2898615539807067e-12, stats.burr12.var(7, 2, scale=3)]
    np.testing.assert_allclose(asnumpy(variance.values), expected, rtol=2e-12, atol=0)
