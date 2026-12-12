"""Clayton boundary values checked independently of its sampler and CDF."""

from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy import stats

from pal import config, set_random_seed
from pal._maths import asnumpy, xp
from pal.copulas import ClaytonCopula
from tests._reference_cache import stored_float_reference


@pytest.fixture(autouse=True)
def _restore_random_source():
    """Keep fixed-seed sampling checks from changing unrelated Monte Carlo tests."""
    previous = config.seed, config.rng
    yield
    config.seed, config.rng = previous


@stored_float_reference
def _cdf_reference(theta: float, points: tuple[float, ...]) -> float:
    """Evaluate the defining Clayton CDF with 400 decimal digits."""
    with localcontext() as context:
        context.prec = 400
        values = [Decimal.from_float(p) for p in points]
        parameter = Decimal.from_float(theta)
        if theta == 0:
            result = Decimal(1)
            for p in values:
                result *= p
        else:
            total = sum(((-parameter * p.ln()).exp() for p in values), Decimal(1 - len(values)))
            result = (-total.ln() / parameter).exp()
        return float(result)


@stored_float_reference
def _generator_reference(theta: float, value: float) -> float:
    """Evaluate the inverse generator without floating-point addition to one."""
    with localcontext() as context:
        context.prec = 400
        return float((-(1 + Decimal.from_float(value)).ln() / Decimal.from_float(theta)).exp())


@pytest.mark.parametrize("dimension", [2, 4, 12])
@pytest.mark.parametrize(
    "theta", [0.0, 5e-324, 1e-320, 2e-308, 3e-308, 1e-300, 1e-100, 1e-16, 1e-12, 1e-8, 0.0099, 0.0101, 0.5, 2.0]
)
def test_clayton_small_parameter_cdf_against_decimal(theta, dimension):
    """Joint probabilities stay accurate and inside the Frechet bounds."""
    points = np.stack([np.linspace(0.2, 0.8, dimension), np.full(dimension, 0.5), np.full(dimension, 0.9)])
    expected = [_cdf_reference(theta, tuple(row)) for row in points]
    actual = asnumpy(ClaytonCopula(theta, dimension).cdf(xp.asarray(points)))
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=0)
    assert np.all(actual <= points.min(axis=1) + 2e-15)
    assert np.all(actual >= np.maximum(points.sum(axis=1) - dimension + 1, 0) - 2e-15)


@pytest.mark.parametrize("theta", [1e-300, 1e-100, 1e-16, 1e-12, 1e-8, 0.1, 1.0])
def test_inverse_generator_keeps_small_increments(theta):
    values = np.array([0.1, 1.0, 10.0]) * theta
    expected = [_generator_reference(theta, float(value)) for value in values]
    actual = ClaytonCopula(theta, 2).generator_inv(xp.asarray(values))
    np.testing.assert_allclose(asnumpy(actual), expected, rtol=3e-15, atol=0)


@pytest.mark.parametrize("theta", [0.0, 5e-324, 1e-320, 2e-308, 3e-308, 1e-100, 1e-16, 1e-12, 1e-8, 0.001])
def test_near_independence_uniform_margins_joint_probability_and_coupling(theta):
    """A valid copula must have uniform margins even arbitrarily close to independence."""
    set_random_seed(551)
    copula = ClaytonCopula(theta, 3)
    margins = list(copula.generate(32768))
    samples = np.stack([asnumpy(margin.values) for margin in margins])
    for margin in samples:
        assert stats.kstest(margin, "uniform").statistic < 0.02
    probability = np.mean(np.all(samples <= 0.5, axis=0))
    assert abs(probability - _cdf_reference(theta, (0.5, 0.5, 0.5))) < 0.012
    assert all(m.coupled_variable_group is margins[0].coupled_variable_group for m in margins)
    combined = margins[0] + margins[1]
    expected = asnumpy(combined.values).copy()[::-1]
    order = xp.arange(32767, -1, -1)
    for member in list(combined.coupled_variable_group):
        member._reorder_sims(order)
    np.testing.assert_array_equal(asnumpy(combined.values), expected)


@pytest.mark.parametrize("theta", [5e-324, 1e-320])
def test_unrepresentable_frailty_uses_floating_point_independence_limit(theta):
    """The gamma shape need not be materialised once its relative variance is negligible."""
    set_random_seed(712)
    expected = [asnumpy(v.values) for v in ClaytonCopula(0.0, 3).generate(128)]
    set_random_seed(712)
    actual = [asnumpy(v.values) for v in ClaytonCopula(theta, 3).generate(128)]
    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=0)
