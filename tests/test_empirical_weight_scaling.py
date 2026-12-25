"""Empirical probability mass must survive common weight rescaling."""

from decimal import Decimal

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import asnumpy, xp
from pal.copulas import apply_copula
from pal.empirical import Empirical


@pytest.mark.parametrize("scale", [1e-308, 1.0, 1e308])
def test_empirical_equal_weights_match_exact_probabilities(scale):
    model = Empirical([1.0, 2.0], [scale, scale])
    np.testing.assert_array_equal(asnumpy(model.cdf([-np.inf, 1, 1.5, 2, np.inf])), [0, 0.5, 0.5, 1, 1])
    np.testing.assert_array_equal(asnumpy(model.invcdf([0, 0.25, 0.5, 0.75, 1])), [1, 1, 1, 2, 2])


@pytest.mark.parametrize("scale", [1e-308, 1.0, 4e307])
def test_empirical_unequal_weights_and_ties_match_decimal_reference(scale):
    samples = np.array([9.0, 1.0, 4.0, 4.0, -100.0])
    relative_weights = [1, 2, 3, 4, 0]
    weights = np.array(relative_weights) * scale
    original = weights.copy()
    model = Empirical(samples, weights)
    points = [-np.inf, 0, 1, 3, 4, 8, 9, np.inf]
    total = sum(Decimal(w) for w in relative_weights)
    expected = [
        float(sum(Decimal(w) for x, w in zip(samples, relative_weights, strict=True) if x <= point) / total)
        for point in points
    ]
    np.testing.assert_allclose(asnumpy(model.cdf(points)), expected, rtol=2e-15, atol=0)
    np.testing.assert_array_equal(asnumpy(model.invcdf([0, 0.1, 0.25, 0.75, 0.95, 1])), [1, 1, 4, 4, 9, 9])
    np.testing.assert_array_equal(weights, original)


@pytest.mark.parametrize("count", [9, 20, 1000])
def test_empirical_cdf_stays_bounded_and_monotone_before_tiny_final_mass(count):
    model = Empirical(np.arange(count + 1), [1.0] * count + [1e-20])
    cumulative = asnumpy(model.cdf(np.arange(count + 1)))
    assert np.all((cumulative >= 0) & (cumulative <= 1))
    assert np.all(np.diff(cumulative) >= 0)
    assert cumulative[-1] == 1
    np.testing.assert_allclose(cumulative[:-1], np.arange(1, count + 1) / count, rtol=2e-15, atol=0)


def test_empirical_large_weight_transforms_follow_argument_reordering():
    model = Empirical([1, 2], [1e308, 1e308])
    points = StochasticScalar([0, 1, 2, np.inf])
    probabilities = StochasticScalar([0, 0.25, 0.75, 1])
    cdf, quantile = model.cdf(points), model.invcdf(probabilities)
    assert cdf.coupled_variable_group is points.coupled_variable_group
    assert quantile.coupled_variable_group is probabilities.coupled_variable_group
    apply_copula(
        [StochasticScalar([0, 1, 2, 3]), points],
        [StochasticScalar([0, 1, 2, 3]), StochasticScalar([3, 0, 2, 1])],
    )
    np.testing.assert_array_equal(asnumpy(cdf.values), np.array([0, 0.5, 1, 1])[[3, 0, 2, 1]])
    np.testing.assert_array_equal(asnumpy(quantile.values), [1, 1, 2, 2])
    assert isinstance(cdf.values, xp.ndarray)
    assert isinstance(quantile.values, xp.ndarray)


@pytest.mark.parametrize("large", [False, True])
def test_empirical_generation_preserves_mass_and_detaches_from_observations(large):
    support = StochasticScalar([1.0, 2.0])
    weights = StochasticScalar([1e308, 1e308] if large else [1, 1])
    model = Empirical(support, weights)
    draws = model.generate(20000, rng=np.random.default_rng(123))
    assert draws.mean() == pytest.approx(1.5, abs=0.02)
    assert draws.coupled_variable_group is not support.coupled_variable_group
    assert draws.coupled_variable_group is not weights.coupled_variable_group
    assert isinstance(draws.values, xp.ndarray)
