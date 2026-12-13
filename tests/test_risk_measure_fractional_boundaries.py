"""Empirical quantile integrals include fractional boundary observations."""

from fractions import Fraction

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import xp
from pal.risk_measures import RiskProfileType, svar, tvar
from tests._assertions import assert_allclose


@pytest.mark.parametrize("mode", ["loss", "profit"])
@pytest.mark.parametrize("values", [[0, 10, 100], [20, -10, 20, 0, 100, -10, 5]])
@pytest.mark.parametrize(
    ("lower", "upper"),
    [(0, 100), (50, 100), (90, 100), (99.5, 100), (25, 75), (33, 34), (1, 2), (12.3, 87.6)],
)
def test_fractional_windows_match_rational_integrals(
    mode: RiskProfileType, values: list[int], lower: float, upper: float
) -> None:
    """Integrate each exact rational empirical-quantile bin independently."""
    n = len(values)
    left, right = Fraction(str(lower)) / 100, Fraction(str(upper)) / 100
    sorted_values = sorted(values, reverse=mode == "profit")
    included = [max(Fraction(0), min(Fraction(i + 1, n), right) - max(Fraction(i, n), left)) for i in range(n)]
    expected = float(sum(value * mass for value, mass in zip(sorted_values, included, strict=True)) / (right - left))
    profile = StochasticScalar(values)
    result = svar(profile, lower, upper, mode)
    assert_allclose(result.value, expected, rtol=1e-12, atol=1e-12)
    assert_allclose(result.weights.mean(), 1, rtol=1e-12)
    assert_allclose(result.allocate(profile), expected, rtol=1e-12, atol=1e-12)
    assert isinstance(result.weights.values, xp.ndarray)
    assert_allclose(profile.values, values)
    if upper == 100:
        tail = tvar(profile, lower, mode)
        assert_allclose(tail.value, expected, rtol=1e-12, atol=1e-12)
        assert_allclose(tail.weights, result.weights)


@pytest.mark.parametrize("mode", ["loss", "profit"])
@pytest.mark.parametrize("bounds", [(50, 100), (25, 75), (33, 34)])
def test_fractional_allocations_follow_scenarios(mode: RiskProfileType, bounds: tuple[float, float]) -> None:
    """Allocations match quantile-bin weights under joint scenario permutations."""
    a, b = np.array([0.0, 2.0, 30.0]), np.array([0.0, 8.0, 70.0])
    left, right = (Fraction(str(bound)) / 100 for bound in bounds)
    masses = [max(Fraction(0), min(Fraction(i + 1, 3), right) - max(Fraction(i, 3), left)) for i in range(3)]
    weights = np.array([float(mass / (right - left)) for mass in masses])
    if mode == "profit":
        weights = weights[::-1]
    for permutation in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
        first, second = StochasticScalar(a[permutation]), StochasticScalar(b[permutation])
        total = first + second
        result = svar(total, *bounds, mode)
        assert_allclose(result.allocate(first), np.dot(a, weights), rtol=1e-12)
        assert_allclose(result.allocate(second), np.dot(b, weights), rtol=1e-12)
        assert_allclose(result.allocate(first) + result.allocate(second), result.value, rtol=1e-12)
        assert_allclose(svar(total * 7 + 13, *bounds, mode).value, result.value * 7 + 13, rtol=1e-12)


@pytest.mark.parametrize("mode", ["loss", "profit"])
@pytest.mark.parametrize("percentile", [0, 50, 100])
def test_point_windows_preserve_order_statistic_convention(mode: RiskProfileType, percentile: float) -> None:
    """Equal-bound SVaR and the TVaR100 endpoint retain their conventions."""
    values = [0, 10, 100]
    result = svar(StochasticScalar(values), percentile, percentile, mode)
    expected = sorted(values, reverse=mode == "profit")[min(int(percentile / 100 * 3), 2)]
    assert_allclose(result.value, expected)
    if percentile == 100:
        assert_allclose(tvar(StochasticScalar(values), percentile, mode).value, expected)


@pytest.mark.parametrize("mode", ["loss", "profit"])
@pytest.mark.parametrize(
    ("lower", "upper", "loss_expected", "profit_expected"),
    [
        (0, 100, 50.5, 50.5),
        (50, 100, 75.5, 25.5),
        (90, 100, 95.5, 5.5),
        (95, 100, 98.0, 3.0),
        (99, 100, 100.0, 1.0),
        (100, 100, 100.0, 1.0),
        (90, 95, 93.0, 8.0),
    ],
)
def test_aligned_percentiles_are_simple_averages(
    mode: RiskProfileType, lower: int, upper: int, loss_expected: float, profit_expected: float
) -> None:
    """With 100 equally likely scenarios, aligned windows average whole observations."""
    # Use an unsorted sample so scenario weights must follow the original ordering.
    values = np.array(list(range(2, 101, 2)) + list(range(1, 100, 2)))
    profile = StochasticScalar(values)
    expected = loss_expected if mode == "loss" else profit_expected
    ranks = values if mode == "loss" else 101 - values
    if lower == upper:
        selected = ranks == 100
    else:
        selected = (ranks > lower) & (ranks <= upper)
    expected_weights = np.where(selected, 100.0 / max(upper - lower, 1), 0.0)

    result = svar(profile, lower, upper, mode)
    assert_allclose(result.value, expected, rtol=1e-12, atol=1e-12)
    assert_allclose(result.weights, expected_weights, rtol=1e-12, atol=1e-12)
    assert_allclose(result.allocate(profile), expected, rtol=1e-12, atol=1e-12)

    if upper == 100:
        tail = tvar(profile, lower, mode)
        assert_allclose(tail.value, expected, rtol=1e-12, atol=1e-12)
        assert_allclose(tail.weights, expected_weights, rtol=1e-12, atol=1e-12)
        assert_allclose(tail.allocate(profile), expected, rtol=1e-12, atol=1e-12)
