"""MM1 joint probabilities retain marginal powers until after the final root."""

import math
from itertools import permutations

import numpy as np
import pytest

from pal._maths import xp
from pal.copulas import MM1Copula
from tests._assertions import assert_allclose, host_values


@pytest.mark.parametrize("dimension", [2, 3, 7])
@pytest.mark.parametrize("theta", [1.0, 10.0, 1000.0, 1e308])
@pytest.mark.parametrize("delta", [1.0, 1.7, 1000.0, 1e308])
def test_equal_mm1_margins_match_closed_form(dimension, theta, delta):
    """On the diagonal, the exponent is (d * 2**(1/delta) / 2)**(1/theta)."""
    margins = np.array([0.001, 0.1, 0.5, 0.9, 0.999])
    matrix = np.full((dimension, dimension), delta).tolist()
    power = math.exp((math.log(dimension / 2) + math.log(2) / delta) / theta)
    expected = margins**power
    actual = MM1Copula(matrix, theta).cdf(xp.asarray(np.repeat(margins[:, None], dimension, axis=1)))
    assert_allclose(actual, expected, rtol=2e-13, atol=0)
    assert np.all(host_values(actual) <= margins + 2e-15)


@pytest.mark.parametrize("theta", [1.0, 10.0, 1000.0])
def test_mm1_with_unit_pair_parameters_matches_gumbel_definition(theta):
    """Delta=1 reduces to the Gumbel copula for unequal coordinates too."""
    points = np.array([[0.1, 0.5, 0.9], [0.9, 0.95, 0.99], [1e-100, 0.2, 0.7]])
    # Normalize the Lp norm before its powers to obtain an independent reference.
    x = -np.log(points)
    scale = x.max(axis=1)
    expected = np.exp(-scale * np.sum((x / scale[:, None]) ** theta, axis=1) ** (1 / theta))
    actual = MM1Copula([[1.0] * 3 for _ in range(3)], theta).cdf(xp.asarray(points))
    assert_allclose(actual, expected, rtol=2e-12, atol=0)


@pytest.mark.skipif(xp.__name__ != "cupy", reason="requires the CuPy backend")
def test_mm1_cdf_does_not_copy_arrays_to_host(monkeypatch):
    points = xp.asarray([[0.1, 0.5, 0.9], [0.9, 0.95, 0.99]])

    def reject_host_copy(*args, **kwargs):
        raise AssertionError("unexpected device-to-host array transfer")

    monkeypatch.setattr(xp, "asnumpy", reject_host_copy)
    result = MM1Copula([[1.0] * 3 for _ in range(3)], 1000.0).cdf(points)
    assert isinstance(result, xp.ndarray)


@pytest.mark.parametrize(
    "theta,expected",
    [
        (10.0, [0.89282478499252709165, 0.08401516415965682359, 0.99892496225916001534, 2.4698244542826433e-108]),
        (1000.0, [0.89993905840396875838, 0.09989796277738806408, 0.99899974797663137228, 8.4538643984768829e-101]),
    ],
)
def test_heterogeneous_mm1_matches_high_precision_definition(theta, expected):
    """References evaluate the defining sum directly with 120 decimal digits."""
    points = np.array(
        [[0.9, 0.90001, 0.90002], [0.1, 0.1001, 0.1002], [0.999, 0.999001, 0.999002], [1e-100, 1.001e-100, 1.002e-100]]
    )
    matrix = [[1.0, 1.3, 2.7], [1.3, 1.0, 4.5], [2.7, 4.5, 1.0]]
    actual = MM1Copula(matrix, theta).cdf(xp.asarray(points))
    assert_allclose(actual, expected, rtol=2e-12, atol=0)
    host = host_values(actual)
    assert np.all(host <= points.min(axis=1) + 2e-15)
    assert np.all(host >= np.maximum(points.sum(axis=1) - 2, 0) - 2e-15)


@pytest.mark.parametrize("theta", [1.0, 10.0, 1e308])
def test_large_pair_parameters_preserve_pairs_excluding_largest_margin(theta):
    """At huge delta, each pair norm is its larger log-loss coordinate."""
    points = np.array(list(permutations([0.1, 0.8, 0.9])))
    x = -np.log(points)
    scale = x.max(axis=1)
    total = np.zeros(len(points))
    for i in range(3):
        for j in range(i):
            total += (np.maximum(x[:, i], x[:, j]) / scale) ** theta
    expected = np.exp(-scale * (total / 2) ** (1 / theta))
    result = MM1Copula([[1e308] * 3 for _ in range(3)], theta).cdf(xp.asarray(points))
    assert_allclose(result, expected, rtol=2e-13, atol=0)
    if theta == 1.0:
        assert_allclose(result, 0.1 * math.sqrt(0.8), rtol=2e-13, atol=0)


@pytest.mark.parametrize("theta", [1.0, 1e308])
def test_negligible_pair_correction_respects_strict_underflow_policy(theta):
    """A subnormal log-norm correction must not interrupt an ordinary CDF."""
    with np.errstate(under="raise"):
        result = MM1Copula([[1e308] * 2 for _ in range(2)], theta).cdf(xp.asarray([0.1, 0.1]))
    assert_allclose(result, 0.1, rtol=2e-14, atol=0)
