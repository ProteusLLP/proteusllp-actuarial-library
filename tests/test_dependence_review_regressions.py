"""Regression references for tied samples, rotated tails and parameter boundaries."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from pal import dependence
from pal.copulas import ClaytonCopula, PairCopula, PlackettCopula
from tests._assertions import host_values


def _checkerboard_reference(data, points):
    """Compute the checkerboard definition using pairwise counts, without ranks."""
    lower = np.array([[np.mean(row < value) for value in row] for row in data])
    width = np.array([[np.mean(row == value) for value in row] for row in data])
    return np.array([np.prod(np.clip((point[:, None] - lower) / width, 0, 1), axis=0).mean() for point in points])


def test_checkerboard_with_zero_inflation_and_permuted_simulations():
    data = np.array([[0, 0, 0, 0, 1, 2, 3, 4], [0, 0, 1, 2, 0, 0, 3, 4]])
    points = np.array([[0.5, 0.5], [0.3, 0.6], [0.8, 0.1]])
    expected = _checkerboard_reference(data, points)
    np.testing.assert_allclose(dependence.empirical_copula(data, points), expected)
    np.testing.assert_allclose(dependence.empirical_copula(data[:, [5, 1, 7, 2, 0, 6, 4, 3]], points), expected)
    margin = np.linspace(0, 1, 17)
    np.testing.assert_allclose(dependence.empirical_copula(data, np.column_stack([margin, np.ones(17)])), margin)


def test_constant_margins_do_not_acquire_dependence_from_order():
    data = np.ones((2, 20))
    points = np.array([[0.5, 0.5], [0.12, 0.43], [0.8, 0.9]])
    np.testing.assert_allclose(dependence.empirical_copula(data, points), points.prod(axis=1))
    for point in ([np.nan, 0.5], [-0.1, 0.5], [1.1, 0.5]):
        with pytest.raises(ValueError, match="unit hypercube"):
            dependence.empirical_copula(data, point)


def test_directional_tail_estimates_with_unequal_tie_masses():
    x = np.array([0, 0, 0, 0, 0, 0, 0, 1, 2, 3])
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 2])
    joint = dependence.jep_matrix([x, y], tail_probability=0.4, tail="upper")
    p = joint.diagonal()
    assert p[0] != p[1]
    default = dependence.tail_dependence_matrix([x, y], 0.4)
    directional = dependence.tail_dependence_matrix([x, y], 0.4, normalization="conditional")
    np.testing.assert_allclose(default, joint / np.sqrt(p[:, None] * p[None, :]))
    np.testing.assert_allclose(directional, joint / p[:, None])
    assert directional[0, 1] != directional[1, 0]
    assert dependence.tail_dependence(x, y, 0.4, normalization="conditional") == directional[0, 1]
    levels = dependence.tail_dependence_matrix([x, y], [0.3, 0.4], normalization="conditional")
    np.testing.assert_allclose(levels[1], directional)
    with pytest.raises(ValueError, match="normalization"):
        dependence.tail_dependence(x, y, normalization="unknown")


@pytest.mark.parametrize("theta", [1e-320, 1e-308, 1e-8, 1e-16, 1e-18, 1e-100, 1.0, 1e100, 1e308])
def test_plackett_cdf_against_high_precision_reference(theta):
    points = [(0.8, 0.9), (0.1, 0.2), (0.4, 0.6), (0.3, 0.8), (0.9, 0.99)]
    with localcontext() as context:
        context.prec = 660
        t = Decimal.from_float(theta)
        for u, v in points:
            x, y = Decimal.from_float(u), Decimal.from_float(v)
            s = 1 + (t - 1) * (x + y)
            root = (s * s - 4 * t * (t - 1) * x * y).sqrt()
            expected = float(2 * t * x * y / (s + root))
            assert PlackettCopula(theta).cdf([u, v]) == pytest.approx(expected, rel=3e-14, abs=5e-324)
            assert PairCopula.Plackett(theta).cdf(u, v) == pytest.approx(expected, rel=3e-14, abs=5e-324)


PAIRS = [
    PairCopula.Independence(),
    PairCopula.Gaussian(0.4),
    PairCopula.StudentsT(0.4, 4),
    PairCopula.Clayton(2),
    PairCopula.Gumbel(2),
    PairCopula.Frank(3),
    PairCopula.Joe(2),
    PairCopula.Plackett(2),
    PairCopula.Galambos(2),
    PairCopula.HuslerReiss(0.8),
    PairCopula.ExtremalT(0.4, 4),
    PairCopula.MM1(2, 1.5),
]


@pytest.mark.parametrize("pair", PAIRS, ids=lambda pair: pair.family)
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotated_cdfs_keep_exact_boundaries_and_finite_tiny_tails(pair, rotation):
    pair = PairCopula(pair.family, pair.parameter, rotation, pair.parameter2)
    u = np.array([0, 1, 0.3, 0.3, 1e-20, 1e-20, 0.2])
    v = np.array([0.3, 0.3, 0, 1, 1e-20, 0.2, 1e-20])
    values = host_values(pair.cdf(u, v))
    np.testing.assert_array_equal(values[:4], [0, 0.3, 0, 0.3])
    assert np.all(np.isfinite(values))
    assert np.all(values[4:] >= np.maximum(u[4:] + v[4:] - 1, 0))
    assert np.all(values <= np.minimum(u, v))


@pytest.mark.parametrize("family", ["gumbel", "joe", "galambos", "husler_reiss", "extremal_t", "mm1"])
def test_survival_cdf_matches_upper_tail_coefficient_below_machine_epsilon(family):
    base = next(pair for pair in PAIRS if pair.family == family)
    rotated = PairCopula(family, base.parameter, 180, base.parameter2)
    assert rotated.cdf(1e-20, 1e-20) / 1e-20 == pytest.approx(base.upper_tail_dependence(), rel=3e-13)


def test_survival_clayton_retains_asymptotically_independent_tail_mass():
    pair = PairCopula.Clayton(2, rotation=180)
    assert pair.cdf(1e-20, 1e-20) == pytest.approx(3e-40, rel=2e-13, abs=0)


def test_clayton_tail_endpoint_and_host_quadrature_on_each_backend():
    with pytest.raises(ValueError):
        ClaytonCopula.from_tail_dependence(1)
    assert ClaytonCopula.from_tail_dependence(0).theta == 0
    # The known Spearman rho for theta=1 follows by integrating uv/(u+v-uv).
    expected = 4 * np.pi**2 - 39
    rho = ClaytonCopula(1).spearman_rho()
    assert rho == pytest.approx(expected, abs=2e-7)
    assert ClaytonCopula.from_spearman_rho(rho).theta == pytest.approx(1, abs=2e-7)


@pytest.mark.parametrize("theta", [1e-320, 1e-308, 1e308])
@pytest.mark.parametrize("rotation", [90, 270])
def test_plackett_reflections_do_not_overflow_reciprocal_odds(theta, rotation):
    with localcontext() as context:
        context.prec = 700
        t = 1 / Decimal.from_float(theta)
        for u, v in [(0.8, 0.9), (0.5, 0.5), (1e-20, 0.2), (0.1, 0.2)]:
            x, y = Decimal.from_float(u), Decimal.from_float(v)
            s = 1 + (t - 1) * (x + y)
            root = (s * s - 4 * t * (t - 1) * x * y).sqrt()
            expected = float(2 * t * x * y / (s + root))
            actual = PairCopula.Plackett(theta, rotation=rotation).cdf(u, v)
            assert actual == pytest.approx(expected, rel=3e-14, abs=5e-324)
