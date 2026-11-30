"""Thorough tests of the machinery behind Spearman's rho for the Student's t copula.

``test_student_t_spearman_series.py`` tests the result against the copula's CDF, simulation and
limits. These tests check each building block against an independent reference (high-precision
decimal arithmetic, closed forms, SciPy's confluent hypergeometric function, exact identities),
and the behaviour at edges: invalid degrees of freedom, empty inputs, the limits of the series,
fallbacks, caching, and the public methods that use it.
"""

import itertools
import math
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest
import scipy.integrate
import scipy.special
import scipy.stats

from pal import config
from pal.copulas import ClaytonCopula, GaussianCopula, PairCopula, StudentsTCopula
from pal.copulas import _measures as measures
from pal.copulas._measures import (
    PairSpec,
    _clear_student_t_moments,
    _student_t_moments,
    _student_t_rho,
    pair_measure,
    pair_parameter,
    pair_parameter_matrix,
    student_t_spearman_rho_matrix,
)
from tests._assertions import host_values


@pytest.fixture(autouse=True)
def _reset_config_rng() -> None:
    config.rng = np.random.default_rng(config.seed)


# ---------------------------------------------------------------------------
# exp(d) - 1 - d without cancellation
# ---------------------------------------------------------------------------


def _decimal_expm1_minus_argument(delta: float) -> float:
    # The result is of order delta^2, so enough digits must survive the cancellation with 1 + delta.
    with localcontext() as context:
        context.prec = 80 + (int(-2 * math.log10(abs(delta))) if delta else 0)
        value = Decimal(delta)
        return float(value.exp() - 1 - value)


@pytest.mark.parametrize(
    "delta",
    [
        -40.0,
        -3.0,
        -1.0,
        -0.3,
        -0.25,
        -0.2499999,
        -1e-3,
        -1e-8,
        -1e-150,
        0.0,
        1e-150,
        1e-8,
        1e-3,
        0.2499999,
        0.25,
        0.3,
        1.0,
        5.0,
        30.0,
    ],
)
def test_expm1_minus_argument_is_accurate_across_the_switch_between_series_and_direct_form(delta):
    result = float(measures._expm1_minus_argument(np.array(delta)))
    expected = _decimal_expm1_minus_argument(delta)
    assert result == pytest.approx(expected, rel=1e-13, abs=0)


def test_expm1_minus_argument_keeps_shape_and_overflows_quietly():
    delta = np.linspace(-2, 2, 24).reshape(2, 3, 4)
    assert measures._expm1_minus_argument(delta).shape == (2, 3, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        huge = measures._expm1_minus_argument(np.array([800.0, -800.0]))
    assert np.isinf(huge[0])
    assert huge[1] == pytest.approx(799.0)
    assert measures._expm1_minus_argument(np.array([])).shape == (0,)


# ---------------------------------------------------------------------------
# The grid and Gamma weights
# ---------------------------------------------------------------------------

_SHAPES = [0.25, 0.5, 1.0, 2.5, 9.99, 10.0, 10.01, 100.0, 1e4, 1e8, 5e11]


@pytest.mark.parametrize("shape", _SHAPES)
def test_grid_weights_reproduce_the_moments_of_the_gamma_distribution(shape):
    """E[1] = 1, E[G] = a, E[G^2] = a(a+1) and E[log G] = digamma(a), with G = a exp(offset)."""
    deltas, step = measures._student_t_grid(2 * shape)
    weights = step * np.exp(measures._gamma_log_peak(shape) - shape * measures._expm1_minus_argument(deltas))
    assert weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.sum(weights * np.exp(deltas)) == pytest.approx(1.0, abs=1e-11)
    assert np.sum(weights * np.exp(2 * deltas)) == pytest.approx((shape + 1) / shape, rel=1e-11)
    assert np.sum(weights * (math.log(shape) + deltas)) == pytest.approx(float(scipy.special.digamma(shape)), abs=1e-9)


@pytest.mark.parametrize("shape", [0.25, 1.0, 4.0, 1e3, 1e8])
def test_grid_is_uniform_covers_the_density_and_has_the_documented_step(shape):
    deltas, step = measures._student_t_grid(2 * shape)
    assert step == pytest.approx(min(0.12, 0.35 / math.sqrt(shape)))
    np.testing.assert_allclose(np.diff(deltas), step, rtol=1e-9)
    assert deltas[0] < 0 < deltas[-1]
    # The density has fallen to exp(-50) of its peak at the lower end, and below that at the upper.
    assert measures._gamma_log_density(float(deltas[0]), shape) == pytest.approx(-measures._T_GRID_CUT, abs=1e-6)
    assert measures._gamma_log_density(float(deltas[-1]), shape) <= -measures._T_GRID_CUT + 1e-6
    assert measures._gamma_log_density(float(deltas[-1]) - 2 * step, shape) > -measures._T_GRID_CUT - 1e-6


def test_gamma_log_density_and_edge_gap():
    assert measures._gamma_log_density(0.0, 3.0) == 0.0
    # The log density relative to the peak is concave with a maximum at the peak.
    assert measures._gamma_log_density(0.4, 3.0) < 0
    assert measures._gamma_log_density(-0.4, 3.0) < 0
    for direction in (-1.0, 1.0):
        assert measures._gamma_edge_gap(0.0, direction, 3.0) == measures._T_GRID_CUT
        assert measures._gamma_edge_gap(1e3, direction, 3.0) < 0
        gaps = [measures._gamma_edge_gap(r, direction, 3.0) for r in np.linspace(0, 20, 50)]
        assert np.all(np.diff(gaps) <= 1e-12)


@pytest.mark.parametrize("shape", [10.0, 15.0, 100.0, 1e3])
def test_log_peak_stirling_form_agrees_with_the_direct_formula_where_both_are_accurate(shape):
    direct = shape * math.log(shape) - shape - float(scipy.special.gammaln(shape))
    assert measures._gamma_log_peak(shape) == pytest.approx(direct, abs=1e-10)


def test_log_peak_is_continuous_across_the_switch_from_direct_to_stirling():
    below, above = measures._gamma_log_peak(10 - 1e-9), measures._gamma_log_peak(10 + 1e-9)
    assert above == pytest.approx(below, abs=1e-7)
    assert measures._gamma_log_peak(1.0) == pytest.approx(-1.0)  # 1 ln 1 - 1 - ln Gamma(1)


# ---------------------------------------------------------------------------
# Arcsine coefficients and the number of terms
# ---------------------------------------------------------------------------


def test_arcsin_coefficients_are_central_binomials_over_four_to_the_n_times_two_n_plus_one():
    coefficients = measures._arcsin_coefficients(60)
    for n in range(60):
        assert coefficients[n] == pytest.approx(math.comb(2 * n, n) / (4**n * (2 * n + 1)), rel=1e-12)
    x = 0.5
    assert np.sum(coefficients * x ** (2 * np.arange(60) + 1)) == pytest.approx(math.asin(x), abs=1e-15)


def test_arcsin_coefficients_are_finite_positive_and_decay_at_large_order():
    coefficients = measures._arcsin_coefficients(70_000)
    assert np.all(np.isfinite(coefficients)) and np.all(coefficients > 0)
    assert np.all(np.diff(coefficients[10:]) < 0)
    n = 60_000
    assert coefficients[n] == pytest.approx(1 / (math.sqrt(math.pi * n) * (2 * n + 1)), rel=1e-4)


# ---------------------------------------------------------------------------
# The moment tables
# ---------------------------------------------------------------------------


def _hyperu_moment(dof: float, n: int) -> float:
    """E[(A1 A2)^p] = E[psi_p(G0)^2] with psi_p(g) = g^a Gamma(a + p) U(a + p, a + 1, g) / Gamma(a)."""
    alpha, p = dof / 2, n + 0.5

    def integrand(g: float) -> float:
        psi = (
            g**alpha
            * math.exp(math.lgamma(alpha + p) - math.lgamma(alpha))
            * float(scipy.special.hyperu(alpha + p, alpha + 1, g))
        )
        return math.exp((alpha - 1) * math.log(g) - g - math.lgamma(alpha)) * psi**2

    total = 0.0
    for lower, upper in ((0.0, 1e-3), (1e-3, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 80.0)):
        total += scipy.integrate.quad(integrand, lower, upper, epsabs=1e-13, epsrel=1e-11, limit=200)[0]
    return total


@pytest.mark.parametrize("dof", [0.9, 3.3, 7.3, 11.7])
def test_moments_match_the_confluent_hypergeometric_closed_form(dof):
    """An independent route: psi_p(g) in terms of Tricomi's U, integrated against the Gamma density.

    SciPy's hyperu is not defined for an integer second argument, which is the case for even
    degrees of freedom, so those are checked by direct integration below.
    """
    moments = _student_t_moments(dof, 25)
    for n in (0, 1, 2, 5, 12, 24):
        assert moments[n] == pytest.approx(_hyperu_moment(dof, n), rel=1e-7)


def _nested_quadrature_moment(dof: float, n: int) -> float:
    """E[(A1 A2)^p] by integrating psi_p(g) = E[(G/(G + g))^p] directly, with no special functions."""
    alpha, p = dof / 2, n + 0.5
    log_norm = math.lgamma(alpha)

    def psi(g: float) -> float:
        def inner(x: float) -> float:
            return math.exp(p * (math.log(x) - math.log(x + g)) + (alpha - 1) * math.log(x) - x - log_norm)

        edges = (0.0, min(g, 1.0), 1.0 + g, 30.0 + 8 * g, 200.0 + 40 * g)
        return sum(
            scipy.integrate.quad(inner, lo, hi, epsabs=1e-13, epsrel=1e-11, limit=200)[0]
            for lo, hi in zip(edges, edges[1:], strict=False)
            if hi > lo
        )

    def outer(g: float) -> float:
        return math.exp((alpha - 1) * math.log(g) - g - log_norm) * psi(g) ** 2

    breaks = (0.0, 1e-2, 0.3, 2.0, 12.0, 60.0)
    return sum(
        scipy.integrate.quad(outer, lo, hi, epsabs=1e-12, epsrel=1e-9, limit=100)[0]
        for lo, hi in zip(breaks, breaks[1:], strict=False)
    )


@pytest.mark.parametrize("dof", [2.0, 4.0])
def test_moments_match_direct_integration_for_even_degrees_of_freedom(dof):
    moments = _student_t_moments(dof, 4)
    for n in (0, 2):
        assert moments[n] == pytest.approx(_nested_quadrature_moment(dof, n), rel=1e-6)


@pytest.mark.parametrize("n", [0, 1, 3, 10])
def test_moments_for_very_many_degrees_of_freedom_are_those_of_one_half(n):
    moments = _student_t_moments(1e9, 12)
    assert moments[n] == pytest.approx(0.5 ** (2 * n + 1), rel=1e-6)


def test_moments_give_perfect_rank_correlation_at_correlation_one():
    """E[arcsin T] = pi / 6 for every nu, so the series sums to one at rho = 1."""
    dof = 4.0
    count = 1 << 16
    moments = _student_t_moments(dof, count)
    total = 6 / math.pi * np.sum(measures._arcsin_coefficients(count) * moments)
    assert total == pytest.approx(1.0, abs=1e-11)


def test_moments_are_positive_decreasing_and_below_one_half_to_the_power_of_nothing():
    for dof in (0.6, 3.0, 25.0):
        moments = _student_t_moments(dof, 200)
        assert np.all(moments > 0) and np.all(moments < 1)
        assert np.all(np.diff(moments) < 0)


def test_extension_in_batches_gives_the_same_moments_as_one_pass(monkeypatch):
    _clear_student_t_moments()
    single = np.array(_student_t_moments(6.0, 300))
    _clear_student_t_moments()
    monkeypatch.setattr(measures, "_T_BATCH_ELEMENTS", 1)  # one moment per batch
    one_by_one = np.array(_student_t_moments(6.0, 300))
    np.testing.assert_allclose(one_by_one, single, rtol=1e-12, atol=0)
    _clear_student_t_moments()
    monkeypatch.setattr(measures, "_T_BATCH_ELEMENTS", 10_000)
    partial = np.array(_student_t_moments(6.0, 37))
    extended = np.array(_student_t_moments(6.0, 300))
    np.testing.assert_array_equal(extended[:37], partial)
    np.testing.assert_allclose(extended, single, rtol=1e-12, atol=0)


def test_new_moment_table_describes_the_grid():
    table = measures._new_moment_table(5.0)
    assert table.lags.shape == (2 * table.size - 1,)
    assert table.length >= 3 * table.size - 2
    assert table.weights.shape == (table.size,)
    assert table.weights.sum() == pytest.approx(1.0, abs=1e-12)
    assert table.moments.shape == (0,)
    assert np.all(table.lags > 0)
    # The grid grows like 1 / dof, which is why few degrees of freedom use another method.
    assert measures._new_moment_table(0.4).size > 2 * measures._new_moment_table(0.8).size * 0.9


def test_moment_cache_is_least_recently_used():
    _clear_student_t_moments()
    kept = measures._T_TABLES_KEPT
    base = 3.0
    for i in range(kept):
        _student_t_moments(base + i, 4)
    assert len(measures._MOMENT_TABLES) == kept
    _student_t_moments(base, 4)  # use the oldest again, so it is now the newest
    _student_t_moments(base + kept, 4)  # evicts the least recently used, which is base + 1
    assert base in measures._MOMENT_TABLES
    assert base + 1 not in measures._MOMENT_TABLES
    assert list(measures._MOMENT_TABLES)[-1] == base + kept
    _clear_student_t_moments()
    # Few degrees of freedom have no grid table, so they never enter this cache.
    assert _student_t_moments(0.01, 5).shape == (5,)
    assert 0.01 not in measures._MOMENT_TABLES


def test_moment_request_returns_a_prefix_and_handles_a_count_of_zero():
    _clear_student_t_moments()
    long = np.array(_student_t_moments(3.5, 90))
    short = _student_t_moments(3.5, 20)
    np.testing.assert_array_equal(short, long[:20])
    empty = _student_t_moments(3.5, 0)
    assert empty.shape == (0,)


# ---------------------------------------------------------------------------
# Series values and slopes over arrays
# ---------------------------------------------------------------------------


def test_rho_array_shapes_branches_and_exact_values():
    dof = 5.0
    assert measures._student_t_rho_array(np.array(0.4), dof).shape == ()
    assert float(measures._student_t_rho_array(np.array(0.4), dof)) == pytest.approx(
        _student_t_rho(0.4, dof), abs=1e-15
    )
    assert measures._student_t_rho_array(np.array([]), dof).shape == (0,)
    assert measures._student_t_rho_array(np.zeros((2, 3, 2)), dof).shape == (2, 3, 2)
    assert np.all(measures._student_t_rho_array(np.zeros(4), dof) == 0)
    np.testing.assert_array_equal(measures._student_t_rho_array(np.array([-1.0, 1.0]), dof), [-1.0, 1.0])
    # Spearman's rho is odd in the correlation, exactly.
    rho = np.linspace(0.01, 0.99, 17)
    np.testing.assert_array_equal(measures._student_t_rho_array(-rho, dof), -measures._student_t_rho_array(rho, dof))
    # Beyond the dof limit it is the Gaussian formula.
    np.testing.assert_allclose(
        measures._student_t_rho_array(np.array([-0.6, 0.3]), 1e13),
        6 / math.pi * np.arcsin(np.array([-0.6, 0.3]) / 2),
        atol=1e-15,
    )
    # Few degrees of freedom: close to Kendall's tau, which is the limit, and below Spearman's rho of larger ones.
    value = measures._student_t_rho_array(np.array([0.3]), 0.01)
    assert value[0] == pytest.approx(2 / math.pi * math.asin(0.3), abs=2e-3)
    assert value[0] < measures._student_t_rho_array(np.array([0.3]), 1.0)[0]


# ---------------------------------------------------------------------------
# Inversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dof", [0.3, 0.5])
def test_inversion_is_safeguarded_for_very_heavy_tails_where_the_starting_guess_is_poor(dof):
    values = np.array([0.1, 0.5, 0.8, 0.95])
    correlations = measures._student_t_correlations_from_rho(values, dof)
    assert np.all(np.diff(correlations) > 0)
    assert np.all((correlations > 0) & (correlations < 1))
    np.testing.assert_allclose([_student_t_rho(float(r), dof) for r in correlations], values, atol=1e-12)


def test_inversion_exact_values_signs_and_shapes():
    dof = 6.0
    result = measures._student_t_correlations_from_rho(np.array([[0.0, 1.0], [-1.0, -0.0]]), dof)
    np.testing.assert_array_equal(result, [[0.0, 1.0], [-1.0, 0.0]])
    assert measures._student_t_correlations_from_rho(np.array([]), dof).shape == (0,)
    assert measures._student_t_correlations_from_rho(np.array([0.3, -0.3]), dof).shape == (2,)
    values = np.linspace(0.02, 0.97, 25)
    positive = measures._student_t_correlations_from_rho(values, dof)
    negative = measures._student_t_correlations_from_rho(-values, dof)
    np.testing.assert_array_equal(negative, -positive)
    assert np.all(np.diff(positive) > 0)


def test_inversion_to_the_gaussian_formula_beyond_the_dof_limit():
    values = np.array([-0.9, 0.0, 0.4, 1.0])
    result = measures._student_t_correlations_from_rho(values, np.inf)
    np.testing.assert_allclose(result[:3], 2 * np.sin(np.pi * values[:3] / 6), atol=1e-15)
    assert result[3] == 1.0


@pytest.mark.parametrize("dof", [0.7, 1.0, 2.5, 6.0, 20.0, 80.0, 250.0])
def test_inversion_round_trips_for_random_rank_correlations(dof):
    rng = np.random.default_rng(int(dof * 10))
    values = np.concatenate([rng.uniform(-0.99, 0.99, size=25), [0.0, 1e-9, -1e-9, 0.9, -0.97]])
    correlations = measures._student_t_correlations_from_rho(values, dof)
    forward = measures._student_t_rho_array(correlations, dof)
    np.testing.assert_allclose(forward, values, atol=1e-12)
    assert np.all(np.abs(correlations) < 1)
    # Heavier tails lower rho_S for a given correlation, so the correlation is at least the Gaussian one.
    gaussian = 2 * np.sin(np.pi * values / 6)
    assert np.all(np.abs(correlations) >= np.abs(gaussian) - 1e-12)


# ---------------------------------------------------------------------------
# Degrees of freedom
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dof", [0.0, -1.0, -1e-9, float("nan")])
def test_invalid_degrees_of_freedom_raise_a_clear_error_in_every_entry_point(dof):
    matrix = np.array([[1.0, 0.5], [0.5, 1.0]])
    for call in (
        lambda: _student_t_rho(0.5, dof),
        lambda: measures._student_t_rho_array(np.array([0.5]), dof),
        lambda: measures._student_t_correlations_from_rho(np.array([0.5]), dof),
        lambda: _student_t_moments(dof, 3),
        lambda: pair_parameter("spearman_rho", 0.5, "students_t", dof),
        lambda: pair_parameter_matrix("spearman_rho", matrix, "students_t", dof, diagonal=1.0),
        lambda: pair_measure("spearman_rho", PairSpec("students_t", 0.5, dof)),
        lambda: student_t_spearman_rho_matrix(matrix, dof),
        lambda: StudentsTCopula.from_spearman_rho_matrix(matrix, dof),
    ):
        with pytest.raises(ValueError, match="degrees of freedom must be positive"):
            call()


def test_infinite_degrees_of_freedom_are_the_gaussian_copula():
    assert _student_t_rho(0.6, math.inf) == 6 / math.pi * math.asin(0.3)
    assert pair_parameter("spearman_rho", 0.5, "students_t", math.inf) == pytest.approx(2 * math.sin(math.pi * 0.5 / 6))


def test_dof_limit_is_continuous():
    below, above = _student_t_rho(0.7, 1e12), _student_t_rho(0.7, 1.0000001e12)
    assert abs(above - below) < 1e-10
    assert _student_t_rho(0.7, 1e11) == pytest.approx(6 / math.pi * math.asin(0.35), abs=1e-9)


@pytest.mark.parametrize("dof", [1e5, 1e8, 1e11])
def test_very_large_degrees_of_freedom_are_stable_and_converge_to_the_gaussian_value(dof):
    """The shortfall from the Gaussian value is first order in 1 / dof with a fixed coefficient."""
    gap = 6 / math.pi * math.asin(0.35) - _student_t_rho(0.7, dof)
    assert gap > 0
    # At 1e11 the gap is 5e-13, a few thousand units of rounding in the value, so allow 1%.
    assert gap * dof == pytest.approx(0.05185, rel=1e-2)


# ---------------------------------------------------------------------------
# Matrices
# ---------------------------------------------------------------------------


def test_matrix_functions_validate_their_arguments():
    good = np.array([[1.0, 0.4], [0.4, 1.0]])
    with pytest.raises(ValueError, match="square"):
        pair_parameter_matrix("spearman_rho", np.ones((2, 3)), "students_t", 4.0, diagonal=1.0)
    with pytest.raises(ValueError, match="symmetric"):
        pair_parameter_matrix("spearman_rho", np.array([[1.0, 0.4], [0.3, 1.0]]), "students_t", 4.0, diagonal=1.0)
    with pytest.raises(ValueError, match="square"):
        student_t_spearman_rho_matrix(np.ones((2, 3)), 4.0)
    with pytest.raises(ValueError, match="square"):
        student_t_spearman_rho_matrix(np.ones(4), 4.0)
    with pytest.raises(ValueError, match="requires its second parameter"):
        pair_parameter_matrix("spearman_rho", good, "students_t", None, diagonal=1.0)
    for bad in (1.0000001, -1.5, float("nan"), float("inf")):
        broken = good.copy()
        broken[0, 1] = broken[1, 0] = bad
        with pytest.raises(ValueError):
            pair_parameter_matrix("spearman_rho", broken, "students_t", 4.0, diagonal=1.0)


@pytest.mark.parametrize("size", [0, 1, 2])
def test_matrix_functions_handle_tiny_matrices(size):
    matrix = np.eye(size) + 0.3 * (1 - np.eye(size))
    converted = pair_parameter_matrix("spearman_rho", matrix, "students_t", 4.0, diagonal=1.0)
    assert converted.shape == (size, size)
    back = student_t_spearman_rho_matrix(converted, 4.0)
    np.testing.assert_allclose(back, matrix, atol=1e-13)
    np.testing.assert_array_equal(np.diag(converted), np.ones(size))


def test_matrix_diagonal_argument_and_vectorised_results_match_per_pair_inversion():
    rng = np.random.default_rng(8)
    size = 9
    values = rng.uniform(-0.95, 0.97, size=(size, size))
    values = (values + values.T) / 2
    converted = pair_parameter_matrix("spearman_rho", values, "students_t", 3.0, diagonal=0.0)
    np.testing.assert_array_equal(np.diag(converted), 0.0)
    for i, j in itertools.combinations(range(size), 2):
        assert converted[i, j] == converted[j, i]
        assert converted[i, j] == pytest.approx(
            pair_parameter("spearman_rho", float(values[i, j]), "students_t", 3.0), abs=1e-13
        )


def test_other_measures_and_families_still_use_the_pairwise_paths():
    tau = np.array([[1.0, 0.3, -0.2], [0.3, 1.0, 0.5], [-0.2, 0.5, 1.0]])
    np.testing.assert_allclose(
        pair_parameter_matrix("kendall_tau", tau, "students_t", 4.0, diagonal=1.0)[np.tril_indices(3, -1)],
        np.sin(np.pi * tau[np.tril_indices(3, -1)] / 2),
    )
    gaussian = pair_parameter_matrix("spearman_rho", tau, "gaussian", diagonal=1.0)
    np.testing.assert_allclose(gaussian[np.tril_indices(3, -1)], 2 * np.sin(np.pi * tau[np.tril_indices(3, -1)] / 6))


# ---------------------------------------------------------------------------
# The public methods
# ---------------------------------------------------------------------------


def _correlation(size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(size, 2))
    matrix = factors @ factors.T + np.eye(size)
    scale = np.sqrt(np.diag(matrix))
    correlation = matrix / np.outer(scale, scale)
    np.fill_diagonal(correlation, 1.0)
    return np.clip(correlation, -1.0, 1.0)


def test_spearman_rho_of_the_copula_uses_the_series_for_every_pair_and_dimension():
    correlation = _correlation(5, 4)
    copula = StudentsTCopula(correlation, 3.5)
    matrix = copula.spearman_rho_matrix()
    for i, j in itertools.combinations(range(5), 2):
        assert copula.spearman_rho(i, j) == _student_t_rho(float(correlation[i, j]), 3.5)
        assert matrix[i, j] == matrix[j, i]
        assert matrix[i, j] == pytest.approx(copula.spearman_rho(i, j), abs=1e-15)
    np.testing.assert_array_equal(np.diag(matrix), 1.0)
    # The measure of a pair is the same as that of a bivariate copula with that correlation.
    pair = StudentsTCopula([[1.0, correlation[0, 3]], [correlation[0, 3], 1.0]], 3.5)
    assert pair.spearman_rho() == copula.spearman_rho(0, 3)
    for index in ((0, 0), (0, 5), (-1, 1)):
        with pytest.raises(ValueError):
            copula.spearman_rho(*index)


def test_copula_matrix_method_uses_the_vectorised_evaluation_only_for_spearman_rho(monkeypatch):
    from pal.copulas import elliptical

    calls = []
    original = elliptical.student_t_spearman_rho_matrix

    def spy(correlation_matrix, dof):
        calls.append(dof)
        return original(correlation_matrix, dof)

    monkeypatch.setattr(elliptical, "student_t_spearman_rho_matrix", spy)
    copula = StudentsTCopula(_correlation(4, 3), 6.0)
    copula.spearman_rho_matrix()
    assert calls == [6.0]
    copula.kendall_tau_matrix()
    copula.lower_tail_dependence_matrix()
    assert calls == [6.0]


def test_matrix_methods_for_other_measures_are_unchanged_by_the_spearman_override():
    correlation = _correlation(4, 9)
    dof = 4.0
    copula = StudentsTCopula(correlation, dof)
    off = ~np.eye(4, dtype=bool)
    np.testing.assert_allclose(
        copula.kendall_tau_matrix()[off], (2 / math.pi * np.arcsin(correlation))[off], atol=1e-14
    )
    np.testing.assert_allclose(
        copula.blomqvist_beta_matrix()[off], (2 / math.pi * np.arcsin(correlation))[off], atol=1e-14
    )
    expected_tail = 2 * scipy.stats.t.cdf(-np.sqrt((dof + 1) * (1 - correlation) / (1 + correlation)), dof + 1)
    np.testing.assert_allclose(copula.lower_tail_dependence_matrix()[off], expected_tail[off], atol=1e-12)
    np.testing.assert_allclose(copula.upper_tail_dependence_matrix()[off], expected_tail[off], atol=1e-12)


def test_pair_copula_rotations_reverse_or_keep_spearman_rho():
    base = PairCopula.StudentsT(0.55, 4.0).spearman_rho()
    assert base == _student_t_rho(0.55, 4.0)
    assert PairCopula.StudentsT(0.55, 4.0, rotation=180).spearman_rho() == pytest.approx(base, abs=1e-15)
    assert PairCopula.StudentsT(0.55, 4.0, rotation=90).spearman_rho() == pytest.approx(-base, abs=1e-15)
    assert PairCopula.StudentsT(0.55, 4.0, rotation=270).spearman_rho() == pytest.approx(-base, abs=1e-15)
    assert PairCopula.StudentsT(-0.3, 4.0).spearman_rho() == pytest.approx(-_student_t_rho(0.3, 4.0), abs=1e-15)


def test_from_spearman_rho_matrix_validates_its_inputs_and_passes_the_repair_options():
    rank = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.4], [0.2, 0.4, 1.0]])
    with pytest.raises(ValueError, match="symmetric"):
        StudentsTCopula.from_spearman_rho_matrix(np.array([[1.0, 0.5], [0.4, 1.0]]), 4.0)
    with pytest.raises(ValueError, match="square"):
        StudentsTCopula.from_spearman_rho_matrix(np.ones((2, 3)), 4.0)
    with pytest.raises(ValueError):
        StudentsTCopula.from_spearman_rho_matrix(np.array([[1.0, 1.4], [1.4, 1.0]]), 4.0)
    copula = StudentsTCopula.from_spearman_rho_matrix(rank, 4.0, repair="none")
    assert copula.dof == 4.0
    np.testing.assert_allclose(copula.spearman_rho_matrix(), rank, atol=1e-12)
    # A matrix of perfect rank correlation is correlation one, the singular limit.
    ones = np.ones((2, 2))
    assert np.all(pair_parameter_matrix("spearman_rho", ones, "students_t", 4.0, diagonal=1.0) == 1.0)


def test_from_spearman_rho_matrix_with_many_degrees_of_freedom_is_the_gaussian_conversion():
    rank = np.array([[1.0, 0.5, 0.2, -0.3], [0.5, 1.0, 0.4, 0.0], [0.2, 0.4, 1.0, 0.6], [-0.3, 0.0, 0.6, 1.0]])
    student = StudentsTCopula.from_spearman_rho_matrix(rank, 1e7, repair="none")
    gaussian = GaussianCopula.from_spearman_rho_matrix(rank, repair="none")
    np.testing.assert_allclose(student.correlation_matrix, gaussian.correlation_matrix, atol=2e-5)


def test_documented_example_runs():
    rho = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
    student = StudentsTCopula.from_spearman_rho_matrix(rho, dof=5)
    np.testing.assert_allclose(student.spearman_rho_matrix(), rho, atol=1e-12)
    # The same correlations are not those of the Kendall's tau conversion.
    assert student.correlation_matrix[0, 1] != pytest.approx(math.sin(math.pi * 0.5 / 2), abs=1e-3)


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dof", [3.0, 12.0])
def test_simulated_rank_correlations_match_the_targets_used_to_build_the_copula(dof):
    """Choose the copula from target rank correlations, simulate it, and measure them back."""
    target = np.array(
        [
            [1.0, 0.85, 0.5, -0.4],
            [0.85, 1.0, 0.45, -0.3],
            [0.5, 0.45, 1.0, -0.2],
            [-0.4, -0.3, -0.2, 1.0],
        ]
    )
    copula = StudentsTCopula.from_spearman_rho_matrix(target, dof, repair="none")
    sample = copula.generate(300_000)
    columns = [host_values(sample[i]) for i in range(4)]
    measured = scipy.stats.spearmanr(np.column_stack(columns))[0]
    np.testing.assert_allclose(measured, target, atol=5e-3)


def test_series_agrees_with_the_copula_cdf_integrated_directly():
    """Spearman's rho is 12 * integral of C - 3, evaluated here with the public cdf on a fine grid."""
    dof, rho = 5.0, 0.6
    copula = StudentsTCopula([[1.0, rho], [rho, 1.0]], dof)
    nodes, weights = np.polynomial.legendre.leggauss(80)
    nodes, weights = (nodes + 1) / 2, weights / 2
    u, v = np.meshgrid(nodes, nodes, indexing="ij")
    points = np.column_stack([u.ravel(), v.ravel()])
    values = np.asarray(host_values(copula.cdf(points))).reshape(80, 80)
    integral = 12 * np.einsum("i,j,ij->", weights, weights, values) - 3
    assert _student_t_rho(rho, dof) == pytest.approx(float(integral), abs=1e-5)


def test_rank_correlation_at_a_given_kendall_tau_rises_with_the_degrees_of_freedom_towards_the_gaussian():
    """The families share Kendall's tau, so the correlation is the same, and Spearman's rho differs."""
    rho = math.sin(math.pi * 0.5 / 2)
    gaussian = 6 / math.pi * math.asin(rho / 2)
    values = [_student_t_rho(rho, dof) for dof in (1.0, 3.0, 10.0, 100.0)]
    assert values == sorted(values)
    assert values[-1] < gaussian
    assert ClaytonCopula.from_kendall_tau(0.5).spearman_rho() != pytest.approx(values[0], abs=1e-3)
