"""The exact expansion of Spearman's rho of the Student's t copula for correlations near one.

With B ~ Beta(a, a) and S ~ Beta(2a, a) independent and a = nu / 2, the variable T in
rho_S = (6 / pi) E[arcsin(rho T)] satisfies T^2 = B (1 - S) / (1 - S B). Then
Q = 1 / T^2 - 1 = V / C with V = (1 - B) / B and C = 1 - S independent, and expanding in
w = 1 - rho^2 gives two power series in w with closed-form coefficients: one in integer powers
and one in powers w^(a - 1/2). The checks here use integration over the two Beta variables, the
Gauss hypergeometric function, and the power series in the correlation as independent references.
"""

import functools
import math
import time
import warnings

import numpy as np
import pytest
import scipy.integrate
import scipy.special

from pal.copulas import _measures as measures
from pal.copulas._measures import (
    _clear_student_t_moments,
    _student_t_moments,
    _student_t_rho,
    pair_parameter,
    pair_parameter_matrix,
    student_t_spearman_rho_matrix,
)
from tests._reference_cache import reference_value, stored_float_reference
from tests._student_t_reference import student_t_rho_quadrature

SIX_OVER_PI = 6 / math.pi


def _beta_expectation(dof: float, function) -> float:
    """E[function(B, S)] for B ~ Beta(a, a) and S ~ Beta(2a, a), by nested adaptive quadrature."""
    a = dof / 2
    log_norm_b = float(scipy.special.betaln(a, a))
    log_norm_s = float(scipy.special.betaln(2 * a, a))

    def integrand(s: float, b: float) -> float:
        density = math.exp((a - 1) * (math.log(b) + math.log1p(-b)) - log_norm_b)
        density *= math.exp((2 * a - 1) * math.log(s) + (a - 1) * math.log1p(-s) - log_norm_s)
        return density * function(b, s)

    value, _ = scipy.integrate.dblquad(integrand, 0.0, 1.0, 0.0, 1.0, epsabs=1e-12, epsrel=1e-10)
    return value


def _t_of(b: float, s: float) -> float:
    return math.sqrt(b * (1 - s) / (1 - s * b))


# ---------------------------------------------------------------------------
# The two-Beta representation itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dof", [2.5, 4.0, 7.0])
def test_two_independent_betas_give_the_moments_of_the_gamma_construction(dof):
    """E[T^(2n+1)] by integrating over the two Betas equals the moments computed from three Gamma variables."""
    moments = _student_t_moments(dof, 6)
    for n in (0, 1, 3):
        power = 2 * n + 1
        expected = reference_value(
            "two-beta-moment",
            (dof, power),
            lambda power=power: _beta_expectation(dof, lambda b, s: _t_of(b, s) ** power),
        )
        assert expected == pytest.approx(moments[n], rel=1e-7)


def test_the_arcsine_of_t_has_mean_pi_over_six_under_the_two_beta_representation():
    """The identity that makes rho_S = 1 at correlation one, checked on the independent representation."""
    value = reference_value(
        "two-beta-arcsine", (3.3,), lambda: _beta_expectation(3.3, lambda b, s: math.asin(_t_of(b, s)))
    )
    assert value == pytest.approx(math.pi / 6, abs=1e-8)


@pytest.mark.parametrize("dof", [2.5, 4.5, 7.7])
@pytest.mark.parametrize("rho", [0.85, 0.95])
def test_expansion_agrees_with_direct_integration_over_the_two_betas(dof, rho):
    """1 - rho_S = (6 / pi) E[arcsin T - arcsin(rho T)], integrated over B and S."""
    direct = SIX_OVER_PI * reference_value(
        "two-beta-expansion",
        (dof, rho),
        lambda: _beta_expectation(dof, lambda b, s: math.asin(_t_of(b, s)) - math.asin(rho * _t_of(b, s))),
    )
    w = np.array([(1 - rho) * (1 + rho)])
    one_minus, _ = measures._student_t_expansion(dof, w)
    assert one_minus[0] == pytest.approx(direct, abs=2e-9)


@pytest.mark.parametrize("dof", [2.7, 4.0, 7.3])
@pytest.mark.parametrize("w", [1e-4, 0.01, 0.1, 0.36])
def test_expansion_slope_matches_the_gauss_hypergeometric_closed_form(dof, w):
    """The slope of rho_S in rho is (6/pi) E_C[sqrt(C) J(w C)], with J(x) = K 2F1(1/2, a + 1/2; 2a + 1/2; 1 - x)."""
    a = dof / 2
    log_k = scipy.special.betaln(a, a + 0.5) - scipy.special.betaln(a, a)
    log_density_norm = scipy.special.betaln(a, 2 * a)

    def integrand(c: float) -> float:
        j = math.exp(log_k) * float(scipy.special.hyp2f1(0.5, a + 0.5, 2 * a + 0.5, 1 - w * c))
        density = math.exp((a - 1) * math.log(c) + (2 * a - 1) * math.log1p(-c) - log_density_norm)
        return math.sqrt(c) * j * density

    pieces = (0.0, 1e-6, 1e-3, 0.1, 0.5, 0.9, 1.0)
    expected = reference_value(
        "two-beta-slope",
        (dof, w),
        lambda: (
            SIX_OVER_PI
            * sum(
                scipy.integrate.quad(integrand, lo, hi, epsabs=1e-14, epsrel=1e-12, limit=200)[0]
                for lo, hi in zip(pieces, pieces[1:], strict=False)
            )
        ),
    )
    _, slope = measures._student_t_expansion(dof, np.array([w]))
    assert slope[0] == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------------------
# Agreement with the power series
# ---------------------------------------------------------------------------


def _series_one_minus(dof: float, rho: np.ndarray) -> np.ndarray:
    return 1 - measures._student_t_series_arrays(rho, dof, slope=False)[0]


@pytest.mark.parametrize("dof", [0.6, 0.9, 1.5, 2.0, 2.5, 3.7, 6.5, 12.5, 40.5, 99.5])
def test_expansion_matches_the_power_series_across_degrees_of_freedom_and_correlations(dof):
    rho = np.array([0.801, 0.85, 0.9, 0.95, 0.99] + ([0.999] if dof >= 6 else []))
    w = (1 - rho) * (1 + rho)
    one_minus, _ = measures._student_t_expansion(dof, w)
    np.testing.assert_allclose(one_minus, _series_one_minus(dof, rho), atol=5e-13, rtol=0)


@pytest.mark.parametrize("dof", [1.0, 3.0, 5.0, 7.0, 9.0, 25.0, 99.0])
def test_exactly_odd_degrees_of_freedom_are_interpolated_to_the_series_value(dof):
    """At an odd integer the two parts of the expansion each diverge and combine into a logarithm."""
    rho = np.array([0.81, 0.9, 0.97, 0.99])
    w = (1 - rho) * (1 + rho)
    one_minus, slope = measures._student_t_expansion(dof, w)
    assert np.all(np.isfinite(one_minus)) and np.all(np.isfinite(slope))
    np.testing.assert_allclose(one_minus, _series_one_minus(dof, rho), atol=1e-12, rtol=0)
    series = measures._student_t_series_arrays(rho, dof, slope=True)
    np.testing.assert_allclose(slope, series[1], rtol=0, atol=2e-11)


@pytest.mark.parametrize("offset", [1e-9, -1e-6, 1e-3, -0.0105, 0.0199, -0.0201, 0.03, -0.05])
@pytest.mark.parametrize("odd", [3.0, 9.0])
def test_degrees_of_freedom_near_an_odd_integer_are_accurate_on_both_sides_of_the_interpolation_region(odd, offset):
    dof = odd + offset
    rho = np.array([0.82, 0.95, 0.995])
    w = (1 - rho) * (1 + rho)
    one_minus, _ = measures._student_t_expansion(dof, w)
    np.testing.assert_allclose(one_minus, _series_one_minus(dof, rho), atol=1e-12, rtol=0)


def test_value_is_continuous_and_smooth_across_an_odd_integer():
    w = np.array([0.1])
    dofs = np.linspace(2.9, 3.1, 81)
    values = np.array([float(measures._student_t_expansion(float(d), w)[0][0]) for d in dofs])
    # A smooth function has small fourth differences; a cancellation error or a seam would not.
    assert np.max(np.abs(np.diff(values, 4))) < 1e-10
    assert np.all(np.diff(values) < 0)  # 1 - rho_S falls as the tails lighten


def test_lagrange_weights_interpolate_polynomials_exactly_and_are_nodal():
    nodes = [0.9, 0.95, 1.01, 1.03, 1.07]
    weights = measures._lagrange_weights(1.0, nodes)
    assert weights.sum() == pytest.approx(1.0, abs=1e-14)
    for degree in range(len(nodes)):
        assert weights @ np.array(nodes) ** degree == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(measures._lagrange_weights(1.03, nodes), [0, 0, 0, 1, 0], atol=1e-14)


def test_expansion_region_boundaries_are_continuous():
    """At the start of the expansion and at its largest degrees of freedom the two methods agree."""
    for dof in (2.0, 7.3, 60.0):
        below, above = (
            _student_t_rho(measures._T_EXPANSION_START - 1e-12, dof),
            _student_t_rho(measures._T_EXPANSION_START + 1e-12, dof),
        )
        assert abs(above - below) < 3e-12
    for rho in (0.81, 0.95, 0.999):
        expansion = _student_t_rho(rho, measures._T_EXPANSION_MAX_DOF)
        series = _student_t_rho(rho, measures._T_EXPANSION_MAX_DOF * (1 + 1e-9))
        assert abs(expansion - series) < 3e-12


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------


def test_expansion_table_leading_coefficients_and_caching():
    shape = 2.0
    table = measures._expansion_table(shape)
    assert table is measures._expansion_table(shape)  # cached
    assert table.exponent == shape - 0.5
    count = max(
        measures._T_EXPANSION_MIN_TERMS,
        int(measures._T_EXPANSION_TERMS_PER_SHAPE * shape) + measures._T_EXPANSION_MIN_TERMS,
    )
    for array in (table.regular, table.singular, table.regular_slope, table.singular_slope):
        assert array.shape == (count,) and np.all(np.isfinite(array))
    # Near perfect dependence 1 - rho_S ~ (6/pi) E[Q^(-1/2)] (1 - rho), the first slope coefficient.
    for gap in (1e-8, 1e-10):
        rho = 1 - gap
        assert (1 - _student_t_rho(rho, 2 * shape)) / gap == pytest.approx(table.regular_slope[0], rel=1e-3)
    expected = SIX_OVER_PI * reference_value(
        "two-beta-leading-slope",
        (shape,),
        lambda: _beta_expectation(2 * shape, lambda b, s: math.sqrt(b * (1 - s) / (1 - b))),
    )
    assert table.regular_slope[0] == pytest.approx(expected, rel=1e-7)
    assert measures._expansion_table(3.0) is not table


def test_expansion_terms_grow_with_the_shape_but_coefficients_stay_finite():
    for shape in (0.03, 0.5, 5.0, 50.0):
        table = measures._expansion_table(shape + 0.123)
        assert np.all(np.isfinite(table.regular)) and np.all(np.isfinite(table.singular))
    assert len(measures._expansion_table(50.123).regular) > len(measures._expansion_table(5.123).regular)


# ---------------------------------------------------------------------------
# Adaptive truncation of the power series
# ---------------------------------------------------------------------------


def test_series_terms_follow_the_decay_of_the_coefficients():
    rho = np.array([0.0, 0.5, 0.8, 0.95, 0.999])
    slow, fast = measures._student_t_series_terms(rho, 2.0), measures._student_t_series_terms(rho, 1000.0)
    for tiers in (slow, fast):
        assert np.all(tiers >= measures._T_SERIES_MIN_TERMS) and np.all(tiers <= measures._T_SERIES_MAX_TERMS)
        assert np.all(tiers & (tiers - 1) == 0)  # powers of two
        assert np.all(np.diff(tiers) >= 0)
    assert slow[-1] > fast[-1]  # heavy tails need far more terms at large correlations
    assert fast[-1] <= 1024
    # Heavy tails, which the exact small-dof moments cover, need the most terms of all.
    assert measures._student_t_series_terms(rho, 0.01)[-1] >= slow[-1]
    assert measures._student_t_series_terms(np.array([]), 4.0).shape == (0,)


@pytest.mark.parametrize(("dof", "rho"), [(3.0, 0.7), (2.0, 0.8), (150.0, 0.9999), (500.0, 0.999999), (101.0, 0.99)])
def test_truncated_series_has_converged(dof, rho):
    """Taking four times as many terms as the bound asks for changes the value by less than rounding."""
    magnitude = np.array([rho])
    tiers = measures._student_t_series_terms(magnitude, dof)
    tier = int(tiers[0])
    longer = 4 * tier
    moments = _student_t_moments(dof, longer)
    terms = SIX_OVER_PI * measures._arcsin_coefficients(longer) * moments * rho ** (2 * np.arange(longer) + 1)
    assert terms[:tier].sum() == pytest.approx(terms.sum(), abs=3e-15)
    value = measures._student_t_series_arrays(magnitude, dof, slope=False)
    assert value[0][0] == pytest.approx(terms.sum(), abs=3e-15)


def test_series_slope_is_the_derivative_in_every_region():
    for dof in (1.2, 5.0, 60.0, 150.0):
        rho = np.array([0.05, 0.4, 0.79, 0.81, 0.9, 0.99])
        result = measures._student_t_values(rho, dof, slope=True)
        value, slope = result
        step = 1e-7
        up = measures._student_t_values(rho + step, dof, slope=False)
        down = measures._student_t_values(rho - step, dof, slope=False)
        assert down is not None
        np.testing.assert_allclose(slope, (up[0] - down[0]) / (2 * step), rtol=2e-6)
        assert np.all(slope > 0)
        np.testing.assert_allclose(value, [_student_t_rho(float(r), dof) for r in rho], atol=1e-14)


def test_values_of_an_entry_do_not_depend_on_the_others_in_the_array():
    rho = np.array([0.02, 0.4, 0.97, 0.9985, 0.6, 0.8, 0.8000001])
    for dof in (3.5, 150.0):
        together = measures._student_t_values(rho, dof, slope=True)
        for index, r in enumerate(rho):
            alone = measures._student_t_values(np.array([r]), dof, slope=True)
            assert alone[0][0] == pytest.approx(together[0][index], abs=1e-14)
            assert alone[1][0] == pytest.approx(together[1][index], rel=1e-12)


def test_values_exist_for_every_degrees_of_freedom_and_for_empty_input():
    for dof in (0.01, 4.0):
        values = measures._student_t_values(np.array([0.3, 0.85, 0.95]), dof, slope=True)
        assert np.all(np.isfinite(values[0])) and np.all(values[1] > 0)
    empty = measures._student_t_values(np.array([]), 4.0, slope=True)
    assert empty[0].shape == (0,)


# ---------------------------------------------------------------------------
# Correlations close to one
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dof", [0.5, 1.0, 3.0, 4.0, 30.0, 100.0, 150.0])
def test_values_approach_one_monotonically_without_warnings_as_the_correlation_approaches_one(dof):
    gaps = np.array([1e-1, 1e-2, 1e-4, 1e-6, 1e-9, 1e-12, 1e-15])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = np.array([_student_t_rho(1 - g, dof) for g in gaps])
        result = measures._student_t_values(1 - gaps, dof, slope=True)
    assert np.all(np.diff(values) > 0) or np.all(np.diff(values) >= 0)
    assert np.all(values < 1) and np.all(values > 0.5)
    assert np.all(result[1] > 0) and np.all(np.isfinite(result[1]))
    # Close to one the shortfall is proportional to the gap, for dof above one.
    if dof > 1:
        ratio = (1 - values[-2]) / gaps[-2], (1 - values[-3]) / gaps[-3]
        assert ratio[0] == pytest.approx(ratio[1], rel=1e-3)


@pytest.mark.parametrize("dof", [1.0, 3.0, 4.0, 15.5])
@pytest.mark.parametrize("value", [0.999, 0.99999, 1 - 1e-8, 1 - 1e-10])
def test_inversion_near_perfect_rank_correlation_round_trips(dof, value):
    rho = pair_parameter("spearman_rho", value, "students_t", dof)
    assert 0.99 < rho < 1
    assert _student_t_rho(rho, dof) == pytest.approx(value, abs=2e-14)
    assert pair_parameter("spearman_rho", -value, "students_t", dof) == -rho


@pytest.mark.parametrize("dof", [1.0, 1.5, 4.0, 30.0, 100.0, 1e13])
@pytest.mark.parametrize("gap", [0.0, 1e-14, 1e-12, 5e-12, 9e-12])
def test_rank_correlation_within_double_precision_of_one_is_correlation_one(dof, gap):
    assert pair_parameter("spearman_rho", 1 - gap, "students_t", dof) == 1.0
    assert pair_parameter("spearman_rho", -(1 - gap), "students_t", dof) == -1.0
    result = measures._student_t_correlations_from_rho(np.array([0.5, 1 - gap, -(1 - gap)]), dof)
    assert result[1] == 1.0 and result[2] == -1.0 and 0 < result[0] < 1


@pytest.mark.parametrize("dof", [1.0, 4.0, 30.0])
def test_rank_correlation_just_outside_the_perfect_range_is_still_solved(dof):
    value = 1 - 3 * measures._T_PERFECT_RANK_GAP
    rho = pair_parameter("spearman_rho", value, "students_t", dof)
    assert rho < 1
    assert _student_t_rho(rho, dof) == pytest.approx(value, abs=2e-14)


def test_unattainable_rank_correlation_is_an_error_only_for_heavy_tails():
    # The correlation limit reaches a shortfall of about 1.3e-9 here, well above the perfect range.
    with pytest.raises(ValueError, match="cannot be attained"):
        pair_parameter("spearman_rho", 1 - 1e-10, "students_t", 0.5)
    with pytest.raises(ValueError, match="cannot be attained"):
        measures._student_t_correlations_from_rho(np.array([0.5, 1 - 1e-10]), 0.5)
    assert pair_parameter("spearman_rho", 1 - 1e-12, "students_t", 0.5) == 1.0


@pytest.mark.parametrize("dof", [3.0, 5.0, 3.004])
def test_matrices_with_strong_and_weak_pairs_round_trip_for_odd_and_near_odd_dof(dof):
    rng = np.random.default_rng(int(dof * 1000))
    size = 40
    values = rng.uniform(-0.6, 0.95, size=(size, size))
    values = (values + values.T) / 2
    np.fill_diagonal(values, 1.0)
    values[1, 7] = values[7, 1] = 0.9993
    values[2, 9] = values[9, 2] = 0.99995
    values[4, 5] = values[5, 4] = -0.9998
    converted = pair_parameter_matrix("spearman_rho", values, "students_t", dof, diagonal=1.0)
    np.testing.assert_allclose(student_t_spearman_rho_matrix(converted, dof), values, atol=1e-13)


# ---------------------------------------------------------------------------
# Small degrees of freedom, where the moments come from their Mellin-Barnes integral
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _grid_moments(dof: float, count: int) -> np.ndarray:
    """Moments from the FFT grid, an independent computation that is practical down to dof of about 0.005."""

    def calculate():
        table = measures._new_moment_table(dof)
        measures._extend_moment_table(table, count)
        return table.moments[:count].tolist()

    return np.asarray(reference_value("student-t-grid-moments", (dof, count), calculate))


@pytest.mark.parametrize("dof", [0.19, 0.1, 0.04, 0.02, 0.01])
def test_small_dof_moments_match_the_independent_grid_computation(dof):
    counts = 40
    np.testing.assert_allclose(_student_t_moments(dof, counts), _grid_moments(dof, counts), rtol=0, atol=2e-14)


def test_moments_are_continuous_across_the_switch_between_the_two_methods():
    below, above = measures._T_SMALL_DOF - 1e-9, measures._T_SMALL_DOF + 1e-9
    assert _student_t_moments(below, 1)[0] == pytest.approx(_student_t_moments(above, 1)[0], abs=1e-8)
    np.testing.assert_allclose(
        _student_t_moments(measures._T_SMALL_DOF, 30), _grid_moments(measures._T_SMALL_DOF, 30), rtol=0, atol=2e-14
    )


@pytest.mark.parametrize("dof", [1e-12, 1e-9, 1e-6, 1e-3])
def test_moments_tend_to_one_third_as_the_degrees_of_freedom_vanish(dof):
    """T is one when the shared Gamma variable is the smallest of three, and zero otherwise."""
    moments = _student_t_moments(dof, 25)
    assert np.all(np.isfinite(moments))
    np.testing.assert_allclose(moments, 1 / 3, atol=1.5 * dof)
    assert np.all(np.diff(moments) <= 1e-15)  # T <= 1, so higher powers are smaller


def test_small_dof_moments_are_read_only_shared_values_and_handle_many_at_once():
    first = measures._small_dof_moments(0.05, 10)
    assert measures._small_dof_moments(0.05, 10) is first
    with pytest.raises(ValueError, match="read-only"):
        first[0] = 0.0
    many = measures._small_dof_moments(0.05, 1500)  # more than one batch of the integral's nodes
    np.testing.assert_allclose(many[:10], first, rtol=0, atol=1e-15)
    assert many.shape == (1500,) and np.all(many > 0) and np.all(np.diff(many) < 0)


@stored_float_reference
def _first_order_coefficient(rho: float) -> float:
    """J(rho) / pi, with J from the two limiting configurations: two comparable Gamma variables.

    Near zero degrees of freedom T is one if the shared Gamma variable is the smallest of three and
    zero otherwise, except when it is comparable with one other, where T = sqrt(1 / (1 + e^D)) for a
    logistic difference D. This gives rho_S = tau + nu J / pi + O(nu^2).
    """

    def shortfall(a: float) -> float:
        return math.asin(rho * math.sqrt(a))

    lower = scipy.integrate.quad(lambda a: shortfall(a) / (a * (1 - a)), 0, 0.5, epsabs=1e-13, epsrel=1e-13)[0]
    upper = scipy.integrate.quad(
        lambda a: (math.asin(rho) - shortfall(a)) / (a * (1 - a)), 0.5, 1, epsabs=1e-13, epsrel=1e-13
    )[0]
    return (lower - upper) / math.pi


@pytest.mark.parametrize("rho", [0.1, 0.3, 0.6, 0.8, 0.95])
def test_rank_correlation_is_kendalls_tau_plus_a_first_order_term_in_the_degrees_of_freedom(rho):
    tau = 2 / math.pi * math.asin(rho)
    slope = _first_order_coefficient(rho)
    for dof in (1e-6, 1e-4, 1e-3):
        value = _student_t_rho(rho, dof)
        assert value == pytest.approx(tau + slope * dof, abs=0.5 * dof**2)
    assert _student_t_rho(rho, 1e-12) == pytest.approx(tau, abs=1e-12)
    assert _first_order_coefficient(1.0) == pytest.approx(0.0, abs=1e-12)  # rho_S(1) = 1 for every dof


@pytest.mark.parametrize("dof", [0.19, 0.1, 0.06, 0.02, 0.01, 0.005])
@pytest.mark.parametrize("rho", [0.05, 0.3, 0.8, 0.9, 0.99])
def test_rank_correlation_for_small_dof_agrees_with_the_grid_series_and_the_expansion(dof, rho):
    """Weak correlations use the series with the exact moments; strong ones the expansion. Both agree with the grid."""
    coefficients = 6 / math.pi * measures._arcsin_coefficients(400) * _grid_moments(dof, 400)
    reference = rho * np.polyval(coefficients[::-1], rho * rho) if rho < 0.99 else None
    value = _student_t_rho(rho, dof)
    if reference is not None:
        assert value == pytest.approx(reference, abs=3e-14)
    else:
        one_minus, _ = measures._student_t_expansion(dof, np.array([1 - rho * rho]))
        assert value == pytest.approx(1 - one_minus[0], abs=1e-15)
        assert 0.8 < value < 1


@pytest.mark.parametrize("dof", [0.1, 0.06])
@pytest.mark.parametrize("rho", [-0.7, 0.2, 0.5])
def test_small_dof_rank_correlation_agrees_with_integration_of_the_copula_cdf(dof, rho):
    # The quadrature reference is itself only accurate to about 1e-7 here.
    assert _student_t_rho(rho, dof) == pytest.approx(student_t_rho_quadrature(rho, dof), abs=1.5e-7)


def test_expansion_is_accurate_for_very_small_degrees_of_freedom():
    for dof in (0.06, 0.02, 0.005, 1e-3):
        rho = np.array([0.82, 0.9, 0.95, 0.99])
        w = (1 - rho) * (1 + rho)
        one_minus, _ = measures._student_t_expansion(dof, w)
        np.testing.assert_allclose(one_minus, _series_one_minus(dof, rho), atol=5e-13, rtol=0)


def test_inversion_for_small_degrees_of_freedom_round_trips_at_every_strength():
    values = np.array([0.01, 0.2, 0.3, 0.55, 0.79, 0.85, 0.97, 0.9995, -0.4, -0.9])
    for dof in (0.19, 0.02, 0.003, 1e-6):
        result = measures._student_t_correlations_from_rho(values, dof)
        assert np.all(np.abs(result) < 1)
        np.testing.assert_allclose(measures._student_t_rho_array(result, dof), values, atol=1e-13)
        assert pair_parameter("spearman_rho", 0.3, "students_t", dof) == pytest.approx(
            measures._student_t_correlations_from_rho(np.array([0.3]), dof)[0], abs=1e-15
        )


def test_matrices_for_small_degrees_of_freedom_round_trip_quickly():
    rng = np.random.default_rng(7)
    size = 100
    values = rng.uniform(-0.5, 0.97, size=(size, size))
    values = (values + values.T) / 2
    np.fill_diagonal(values, 1.0)
    for dof in (0.15, 0.01):
        start = time.perf_counter()
        converted = pair_parameter_matrix("spearman_rho", values, "students_t", dof, diagonal=1.0)
        elapsed = time.perf_counter() - start
        np.testing.assert_allclose(student_t_spearman_rho_matrix(converted, dof), values, atol=1e-13)
        assert elapsed < 10.0


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------


def test_a_large_matrix_of_strong_correlations_is_converted_quickly_and_without_big_tables():
    _clear_student_t_moments()
    rng = np.random.default_rng(1)
    size = 300
    values = rng.uniform(0.9, 0.99995, size=(size, size))
    values = (values + values.T) / 2
    np.fill_diagonal(values, 1.0)
    start = time.perf_counter()
    converted = pair_parameter_matrix("spearman_rho", values, "students_t", 4.0, diagonal=1.0)
    elapsed = time.perf_counter() - start
    np.testing.assert_allclose(student_t_spearman_rho_matrix(converted, 4.0), values, atol=1e-13)
    assert elapsed < 10.0
    # Only the small tables are needed: no table of thousands of moments.
    table = measures._MOMENT_TABLES.get(4.0)
    assert table is None or table.moments.shape[0] <= 1024
