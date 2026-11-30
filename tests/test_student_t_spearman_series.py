"""Spearman's rho of the Student's t copula from a series in the correlation.

The series is rho_S = (6 / pi) E[arcsin(rho T)], with T^2 = A1 A2 and A_i = G_i / (G_i + G_0) for
independent Gamma(nu / 2) variables. The checks use routes that do not share its derivation:
the copula's CDF integrated numerically, simulation, the Gaussian limit and the identity
E[arcsin(T)] = pi / 6 that holds at rho = 1.
"""

import math
import time

import numpy as np
import pytest
import scipy.stats

from pal import config
from pal.copulas import GaussianCopula, StudentsTCopula
from pal.copulas import _measures as measures
from pal.copulas._measures import (
    PairSpec,
    _clear_student_t_moments,
    _student_t_moments,
    _student_t_rho,
    pair_measure,
    pair_parameter,
)
from tests._assertions import host_values
from tests._student_t_reference import student_t_rho_quadrature


@pytest.fixture(autouse=True)
def _reset_config_rng() -> None:
    config.rng = np.random.default_rng(config.seed)


def _gaussian_rho(rho: float) -> float:
    return 6 / math.pi * math.asin(rho / 2)


@pytest.mark.parametrize("dof", [1.5, 4.0, 25.0])
@pytest.mark.parametrize("rho", [-0.7, 0.3, 0.9])
def test_series_agrees_with_numerical_integration_of_the_copula_cdf(dof, rho):
    """The reference is 12 * integral(C) - 3, with C the bivariate t copula CDF."""
    assert _student_t_rho(rho, dof) == pytest.approx(student_t_rho_quadrature(rho, dof), abs=2e-10)


@pytest.mark.parametrize("dof", [0.5, 3.0, 1e5])
def test_series_does_not_depend_on_the_grid_used_for_the_moments(dof, monkeypatch):
    base = {rho: _student_t_rho(rho, dof) for rho in (0.4, 0.95, 0.99)}
    original = measures._student_t_grid

    def finer(value):
        deltas, step = original(value)
        half = step / 2
        return deltas[0] + half * np.arange(int(math.ceil((deltas[-1] - deltas[0]) / half)) + 1), half

    monkeypatch.setattr(measures, "_student_t_grid", finer)
    _clear_student_t_moments()
    try:
        for rho, value in base.items():
            assert _student_t_rho(rho, dof) == pytest.approx(value, abs=1e-12)
    finally:
        monkeypatch.undo()
        _clear_student_t_moments()


@pytest.mark.parametrize("dof", [1.0, 4.0, 12.0])
def test_series_matches_the_rank_correlation_of_simulated_data(dof):
    rho = 0.6
    copula = StudentsTCopula([[1.0, rho], [rho, 1.0]], dof)
    sample = copula.generate(400_000)
    simulated = scipy.stats.spearmanr(host_values(sample[0]), host_values(sample[1]))[0]
    assert _student_t_rho(rho, dof) == pytest.approx(simulated, abs=5e-3)


@pytest.mark.parametrize("dof", [2.0, 7.0])
def test_moments_are_the_moments_of_the_gamma_construction_and_arcsine_has_mean_pi_over_six(dof):
    """E[T^(2n+1)] by simulating the three Gamma variables, and E[arcsin T] = pi / 6, i.e. rho_S(1) = 1."""
    rng = np.random.default_rng(5)
    g0, g1, g2 = rng.gamma(dof / 2, size=(3, 2_000_000))
    t_values = np.sqrt(g1 / (g1 + g0) * g2 / (g2 + g0))
    moments = _student_t_moments(dof, 64)
    for n in range(4):
        assert moments[n] == pytest.approx(np.mean(t_values ** (2 * n + 1)), abs=1.5e-3)
    assert np.mean(np.arcsin(t_values)) == pytest.approx(math.pi / 6, abs=1.5e-3)
    assert np.all(moments > 0)
    assert np.all(np.diff(moments) < 0)
    assert moments[0] < 1


def test_large_degrees_of_freedom_approach_the_gaussian_copula_at_rate_one_over_dof():
    rho = 0.7
    scaled = [(_student_t_rho(rho, dof) - _gaussian_rho(rho)) * dof for dof in (1e4, 1e6, 1e8)]
    # The difference is first order in 1 / dof: its coefficient is the same at every dof.
    assert scaled[0] == pytest.approx(scaled[1], rel=5e-4)
    assert scaled[1] == pytest.approx(scaled[2], rel=5e-4)
    assert scaled[0] < 0  # heavier tails lower the rank correlation for a given correlation
    assert _student_t_rho(rho, 1e13) == _gaussian_rho(rho)
    assert pair_measure("spearman_rho", PairSpec("students_t", rho, 1e5)) == pytest.approx(_gaussian_rho(rho), abs=1e-5)


@pytest.mark.parametrize("dof", [1.0, 3.0, 50.0])
def test_series_is_odd_increasing_and_has_the_right_limits(dof):
    correlations = np.linspace(-0.98, 0.98, 25)
    values = np.array([_student_t_rho(float(r), dof) for r in correlations])
    assert np.all(np.diff(values) > 0)
    np.testing.assert_allclose(values, -values[::-1], atol=1e-14)
    assert _student_t_rho(0.0, dof) == 0.0
    assert _student_t_rho(1.0, dof) == 1.0
    assert _student_t_rho(-1.0, dof) == -1.0
    # For a given correlation, heavier tails lower Spearman's rho towards zero.
    assert 0 < _student_t_rho(0.5, dof) < _student_t_rho(0.5, 1e6) + 1e-12


@pytest.mark.parametrize("dof", [2.0, 4.0, 20.0])
@pytest.mark.parametrize("rho", [0.99, 0.995, 0.999])
def test_series_reaches_strong_correlations_that_the_quadrature_also_evaluates(dof, rho):
    """Up to correlation 0.999 the series uses many thousands of terms; the quadrature is the reference."""
    assert _student_t_rho(rho, dof) == pytest.approx(student_t_rho_quadrature(rho, dof), abs=5e-8)


def test_moments_are_cached_so_repeated_evaluations_are_cheap():
    _student_t_rho(0.3, 6.0)  # builds the table
    start = time.perf_counter()
    for rho in np.linspace(-0.95, 0.95, 200):
        _student_t_rho(float(rho), 6.0)
    assert time.perf_counter() - start < 0.5


@pytest.mark.parametrize("dof", [0.5, 2.0, 9.0, 40.0])
@pytest.mark.parametrize("value", [-0.95, -0.4, 0.0, 0.25, 0.7, 0.985])
def test_spearman_rho_inversion_round_trips(dof, value):
    rho = pair_parameter("spearman_rho", value, "students_t", dof)
    assert abs(rho) < 1
    assert _student_t_rho(rho, dof) == pytest.approx(value, abs=1e-12)
    assert np.sign(rho) == np.sign(value)
    # Heavier tails lower Spearman's rho for a given correlation, so a t copula needs a larger
    # absolute correlation than the Gaussian copula to reach the same rank correlation.
    assert abs(rho) >= abs(2 * math.sin(math.pi * value / 6)) - 1e-12


def test_spearman_rho_inversion_beyond_the_series_and_at_the_boundary():
    rho = pair_parameter("spearman_rho", 0.9965, "students_t", 3.0)
    assert 0.99 < rho < 1
    assert _student_t_rho(rho, 3.0) == pytest.approx(0.9965, abs=1e-8)
    # Perfect rank correlation is correlation one, as for Kendall's tau.
    assert pair_parameter("spearman_rho", 1.0, "students_t", 3.0) == 1.0
    assert pair_parameter("spearman_rho", -1.0, "students_t", 3.0) == -1.0
    with pytest.raises(ValueError):
        pair_parameter("spearman_rho", 1.2, "students_t", 3.0)


def test_from_spearman_rho_matrix_recovers_the_rank_correlations():
    rank = np.array([[1.0, 0.5, 0.3, -0.2], [0.5, 1.0, 0.4, 0.1], [0.3, 0.4, 1.0, 0.2], [-0.2, 0.1, 0.2, 1.0]])
    copula = StudentsTCopula.from_spearman_rho_matrix(rank, 4.0, repair="none")
    assert copula.dof == 4.0
    np.testing.assert_allclose(copula.spearman_rho_matrix(), rank, atol=1e-10)
    # It differs from the Gaussian conversion, which ignores the degrees of freedom.
    gaussian = GaussianCopula.from_spearman_rho_matrix(rank, repair="none")
    assert np.all(np.abs(copula.correlation_matrix - gaussian.correlation_matrix)[np.triu_indices(4, 1)] > 1e-3)
    # The correlation matrix of a t copula with many degrees of freedom is the Gaussian one.
    near_gaussian = StudentsTCopula.from_spearman_rho_matrix(rank, 1e9, repair="none")
    np.testing.assert_allclose(near_gaussian.correlation_matrix, gaussian.correlation_matrix, atol=1e-7)


def test_from_spearman_rho_matrix_repairs_matrices_that_are_not_valid_and_validates_arguments():
    invalid = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    with pytest.warns(UserWarning, match="Higham"):
        repaired = StudentsTCopula.from_spearman_rho_matrix(invalid, 5.0)
    assert np.all(np.linalg.eigvalsh(repaired.correlation_matrix) > -1e-10)
    with pytest.raises(ValueError):
        StudentsTCopula.from_spearman_rho_matrix(invalid, 5.0, repair="none")
    with pytest.raises(ValueError):
        StudentsTCopula.from_spearman_rho_matrix(np.eye(2), -1.0)


def test_copula_methods_use_the_series():
    dof, rho = 4.0, 0.5
    copula = StudentsTCopula([[1.0, rho], [rho, 1.0]], dof)
    assert copula.spearman_rho() == _student_t_rho(rho, dof)
    assert copula.spearman_rho() == pytest.approx(0.4690, abs=1e-3)
    # Kendall's tau is unaffected and exact for every dof, so tau and rho_S now agree with simulation.
    assert copula.kendall_tau() == pytest.approx(2 / math.pi * math.asin(rho), abs=1e-15)
    np.testing.assert_allclose(
        copula.spearman_rho_matrix(), [[1.0, copula.spearman_rho()], [copula.spearman_rho(), 1.0]]
    )


# ---------------------------------------------------------------------------
# Large matrices: evaluation and inversion over all the pairs together
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dof", [1.5, 6.0])
def test_array_evaluation_matches_the_scalar_series(dof):
    rho = np.array([[0.0, 0.3, -0.7, 0.95], [-0.99, 0.999, 0.9995, -1.0], [1.0, 0.5, -0.2, 0.9991]])
    result = measures._student_t_rho_array(rho, dof)
    assert result.shape == rho.shape
    expected = [[_student_t_rho(float(r), dof) for r in row] for row in rho]
    np.testing.assert_allclose(result, expected, atol=1e-14)
    np.testing.assert_array_equal(np.sign(result), np.sign(rho))


@pytest.mark.parametrize("dof", [2.0, 4.0, 40.0])
def test_array_inversion_matches_one_at_a_time_inversion(dof):
    values = np.array([[0.0, 0.2, -0.45, 0.8], [-0.97, 0.995, 1.0, -1.0], [0.997, -0.998, 0.5, 0.05]])
    result = measures._student_t_correlations_from_rho(values, dof)
    assert result.shape == values.shape
    for value, rho in zip(values.ravel(), result.ravel(), strict=True):
        if abs(value) == 1:
            assert rho == value
        else:
            assert _student_t_rho(float(rho), dof) == pytest.approx(value, abs=1e-12)
            assert rho == pytest.approx(pair_parameter("spearman_rho", float(value), "students_t", dof), abs=1e-12)
    assert np.all(np.sign(result) == np.sign(values))


def test_array_inversion_of_heavy_tails_and_moderate_values():
    values = np.array([0.3, -0.9, 0.0, 0.6])
    result = measures._student_t_correlations_from_rho(values, 0.8)
    np.testing.assert_allclose([_student_t_rho(float(r), 0.8) for r in result], values, atol=1e-12)


def test_matrix_conversion_matches_converting_each_pair():
    rng = np.random.default_rng(1)
    size = 12
    values = rng.uniform(-0.9, 0.95, size=(size, size))
    values = (values + values.T) / 2
    np.fill_diagonal(values, 1.0)
    values[2, 5] = values[5, 2] = 0.995
    result = measures.pair_parameter_matrix("spearman_rho", values, "students_t", 5.0, diagonal=1.0)
    np.testing.assert_array_equal(result, result.T)
    np.testing.assert_array_equal(np.diag(result), 1.0)
    for i in range(size):
        for j in range(i):
            assert result[i, j] == pytest.approx(
                pair_parameter("spearman_rho", float(values[i, j]), "students_t", 5.0), abs=1e-12
            )
    for bad in (1.5, float("nan")):
        broken = values.copy()
        broken[0, 1] = broken[1, 0] = bad
        with pytest.raises(ValueError):
            measures.pair_parameter_matrix("spearman_rho", broken, "students_t", 5.0, diagonal=1.0)


def test_spearman_rho_matrix_of_the_copula_matches_pairwise_evaluation():
    rng = np.random.default_rng(2)
    factors = rng.normal(size=(8, 2))
    correlation = factors @ factors.T + np.eye(8)
    scale = np.sqrt(np.diag(correlation))
    correlation = correlation / np.outer(scale, scale)
    copula = StudentsTCopula(correlation, 5.0)
    matrix = copula.spearman_rho_matrix()
    for i in range(8):
        for j in range(8):
            expected = 1.0 if i == j else copula.spearman_rho(i, j)
            assert matrix[i, j] == pytest.approx(expected, abs=1e-14)
    np.testing.assert_array_equal(matrix, matrix.T)


def test_moments_are_extended_without_recomputing_and_the_cache_is_bounded():
    _clear_student_t_moments()
    first = np.array(_student_t_moments(5.0, 100))
    longer = _student_t_moments(5.0, 700)
    np.testing.assert_array_equal(longer[:100], first)
    assert measures._MOMENT_TABLES[5.0].moments.shape[0] == 700
    assert _student_t_moments(5.0, 50) is not None  # a smaller request is a prefix of the table
    for dof in np.linspace(3, 40, 40):
        _student_t_moments(float(dof), 8)
    assert len(measures._MOMENT_TABLES) <= measures._T_TABLES_KEPT
    _clear_student_t_moments()
    assert not measures._MOMENT_TABLES


def test_a_matrix_of_five_hundred_variables_is_converted_in_seconds():
    """124,750 pairs; converting each by its own root find took about half a minute."""
    rng = np.random.default_rng(0)
    size = 500
    loadings = rng.normal(size=(size, 3))
    loadings = loadings / np.linalg.norm(loadings, axis=1, keepdims=True) * rng.uniform(0.3, 0.95, size=(size, 1))
    correlation = loadings @ loadings.T
    np.fill_diagonal(correlation, 1.0)
    rank = 6 / math.pi * np.arcsin(correlation / 2)
    np.fill_diagonal(rank, 1.0)
    start = time.perf_counter()
    converted = measures.pair_parameter_matrix("spearman_rho", rank, "students_t", 4.0, diagonal=1.0)
    elapsed = time.perf_counter() - start
    back = measures.student_t_spearman_rho_matrix(converted, 4.0)
    np.testing.assert_allclose(back, rank, atol=1e-12)
    assert elapsed < 10.0
