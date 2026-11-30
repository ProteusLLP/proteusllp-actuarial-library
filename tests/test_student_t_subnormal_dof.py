"""Tiny degrees of freedom retain the analytical zero-degree Spearman limit."""

import math
import warnings

import numpy as np
import pytest

from pal.copulas import PairCopula, StudentsTCopula
from pal.copulas._measures import (
    _T_ZERO_DOF_LIMIT,
    _student_t_correlations_from_rho,
    _student_t_moments,
    _student_t_rho_array,
    _student_t_values,
)
from tests._assertions import assert_allclose

DEGREES = [np.nextafter(0.0, 1.0), 1e-320, 1e-310, 1e-308, 1e-20, 1e-16, _T_ZERO_DOF_LIMIT]


@pytest.mark.parametrize("dof", DEGREES)
@pytest.mark.parametrize("rho", [-0.9, 0.0, 0.6])
def test_public_spearman_matches_the_analytical_limit_for_tiny_degrees_of_freedom(dof, rho):
    # T converges to a Bernoulli(1/3) variable, so (6/pi) E[asin(rho*T)] = (2/pi) asin(rho).
    expected = 2 / math.pi * math.asin(rho)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = PairCopula.StudentsT(rho, dof).spearman_rho()
    assert actual == pytest.approx(expected, rel=0, abs=3e-16)


@pytest.mark.parametrize("dof", DEGREES)
@pytest.mark.parametrize("rank", [-0.6, 0.0, 0.6])
def test_inversion_matches_the_independent_kendall_limit(dof, rank):
    expected = math.sin(math.pi * rank / 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = _student_t_correlations_from_rho(np.array([rank]), dof)
    assert_allclose(actual, [expected], rtol=0, atol=2e-15)


@pytest.mark.parametrize("dof", DEGREES)
def test_matrix_conversion_and_forward_measure_keep_their_public_contract(dof):
    rank = np.array([[1.0, 0.6], [0.6, 1.0]])
    expected = np.array([[1.0, math.sin(0.3 * math.pi)], [math.sin(0.3 * math.pi), 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        copula = StudentsTCopula.from_spearman_rho_matrix(rank, dof, repair="none")
        measured = copula.spearman_rho_matrix()
    assert_allclose(copula.correlation_matrix, expected, rtol=0, atol=2e-15)
    assert_allclose(measured, rank, rtol=0, atol=3e-15)


@pytest.mark.parametrize("dof", DEGREES)
def test_positive_moments_are_the_bernoulli_limit(dof):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        moments = _student_t_moments(dof, 64)
    assert_allclose(moments, 1 / 3, rtol=0, atol=1e-15)
    assert not moments.flags.writeable


def test_limit_is_continuous_at_the_normal_gamma_shape_boundary():
    boundary = 2 * np.finfo(float).tiny
    dof = [np.nextafter(boundary, 0.0), boundary, np.nextafter(boundary, np.inf)]
    expected = 2 / math.pi * np.arcsin(np.array([0.6, 0.9]))
    for value in dof:
        assert_allclose(_student_t_rho_array(np.array([0.6, 0.9]), value), expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("dof", DEGREES)
def test_forward_arrays_and_slopes_match_the_zero_degree_limit(dof):
    rho = np.array([0.0, 0.1, 0.6, 0.8, 0.9, 0.99, np.nextafter(1.0, 0.0)])
    expected = 2 / math.pi * np.arcsin(rho)
    slope_expected = 2 / math.pi / np.sqrt((1 - rho) * (1 + rho))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual, slope = _student_t_values(rho, dof, slope=True)
        signed = _student_t_rho_array(np.concatenate((-rho, rho, [-1.0, 1.0])), dof)
    assert_allclose(actual, expected, rtol=0, atol=3.5 * dof + 3e-16)
    assert_allclose(slope, slope_expected, rtol=60 * dof + 3e-15, atol=0)
    assert_allclose(signed, np.concatenate((-expected, expected, [-1.0, 1.0])), rtol=0, atol=4e-15)


def test_limit_is_continuous_at_the_new_switch():
    boundary = _T_ZERO_DOF_LIMIT
    degrees = [np.nextafter(boundary, 0.0), boundary, np.nextafter(boundary, np.inf)]
    rho = np.array([0.0, 0.3, 0.6, 0.8, 0.9, 0.99, np.nextafter(1.0, 0.0)])
    rank = np.array([-0.9, -0.4, 0.0, 0.4, 0.9])
    expected = 2 / math.pi * np.arcsin(rho)
    slope_expected = 2 / math.pi / np.sqrt((1 - rho) * (1 + rho))
    for dof in degrees:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            actual, slope = _student_t_values(rho, dof, slope=True)
            moments = _student_t_moments(dof, 64)
            inverse = _student_t_correlations_from_rho(rank, dof)
        # The finite-dof path also has floating-point cancellation in its Gamma ratios.
        assert_allclose(actual, expected, rtol=0, atol=2e-12)
        assert_allclose(slope, slope_expected, rtol=2e-12, atol=0)
        assert_allclose(moments, 1 / 3, rtol=0, atol=2e-12)
        assert_allclose(inverse, np.sin(math.pi * rank / 2), rtol=0, atol=2e-12)
