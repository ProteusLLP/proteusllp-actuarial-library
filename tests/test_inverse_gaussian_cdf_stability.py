"""Inverse Gaussian probabilities retain finite tails and scenario ancestry."""

import numpy as np
import pytest
from scipy import stats

from pal import StochasticScalar
from pal._maths import asnumpy, xp
from pal.distributions import InverseGaussian

# Direct evaluation of the defining Normal-CDF formula at 100-digit precision.
REFERENCES = [
    (1.0, 1.0, 0.668102001223170606427149114029),
    (0.001, 1.0, 0.975736006751038764773156445693),
    (1000.0, 0.5, 6.33973524314959954472118926002e-111),
    (1000.0, 0.9, 0.000453406040278235410152843540222),
    (1000.0, 1.0, 0.506306255528466690646614735957),
    (1000.0, 1.1, 0.998782451419392814586887237824),
    (1_000_000.0, 1.001, 0.841344866932957676003654853588),
    (100_000_000.0, 1.0, 0.500019947113970203849220826601),
    (100_000_000.0, 1.0000000566025469, 0.5002457585835819),
]


@pytest.mark.parametrize("shape,point,expected", REFERENCES)
@pytest.mark.parametrize("unit", [1e-100, 1.0, 1e100])
def test_inverse_gaussian_cdf_matches_high_precision_and_rescaling(shape, point, expected, unit):
    actual = InverseGaussian(unit, shape * unit).cdf(point * unit)
    assert actual == pytest.approx(expected, rel=3e-12, abs=0)


@pytest.mark.parametrize("shape", [1.0, 1000.0])
@pytest.mark.parametrize("point,expected", [(-np.inf, 0.0), (-1.0, 0.0), (0.0, 0.0), (np.inf, 1.0), (np.nan, np.nan)])
def test_inverse_gaussian_cdf_support(shape, point, expected):
    result = InverseGaussian(1.0, shape).cdf(point)
    if np.isnan(expected):
        assert np.isnan(result)
    else:
        assert result == expected


@pytest.mark.parametrize("shape", [0.001, 1.0, 1000.0])
def test_inverse_gaussian_cdf_at_scipy_quantiles_is_bounded_and_monotone(shape):
    probabilities = np.array([1e-12, 1e-6, 0.01, 0.5, 0.99, 1 - 1e-8])
    points = stats.invgauss.ppf(probabilities, 1 / shape, scale=shape)
    values = InverseGaussian(1.0, shape).cdf(StochasticScalar(points))
    actual = asnumpy(values.values)
    np.testing.assert_allclose(actual, probabilities, rtol=3e-6, atol=2e-11)
    assert np.all((actual >= 0) & (actual <= 1))
    assert np.all(np.diff(actual) >= 0)


def test_inverse_gaussian_cdf_broadcasts_constants_and_keeps_alignment():
    point = StochasticScalar([1.0])
    mean = StochasticScalar([0.9, 1.0, 1.1, 2.0])
    shape = StochasticScalar([1000.0, 2000.0, 3000.0, 4000.0])
    result = InverseGaussian(mean, shape).cdf(point)
    expected = stats.invgauss.cdf(
        1.0, np.array([0.9, 1.0, 1.1, 2.0]) / [1000, 2000, 3000, 4000], scale=[1000, 2000, 3000, 4000]
    )
    np.testing.assert_allclose(asnumpy(result.values), expected, rtol=1e-10, atol=1e-12)
    assert result.coupled_variable_group is mean.coupled_variable_group is shape.coupled_variable_group
    assert point.coupled_variable_group is not result.coupled_variable_group
    for variable in list(result.coupled_variable_group):
        variable._reorder_sims([3, 1, 0, 2])
    np.testing.assert_allclose(asnumpy(result.values), expected[[3, 1, 0, 2]], rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(asnumpy(point.values), [1.0])


def test_inverse_gaussian_cdf_mismatched_axes_fail_without_coupling():
    point = StochasticScalar([0.9, 1.0])
    mean = StochasticScalar([1.0, 2.0, 3.0])
    shape = StochasticScalar([1000.0, 2000.0, 3000.0])
    groups = [value.coupled_variable_group for value in [point, mean, shape]]
    with pytest.raises(ValueError, match="matching n_sims"):
        InverseGaussian(mean, shape).cdf(point)
    assert all(value.coupled_variable_group is group for value, group in zip([point, mean, shape], groups, strict=True))


@pytest.mark.skipif(xp is np, reason="Requires CuPy or strict simulated GPU")
def test_inverse_gaussian_cdf_remains_on_device(monkeypatch):
    point = StochasticScalar([0.0, 0.9, 1.0, 1.1, np.inf])

    def reject_host_copy(*args, **kwargs):
        pytest.fail("Inverse Gaussian CDF copied values to the host")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        result = InverseGaussian(1.0, 1000.0).cdf(point)
        assert isinstance(result.values, xp.ndarray)
    np.testing.assert_allclose(
        asnumpy(result.values), [0.0, REFERENCES[3][2], REFERENCES[4][2], REFERENCES[5][2], 1.0], rtol=3e-12
    )


@pytest.mark.parametrize("mean,shape", [(10**20, 1e20), (1e20, 10**20), (10**20, 10**20)])
def test_inverse_gaussian_cdf_accepts_large_integer_parameters(mean, shape):
    assert InverseGaussian(mean, shape).cdf(1e20) == pytest.approx(REFERENCES[0][2], rel=3e-12)


@pytest.mark.parametrize("mean,shape", [(0, 1), (-1, 1), (np.nan, 1), (1, 0), (1, -1), (1, np.nan)])
@pytest.mark.parametrize("point", [-1.0, 0.0, 1.0, np.inf])
def test_inverse_gaussian_invalid_parameters_remain_nan_at_support_endpoints(mean, shape, point):
    assert np.isnan(InverseGaussian(mean, shape).cdf(point))


def test_inverse_gaussian_invalid_stochastic_rows_do_not_hide_at_endpoints():
    mean = StochasticScalar([1.0, np.nan, 0.0, 1.0, 1.0, 1.0])
    shape = StochasticScalar([1000.0, 1000.0, 1000.0, np.nan, -1.0, 1000.0])
    point = StochasticScalar([0.0, 0.0, 1.0, np.inf, -1.0, np.inf])
    result = InverseGaussian(mean, shape).cdf(point)
    np.testing.assert_array_equal(asnumpy(result.values), [0.0, np.nan, np.nan, np.nan, np.nan, 1.0])
    assert (
        result.coupled_variable_group
        is mean.coupled_variable_group
        is shape.coupled_variable_group
        is point.coupled_variable_group
    )


@pytest.mark.parametrize("unit", [1e-20, 1.0, 1e20])
def test_inverse_gaussian_lower_tail_retains_subnormal_probability(unit):
    # The defining CDF is about 4.14e-324: each separate term rounds to zero,
    # but their sum rounds to the smallest positive binary64 value.
    value = InverseGaussian(1e12 * unit, 1481.4801 * unit).cdf(unit)
    assert value == np.nextafter(0.0, 1.0)
    assert np.isfinite(np.log(value))


def test_inverse_gaussian_subnormal_rows_preserve_device_and_coupling():
    point = StochasticScalar([1.0, 1.0, 1.0])
    shape = StochasticScalar([1481.47, 1481.4801, 1483.0])
    result = InverseGaussian(1e12, shape).cdf(point)
    assert isinstance(result.values, xp.ndarray)
    np.testing.assert_array_equal(asnumpy(result.values), [np.nextafter(0.0, 1.0), np.nextafter(0.0, 1.0), 0.0])
    assert result.coupled_variable_group is point.coupled_variable_group is shape.coupled_variable_group


@pytest.mark.parametrize("mean,shape", [(np.inf, 1.0), (1.0, np.inf), (np.inf, np.inf), (-np.inf, 1.0), (1.0, -np.inf)])
@pytest.mark.parametrize("point", [-1.0, 0.0, 1.0, np.inf])
def test_inverse_gaussian_nonfinite_parameters_are_invalid(mean, shape, point):
    assert np.isnan(InverseGaussian(mean, shape).cdf(point))


def test_inverse_gaussian_infinite_parameters_do_not_hide_in_stochastic_endpoints():
    mean = StochasticScalar([1.0, np.inf, 1.0, np.inf])
    shape = StochasticScalar([1000.0, 1000.0, np.inf, np.inf])
    points = StochasticScalar([np.inf, 0.0, 1.0, np.inf])
    result = InverseGaussian(mean, shape).cdf(points)
    np.testing.assert_array_equal(asnumpy(result.values), [1.0, np.nan, np.nan, np.nan])
    assert (
        result.coupled_variable_group
        is mean.coupled_variable_group
        is shape.coupled_variable_group
        is points.coupled_variable_group
    )
