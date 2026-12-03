"""Uniform interval arithmetic checked against exact binary-input Decimal values."""

import datetime as dt
from decimal import Decimal, localcontext

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import asnumpy, create_random_generator, to_backend, xp
from pal.distributions import Uniform
from pal.qmc import RandomizedQMCGenerator

_TINY = np.nextafter(0.0, 1.0)
_INTERVALS = [
    (-1e308, 1e308),
    (-1.7e308, 1e308),
    (-1.6777553819470441e308, 1.8690243725909752e307),
    (-np.finfo(float).max, np.finfo(float).max),
    (-1e154, 1e154),
    (1e308, np.nextafter(1e308, np.inf)),
    (-4 * _TINY, 4 * _TINY),
    (0.0, _TINY),
    (2.0, 5.0),
]


def _decimal(value):
    return Decimal.from_float(float(value))


@pytest.mark.parametrize(("a", "b"), _INTERVALS)
def test_probability_transforms_against_decimal(a, b):
    probabilities = np.array([0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0])
    with localcontext() as context:
        context.prec = 800
        lower, upper = _decimal(a), _decimal(b)
        quantiles = np.array([float(lower + (upper - lower) * _decimal(u)) for u in probabilities])
        points = np.unique(np.r_[a, quantiles, b])
        cdf = np.array([float((_decimal(x) - lower) / (upper - lower)) for x in points])
    model = Uniform(a, b)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = model.invcdf(to_backend(probabilities))
        actual_cdf = model.cdf(to_backend(points))
    assert isinstance(result, xp.ndarray)
    assert isinstance(actual_cdf, xp.ndarray)
    assert asnumpy(result)[0] == a
    assert asnumpy(result)[-1] == b
    # An ulp allowance also covers intervals in the subnormal range.
    ulp = np.abs(quantiles - np.nextafter(quantiles, 0.0))
    np.testing.assert_array_less(np.abs(asnumpy(result) - quantiles), np.maximum(4 * ulp, _TINY))
    np.testing.assert_allclose(asnumpy(actual_cdf), cdf, rtol=4e-15, atol=0)


@pytest.mark.parametrize(("a", "b"), _INTERVALS[:4])
def test_wide_support_endpoints_outside_values_and_nan(a, b):
    points = to_backend([-np.inf, a, 0.0, b, np.inf, np.nan])
    with np.errstate(over="raise", invalid="raise"):
        values = asnumpy(Uniform(a, b).cdf(points))
    assert values[0] == values[1] == 0
    assert values[3] == values[4] == 1
    assert np.isnan(values[-1])
    assert np.isscalar(Uniform(a, b).cdf(0.0))


@pytest.mark.parametrize(("a", "b"), _INTERVALS)
def test_fitted_likelihood_uses_finite_log_width(a, b):
    with localcontext() as context:
        context.prec = 800
        expected = float(-Decimal(5) * (_decimal(b) - _decimal(a)).ln())
    fit = Uniform.fit([a, b], weights=[2, 3])
    assert fit.converged
    assert np.isfinite(fit.log_likelihood)
    assert fit.log_likelihood == pytest.approx(expected, rel=3e-15)
    assert fit.parameters == {"a": a, "b": b}


@pytest.mark.parametrize(("a", "b"), _INTERVALS[:5])
def test_moments_and_capped_expectations_against_decimal(a, b):
    model = Uniform(a, b)
    thresholds = np.array([a, a / 2, 0.0, b / 2, b])
    with localcontext() as context:
        context.prec = 800
        lower, upper = _decimal(a), _decimal(b)
        width = upper - lower
        mean = float((lower + upper) / 2)
        variance = float(width * width / 12)
        sd = float(width / Decimal(12).sqrt())
        lev, excess = [], []
        for value in thresholds:
            threshold = _decimal(value)
            clipped = min(max(threshold, lower), upper)
            lev.append(float(threshold if threshold <= lower else clipped - (clipped - lower) ** 2 / (2 * width)))
            excess.append(float((upper + max(threshold, lower)) / 2 - threshold) if threshold < upper else np.nan)
    assert model.mean() == pytest.approx(mean, rel=3e-15)
    assert model.variance() == pytest.approx(variance, rel=3e-15)
    assert model.sd() == pytest.approx(sd, rel=3e-15)
    assert model.skewness() == 0
    assert model.kurtosis() == 1.8
    np.testing.assert_allclose(model.lev(thresholds), lev, rtol=4e-15, atol=0)
    np.testing.assert_allclose(model.mean_excess(thresholds), excess, rtol=4e-15, atol=0, equal_nan=True)


def test_wide_mean_excess_below_support_avoids_subtraction_overflow():
    assert Uniform(0.0, 1e308).mean_excess(-1e308) == pytest.approx(1.5e308)


def test_uniform_fit_rejects_unrepresentable_likelihood():
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="log-likelihood is not representable"):
            Uniform.fit([1.0, 3.0], weights=[np.finfo(float).max, np.finfo(float).max])


@pytest.mark.parametrize("method", ["invcdf", "sd"])
def test_wide_methods_validate_axes_before_coupling(method):
    lower = StochasticScalar([-1e308] * 3)
    upper = StochasticScalar([1e308] * 2)
    groups = (lower.coupled_variable_group, upper.coupled_variable_group)
    with pytest.raises(ValueError):
        if method == "sd":
            Uniform(lower, upper).sd()
        else:
            Uniform(lower, upper).invcdf(0.5)
    assert lower.coupled_variable_group is groups[0]
    assert upper.coupled_variable_group is groups[1]


@pytest.mark.skipif(xp is np, reason="Requires actual CuPy backend")
def test_wide_numeric_transforms_do_not_copy_to_host(monkeypatch):
    lower, upper = StochasticScalar([-1e308, -1.7e308]), StochasticScalar([1e308, 1e308])
    point, probability = StochasticScalar([0.0, 0.0]), StochasticScalar([0.5, 0.5])

    def reject_host_copy(*args, **kwargs):
        pytest.fail("Numeric uniform transforms must remain on the device")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        for value in (
            Uniform(lower, upper).cdf(point),
            Uniform(lower, upper).invcdf(probability),
            Uniform(lower, upper).sd(),
        ):
            assert isinstance(value.values, xp.ndarray)


@pytest.mark.parametrize("method", ["cdf", "invcdf", "sd"])
def test_wide_stochastic_parameters_retain_alignment_and_device_residency(method):
    lower = StochasticScalar([-1e308, -1.7e308, 0.0])
    upper = StochasticScalar([1e308, 1e308, 10.0])
    argument = StochasticScalar([0.0, 0.0, 5.0] if method == "cdf" else [0.5, 0.5, 0.5])
    model = Uniform(lower, upper)
    if method == "sd":
        result = model.sd()
        reference = [float(Decimal(width) / Decimal(12).sqrt()) for width in ("2e308", "2.7e308", "10")]
    else:
        result = getattr(model, method)(argument)
        reference = [0.5, 1.7 / 2.7, 0.5] if method == "cdf" else [0, -3.5e307, 5.0]
        assert result.coupled_variable_group is argument.coupled_variable_group
    assert isinstance(result, StochasticScalar)
    assert isinstance(result.values, xp.ndarray)
    assert result.coupled_variable_group is lower.coupled_variable_group
    assert result.coupled_variable_group is upper.coupled_variable_group
    np.testing.assert_allclose(asnumpy(result.values), reference, rtol=4e-15, atol=0)


@pytest.mark.parametrize("rqmc", [False, True])
def test_sampling_preserves_ordinary_stream_and_handles_wide_bounds(rqmc):
    factory = RandomizedQMCGenerator if rqmc else create_random_generator
    probabilities = factory(179).uniform(size=256)
    ordinary = Uniform(-2.0, 5.0).generate(256, factory(179))
    np.testing.assert_array_equal(asnumpy(ordinary.values), asnumpy(-2 + 7 * probabilities))
    wide = Uniform(-1e308, 1e308).generate(256, factory(179))
    assert isinstance(wide.values, xp.ndarray)
    assert np.all(np.isfinite(asnumpy(wide.values)))
    with localcontext() as context:
        context.prec = 800
        expected = [float(_decimal(-1e308) + 2 * _decimal(1e308) * _decimal(u)) for u in asnumpy(probabilities)]
    # Subtraction near the median is ill-conditioned in relative output units.
    # Bound its forward error in interval units by four float64 roundoffs.
    np.testing.assert_allclose(
        asnumpy(wide.values) / 1e308, np.asarray(expected) / 1e308, rtol=0, atol=4 * np.finfo(float).eps
    )


def test_date_behavior_and_invalid_numeric_sd_are_preserved():
    model = Uniform(dt.date(2026, 1, 1), dt.date(2026, 1, 2))
    assert model.cdf(dt.date(2026, 1, 1)) == 0.5
    assert model.invcdf(0.5) == dt.date(2026, 1, 2)
    with pytest.raises(TypeError, match="numeric"):
        model.sd()
    assert np.isnan(Uniform(2.0, 1.0).sd())
