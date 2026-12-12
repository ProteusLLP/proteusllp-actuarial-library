"""Contract and smoke tests executed only by the simulated-GPU runner."""

import numpy as np
import pytest
from scipy.stats import norm

from pal import StochasticScalar, set_random_seed
from pal._maths import asnumpy, special, to_backend, xp
from pal.config import SamplingMethod, config
from pal.distributions import Normal
from pal.examples.example_qmc_vs_mc import copula_samples
from pal.frequency_severity import FreqSevSims


def test_simulator_rejects_accidental_host_conversion() -> None:
    """Raw device arrays cannot silently cross the host boundary."""
    host = np.array([1.0, 2.0, 3.0])
    device = xp.asarray(host)
    assert isinstance(device, xp.ndarray)
    assert not isinstance(device, np.ndarray)
    with pytest.raises(TypeError, match="Implicit conversion"):
        np.asarray(device)
    with pytest.raises(TypeError, match="Mixed host/device"):
        np.add(device, host)
    np.testing.assert_array_equal(asnumpy(device + to_backend(host)), 2 * host)
    copied = asnumpy(device)
    copied[0] = 999
    np.testing.assert_array_equal(asnumpy(device), host)


def test_simulator_rejects_unimplemented_operations() -> None:
    """No unrestricted NumPy/SciPy passthrough is available."""
    device = xp.asarray([1.0, 2.0])
    with pytest.raises(AttributeError):
        _ = xp.polyfit
    with pytest.raises(AttributeError):
        _ = special.hyp2f2
    with pytest.raises(TypeError):
        np.polyfit(device, device, 1)


def test_column_stack_keeps_device_arrays_and_rejects_host_inputs() -> None:
    """Stacking posterior development vectors must retain the device boundary."""
    first = xp.asarray([1.0, 2.0])
    second = xp.asarray([3.0, 4.0])
    result = xp.column_stack((first, second))
    assert isinstance(result, xp.ndarray)
    np.testing.assert_array_equal(asnumpy(result), [[1.0, 3.0], [2.0, 4.0]])
    with pytest.raises(TypeError, match="Mixed host/device"):
        xp.column_stack((first, np.array([3.0, 4.0])))


def test_simulated_reductions_and_indexing() -> None:
    """CuPy-style scalar results stay zero-dimensional until extracted."""
    device = xp.asarray([1.0, 2.0, 3.0])
    reduced = xp.sum(device)
    assert isinstance(reduced, xp.ndarray)
    assert reduced.ndim == 0
    assert reduced.item() == 6.0
    assert device[0].ndim == 0
    assert isinstance(device[device > 1], xp.ndarray)
    np.testing.assert_array_equal(asnumpy(device[device > 1]), [2.0, 3.0])


def test_extended_device_operations_preserve_values_and_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard the allowlisted operations needed by the application tests."""
    values = xp.asarray([0.0, 2.0, 0.0, 5.0])
    ordered = xp.asarray([1.0, 3.0, 3.0, 7.0])
    query = xp.asarray([0.0, 3.0, 8.0])
    indices = xp.asarray([0, 4, 7])

    def reject_host_copy(*args: object, **kwargs: object) -> None:
        raise AssertionError("unexpected device-to-host array transfer")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        count = xp.count_nonzero(values)
        percentile = xp.percentile(values, 50)
        product = values.dot(values)
        left = ordered.searchsorted(query, side="left")
        right = ordered.searchsorted(query, side="right")
        remainder = indices % 3
        assert all(isinstance(value, xp.ndarray) for value in (count, percentile, product, left, right, remainder))
        assert all(value.ndim == 0 for value in (count, percentile, product))
    np.testing.assert_array_equal(asnumpy(count), 2)
    np.testing.assert_array_equal(asnumpy(percentile), 1)
    np.testing.assert_array_equal(asnumpy(product), 29)
    np.testing.assert_array_equal(asnumpy(left), [0, 1, 4])
    np.testing.assert_array_equal(asnumpy(right), [0, 3, 4])
    np.testing.assert_array_equal(asnumpy(remainder), [0, 1, 1])


@pytest.mark.parametrize("family", ["Gaussian", "Student t (4 df)"])
def test_public_mc_copula_examples_restore_configuration(family: str) -> None:
    """Public plotting helpers return host samples and restore caller settings."""
    before = (config.seed, config.sampling_method, config.qmc_dimensions, config.rng)
    points = copula_samples(family, SamplingMethod.MC, n_sims=64, seed=20261210)
    assert isinstance(points, np.ndarray)
    assert points.shape == (64, 2)
    assert np.all(np.isfinite(points))
    assert np.all((points >= 0) & (points <= 1))
    assert before == (config.seed, config.sampling_method, config.qmc_dimensions, config.rng)


def test_normal_generation_and_dispatch_stay_on_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Protect the sampling, special-function and NumPy dispatch path."""
    set_random_seed(123456789)
    assert type(config.rng).__module__.startswith("cupy")
    distribution = Normal(0, 1)

    def reject_host_copy(*args: object, **kwargs: object) -> None:
        raise AssertionError("unexpected device-to-host array transfer")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        sample = distribution.generate(128)
        transformed = np.where(sample > 0, np.exp(sample), np.square(sample))
        probabilities = distribution.cdf(sample)
        assert isinstance(sample.values, xp.ndarray)
        assert isinstance(transformed.values, xp.ndarray)
        assert isinstance(probabilities.values, xp.ndarray)
        assert probabilities.coupled_variable_group is sample.coupled_variable_group
    values = asnumpy(sample.values)
    np.testing.assert_allclose(asnumpy(transformed.values), np.where(values > 0, np.exp(values), values**2))
    np.testing.assert_allclose(asnumpy(probabilities.values), norm.cdf(values))


def test_event_aggregation_stays_on_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Indexed reductions must not copy event arrays back to the host."""
    events = FreqSevSims([0, 0, 2], [1.0, 3.0, 5.0], 4)

    def reject_host_copy(*args: object, **kwargs: object) -> None:
        raise AssertionError("unexpected device-to-host array transfer")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        aggregate = events.aggregate()
        assert isinstance(aggregate, StochasticScalar)
        assert isinstance(aggregate.values, xp.ndarray)
        assert aggregate.coupled_variable_group is events.coupled_variable_group
    np.testing.assert_array_equal(asnumpy(aggregate.values), [4.0, 0.0, 5.0, 0.0])
