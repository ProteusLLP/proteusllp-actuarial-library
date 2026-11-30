"""Contract and smoke tests executed only by the simulated-GPU runner."""

import numpy as np
import pytest
from scipy.stats import norm

from pal import StochasticScalar, set_random_seed
from pal._maths import asnumpy, special, to_backend, xp
from pal.config import config
from pal.distributions import Normal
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
        getattr(xp, "polyfit")
    with pytest.raises(AttributeError):
        getattr(special, "hyp2f2")
    with pytest.raises(TypeError):
        np.polyfit(device, device, 1)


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
