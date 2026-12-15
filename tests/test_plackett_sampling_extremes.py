"""Plackett quantiles and sampling retain finite strong-dependence limits."""

import numpy as np
import pytest

from pal._maths import asnumpy, create_random_generator, xp
from pal.copulas import PairCopula, PlackettCopula

# Rounded from 100-digit bisection of the derivative of the defining CDF,
# using the exact float inputs. These are independent of the quadratic inverse.
REFERENCES = [
    (2.0, 0.1, 0.2, 0.07299606252689864),
    (2.0, 0.5, 0.7, 0.5666666666666667),
    (2.0, 0.9, 0.4, 0.8780369863289172),
    (2.0, 1e-8, 0.2, 7.200000008640001e-9),
    (5.0, 0.1, 0.2, 0.061408486431905634),
    (5.0, 0.5, 0.7, 0.6333333333333333),
    (5.0, 0.9, 0.4, 0.8173335850955794),
    (5.0, 1e-8, 0.2, 6.479999956454402e-9),
    (1e6, 0.1, 0.2, 0.19893606816830722),
    (1e6, 0.5, 0.7, 0.6999996000004),
    (1e6, 0.9, 0.4, 0.40130729998358344),
    (1e6, 1e-8, 0.2, 0.0003985693726202566),
]


@pytest.mark.parametrize("delta,probability,given,expected", REFERENCES)
def test_plackett_quantile_matches_independent_cdf_derivative(delta, probability, given, expected):
    result = PairCopula.Plackett(delta)._inverse(xp.asarray([probability]), xp.asarray([given]), first=True)
    np.testing.assert_allclose(asnumpy(result), [expected], rtol=2e-14, atol=0)


@pytest.mark.parametrize("delta", [1e103, 1e110, 1e150, 1e155, 1e300, np.finfo(float).max])
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_plackett_extreme_conditional_quantile_has_finite_limit(delta, rotation):
    p = xp.asarray([0.01, 0.25, 0.5, 0.75, 0.99])
    given = xp.asarray([0.1, 0.2, 0.4, 0.7, 0.9])
    pair = PairCopula.Plackett(delta, rotation=rotation)
    for first in [False, True]:
        result = pair._inverse(p, given, first=first)
        expected = 1 - given if rotation in [90, 270] else given
        np.testing.assert_allclose(asnumpy(result), asnumpy(expected), rtol=2e-14, atol=0)
        assert isinstance(result, xp.ndarray)


@pytest.mark.parametrize(
    "delta",
    [1e102, 1e103, 1e155, 1e300, np.finfo(float).max],
)
def test_plackett_public_sampling_preserves_uniform_margins_and_coupling(delta):
    rng = create_random_generator(321)
    expected_first = create_random_generator(321).uniform(0, 1, size=4096)
    result = PlackettCopula(delta).generate(4096, rng=rng)
    np.testing.assert_array_equal(asnumpy(result[0].values), asnumpy(expected_first))
    np.testing.assert_allclose(asnumpy(result[1].values), asnumpy(expected_first), rtol=2e-14, atol=0)
    ordered = np.sort(asnumpy(result[0].values))
    assert np.max(np.abs(ordered - np.arange(1, 4097) / 4096)) < 0.03
    assert result[0].coupled_variable_group is result[1].coupled_variable_group


@pytest.mark.skipif(xp is np, reason="Requires GPU backend")
def test_plackett_extreme_sampling_stays_on_device(monkeypatch):
    def reject_host_copy(*args, **kwargs):
        raise AssertionError("Unexpected device-to-host transfer")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        samples = PlackettCopula(1e300).generate(64, rng=create_random_generator(42))
        assert all(isinstance(samples[i].values, xp.ndarray) for i in [0, 1])
