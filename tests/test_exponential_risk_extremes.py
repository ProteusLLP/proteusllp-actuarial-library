"""Exponential spectra remain finite at extreme risk-aversion parameters."""

import math

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import asnumpy, xp
from pal.copulas import apply_copula
from pal.risk_measures import exponential_transform


@pytest.mark.parametrize("gamma", [-1e308, -1000.0, -20.0, 0.0, 20.0, 1000.0, 1e308])
@pytest.mark.parametrize("mode", ["loss", "profit"])
@pytest.mark.parametrize("values", [[7.0], [30.0, -10.0, 0.0, 100.0, 2.0]])
def test_exponential_risk_matches_geometric_weight_reference(gamma, mode, values):
    n = len(values)
    ratio = math.exp(-abs(gamma) / n)
    powers = np.arange(n - 1, -1, -1) if gamma >= 0 else np.arange(n)
    raw = ratio**powers
    probabilities = raw / raw.sum()
    ordered = np.sort(values)
    if mode == "profit":
        ordered = ordered[::-1]
    expected = np.dot(ordered, probabilities)
    profile = StochasticScalar(values)
    result = exponential_transform(profile, gamma, mode)
    np.testing.assert_allclose(result.value, expected, rtol=2e-14, atol=1e-12)
    np.testing.assert_allclose(result.allocate(profile), expected, rtol=2e-14, atol=1e-12)
    np.testing.assert_allclose(result.weights.mean(), 1.0, rtol=2e-14)
    assert np.all(np.isfinite(asnumpy(result.weights.values)))
    assert np.all(asnumpy(result.weights.values) >= 0)
    assert isinstance(result.weights.values, xp.ndarray)
    assert result.weights.coupled_variable_group is profile.coupled_variable_group


def test_exponential_risk_extreme_weights_follow_copula_reordering():
    profile = StochasticScalar([30.0, -10.0, 0.0, 100.0, 2.0])
    component = profile * 0.25
    result = exponential_transform(profile, 1000)
    np.testing.assert_allclose(result.allocate(component), 25.0, rtol=1e-14)
    apply_copula(
        [StochasticScalar([0, 1, 2, 3, 4]), profile],
        [StochasticScalar([0, 1, 2, 3, 4]), StochasticScalar([4, 1, 3, 0, 2])],
    )
    np.testing.assert_allclose(result.allocate(component), 25.0, rtol=1e-14)
    np.testing.assert_allclose(result.allocate(profile), result.value, rtol=1e-14)
