"""A single selected model broadcasts over scenario-valued inputs."""

import numpy as np
import pytest

from pal import FrequencySeverityModel, StochasticScalar
from pal._maths import asnumpy, xp
from pal.copulas import apply_copula
from pal.distributions import DistributionBase, Normal, Uniform
from pal.model_averaging import WeightedDistribution


@pytest.mark.parametrize("selected", [0, 1])
@pytest.mark.parametrize("stochastic_parameter", [False, True])
@pytest.mark.parametrize("stochastic_argument", [False, True])
@pytest.mark.parametrize("method", ["cdf", "invcdf"])
def test_constant_selection_probability_axis(selected, stochastic_parameter, stochastic_argument, method):
    """Normal reference values retain the full input axis and later reordering."""
    choices = StochasticScalar([selected])
    choice_group = choices.coupled_variable_group
    mean = StochasticScalar([1.0, 2.0, 3.0]) if stochastic_parameter else 0.0
    model = WeightedDistribution([Normal(mean, 1), Normal(10, 2)], [1, 1], model_indices=choices)
    mu = np.array([1.0, 2.0, 3.0]) if selected == 0 and stochastic_parameter else np.full(3, 0 if selected == 0 else 10)
    sigma = 1 if selected == 0 else 2
    quantiles = mu + sigma * np.array([-1.0, 0.0, 1.0])
    probabilities = np.array([0.15865525393145707, 0.5, 0.8413447460685429])
    values, expected = (quantiles, probabilities) if method == "cdf" else (probabilities, quantiles)
    argument = StochasticScalar(values) if stochastic_argument else values
    result = getattr(model, method)(argument)
    assert isinstance(result, StochasticScalar)
    assert isinstance(result.values, xp.ndarray)
    assert result.n_sims == 3
    np.testing.assert_allclose(asnumpy(result.values), expected, rtol=1e-13, atol=1e-13)
    if stochastic_parameter:
        assert result.coupled_variable_group is mean.coupled_variable_group
        np.testing.assert_array_equal(asnumpy(mean.values), [1, 2, 3])
    if stochastic_argument:
        assert result.coupled_variable_group is argument.coupled_variable_group
    assert choices.coupled_variable_group is choice_group
    np.testing.assert_array_equal(asnumpy(choices.values), [selected])
    apply_copula(
        [StochasticScalar([0, 1, 2]), result],
        [StochasticScalar([0, 1, 2]), StochasticScalar([2, 1, 0])],
    )
    np.testing.assert_allclose(asnumpy(result.values), expected[::-1], rtol=1e-13, atol=1e-13)
    assert model.model_indices is choices
    assert choices.n_sims == 1


class _FixedFrequency(DistributionBase):
    def _generate(self, n_sims, rng):
        return StochasticScalar([2, 0, 3])


@pytest.mark.parametrize("selected", [0, 1])
def test_constant_selection_generation_moments_and_compound_parameters(selected):
    """Selected Uniform laws give independent exact sampling and moment references."""
    lower = StochasticScalar([10.0, 20.0, 30.0])
    first = Uniform(lower, lower + 1)
    choices = StochasticScalar([selected])
    model = WeightedDistribution([first, Uniform(100, 102)], [1, 1], model_indices=choices)
    rng = np.random.default_rng(191)
    result = model.generate(3, rng)
    reference = np.random.default_rng(191)
    draws = [reference.uniform(size=3), reference.uniform(size=3)]
    expected = np.array([10, 20, 30]) + draws[0] if selected == 0 else 100 + 2 * draws[1]
    np.testing.assert_allclose(asnumpy(result.values), expected, rtol=1e-14)
    assert result.coupled_variable_group is lower.coupled_variable_group
    for method, expected in (
        ("mean", np.array([10.5, 20.5, 30.5]) if selected == 0 else [101] * 3),
        ("variance", [1 / 12 if selected == 0 else 1 / 3] * 3),
        ("sd", [np.sqrt(1 / 12 if selected == 0 else 1 / 3)] * 3),
        ("skewness", [0] * 3),
        ("kurtosis", [1.8] * 3),
    ):
        moment = getattr(model, method)()
        np.testing.assert_allclose(asnumpy(moment.values), expected, rtol=1e-13, atol=1e-13)
        assert moment.coupled_variable_group is lower.coupled_variable_group
    compound = FrequencySeverityModel(_FixedFrequency(), model).generate(3, np.random.default_rng(192))
    reference = np.random.default_rng(192)
    draws = [reference.uniform(size=5), reference.uniform(size=5)]
    expected = np.array([10, 10, 30, 30, 30]) + draws[0] if selected == 0 else 100 + 2 * draws[1]
    np.testing.assert_allclose(asnumpy(compound.values), expected, rtol=1e-14)
    np.testing.assert_array_equal(asnumpy(compound.sim_index), [0, 0, 2, 2, 2])
    assert compound.coupled_variable_group is lower.coupled_variable_group
    assert model.model_indices is choices and first._params["a"] is lower
    np.testing.assert_array_equal(asnumpy(lower.values), [10, 20, 30])
    np.testing.assert_array_equal(asnumpy(choices.values), [selected])


def test_nonconstant_selection_axes_still_rejected_without_coupling():
    """Constant broadcasting does not excuse incompatible full scenario vectors."""
    mean = StochasticScalar([1.0, 2.0, 3.0])
    choices = StochasticScalar([0, 1])
    groups = (mean.coupled_variable_group, choices.coupled_variable_group)
    with pytest.raises(ValueError, match="n_sims"):
        WeightedDistribution([Normal(mean, 1), Normal(10, 2)], [1, 1], model_indices=choices)
    assert mean.coupled_variable_group is groups[0]
    assert choices.coupled_variable_group is groups[1]
    selected = WeightedDistribution([Normal(mean, 1), Normal(10, 2)], [1, 1], model_indices=StochasticScalar([0]))
    argument = StochasticScalar([0.2, 0.8])
    with pytest.raises(ValueError, match="n_sims"):
        selected.invcdf(argument)
    assert argument.coupled_variable_group is not mean.coupled_variable_group
