"""A single selected model broadcasts over scenario-valued inputs."""

import numpy as np
import pytest
from scipy.optimize import brentq

from pal import FrequencySeverityModel, StochasticScalar
from pal._maths import asnumpy, create_random_generator, xp
from pal.copulas import apply_copula
from pal.distributions import DistributionBase, HyperExponential, Normal, Uniform
from pal.model_averaging import WeightedDistribution
from tests._backend_rng import HostReplay


@pytest.mark.parametrize("method", ["cdf", "invcdf"])
@pytest.mark.parametrize("parameter", ["rate", "weight", "loc"])
@pytest.mark.parametrize("argument", [0.5, np.array([0.5]), np.array([0.2, 0.5, 0.8])])
def test_unselected_mixture_singleton_parameters_broadcast(method, parameter, argument):
    """Constant mixture parameters permit raw probability axes of any length."""
    constant = StochasticScalar([2.0 if parameter == "rate" else 1.0])
    group = constant.coupled_variable_group
    hyper = HyperExponential(
        [constant if parameter == "weight" else 1.0],
        [constant if parameter == "rate" else 2.0],
        loc=constant if parameter == "loc" else 0.0,
    )
    model = WeightedDistribution([hyper, Uniform(0, 2)], [3, 1])
    values = np.atleast_1d(argument)
    loc = 1.0 if parameter == "loc" else 0.0

    def mixture_cdf(x):
        return 0.75 * -np.expm1(-2 * np.maximum(x - loc, 0)) + 0.25 * np.clip(x / 2, 0, 1)

    expected = (
        mixture_cdf(values)
        if method == "cdf"
        else np.array([brentq(lambda x, p=p: mixture_cdf(x) - p, 0, 30) for p in values])
    )
    result = getattr(model, method)(argument)
    np.testing.assert_allclose(asnumpy(result.values), expected, rtol=1e-11, atol=1e-12)
    assert result.n_sims == len(values)
    assert constant.n_sims == 1
    if result.n_sims > 1:
        assert constant.coupled_variable_group is group
        assert result.coupled_variable_group is not group


@pytest.mark.parametrize("parameter", ["rate", "weight", "both"])
@pytest.mark.parametrize("selection", [None, 0, 1])
def test_hyperexponential_singleton_generation_broadcast(parameter, selection):
    """One-row component arrays broadcast without changing the RNG draw order."""
    rate = StochasticScalar([2.0]) if parameter != "weight" else 2.0
    weight = StochasticScalar([1.0]) if parameter != "rate" else 1.0
    hyper = HyperExponential([weight], [rate])
    lower = StochasticScalar([10.0, 20.0, 30.0])
    model = (
        hyper
        if selection is None
        else WeightedDistribution(
            [hyper, Uniform(lower, lower + 1)], [1, 1], model_indices=StochasticScalar([selection])
        )
    )
    rng = create_random_generator(629)
    result = model.generate(3, rng)
    reference = HostReplay(629)
    reference.uniform(size=3)
    expected = -np.log1p(-reference.uniform(size=3)) / 2
    if selection is not None:
        other = np.array([10, 20, 30]) + reference.uniform(size=3)
        if selection == 1:
            expected = other
        assert result.coupled_variable_group is lower.coupled_variable_group
    np.testing.assert_allclose(asnumpy(result.values), expected, rtol=1e-13)
    np.testing.assert_array_equal(asnumpy(rng.uniform(size=3)), reference.uniform(size=3))
    for source in (rate, weight):
        if isinstance(source, StochasticScalar):
            assert source.n_sims == 1
            assert result.coupled_variable_group is not source.coupled_variable_group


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
    rng = create_random_generator(191)
    result = model.generate(3, rng)
    reference = HostReplay(191)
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
    compound = FrequencySeverityModel(_FixedFrequency(), model).generate(3, create_random_generator(192))
    reference = HostReplay(192)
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


@pytest.mark.parametrize("method", ["cdf", "invcdf"])
@pytest.mark.parametrize("shape", [(2,), (2, 3), (3, 1)])
def test_invalid_raw_probability_shape_does_not_merge_parameters(method, shape):
    """Reject incompatible raw inputs before component arithmetic can couple bounds."""
    lower = StochasticScalar([0.0, 1.0, 2.0])
    upper = StochasticScalar([3.0, 4.0, 5.0])
    groups = (lower.coupled_variable_group, upper.coupled_variable_group)
    model = WeightedDistribution([Uniform(lower, upper), Uniform(10, 20)], [1, 1], model_indices=StochasticScalar([0]))
    with pytest.raises(ValueError):
        getattr(model, method)(xp.full(shape, 0.5))
    assert lower.coupled_variable_group is groups[0]
    assert upper.coupled_variable_group is groups[1]
    np.testing.assert_array_equal(asnumpy(lower.values), [0, 1, 2])
    np.testing.assert_array_equal(asnumpy(upper.values), [3, 4, 5])


@pytest.mark.parametrize("method", ["cdf", "invcdf"])
@pytest.mark.parametrize("values", [0.5, [0.5], [0.25, 0.5, 0.75]])
def test_raw_scalar_singleton_and_scenario_inputs_broadcast(method, values):
    """Raw-input preflight permits every supported one-dimensional broadcast."""
    lower = StochasticScalar([0.0, 1.0, 2.0])
    model = WeightedDistribution(
        [Uniform(lower, lower + 4), Uniform(10, 20)], [1, 1], model_indices=StochasticScalar([0])
    )
    raw = np.asarray(values)
    expected = np.clip((raw - np.arange(3)) / 4, 0, 1) if method == "cdf" else np.arange(3) + 4 * raw
    np.testing.assert_allclose(asnumpy(getattr(model, method)(raw).values), expected)


def _hyper_component(mode):
    weight = StochasticScalar([0.2, 0.5, 0.8]) if mode != "rates" else 0.4
    rate = StochasticScalar([0.5, 1.0, 2.0]) if mode != "weights" else 0.5
    hyper = HyperExponential([weight, 1 - weight], [rate, 3.0], loc=1.0)
    weights = np.array([0.2, 0.5, 0.8]) if mode != "rates" else np.full(3, 0.4)
    rates = np.array([0.5, 1.0, 2.0]) if mode != "weights" else np.full(3, 0.5)
    sources = [value for value in (weight, rate) if isinstance(value, StochasticScalar)]
    return hyper, weights, rates, sources


@pytest.mark.parametrize("mode", ["rates", "weights", "both"])
@pytest.mark.parametrize("selection", [[0], [1], [0, 1, 0]])
def test_nested_hyperexponential_probabilities_follow_all_sources(mode, selection):
    """Nested exponential mixtures retain weight/rate ancestry and independent roots."""
    hyper, weights, rates, sources = _hyper_component(mode)
    choices = StochasticScalar(selection)
    model = WeightedDistribution([hyper, Uniform(10, 20)], [1, 1], model_indices=choices)
    selected = np.broadcast_to(selection, (3,))
    expected_cdf = np.where(selected == 0, weights * -np.expm1(-rates) + (1 - weights) * -np.expm1(-3), 0)
    probabilities = np.array([0.2, 0.5, 0.8])
    expected_quantiles = np.array(
        [
            brentq(lambda x, w=w, r=r, p=p: w * -np.expm1(-r * (x - 1)) + (1 - w) * -np.expm1(-3 * (x - 1)) - p, 1, 100)
            if choice == 0
            else 10 + 10 * p
            for w, r, p, choice in zip(weights, rates, probabilities, selected, strict=True)
        ]
    )
    cdf = model.cdf(2.0)
    quantiles = model.invcdf(probabilities)
    np.testing.assert_allclose(asnumpy(cdf.values), expected_cdf, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(asnumpy(quantiles.values), expected_quantiles, rtol=1e-11, atol=1e-11)
    for result in (cdf, quantiles):
        assert all(result.coupled_variable_group is source.coupled_variable_group for source in sources)
    apply_copula(
        [StochasticScalar([0, 1, 2]), sources[0]],
        [StochasticScalar([0, 1, 2]), StochasticScalar([2, 1, 0])],
    )
    np.testing.assert_allclose(asnumpy(cdf.values), expected_cdf[::-1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(asnumpy(quantiles.values), expected_quantiles[::-1], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("mode", ["rates", "weights", "both"])
@pytest.mark.parametrize("selection", [[0], [1], [0, 1, 0]])
def test_hyperexponential_compound_parameters_expand_per_claim(mode, selection):
    """Standalone and nested mixtures use each event's original simulation parameters."""
    for nested in (False, True):
        hyper, weights, rates, sources = _hyper_component(mode)
        choices = StochasticScalar(selection)
        model = WeightedDistribution([hyper, Uniform(10, 20)], [1, 1], model_indices=choices) if nested else hyper
        result = FrequencySeverityModel(_FixedFrequency(), model).generate(3, create_random_generator(611))
        indices = np.array([0, 0, 2, 2, 2])
        reference = HostReplay(611)
        mixture_u, exponential_u = reference.uniform(size=5), reference.uniform(size=5)
        rate = np.where(mixture_u <= weights[indices], rates[indices], 3.0)
        expected = 1 - np.log1p(-exponential_u) / rate
        if nested:
            uniform = 10 + 10 * reference.uniform(size=5)
            selected = np.broadcast_to(selection, (3,))[indices]
            expected = np.where(selected == 0, expected, uniform)
        np.testing.assert_allclose(asnumpy(result.values), expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(asnumpy(result.sim_index), indices)
        assert all(result.coupled_variable_group is source.coupled_variable_group for source in sources)
        for source, expected_source in zip(
            sources, [weights, rates] if mode == "both" else [rates if mode == "rates" else weights], strict=True
        ):
            np.testing.assert_array_equal(asnumpy(source.values), expected_source)
