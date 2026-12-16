"""Mixture probabilities respect common scales and inactive components."""

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import asnumpy, xp
from pal.distributions import Exponential, Gamma, Normal, Uniform, WeightedDistribution
from tests._assertions import assert_allclose, assert_array_equal


@pytest.mark.parametrize(
    "scale", [np.finfo(float).smallest_subnormal, 1e-300, 1e-100, 1.0, 1e100, 1e308, np.finfo(float).max]
)
def test_common_weight_scale_preserves_the_mixture(scale: float) -> None:
    """Equal finite weights retain an exact half/half bounded probability law."""
    model = WeightedDistribution([Uniform(0, 1), Uniform(2, 3)], [scale, scale])
    assert_array_equal(model.weights, [0.5, 0.5])
    assert_allclose(model.cdf(np.array([-1, 0, 0.5, 1, 1.5, 2, 2.5, 3, 4])), [0, 0, 0.25, 0.5, 0.5, 0.5, 0.75, 1, 1])
    assert_allclose(
        model.invcdf([0, 0.125, 0.25, 0.499, 0.501, 0.75, 0.875, 1]), [0, 0.25, 0.5, 0.998, 2.002, 2.5, 2.75, 3]
    )
    assert_allclose(model.lev(np.array([0, 0.5, 1, 2, 2.5, 4])), [0, 0.4375, 0.75, 1.25, 1.4375, 1.5])

    # The categorical inverse uses one uniform before any component sampling.
    seed, count = 20261210, 128
    expected = np.random.default_rng(seed).random(count) >= 0.5
    selected = model.sample_models(count, rng=np.random.default_rng(seed))
    assert selected.model_indices is not None
    assert_array_equal(selected.model_indices.values, expected.astype(int))


@pytest.mark.parametrize("inactive", ["bounded", "wide", "unbounded"])
@pytest.mark.parametrize("reverse", [False, True])
def test_zero_weight_components_do_not_affect_marginal_quantiles(inactive: str, reverse: bool) -> None:
    """Support and interior quantiles equal the active Uniform's exact quantiles."""
    active = Uniform(0, 1)
    other = {"bounded": Uniform(-10, 20), "wide": Uniform(-1e100, 1e100), "unbounded": Normal(0, 1)}[inactive]
    components, weights = ([other, active], [0, 1]) if reverse else ([active, other], [1, 0])
    model = WeightedDistribution(components, weights)
    probabilities = np.array([[0.0, 0.125, 0.5], [0.75, 0.9, 1.0]])
    assert_array_equal(model.invcdf(probabilities), probabilities)
    assert_allclose(model.cdf(probabilities), probabilities)
    assert model.distributions == tuple(components)
    assert_array_equal(model.weights, weights)


def test_inactive_component_parameters_keep_existing_scenario_alignment() -> None:
    """Marginal quantile filtering preserves the declared stochastic sources."""
    unused_location = StochasticScalar([-1e100, 0.0, 1e100, 2e100])
    probabilities = StochasticScalar([0.1, 0.3, 0.7, 0.9])
    model = WeightedDistribution([Uniform(0, 1), Normal(unused_location, 1)], [1, 0])
    result = model.invcdf(probabilities)
    assert_array_equal(result.values, probabilities.values)
    assert isinstance(result.values, xp.ndarray)
    assert result.coupled_variable_group is probabilities.coupled_variable_group
    assert result.coupled_variable_group is unused_location.coupled_variable_group


def test_explicit_scenario_choices_preserve_selected_component_semantics() -> None:
    """A supplied model index continues to choose that component directly."""
    indices = StochasticScalar([0, 1])
    model = WeightedDistribution([Uniform(0, 1), Uniform(2, 3)], [1, 0], model_indices=indices)
    result = model.invcdf(0.25)
    assert_array_equal(result.values, [0.25, 2.25])
    assert result.coupled_variable_group is indices.coupled_variable_group


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_scalar_quantile_with_only_inactive_stochastic_parameters(reverse, probability):
    unused_location = StochasticScalar([2.0, 3.0])
    active, inactive = Uniform(0, 1), Normal(unused_location, 1)
    components, weights = ([inactive, active], [0, 1]) if reverse else ([active, inactive], [1, 0])
    result = WeightedDistribution(components, weights).invcdf(probability)
    assert result.n_sims == 2
    assert_array_equal(result.values, [probability, probability])
    assert result.coupled_variable_group is unused_location.coupled_variable_group
    assert_array_equal(unused_location.values, [2.0, 3.0])


def test_large_user_fit_weights_are_normalized() -> None:
    """Fitting uses the same stable model-weight normalization as construction."""
    result = WeightedDistribution.fit([1, 2, 3, 4, 5, 6, 8, 10], [Gamma, Exponential], model_weights=[1e308, 1e308])
    assert_array_equal(result.weights, [0.5, 0.5])
    assert_array_equal(result.distribution.weights, result.weights)
    assert float(asnumpy(result.distribution.cdf(np.inf))) == 1


@pytest.mark.parametrize("weights", [[0, 0], [-1, 1], [np.nan, 1], [np.inf, 1], [1]])
def test_weight_validation_remains_strict(weights: list[float]) -> None:
    """Nonfinite, negative, empty-mass and incorrectly sized weights are rejected."""
    with pytest.raises(ValueError, match="weights"):
        WeightedDistribution([Uniform(0, 1), Uniform(2, 3)], weights)
