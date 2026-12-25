"""Finite empirical mixtures use observed support, not the count lattice."""

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import xp
from pal.empirical import Empirical
from pal.maths import asnumpy
from pal.model_averaging import WeightedDistribution


@pytest.mark.parametrize("shift", [0.0, -3.5])
@pytest.mark.parametrize("reverse", [False, True])
def test_empirical_mixture_quantiles_match_finite_law(shift, reverse):
    components = [Empirical(np.array([0.2, 0.7]) + shift), Empirical(np.array([1.2, 1.8]) + shift)]
    if reverse:
        components.reverse()
    mixture = WeightedDistribution(components, [1, 1])
    probabilities = np.array([0, 0.1, 0.25, np.nextafter(0.25, 1), 0.5, 0.6, 0.9, 1])
    expected = np.array([0.2, 0.2, 0.2, 0.7, 0.7, 1.2, 1.8, 1.8]) + shift
    np.testing.assert_array_equal(asnumpy(mixture.invcdf(probabilities)), expected)
    stochastic = StochasticScalar(probabilities)
    result = mixture.invcdf(stochastic)
    np.testing.assert_array_equal(asnumpy(result.values), expected)
    assert result.coupled_variable_group is stochastic.coupled_variable_group
    for probability, reference in zip(probabilities, expected, strict=True):
        assert mixture.invcdf(float(probability)) == reference


def test_empirical_mixture_ties_weights_and_inactive_support():
    mixture = WeightedDistribution(
        [Empirical([0.2, 0.2, 0.7], [1, 2, 1]), Empirical([0.2, 1.8]), Empirical([-1e6, 1e6])],
        [2, 1, 0],
    )
    # Masses at .2, .7 and 1.8 are 2/3, 1/6 and 1/6.
    probabilities = np.array([[0, 0.5, 0.7], [0.8, 0.9, 1]])
    np.testing.assert_array_equal(asnumpy(mixture.invcdf(probabilities)), [[0.2, 0.2, 0.7], [0.7, 1.8, 1.8]])


def test_single_empirical_component_and_invalid_probabilities():
    law = Empirical([0.2, 0.7, 1.2])
    mixture = WeightedDistribution([law], [1])
    p = np.array([0, 0.2, 0.5, 0.9, 1])
    np.testing.assert_array_equal(asnumpy(mixture.invcdf(p)), asnumpy(law.invcdf(p)))
    for invalid in [-0.1, 1.1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="probabilities"):
            mixture.invcdf(invalid)


def test_selected_empirical_models_still_delegate_to_each_component():
    indices = StochasticScalar([1, 0])
    probabilities = StochasticScalar([0.5, 0.9])
    mixture = WeightedDistribution([Empirical([0.2, 0.7]), Empirical([1.2, 1.8])], [1, 1], model_indices=indices)
    result = mixture.invcdf(probabilities)
    np.testing.assert_array_equal(asnumpy(result.values), [1.2, 0.7])
    assert result.coupled_variable_group is indices.coupled_variable_group
    assert result.coupled_variable_group is probabilities.coupled_variable_group


def test_empirical_mixture_quantiles_do_not_transfer_device_arrays(monkeypatch):
    if xp is np:
        pytest.skip("Requires the GPU backend or strict simulated GPU")
    mixture = WeightedDistribution([Empirical([0.2, 0.7]), Empirical([1.2, 1.8])], [1, 1])
    probabilities = StochasticScalar([0.25, 0.9])

    def reject_host_transfer(*args, **kwargs):
        raise AssertionError("Unexpected device-to-host transfer")

    with monkeypatch.context() as patch:
        patch.setattr(xp, "asnumpy", reject_host_transfer)
        result = mixture.invcdf(probabilities)
        assert isinstance(result.values, xp.ndarray)
    np.testing.assert_array_equal(asnumpy(result.values), [0.2, 1.8])
