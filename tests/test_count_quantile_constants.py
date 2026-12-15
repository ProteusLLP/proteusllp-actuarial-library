"""Count quantiles broadcast singleton constants on the validated scenario axis."""

import math

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import asnumpy, xp
from pal.distributions import Binomial, NegBinomial, Poisson


def _pmf_quantile(family, probability, first, second=None):
    """Sum the defining PMF instead of using a probability-function inverse."""
    mass = math.exp(-first) if family is Poisson else (1 - second) ** first if family is Binomial else second**first
    cumulative = mass
    for count in range(4096):
        if cumulative >= probability:
            return count
        k = count + 1
        mass *= (
            first / k
            if family is Poisson
            else (first - count) * second / (k * (1 - second))
            if family is Binomial
            else (first + count) * (1 - second) / k
        )
        cumulative += mass
    raise AssertionError("Reference PMF did not reach the supplied probability")


@pytest.mark.parametrize("family", [Binomial, NegBinomial])
@pytest.mark.parametrize("varying", [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)])
def test_count_quantiles_broadcast_constants_in_every_position(family, varying):
    arrays = [
        [0.17, 0.43, 0.71, 0.93] if 0 in varying else [0.63],
        ([4, 8, 12, 20] if family is Binomial else [0.5, 1.5, 3.5, 8.0]) if 1 in varying else [5.0],
        [0.2, 0.35, 0.6, 0.8] if 2 in varying else [0.4],
    ]
    sources = [StochasticScalar(values) for values in arrays]
    result = family(*sources[1:]).invcdf(sources[0])
    broadcast = np.broadcast_arrays(*[np.asarray(values) for values in arrays])
    expected = [_pmf_quantile(family, u, n, p) for u, n, p in zip(*broadcast, strict=True)]

    np.testing.assert_array_equal(asnumpy(result.values), expected)
    assert result.n_sims == 4
    assert isinstance(result.values, xp.ndarray)
    for source, values in zip(sources, arrays, strict=True):
        assert (source.coupled_variable_group is result.coupled_variable_group) == (source.n_sims == 4)
        np.testing.assert_array_equal(asnumpy(source.values), values)


@pytest.mark.parametrize("family", [Binomial, NegBinomial])
@pytest.mark.parametrize("varying", [(1,), (2,), (1, 2)])
def test_scalar_probability_with_constant_parameter_before_varying_parameter(family, varying):
    first = StochasticScalar(
        ([4, 8, 12, 20] if family is Binomial else [0.5, 1.5, 3.5, 8.0]) if 1 in varying else [5.0]
    )
    second = StochasticScalar([0.2, 0.35, 0.6, 0.8] if 2 in varying else [0.4])
    result = family(first, second).invcdf(0.63)
    arrays = np.broadcast_arrays(asnumpy(first.values), asnumpy(second.values))
    expected = [_pmf_quantile(family, 0.63, n, p) for n, p in zip(*arrays, strict=True)]
    np.testing.assert_array_equal(asnumpy(result.values), expected)
    assert result.n_sims == 4


def test_poisson_singleton_probability_keeps_parameter_and_result_alignment():
    probability = StochasticScalar([0.63])
    means = StochasticScalar([0.5, 2.0, 5.0, 12.0])
    result = Poisson(means).invcdf(probability)
    expected = [_pmf_quantile(Poisson, 0.63, mean) for mean in [0.5, 2.0, 5.0, 12.0]]
    np.testing.assert_array_equal(asnumpy(result.values), expected)
    assert means.coupled_variable_group is result.coupled_variable_group
    assert probability.coupled_variable_group is not result.coupled_variable_group
    order = [3, 1, 0, 2]
    for variable in list(result.coupled_variable_group):
        variable._reorder_sims(order)
    np.testing.assert_array_equal(asnumpy(result.values), np.asarray(expected)[order])
    np.testing.assert_array_equal(asnumpy(probability.values), [0.63])


def test_singleton_constants_do_not_hide_incompatible_full_axes():
    count = StochasticScalar([5.0])
    probability = StochasticScalar([0.2, 0.4, 0.6])
    success = StochasticScalar([0.2, 0.4, 0.6, 0.8])
    sources = [count, probability, success]
    groups = [source.coupled_variable_group for source in sources]
    with pytest.raises(ValueError, match="matching n_sims"):
        Binomial(count, success).invcdf(probability)
    assert all(source.coupled_variable_group is group for source, group in zip(sources, groups, strict=True))
