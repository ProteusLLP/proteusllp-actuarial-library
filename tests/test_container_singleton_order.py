"""Named containers accept stochastic constants in every label order."""

from itertools import permutations

import numpy as np
import pytest

from pal import ProteusVariable, StochasticScalar
from pal._maths import asnumpy, xp


@pytest.mark.parametrize("order", list(permutations(["constant", "scalar", "a", "b"])))
def test_container_constants_preserve_axis_values_and_coupling(order):
    constant = StochasticScalar([2])
    a = StochasticScalar([0, 1, -2])
    b = StochasticScalar([3, 0, 5])
    entries = {"constant": constant, "scalar": -1, "a": a, "b": b}
    groups = [item.coupled_variable_group for item in [constant, a, b]]
    container = ProteusVariable("component", {key: entries[key] for key in order})
    assert container.n_sims == 3
    assert list(container.values) == list(order)
    assert all(item.coupled_variable_group is group for item, group in zip([constant, a, b], groups, strict=True))
    total = container.sum()
    any_result = container.any()
    all_result = container.all()
    references = [(total, [4, 2, 4]), (any_result, [True, True, True]), (all_result, [False, False, True])]
    for result, expected in references:
        assert isinstance(result.values, xp.ndarray)
        np.testing.assert_array_equal(asnumpy(result.values), expected)
        assert result.coupled_variable_group is a.coupled_variable_group is b.coupled_variable_group
    assert constant.coupled_variable_group is groups[0]
    assert constant.coupled_variable_group is not a.coupled_variable_group
    for variable in list(a.coupled_variable_group):
        variable._reorder_sims([2, 0, 1])
    for result, expected in references:
        np.testing.assert_array_equal(asnumpy(result.values), np.asarray(expected)[[2, 0, 1]])
    np.testing.assert_array_equal(asnumpy(constant.values), [2])


@pytest.mark.parametrize("order", list(permutations(["constant", "short", "long"])))
def test_container_constant_does_not_hide_incompatible_full_axes(order):
    entries = {
        "constant": StochasticScalar([2]),
        "short": StochasticScalar([1, 2]),
        "long": StochasticScalar([1, 2, 3]),
    }
    groups = [item.coupled_variable_group for item in entries.values()]
    with pytest.raises(ValueError, match="simulations do not match"):
        ProteusVariable("component", {key: entries[key] for key in order})
    assert all(item.coupled_variable_group is group for item, group in zip(entries.values(), groups, strict=True))


def test_singleton_only_container_still_has_one_simulation():
    source = ProteusVariable("component", {"a": StochasticScalar([2]), "b": StochasticScalar([3])})
    assert source.n_sims == 1
    np.testing.assert_array_equal(asnumpy(source.sum().values), [5])
