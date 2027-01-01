"""Large coupling groups are merged and reordered without repeated work."""

import numpy as np
import pytest

from pal import FreqSevSims, StochasticScalar
from pal._maths import xp
from pal.copulas import apply_copula
from pal.couplings import CouplingGroup, ProteusStochasticVariable
from tests._assertions import assert_array_equal

_REORDERING = np.array([3, 0, 2, 1])


def _reorder_with(variable: StochasticScalar) -> None:
    """Move the simulations of an increasing variable to a fixed new order."""
    increasing = np.arange(4.0)
    apply_copula(
        [StochasticScalar(increasing), variable],
        [StochasticScalar(increasing), StochasticScalar(_REORDERING)],
    )


@pytest.mark.parametrize("total_first", [True, False])
def test_running_total_moves_each_variable_a_fixed_number_of_times(
    total_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cost of a sum does not depend on the order of its operands."""
    moves = 0
    add = CouplingGroup.add

    def count(group: CouplingGroup, variable: ProteusStochasticVariable) -> None:
        nonlocal moves
        moves += 1
        add(group, variable)

    monkeypatch.setattr(CouplingGroup, "add", count)
    total = StochasticScalar(np.zeros(4))
    variables = [total]
    for _ in range(100):
        variable = StochasticScalar(np.arange(4.0))
        total = total + variable if total_first else variable + total
        variables += [variable, total]

    # Each step adds one variable and one result to the group.
    assert moves <= 2 * 100 + 1
    assert len(total.coupled_variable_group) == len(variables) == 201
    assert all(variable.coupled_variable_group is total.coupled_variable_group for variable in variables)


@pytest.mark.parametrize("large_position", [0, 1])
def test_copula_retains_the_larger_group(large_position: int) -> None:
    """Every variable of both groups moves with the surviving group."""
    large, small = StochasticScalar(np.arange(4.0)), StochasticScalar(np.arange(4.0))
    derived = [large * i for i in range(5)]
    group = large.coupled_variable_group
    margins = [large, small] if large_position == 0 else [small, large]

    apply_copula(margins, [StochasticScalar(np.arange(4.0)), StochasticScalar(_REORDERING)])

    assert all(variable.coupled_variable_group is group for variable in (large, small, *derived))
    assert len(group) == 7
    assert_array_equal(margins[1], _REORDERING)
    for i, variable in enumerate(derived):
        assert_array_equal(variable, large.values * i)


def test_event_results_share_their_index_after_a_copula() -> None:
    """Layers of the same events need one simulation index, not one each."""
    events = FreqSevSims([0, 1, 1, 2, 3, 3], [0.0, 0.5, 0.5, 2.0, 1.0, 2.0], 4)
    layers = [np.minimum(events, limit) for limit in (0.5, 1.0, 1.5)]
    separate = events.copy()
    aggregate = events.aggregate()
    assert all(layer.sim_index is events.sim_index for layer in layers)
    original = events.sim_index

    _reorder_with(aggregate)

    expected = np.argsort(_REORDERING)[[0, 1, 1, 2, 3, 3]]
    assert_array_equal(events.sim_index, expected)
    assert all(layer.sim_index is events.sim_index for layer in layers)
    # Events with an index of their own are reordered in the same way, once.
    assert separate.sim_index is not events.sim_index
    assert_array_equal(separate.sim_index, expected)
    assert_array_equal(original, [0, 1, 1, 2, 3, 3])
    assert_array_equal(events.aggregate(), aggregate)


def test_repeated_reordering_of_shared_and_separate_indices() -> None:
    """Arrays released during one reordering cannot be confused with later ones."""
    rng = np.random.default_rng(31)
    n_sims, sim_index = 50, np.sort(rng.integers(0, 50, 200))
    events = FreqSevSims(sim_index, rng.uniform(size=200), n_sims)
    derived = [events * 1.0 if i % 2 else events.copy() for i in range(40)]
    expected = sim_index
    for _ in range(20):
        order = rng.permutation(n_sims)
        events.coupled_variable_group.reorder(xp.asarray(order))
        expected = np.argsort(order)[expected]
        for variable in (events, *derived):
            assert_array_equal(variable.sim_index, expected)
    assert len({id(variable.sim_index) for variable in (events, *derived)}) == 21
