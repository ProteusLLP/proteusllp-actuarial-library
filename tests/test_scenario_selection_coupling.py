"""Ranks follow their variable, and resampled values follow their simulation index."""

import numpy as np
import pytest

from pal import FreqSevSims, ProteusVariable, StochasticScalar
from pal.copulas import apply_copula
from tests._assertions import assert_array_equal

_ASCENDING = [0.1, 0.2, 0.3, 0.4]
_DESCENDING = [0.4, 0.3, 0.2, 0.1]


def _reorder(variable: StochasticScalar) -> None:
    """Make a variable countermonotonic with an independent ascending driver."""
    apply_copula(
        [StochasticScalar(_ASCENDING), variable], [StochasticScalar(_ASCENDING), StochasticScalar(_DESCENDING)]
    )


def test_ranks_follow_later_reordering() -> None:
    """Ranks taken before a copula still describe the variable afterwards."""
    variable = StochasticScalar([10.0, 40.0, 20.0, 30.0])
    ranks = variable.ranks
    assert_array_equal(ranks, [0, 3, 1, 2])
    assert ranks.coupled_variable_group is variable.coupled_variable_group

    _reorder(variable)

    assert_array_equal(variable, [40.0, 30.0, 20.0, 10.0])
    assert_array_equal(ranks, [3, 2, 1, 0])


def test_ranks_do_not_couple_independent_variables() -> None:
    """Comparing the ranks of two variables as arrays leaves them independent."""
    first, second = StochasticScalar([1.0, 3.0, 2.0]), StochasticScalar([5.0, 4.0, 6.0])
    ranks = first.ranks, second.ranks
    assert ranks[0].coupled_variable_group is not ranks[1].coupled_variable_group


def _model() -> ProteusVariable:
    scalar = StochasticScalar([10.0, 20.0, 30.0, 40.0])
    return ProteusVariable(
        "item",
        {
            "scalar": scalar,
            "nested": ProteusVariable("line", {"double": scalar * 2.0}),
            "independent": StochasticScalar([1.0, 2.0, 3.0, 4.0]),
        },
    )


def test_selected_simulations_follow_the_index_and_not_their_source() -> None:
    """Every selected leaf joins the index's group and leaves the source groups alone."""
    source = _model()
    index = StochasticScalar([3, 0, 2, 1])
    selected = source.get_value_at_sim(index)
    leaves = selected["scalar"], selected["nested"]["double"], selected["independent"]

    assert all(leaf.coupled_variable_group is index.coupled_variable_group for leaf in leaves)
    assert index.coupled_variable_group is not source["scalar"].coupled_variable_group
    assert source["scalar"].coupled_variable_group is not source["independent"].coupled_variable_group
    assert len(index.coupled_variable_group) == 4

    _reorder(source["scalar"])
    assert_array_equal(source["scalar"], [40.0, 30.0, 20.0, 10.0])
    assert_array_equal(selected["scalar"], [40.0, 10.0, 30.0, 20.0])

    _reorder(selected["nested"]["double"])
    assert_array_equal(selected["nested"]["double"], [80.0, 60.0, 40.0, 20.0])
    assert_array_equal(selected["scalar"], [40.0, 30.0, 20.0, 10.0])
    assert_array_equal(selected["independent"], [4.0, 3.0, 2.0, 1.0])
    assert_array_equal(index, [3, 2, 1, 0])


def test_selected_scalars_and_events_stay_aligned_when_the_simulation_count_changes() -> None:
    """Scalar and event leaves are selected with the same coupling contract."""
    events = FreqSevSims([0, 1, 1], [5.0, 1.0, 2.0], 2)
    source = ProteusVariable("item", {"events": events, "aggregate": events.aggregate()})
    index = StochasticScalar([1, 0, 0, 1])
    selected = source.get_value_at_sim(index)

    assert selected["aggregate"].coupled_variable_group is selected["events"].coupled_variable_group
    assert selected["aggregate"].coupled_variable_group is index.coupled_variable_group
    assert events.coupled_variable_group is not index.coupled_variable_group

    _reorder(selected["aggregate"])
    assert_array_equal(selected["aggregate"], [5.0, 5.0, 3.0, 3.0])
    assert_array_equal(selected["events"].aggregate(), selected["aggregate"])
    assert_array_equal(events.aggregate(), [5.0, 3.0])


def test_single_simulations_are_selected_repeatedly() -> None:
    """Every entry has the simulations of the index, whatever the source had."""
    constant, events = StochasticScalar([7.0]), FreqSevSims([0, 0], [1.0, 2.0], 1)
    index = StochasticScalar([0, 0, 0])

    selected = ProteusVariable("item", {"constant": constant, "events": events}).get_value_at_sim(index)

    assert_array_equal(selected["constant"], [7.0, 7.0, 7.0])
    assert_array_equal(selected["events"].values, [1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    assert_array_equal(selected["events"].sim_index, [0, 0, 1, 1, 2, 2])
    assert all(leaf.coupled_variable_group is index.coupled_variable_group for leaf in selected)
    assert_array_equal((selected["events"] + index).aggregate(), [3.0, 3.0, 3.0])
    assert len(constant.coupled_variable_group) == len(events.coupled_variable_group) == 1


def test_constant_has_a_value_in_every_simulation() -> None:
    """A single value next to full simulations can be selected at any position."""
    source = ProteusVariable("item", {"loss": StochasticScalar([1.0, 2.0, 3.0]), "rate": StochasticScalar([0.5])})
    selected = source.get_value_at_sim(StochasticScalar([2, 0]))
    assert_array_equal(selected["loss"], [3.0, 1.0])
    assert_array_equal(selected["rate"], [0.5, 0.5])


@pytest.mark.parametrize("positions", [[0.0, np.inf], [0.0, np.nan], [0.0, 0.5], [True, False], [0j, 1j]])
@pytest.mark.parametrize("source", [StochasticScalar([1.0, 2.0]), FreqSevSims([0, 1], [1.0, 2.0], 2)])
def test_positions_must_be_finite_whole_numbers(
    positions: list[complex], source: StochasticScalar | FreqSevSims
) -> None:
    """Nothing is converted to a position that was not meant."""
    with pytest.raises(IndexError, match="whole numbers"):
        ProteusVariable("item", {"a": source}).get_value_at_sim(StochasticScalar(positions))
