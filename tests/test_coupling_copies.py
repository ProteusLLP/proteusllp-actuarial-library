"""Copied and pickled variables keep valid coupling groups."""

import copy
import gc
import pickle
import typing as t
import weakref
from collections.abc import Callable
from functools import partial

import pytest

from pal import FreqSevSims, ProteusVariable, StochasticScalar
from pal.copulas import apply_copula
from pal.distributions import Normal
from tests._assertions import assert_allclose, assert_array_equal, host_values


def _load(data: bytes) -> t.Any:
    return pickle.loads(data)  # noqa: S301  (only data pickled by these tests)


def _pickle_round_trip(value: t.Any, protocol: int) -> t.Any:
    return _load(pickle.dumps(value, protocol=protocol))


_DETACHED_COPIES = [
    pytest.param(copy.deepcopy, id="deepcopy"),
    *(
        pytest.param(partial(_pickle_round_trip, protocol=protocol), id=f"pickle-{protocol}")
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
    ),
]


def _reverse(variable: StochasticScalar) -> None:
    """Reverse a variable already in ascending order, with a copula against an ascending driver."""
    n_sims = variable.n_sims
    driver = StochasticScalar(list(range(n_sims)))
    samples = [StochasticScalar(list(range(n_sims))), StochasticScalar(list(range(n_sims, 0, -1)))]
    apply_copula([driver, variable], samples)


@pytest.mark.parametrize("duplicate", _DETACHED_COPIES)
def test_copula_on_detached_copy_reorders_the_copy_and_not_the_original(duplicate: Callable[[t.Any], t.Any]) -> None:
    """The copy tracks itself; the original keeps its simulations and its group."""
    original = StochasticScalar([1.0, 2.0, 3.0, 4.0])
    duplicated = duplicate(original)

    assert list(map(id, duplicated.coupled_variable_group)) == [id(duplicated)]
    assert list(map(id, original.coupled_variable_group)) == [id(original)]
    assert original not in duplicated.coupled_variable_group

    _reverse(duplicated)

    assert_array_equal(duplicated, [4.0, 3.0, 2.0, 1.0])
    assert_array_equal(original, [1.0, 2.0, 3.0, 4.0])


@pytest.mark.parametrize("duplicate", _DETACHED_COPIES)
def test_arithmetic_with_detached_copy_does_not_couple_the_original(duplicate: Callable[[t.Any], t.Any]) -> None:
    """Merging the copy's group must not move the original into another group."""
    original = StochasticScalar([1.0, 2.0, 3.0])
    group = original.coupled_variable_group
    other = StochasticScalar([5.0, 6.0, 7.0])
    duplicated = duplicate(original)

    total = other + duplicated

    assert original.coupled_variable_group is group
    assert total.coupled_variable_group is duplicated.coupled_variable_group is other.coupled_variable_group
    assert len(total.coupled_variable_group) == 3


@pytest.mark.parametrize("duplicate", _DETACHED_COPIES)
def test_variables_copied_together_keep_their_group_boundaries(duplicate: Callable[[t.Any], t.Any]) -> None:
    """Scalars and events copied in one operation stay aligned; independent leaves stay independent."""
    events = FreqSevSims([0, 1, 1, 3], [1.0, 2.0, 3.0, 9.0], 4)
    aggregate = events.aggregate()
    other = StochasticScalar([8.0, 6.0, 7.0, 5.0])
    model = {"events": events, "nested": ProteusVariable("line", {"aggregate": aggregate, "other": other})}

    copied = duplicate(model)
    copied_events, nested = copied["events"], copied["nested"]
    assert copied_events.coupled_variable_group is nested["aggregate"].coupled_variable_group
    assert copied_events.coupled_variable_group is not nested["other"].coupled_variable_group
    assert len(copied_events.coupled_variable_group) == 2

    samples = [StochasticScalar([0.1, 0.2, 0.3, 0.4]), StochasticScalar([0.4, 0.3, 0.2, 0.1])]
    apply_copula([nested["other"], nested["aggregate"]], samples)

    # The other variable has ranks 3, 1, 2, 0 and is countermonotonic with the
    # aggregate, whose ascending values are 0, 1, 5, 9.
    assert_array_equal(nested["aggregate"], [0.0, 5.0, 1.0, 9.0])
    assert_array_equal(copied_events.aggregate(), nested["aggregate"])
    assert_array_equal(aggregate, [1.0, 5.0, 0.0, 9.0])
    assert_array_equal(events.sim_index, [0, 1, 1, 3])


@pytest.mark.parametrize("duplicate", _DETACHED_COPIES)
def test_separate_copies_are_independent_of_each_other(duplicate: Callable[[t.Any], t.Any]) -> None:
    """Only variables copied in the same operation share a new group."""
    original = StochasticScalar([1.0, 2.0, 3.0])
    first, second = duplicate(original), duplicate(original)
    assert first.coupled_variable_group is not second.coupled_variable_group

    _reverse(first)

    assert_array_equal(first, [3.0, 2.0, 1.0])
    assert_array_equal(second, [1.0, 2.0, 3.0])


@pytest.mark.parametrize("duplicate", _DETACHED_COPIES)
def test_copied_distribution_stays_coupled_to_its_copied_parameter(duplicate: Callable[[t.Any], t.Any]) -> None:
    """A stochastic parameter and its distribution are copied as one model."""
    mean = StochasticScalar([10.0, 20.0, 30.0])
    copied_mean, distribution = duplicate((mean, Normal(mean, 1e-9)))

    losses = distribution.generate(3)
    assert losses.coupled_variable_group is copied_mean.coupled_variable_group
    assert losses.coupled_variable_group is not mean.coupled_variable_group

    _reverse(losses)
    assert_array_equal(copied_mean, [30.0, 20.0, 10.0])
    assert_allclose(losses, copied_mean, atol=1e-6)
    assert_array_equal(mean, [10.0, 20.0, 30.0])


def test_shallow_copy_is_a_tracked_member_of_the_original_group() -> None:
    """Shallow copies follow the original, including after groups merge."""
    original = StochasticScalar([1.0, 2.0, 3.0])
    copied = copy.copy(original)
    group = original.coupled_variable_group
    assert copied.coupled_variable_group is group
    assert sorted(map(id, group)) == sorted([id(original), id(copied)])

    # The group of the original is absorbed into another one here.
    linked = StochasticScalar([0.0, 0.0, 0.0]) + original
    assert copied.coupled_variable_group is linked.coupled_variable_group is original.coupled_variable_group

    _reverse(original)
    assert_array_equal(original, [3.0, 2.0, 1.0])
    assert_array_equal(copied, original)


def test_shallow_copy_of_events_follows_simulation_reordering() -> None:
    """Event assignments of a shallow copy move with the original."""
    events = FreqSevSims([0, 1, 1, 2], [1.0, 1.0, 2.0, 9.0], 3)
    copied = copy.copy(events)

    _reverse(events.aggregate())

    assert_array_equal(events.aggregate(), [9.0, 3.0, 1.0])
    assert_array_equal(copied.sim_index, events.sim_index)
    assert_array_equal((copied - events).values, [0.0, 0.0, 0.0, 0.0])


def test_unpickled_identifiers_do_not_collide_with_live_variables() -> None:
    """A stale identifier would replace a live variable in a shared group."""
    original = StochasticScalar([1.0, 2.0, 3.0])
    data = pickle.dumps(original)
    first, second = _load(data), _load(data)

    total = original + first + second

    members = {id(member) for member in total.coupled_variable_group}
    assert {id(original), id(first), id(second), id(total)} <= members


@pytest.mark.parametrize("duplicate", [copy.copy, *_DETACHED_COPIES])
def test_copies_do_not_extend_variable_lifetimes(duplicate: Callable[[t.Any], t.Any]) -> None:
    """Groups still hold weak references after copying."""
    original = StochasticScalar([1.0, 2.0, 3.0])
    copied = duplicate(original)
    original_ref, copied_ref = weakref.ref(original), weakref.ref(copied)
    del copied
    gc.collect()
    assert copied_ref() is None
    assert len(original.coupled_variable_group) == 1

    copied = duplicate(original)
    del original
    gc.collect()
    assert original_ref() is None
    assert host_values(copied).tolist() == [1.0, 2.0, 3.0]
    assert len(copied.coupled_variable_group) == 1
