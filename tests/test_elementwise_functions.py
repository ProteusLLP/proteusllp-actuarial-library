"""NumPy functions which act on each simulation keep coupling on every PAL type."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pal import FreqSevSims, ProteusVariable, StochasticScalar
from pal.copulas import apply_copula
from tests._assertions import assert_allclose, assert_array_equal, host_values

_TABLE_X = [0.0, 1.0, 2.0]
_TABLE_Y = [0.0, 10.0, 40.0]
# No two simulations have the same value or aggregate, as copulas order ties at random.
_VALUES = np.array([0.2, 1.7, 0.9, 1.1, 2.3, 0.4])
_EVENT_SIMS = np.array([0, 1, 1, 3, 4, 5])
_REORDERING = np.array([3, 0, 5, 1, 4, 2])

_CASES: dict[str, Callable[[Any], Any]] = {
    "angle": lambda v: np.angle(v),
    "around": lambda v: np.around(v, 1),
    "atleast_1d": lambda v: np.atleast_1d(v),
    "broadcast_to": lambda v: np.broadcast_to(v, (6,)),
    "clip": lambda v: np.clip(v, 0.5, 1.5),
    "clip_keywords": lambda v: np.clip(a=v, a_min=0.5, a_max=None),
    "copy": lambda v: np.copy(v),
    "digitize": lambda v: np.digitize(v, _TABLE_X),
    "i0": lambda v: np.i0(v),
    "imag": lambda v: np.imag(v),
    "interp": lambda v: np.interp(v, _TABLE_X, _TABLE_Y),
    "interp_keywords": lambda v: np.interp(x=v, xp=_TABLE_X, fp=_TABLE_Y, right=-1.0),
    "isclose": lambda v: np.isclose(v, 1.1),
    "iscomplex": lambda v: np.iscomplex(v),
    "isin": lambda v: np.isin(v, [0.9, 1.1]),
    "isneginf": lambda v: np.isneginf(np.where(v > 1.0, v, -np.inf)),
    "isposinf": lambda v: np.isposinf(np.where(v > 1.0, v, np.inf)),
    "isreal": lambda v: np.isreal(v),
    "nan_to_num": lambda v: np.nan_to_num(v),
    "polyval": lambda v: np.polyval([1.0, -2.0, 0.5], v),
    "ravel": lambda v: np.ravel(v),
    "real": lambda v: np.real(v),
    "real_if_close": lambda v: np.real_if_close(v),
    "reshape": lambda v: np.reshape(v, -1),
    "round": lambda v: np.round(v),
    "searchsorted": lambda v: np.searchsorted(_TABLE_X, v),
    "select": lambda v: np.select([v > 1.5, v > 0.5], [v * 2, v], 0.0),
    "select_scalars": lambda v: np.select([v > 1.5, v > 0.5], [2.0, v], default=v * 10),
    "sinc": lambda v: np.sinc(v),
    "squeeze": lambda v: np.squeeze(v),
    "transpose": lambda v: np.transpose(v),
    "where": lambda v: np.where(v > 1.0, v, -1.0),
}


def _reorder(variable: StochasticScalar) -> None:
    """Move the simulations of a variable and its group to a fixed new order."""
    before = host_values(variable).copy()
    order = np.argsort(np.argsort(before))[_REORDERING]
    apply_copula(
        [StochasticScalar(np.arange(6.0)), variable], [StochasticScalar(np.arange(6.0)), StochasticScalar(order)]
    )
    assert_array_equal(variable, before[_REORDERING])


@pytest.mark.parametrize("name", _CASES)
def test_scalar_result_matches_numpy_and_follows_reordering(name: str) -> None:
    """Results hold NumPy's values before and after a copula moves the simulations."""
    function = _CASES[name]
    source = StochasticScalar(_VALUES)

    result = function(source)

    assert isinstance(result, StochasticScalar)
    assert_allclose(result, function(_VALUES), rtol=1e-12)
    assert result.coupled_variable_group is source.coupled_variable_group
    _reorder(source)
    assert_allclose(result, function(_VALUES)[_REORDERING], rtol=1e-12)


@pytest.mark.parametrize("name", _CASES)
def test_event_result_matches_numpy_and_follows_reordering(name: str) -> None:
    """Events keep their simulation when the aggregate loss is reordered."""
    function = _CASES[name]
    events = FreqSevSims(_EVENT_SIMS, _VALUES, 6)
    result = function(events)

    assert isinstance(result, FreqSevSims)
    assert_allclose(result.values, function(_VALUES), rtol=1e-12)
    assert result.coupled_variable_group is events.coupled_variable_group
    _reorder(events.aggregate())
    assert_array_equal(result.sim_index, np.argsort(_REORDERING)[_EVENT_SIMS])
    assert_array_equal(result.sim_index, events.sim_index)


@pytest.mark.parametrize("name", _CASES)
def test_function_applies_to_each_entry_of_a_variable(name: str) -> None:
    """Nested entries of any type give the same results as separate calls."""
    function = _CASES[name]
    scalar = StochasticScalar(_VALUES)
    events = FreqSevSims(_EVENT_SIMS, _VALUES * 2, 6)
    variable = ProteusVariable(
        "class", {"motor": ProteusVariable("peril", {"attritional": scalar}), "property": events}
    )

    result = function(variable)

    assert isinstance(result, ProteusVariable)
    assert result.dimensions == ["class", "peril"]
    attritional, property_events = result["motor"]["attritional"], result["property"]
    assert_allclose(attritional, function(_VALUES), rtol=1e-12)
    assert_allclose(property_events.values, function(_VALUES * 2), rtol=1e-12)
    assert attritional.coupled_variable_group is scalar.coupled_variable_group
    assert property_events.coupled_variable_group is events.coupled_variable_group
    assert scalar.coupled_variable_group is not events.coupled_variable_group


def test_every_elementwise_operand_is_coupled() -> None:
    """Conditions, limits and choices nested in lists all determine the result."""
    x, lower, choice, default = (StochasticScalar(_VALUES[np.roll(np.arange(6), i)]) for i in range(4))

    result = np.select([x > 1], [np.clip(choice, lower, None)], default)

    expected = np.where(host_values(x) > 1, np.maximum(host_values(choice), host_values(lower)), host_values(default))
    assert_allclose(result, expected)
    assert all(value.coupled_variable_group is result.coupled_variable_group for value in (x, lower, choice, default))


def test_variables_are_matched_by_entry_with_other_operands() -> None:
    """Scalars apply to every entry and variables to the entry of the same name."""
    first, second, scalar = StochasticScalar(_VALUES), StochasticScalar(_VALUES[::-1]), StochasticScalar(_VALUES + 1)
    losses = ProteusVariable("line", {"a": first, "b": second})
    # Entries are matched by name, not by position.
    limits = ProteusVariable("line", {"b": 1.0, "a": 2.0})

    limited = np.clip(losses, None, limits)
    chosen = np.where(scalar > 2, losses, limits)

    assert_allclose(limited["a"], np.minimum(_VALUES, 2.0))
    assert_allclose(limited["b"], np.minimum(_VALUES[::-1], 1.0))
    assert_allclose(chosen["a"], np.where(_VALUES + 1 > 2, _VALUES, 2.0))
    assert_allclose(chosen["b"], np.where(_VALUES + 1 > 2, _VALUES[::-1], 1.0))
    assert chosen["a"].coupled_variable_group is scalar.coupled_variable_group


def test_variable_of_numbers_gives_numbers() -> None:
    """Statistics of a variable can be rounded or limited without becoming simulations."""
    means = ProteusVariable("line", {"a": 1.26, "b": 3.0})
    assert np.round(means, 1).values == {"a": 1.3, "b": 3.0}
    assert np.where(means > 2, means, 0.0).values == {"a": 0.0, "b": 3.0}
    assert all(isinstance(value, float) for value in np.clip(means, 0.0, 2.0).values.values())


def test_variables_with_different_entries_are_rejected() -> None:
    """An entry without a counterpart must not be dropped."""
    losses = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES)})
    with pytest.raises(ValueError, match="same entries"):
        np.clip(losses, None, ProteusVariable("line", {"a": 1.0}))


def test_lookup_table_is_not_coupled_to_the_result() -> None:
    """A simulated table may have any length and does not share the simulations."""
    x = StochasticScalar(_VALUES)
    table_x, table_y = StochasticScalar(_TABLE_X), StochasticScalar(_TABLE_Y)

    result = np.interp(x, table_x, table_y)

    assert_allclose(result, np.interp(_VALUES, _TABLE_X, _TABLE_Y))
    assert result.coupled_variable_group is x.coupled_variable_group
    assert table_x.coupled_variable_group is not x.coupled_variable_group
    assert len(table_y.coupled_variable_group) == 1


@pytest.mark.parametrize(
    "function",
    [
        lambda table, x: np.searchsorted(table, x),
        lambda table, x: np.polyval(table, x),
        lambda table, x: np.percentile(table, x * 10),
        lambda table, x: np.quantile(a=table, q=x / 10),
    ],
)
@pytest.mark.parametrize("same_size", [True, False])
def test_table_as_first_argument_is_not_coupled(function: Callable[[Any, Any], Any], same_size: bool) -> None:
    """NumPy offers the call to the table first, which does not make the result follow it."""
    table_values = np.sort(_VALUES) if same_size else _TABLE_X
    table, x = StochasticScalar(table_values), StochasticScalar(_VALUES)

    result = function(table, x)

    assert_allclose(result, function(table_values, _VALUES))
    assert result.coupled_variable_group is x.coupled_variable_group
    assert len(table.coupled_variable_group) == 1


def test_percentiles_at_the_levels_of_each_entry() -> None:
    """Percentiles are lookups if the levels are simulated, and statistics otherwise."""
    sample = np.sort(_VALUES)
    levels = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    result = np.percentile(sample, levels)
    assert_allclose(result["b"], np.percentile(sample, _VALUES * 2))
    assert result["b"].coupled_variable_group is levels["b"].coupled_variable_group
    events = FreqSevSims(_EVENT_SIMS, _VALUES, 6)
    assert_allclose(np.percentile(StochasticScalar(sample), events).values, np.percentile(sample, _VALUES))
    assert np.percentile(levels["a"], 50) == np.percentile(_VALUES, 50)


def test_events_can_be_looked_up_in_a_simulated_table() -> None:
    """Table entries are not matched with the simulations of the events."""
    events = FreqSevSims(_EVENT_SIMS, _VALUES, 6)
    table = StochasticScalar(_TABLE_X)
    assert_array_equal(np.searchsorted(table, events).values, np.searchsorted(_TABLE_X, _VALUES))
    assert_array_equal(np.isin(events, events + 0.2).values, np.isin(_VALUES, _VALUES + 0.2))
    assert table.coupled_variable_group is not events.coupled_variable_group


def test_events_as_a_lookup_table() -> None:
    """The looked-up events, not the table, give the result its simulations."""
    events = FreqSevSims([0, 1, 1], [0.0, 2.0, 1.0], 6)
    table = FreqSevSims([2, 2, 4, 5], [0.5, 1.0, 1.5, 3.0], 6)

    result = np.searchsorted(table, events)

    assert_array_equal(result.values, [0, 3, 1])
    assert_array_equal(result.sim_index, [0, 1, 1])
    assert result.coupled_variable_group is events.coupled_variable_group
    assert result.coupled_variable_group is not table.coupled_variable_group
    with pytest.raises(TypeError, match="lookup table"):
        np.isin(StochasticScalar(_VALUES), events)


@pytest.mark.parametrize("kind", ["events", "variable"])
def test_default_of_select_determines_the_type_of_the_result(kind: str) -> None:
    """NumPy does not offer this argument for dispatch, so PAL has to inspect it."""
    x = StochasticScalar(_VALUES)
    if kind == "events":
        default: Any = FreqSevSims(_EVENT_SIMS, _VALUES, 6)
        result = np.select([x > 1], [0.0], default)
    else:
        default = ProteusVariable("line", {"a": FreqSevSims(_EVENT_SIMS, _VALUES, 6)})
        result = np.select([x > 1], [0.0], default)["a"]
    assert isinstance(result, FreqSevSims)
    assert_allclose(result.values, np.where(_VALUES[_EVENT_SIMS] > 1, 0.0, _VALUES))
    assert result.coupled_variable_group is x.coupled_variable_group


@pytest.mark.parametrize("raw", [False, True])
def test_event_limits_follow_the_simulation_of_each_event(raw: bool) -> None:
    """np.clip agrees with np.minimum and np.maximum for a limit per simulation."""
    limits = np.array([0.1, 1.0, 5.0, 1.0, 2.0, 0.5])
    events = FreqSevSims(_EVENT_SIMS, _VALUES, 6)
    upper = limits if raw else StochasticScalar(limits)

    result = np.clip(events, None, upper)

    assert_allclose(result.values, np.minimum(_VALUES, limits[_EVENT_SIMS]))
    assert_allclose(result.values, np.minimum(events, upper).values)


@pytest.mark.parametrize("name", ["atleast_1d", "broadcast_to", "copy", "ravel", "real", "reshape", "transpose"])
def test_result_can_be_modified_without_changing_the_source(name: str) -> None:
    """Functions which return NumPy views must not share simulated values."""
    source, events = StochasticScalar(_VALUES), FreqSevSims(_EVENT_SIMS, _VALUES, 6)
    _CASES[name](source).values[:] = 0.0
    _CASES[name](events).values[:] = 0.0
    assert_array_equal(source, _VALUES)
    assert_array_equal(events.values, _VALUES)


@pytest.mark.parametrize("function", [np.squeeze, np.ravel, np.copy])
def test_single_event_remains_an_event(function: Callable[[Any], Any]) -> None:
    """The type of a result does not depend on the number of simulated events."""
    result = function(FreqSevSims([2], [5.0], 6))
    assert isinstance(result, FreqSevSims)
    assert_array_equal(result.aggregate(), [0, 0, 5, 0, 0, 0])


def test_output_destinations() -> None:
    """Destinations are coupled when supplied by position or keyword."""
    source, by_position, by_keyword = (StochasticScalar(values) for values in (_VALUES, _VALUES * 0, _VALUES * 0))

    assert np.isposinf(np.where(source > 1, source, np.inf), by_position) is by_position
    assert np.clip(source, 0.5, 1.5, out=by_keyword) is by_keyword

    assert_array_equal(by_position, _VALUES <= 1)
    assert_allclose(by_keyword, np.clip(_VALUES, 0.5, 1.5))
    assert by_position.coupled_variable_group is by_keyword.coupled_variable_group is source.coupled_variable_group


@pytest.mark.parametrize("keyword", [False, True])
def test_unsupported_mutation_is_rejected(keyword: bool) -> None:
    """Values are never changed without updating the coupling groups."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES)})
    events = FreqSevSims(_EVENT_SIMS, _VALUES, 6)
    with pytest.raises(TypeError, match="out="):
        np.clip(variable, 0, 1, **({"out": variable})) if keyword else np.clip(variable, 0, 1, variable)
    with pytest.raises(ValueError, match="mutate"):
        np.nan_to_num(events, **({"copy": False})) if keyword else np.nan_to_num(events, False)


def test_labels_can_be_matched_against_a_list() -> None:
    """Simulated categories give a coupled condition."""
    ratings = StochasticScalar(["AAA", "BBB", "AA", "BBB"])
    result = np.isin(ratings, ["AAA", "AA"])
    assert_array_equal(result, [True, False, True, False])
    assert result.coupled_variable_group is ratings.coupled_variable_group


def test_positions_and_order_dependent_results_stay_detached() -> None:
    """Only the elementwise form of a function follows the simulations."""
    source = StochasticScalar(_VALUES)
    assert_array_equal(np.where(source > 1)[0], np.flatnonzero(_VALUES > 1))
    for result in (np.sort(source), np.cumsum(source), np.interp(_VALUES, np.sort(source), _VALUES)):
        assert isinstance(result, StochasticScalar)
        assert result.coupled_variable_group is not source.coupled_variable_group
