"""Results which may have lost their simulation order raise an error."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pal import FreqSevSims, ProteusVariable, StochasticScalar
from pal._maths import xp
from tests._assertions import assert_array_equal

_VALUES = np.array([3.0, 1.0, 4.0, 1.5, 9.0, 2.0])


@pytest.mark.parametrize(
    "function",
    [
        np.fft.fft,
        lambda x: np.piecewise(x, [x > 2], [lambda values: values * 2, 0.0]),
        lambda x: np.apply_along_axis(np.sort, 0, x),
        lambda x: np.linalg.solve(np.eye(6), x),
    ],
)
def test_unrecognised_function_is_rejected(function: Callable[[Any], Any]) -> None:
    """PAL neither guesses an alignment nor drops it silently."""
    source = StochasticScalar(_VALUES)
    with pytest.raises(NotImplementedError, match=r"cannot tell.*np\.asarray"):
        function(source)
    # The suggested alternative gives NumPy's result.
    assert_array_equal(np.fft.fft(np.asarray(source)), np.fft.fft(_VALUES))


@pytest.mark.parametrize(
    "function",
    [
        np.sort,
        np.argsort,
        np.cumsum,
        np.unique,
        np.zeros_like,
        lambda x: np.roll(x, 1),
        lambda x: np.diff(x, prepend=0.0),
        lambda x: np.percentile(x, [0, 20, 40, 60, 80, 100]),
        lambda x: np.take(x, [5, 4, 3, 2, 1, 0]),
    ],
)
def test_functions_of_the_whole_sample_return_uncoupled_results(function: Callable[[Any], Any]) -> None:
    """Order statistics and sequences are not simulations, whatever their length."""
    source = StochasticScalar(_VALUES)
    result = function(source)
    assert isinstance(result, StochasticScalar)
    assert_array_equal(result, function(_VALUES))
    assert result.coupled_variable_group is not source.coupled_variable_group


def test_statistics_remain_available() -> None:
    """Results which are not simulations are unaffected."""
    x, y = StochasticScalar(_VALUES), StochasticScalar(_VALUES[::-1])
    assert np.median(x) == np.median(_VALUES)
    assert_array_equal(np.corrcoef(x, y), np.corrcoef(_VALUES, _VALUES[::-1]))
    assert_array_equal(np.max(x, keepdims=True), [9.0])
    assert_array_equal(np.polyfit(x, y, 1), np.polyfit(_VALUES, _VALUES[::-1], 1))


@pytest.mark.parametrize("function", [np.max, np.median, np.ptp, lambda v, axis: np.percentile(v, 50, axis=axis)])
def test_statistic_across_entries_is_not_split_between_them(function: Callable[..., Any]) -> None:
    """One value per simulation must not be divided into consecutive blocks."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    with pytest.raises(NotImplementedError, match="across the entries"):
        function(variable, axis=1)
    by_entry = function(variable, axis=0)
    assert_array_equal(by_entry["a"], [function(_VALUES, axis=0)])
    assert_array_equal(by_entry["b"], [function(_VALUES * 2, axis=0)])


def test_unrecognised_function_of_a_variable_is_rejected() -> None:
    """Columns of an unknown result are not assigned to entries."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    with pytest.raises(NotImplementedError, match="cannot tell"):
        np.fft.fft(variable, axis=0)
    assert_array_equal(np.sort(variable, axis=0)["b"], np.sort(_VALUES * 2))


@pytest.mark.parametrize("function", [np.sort, np.cumsum, np.sum, np.std, lambda variable: np.flip(variable, axis=1)])
def test_event_rows_of_a_variable_are_not_mistaken_for_simulations(function: Callable[[Any], Any]) -> None:
    """There are as many events as simulations, but they do not correspond."""
    events = FreqSevSims([0, 0, 2, 3, 3, 5], _VALUES, 6)
    with pytest.raises(NotImplementedError, match="Aggregate the events"):
        function(ProteusVariable("line", {"a": events, "b": events * 2}))
    assert np.max(ProteusVariable("line", {"a": events, "b": events * 2})) == 18.0


def test_result_must_have_a_column_for_each_entry() -> None:
    """Additional columns are not dropped."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    with pytest.raises(ValueError, match="4 columns for the 2 entries"):
        np.tile(variable, 2)


@pytest.mark.skipif(xp is not np, reason="CuPy has no matrix rank for several tolerances")
def test_unknown_result_with_a_value_for_every_loss_is_rejected() -> None:
    """A flattened result is not divided between the entries."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    with pytest.raises(NotImplementedError, match="cannot tell"):
        np.linalg.matrix_rank(variable, variable)


def test_ufunc_destinations_and_masks_of_a_variable_are_rejected() -> None:
    """One destination cannot hold every entry, and an unsupported mask must not recurse forever."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    values = xp.ones(len(_VALUES))
    for destination in (values, variable):
        with pytest.raises(TypeError, match="does not support out="):
            np.add(variable, 1.0, out=destination)
    with pytest.raises(TypeError, match="does not support out="):
        np.absolute(values, out=variable)
    with pytest.raises(TypeError, match="as where="):
        np.add(variable, 1.0, where=variable > 2)
    with pytest.raises((TypeError, ValueError)):  # NumPy before 1.25 does not offer PAL the mask.
        np.add(values, 1.0, where=variable > 2)
    assert_array_equal(values, np.ones(len(_VALUES)))
    assert_array_equal(np.add(variable, 1.0, out=None)["b"], _VALUES * 2 + 1)


@pytest.mark.parametrize(
    "function",
    [
        np.stack,
        np.concatenate,
        np.column_stack,
        lambda variable: np.concatenate([variable, variable]),
    ],
)
def test_variable_as_a_sequence_of_arrays_is_rejected(function: Callable[[Any], Any]) -> None:
    """NumPy finds the entries of the variable, whose dispatch must not start again."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    with pytest.raises(TypeError, match=r"Use list\(variable\)"):
        function(variable)


@pytest.mark.parametrize("function", [np.sort, np.cumsum, np.sum, np.mean, np.std, np.max])
def test_variable_can_be_supplied_by_keyword(function: Callable[..., Any]) -> None:
    """A keyword argument has the same meaning as a positional one."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    expected, result = function(variable), function(a=variable)
    assert type(result) is type(expected)
    if isinstance(expected, ProteusVariable):
        for key in ("a", "b"):
            assert_array_equal(result[key], expected[key])
    else:
        assert_array_equal(result, expected)


def test_variable_supplied_by_keyword_and_by_position() -> None:
    """The same variable is replaced everywhere, and another one is not ignored."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    assert np.array_equal(variable, a2=variable)
    with pytest.raises(TypeError, match="second ProteusVariable"):
        np.array_equal(variable, a2=variable * 2)


def test_entries_of_a_variable_can_be_stacked() -> None:
    """The alternative suggested by the error works."""
    variable = ProteusVariable("line", {"a": StochasticScalar(_VALUES), "b": StochasticScalar(_VALUES * 2)})
    assert_array_equal(np.stack(list(variable)), [_VALUES, _VALUES * 2])


def test_scalar_in_an_object_array_is_rejected() -> None:
    """NumPy also iterates over arrays of objects."""
    array = np.empty(2, dtype=object)
    array[:] = [StochasticScalar(_VALUES), StochasticScalar(_VALUES)]
    with pytest.raises(TypeError, match="does not support a StochasticScalar in this position"):
        np.concatenate(array)
