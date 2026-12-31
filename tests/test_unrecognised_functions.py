"""Results which may have lost their simulation order raise an error."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pal import ProteusVariable, StochasticScalar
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
