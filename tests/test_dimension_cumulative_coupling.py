"""Dimension prefixes retain simulation ancestry through later copula reordering."""

from __future__ import annotations

import numpy as np
import pytest

from pal import ProteusVariable, StochasticScalar
from pal import maths as pnp
from pal.copulas import apply_copula
from tests._assertions import assert_array_equal


@pytest.mark.parametrize("operation", ["cumsum", "cumprod"])
@pytest.mark.parametrize("axis", ["default", 1, -1])
def test_dimension_prefixes_follow_source_copula(operation: str, axis: str | int) -> None:
    a = StochasticScalar([1, 2, 3, 4])
    b = StochasticScalar([10, 20, 30, 40])
    c = StochasticScalar([-2, 0, 2, 3])
    ancestor = a + 100
    source = ProteusVariable("component", {"a": a, "b": b, "c": c})
    function = getattr(np, operation)
    result = function(source) if axis == "default" else function(source, axis=axis)
    expected = (
        [[1, 2, 3, 4], [11, 22, 33, 44], [9, 22, 35, 47]]
        if operation == "cumsum"
        else [[1, 2, 3, 4], [10, 40, 90, 160], [-20, 0, 180, 480]]
    )
    assert result.dim_name == "component"
    assert list(result.values) == ["a", "b", "c"]
    for value, reference in zip(result, expected, strict=True):
        assert_array_equal(value, reference)
        assert value.coupled_variable_group is a.coupled_variable_group
    assert b.coupled_variable_group is a.coupled_variable_group
    assert c.coupled_variable_group is a.coupled_variable_group

    unrelated = StochasticScalar([7, 8, 9, 10])
    assert unrelated.coupled_variable_group is not a.coupled_variable_group
    apply_copula(
        [unrelated, a],
        [StochasticScalar([0, 1, 2, 3]), StochasticScalar([3, 0, 2, 1])],
    )
    selection = [3, 0, 2, 1]
    for value, reference in zip(result, expected, strict=True):
        assert_array_equal(value, [reference[i] for i in selection])
    assert_array_equal(a, [4, 1, 3, 2])
    assert_array_equal(b, [40, 10, 30, 20])
    assert_array_equal(c, [3, -2, 2, 0])
    assert_array_equal(ancestor, [104, 101, 103, 102])


def test_public_cumsum_wrapper_retains_dimension_ancestry() -> None:
    a = StochasticScalar([1, 2, 3])
    b = StochasticScalar([10, 20, 30])
    result = pnp.cumsum(ProteusVariable("component", {"a": a, "b": b}))
    assert_array_equal(result["b"], [11, 22, 33])
    assert result["b"].coupled_variable_group is a.coupled_variable_group
    assert b.coupled_variable_group is a.coupled_variable_group


@pytest.mark.parametrize("operation", ["cumsum", "cumprod"])
@pytest.mark.parametrize("axis", [0, None])
def test_scenario_prefixes_remain_detached(operation: str, axis: int | None) -> None:
    a = StochasticScalar([1, 2, 3, 4])
    b = StochasticScalar([10, 20, 30, 40])
    source = ProteusVariable("component", {"a": a, "b": b})
    a_group, b_group = a.coupled_variable_group, b.coupled_variable_group
    result = getattr(np, operation)(source, axis=axis)
    assert a.coupled_variable_group is a_group
    assert b.coupled_variable_group is b_group
    assert a_group is not b_group
    for value in result:
        assert value.coupled_variable_group is not a_group
        assert value.coupled_variable_group is not b_group


@pytest.mark.parametrize("operation", ["cumsum", "cumprod"])
def test_failed_cumulative_operation_does_not_merge_sources(operation: str) -> None:
    a = StochasticScalar([1, 2, 3])
    b = StochasticScalar([10, 20, 30])
    source = ProteusVariable("component", {"a": a, "b": b})
    a_group, b_group = a.coupled_variable_group, b.coupled_variable_group
    with pytest.raises(ValueError):
        getattr(np, operation)(source, axis=2)
    assert a.coupled_variable_group is a_group
    assert b.coupled_variable_group is b_group
    assert a_group is not b_group
    assert_array_equal(a, [1, 2, 3])
    assert_array_equal(b, [10, 20, 30])
