"""Sequence-taking NumPy operations unwrap stochastic leaves without coupling."""

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import asnumpy, xp


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("right_values", [[], [3.0], [3.0, 4.0], [3.0, 4.0, 5.0]])
def test_concatenate_detaches_unequal_and_empty_inputs(container, right_values) -> None:
    left = StochasticScalar([1.0, 2.0])
    right = StochasticScalar(right_values)
    groups = (left.coupled_variable_group, right.coupled_variable_group)

    result = np.concatenate(container([left, right]))

    assert isinstance(result, StochasticScalar)
    np.testing.assert_array_equal(asnumpy(result.values), [1.0, 2.0, *right_values])
    assert all(result.coupled_variable_group is not group for group in groups)
    assert left.coupled_variable_group is groups[0]
    assert right.coupled_variable_group is groups[1]


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_stack_returns_raw_array_without_joining_scenarios(container, axis) -> None:
    left = StochasticScalar([1.0, 2.0])
    right = StochasticScalar([3.0, 4.0])
    groups = (left.coupled_variable_group, right.coupled_variable_group)

    result = np.stack(container([left, right]), axis=axis)

    assert isinstance(result, xp.ndarray)
    expected = [[1.0, 2.0], [3.0, 4.0]] if axis == 0 else [[1.0, 3.0], [2.0, 4.0]]
    np.testing.assert_array_equal(asnumpy(result), expected)
    assert left.coupled_variable_group is groups[0]
    assert right.coupled_variable_group is groups[1]


def test_concatenation_with_raw_output() -> None:
    left = StochasticScalar([1.0, 2.0])
    right = StochasticScalar([3.0, 4.0])
    destination = xp.zeros(4)

    returned = np.concatenate((left, right), out=destination)

    assert returned is destination
    np.testing.assert_array_equal(asnumpy(destination), [1.0, 2.0, 3.0, 4.0])
    assert left.coupled_variable_group is not right.coupled_variable_group


def test_invalid_stack_leaves_inputs_and_output_unchanged() -> None:
    left = StochasticScalar([1.0, 2.0])
    right = StochasticScalar([3.0, 4.0, 5.0])
    groups = (left.coupled_variable_group, right.coupled_variable_group)
    destination = xp.full((2, 2), -1.0)

    with pytest.raises(ValueError):
        np.stack([left, right], out=destination)

    np.testing.assert_array_equal(asnumpy(destination), [[-1.0, -1.0], [-1.0, -1.0]])
    np.testing.assert_array_equal(asnumpy(left.values), [1.0, 2.0])
    np.testing.assert_array_equal(asnumpy(right.values), [3.0, 4.0, 5.0])
    assert left.coupled_variable_group is groups[0]
    assert right.coupled_variable_group is groups[1]


@pytest.mark.skipif(xp is np, reason="Requires the GPU backend")
def test_sequence_operations_keep_device_values(monkeypatch: pytest.MonkeyPatch) -> None:
    left = StochasticScalar([1.0, 2.0])
    right = StochasticScalar([3.0, 4.0])

    def reject_host_copy(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected device-to-host transfer")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        concatenated = np.concatenate([left, right, np.array([5.0])])
        stacked = np.stack((left, right))
        assert isinstance(concatenated.values, xp.ndarray)
        assert isinstance(stacked, xp.ndarray)

    np.testing.assert_array_equal(asnumpy(concatenated.values), [1.0, 2.0, 3.0, 4.0, 5.0])
    np.testing.assert_array_equal(asnumpy(stacked), [[1.0, 2.0], [3.0, 4.0]])


def test_concatenation_keeps_host_category_values() -> None:
    left = StochasticScalar(["low", "high"])
    right = StochasticScalar(["medium"])

    result = np.concatenate([left, right])

    assert isinstance(result.values, np.ndarray)
    np.testing.assert_array_equal(result.values, ["low", "high", "medium"])
    assert result.coupled_variable_group is not left.coupled_variable_group
    assert result.coupled_variable_group is not right.coupled_variable_group
