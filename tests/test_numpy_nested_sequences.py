"""Sequence-taking NumPy operations unwrap stochastic leaves without coupling."""

import numpy as np
import pytest

from pal import FreqSevSims, StochasticScalar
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


@pytest.mark.parametrize("function", [np.concatenate, np.stack])
@pytest.mark.parametrize("device_output", [False, True])
def test_sequence_positional_output_keeps_identity_and_storage(function, device_output):
    left, right = StochasticScalar([1.0, 2.0]), StochasticScalar([3.0, 4.0])
    shape = (4,) if function is np.concatenate else (2, 2)
    destination = (xp if device_output else np).full(shape, -1.0)
    result = function([left, right], 0, destination)
    assert result is destination
    expected = [1.0, 2.0, 3.0, 4.0] if function is np.concatenate else [[1.0, 2.0], [3.0, 4.0]]
    np.testing.assert_array_equal(asnumpy(destination), expected)
    assert left.coupled_variable_group is not right.coupled_variable_group


@pytest.mark.parametrize("function", [np.concatenate, np.stack])
@pytest.mark.parametrize("positional", [False, True])
def test_sequence_output_honors_unsafe_casting(function, positional):
    left, right = StochasticScalar([1.5, 2.5]), StochasticScalar([3.5, 4.5])
    shape = (4,) if function is np.concatenate else (2, 2)
    destination = xp.zeros(shape, dtype=int)
    result = (
        function([left, right], 0, destination, casting="unsafe")
        if positional
        else function([left, right], out=destination, casting="unsafe")
    )
    assert result is destination
    expected = [1, 2, 3, 4] if function is np.concatenate else [[1, 2], [3, 4]]
    np.testing.assert_array_equal(asnumpy(destination), expected)


@pytest.mark.parametrize("function", [np.concatenate, np.stack])
@pytest.mark.parametrize("casting", ["no", "equiv", "safe"])
def test_sequence_rejected_casting_leaves_destination_unchanged(function, casting):
    left, right = StochasticScalar([1.0, 2.0]), StochasticScalar([3.0, 4.0])
    shape = (4,) if function is np.concatenate else (2, 2)
    destination = xp.full(shape, -1.0, dtype=np.float32)
    with pytest.raises(TypeError):
        function([left, right], out=destination, casting=casting)
    np.testing.assert_array_equal(asnumpy(destination), np.full(shape, -1.0))
    assert left.coupled_variable_group is not right.coupled_variable_group


@pytest.mark.parametrize("function", [np.concatenate, np.stack])
def test_sequence_out_and_dtype_remain_mutually_exclusive(function):
    values = StochasticScalar([1.0, 2.0])
    destination = xp.zeros(4 if function is np.concatenate else (2, 2))
    with pytest.raises(TypeError):
        function([values, values], out=destination, dtype="float64")
    np.testing.assert_array_equal(asnumpy(destination), np.zeros(destination.shape))


@pytest.mark.skipif(xp is np, reason="Requires the GPU backend")
@pytest.mark.parametrize(
    "options", [{"dtype": "float64"}, {"casting": "safe"}, {"dtype": "float32", "casting": "same_kind"}]
)
def test_sequence_numeric_options_do_not_copy_device_operands(options, monkeypatch):
    left, right = StochasticScalar([1.0, 2.0]), StochasticScalar([3.0, 4.0])

    def reject_host_copy(*args, **kwargs):
        pytest.fail("Numeric dispatch options caused a device-to-host transfer")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        concatenated = np.concatenate([left, right], **options)
        stacked = np.stack([left, right], **options)
        keyword_stacked = np.stack(arrays=[left, right], **options)
        assert isinstance(keyword_stacked, xp.ndarray)
        assert isinstance(concatenated.values, xp.ndarray)
        assert isinstance(stacked, xp.ndarray)
    np.testing.assert_array_equal(asnumpy(concatenated.values), [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_array_equal(asnumpy(stacked), [[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_stack_accepts_keyword_arrays_without_joining_sources(axis):
    left, right = StochasticScalar([1.0, 2.0]), StochasticScalar([3.0, 4.0])
    result = np.stack(arrays=[left, right], axis=axis)
    expected = [[1.0, 2.0], [3.0, 4.0]] if axis == 0 else [[1.0, 3.0], [2.0, 4.0]]
    np.testing.assert_array_equal(asnumpy(result), expected)
    assert isinstance(result, xp.ndarray)
    assert left.coupled_variable_group is not right.coupled_variable_group


@pytest.mark.parametrize("device_output", [False, True])
def test_stack_keyword_arrays_preserves_output_identity(device_output):
    left, right = StochasticScalar([1.0, 2.0]), StochasticScalar([3.0, 4.0])
    output = (xp if device_output else np).zeros((2, 2))
    result = np.stack(arrays=[left, right], out=output, casting="no")
    assert result is output
    np.testing.assert_array_equal(asnumpy(output), [[1.0, 2.0], [3.0, 4.0]])


@pytest.mark.parametrize("event_input", [False, True])
@pytest.mark.parametrize("function", [np.sum, np.mean])
def test_numeric_dtype_descriptors_preserve_reduction_values(event_input, function):

    source = FreqSevSims([0, 0, 2], [1.0, 2.0, 4.0], 4) if event_input else StochasticScalar([1.0, 2.0, 4.0, 0.0])
    result = function(source, dtype="float64")
    assert result == (7.0 if function is np.sum else 1.75)


@pytest.mark.skipif(xp is np, reason="Requires the GPU backend")
@pytest.mark.parametrize("event_input", [False, True])
def test_reduction_numeric_dtype_options_do_not_copy_device_arrays(event_input, monkeypatch):

    source = FreqSevSims([0, 0, 2], [1.0, 2.0, 4.0], 4) if event_input else StochasticScalar([1.0, 2.0, 4.0, 0.0])

    def reject_host_copy(*args, **kwargs):
        pytest.fail("Numeric reduction dtype copied device arrays to the host")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        assert np.sum(source, dtype="float64") == 7.0
        assert np.sum(source, None, "float64") == 7.0
        assert np.mean(source, dtype="float64") == 1.75
        assert np.mean(source, None, "float64") == 1.75


@pytest.mark.parametrize("axis", [None, 0, -1])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_event_mean_positional_dtype_uses_annual_totals(axis, dtype):
    """Annual means include empty years regardless of positional options."""
    source = FreqSevSims([0, 0, 2], [1.0, 2.0, 4.0], 4)
    output = xp.zeros((), dtype=dtype)
    assert np.mean(source, axis, dtype) == 1.75
    assert np.mean(source, axis, dtype, output) is output
    assert float(output) == 1.75


def test_event_mean_positional_dtype_retains_argument_validation():
    """Forward reduction options so NumPy rejects duplicate or invalid axes."""
    source = FreqSevSims([0, 0, 2], [1.0, 2.0, 4.0], 4)
    with pytest.raises(TypeError):
        np.mean(source, None, "float64", dtype="float64")
    with pytest.raises(ValueError):
        np.mean(source, 1, "float64")


@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("device_output", [False, True])
@pytest.mark.parametrize("positional", [False, True])
def test_event_mean_output_matches_reduction_shape(keepdims, device_output, positional):
    """Raw destinations match the annual mean's scalar or retained axis."""
    source = FreqSevSims([0, 0, 2], [1.0, 2.0, 4.0], 4)
    expected = np.mean([3.0, 0.0, 4.0, 0.0], dtype="float64", keepdims=keepdims)
    output = (xp if device_output else np).full(np.shape(expected), -1.0)
    result = (
        np.mean(source, None, "float64", output, keepdims)
        if positional
        else np.mean(source, dtype="float64", out=output, keepdims=keepdims)
    )
    assert result is output
    np.testing.assert_array_equal(asnumpy(output), expected)


@pytest.mark.parametrize("keepdims", [False, True])
def test_event_mean_wrong_output_shape_is_not_written(keepdims):
    """An incompatible destination retains its original values."""
    source = FreqSevSims([0, 0, 2], [1.0, 2.0, 4.0], 4)
    output = xp.full((2,), -1.0)
    with pytest.raises(ValueError):
        np.mean(source, None, "float64", output, keepdims)
    np.testing.assert_array_equal(asnumpy(output), [-1.0, -1.0])


def test_object_dtype_requests_still_use_host_storage():
    source = StochasticScalar([1.0, 2.0, 4.0, 0.0])
    assert np.sum(source, dtype="object") == 7.0
    result = np.stack(arrays=[source, source], dtype="object")
    assert isinstance(result, np.ndarray)
    assert result.dtype.kind == "O"


@pytest.mark.parametrize("dtype", [object, "object", np.dtype("O")])
@pytest.mark.parametrize("right_values", [[3.0, 4.0], ["low", "high"], []])
def test_concatenation_preserves_explicit_object_dtype(dtype, right_values):
    """An explicit object result retains both numeric and category entries."""
    left = StochasticScalar([1.0, 2.0])
    right = StochasticScalar(right_values)
    groups = (left.coupled_variable_group, right.coupled_variable_group)
    left_values = asnumpy(left.values).copy()
    right_values = asnumpy(right.values).copy()
    expected = np.concatenate([left_values, right_values], dtype=dtype)

    result = np.concatenate([left, right], dtype=dtype)

    assert isinstance(result, StochasticScalar)
    assert isinstance(result.values, np.ndarray)
    assert result.values.dtype == expected.dtype
    assert result.n_sims == len(expected)
    np.testing.assert_array_equal(result.values, expected)
    assert all(result.coupled_variable_group is not group for group in groups)
    assert left.coupled_variable_group is groups[0]
    assert right.coupled_variable_group is groups[1]
    np.testing.assert_array_equal(asnumpy(left.values), left_values)
    np.testing.assert_array_equal(asnumpy(right.values), right_values)

    repeated = np.concatenate([result, result])
    assert isinstance(repeated.values, np.ndarray)
    assert repeated.values.dtype == expected.dtype
    np.testing.assert_array_equal(repeated.values, np.concatenate([expected, expected]))
    assert repeated.coupled_variable_group is not result.coupled_variable_group
