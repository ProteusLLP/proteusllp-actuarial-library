"""Mixed NumPy array functions retain scenario metadata until event alignment."""

import numpy as np
import pytest

from pal import FreqSevSims, StochasticScalar
from pal._maths import asnumpy, xp


@pytest.mark.parametrize("indices", [[], [2, 0, 2], [2, 0, 2, 0, 1]])
@pytest.mark.parametrize("event_branch", ["true", "false", "both"])
def test_scenario_mask_where_aligns_unsorted_events(indices, event_branch):
    losses = np.arange(1, len(indices) + 1, dtype=float) * 10
    events = FreqSevSims(indices, losses, 3)
    mask = StochasticScalar([True, False, False])
    alternative = events * -1 if event_branch == "both" else -1.0
    true_value = alternative if event_branch == "false" else events
    false_value = events if event_branch == "false" else alternative

    result = np.where(mask, true_value, false_value)

    expected = [
        (loss if event_branch != "false" else -1.0)
        if sim == 0
        else (loss if event_branch == "false" else -loss if event_branch == "both" else -1.0)
        for sim, loss in zip(indices, losses, strict=True)
    ]
    np.testing.assert_array_equal(asnumpy(result.values), expected)
    np.testing.assert_array_equal(asnumpy(result.sim_index), indices)
    assert result.n_sims == 3
    assert isinstance(result.values, xp.ndarray)
    assert mask.coupled_variable_group is events.coupled_variable_group
    assert result.coupled_variable_group is mask.coupled_variable_group


@pytest.mark.parametrize("branch", ["true", "false"])
def test_raw_condition_with_scenario_values_before_events(branch):
    events = FreqSevSims([2, 0, 2], [10.0, 20.0, 30.0], 3)
    scenario = StochasticScalar([100.0, 200.0, 300.0])
    condition = xp.asarray([True, False, True])
    operands = (scenario, events) if branch == "true" else (events, scenario)

    result = np.where(condition, *operands)

    expected = [300.0, 20.0, 300.0] if branch == "true" else [10.0, 100.0, 30.0]
    np.testing.assert_array_equal(asnumpy(result.values), expected)
    assert result.coupled_variable_group is scenario.coupled_variable_group
    assert result.coupled_variable_group is events.coupled_variable_group


def test_reordering_scenarios_retains_mask_and_selected_claim_alignment():
    events = FreqSevSims([2, 0, 2], [10.0, 20.0, 30.0], 3)
    mask = StochasticScalar([True, False, False])
    result = np.where(mask, events, 0.0)
    order = [2, 0, 1]
    for variable in list(result.coupled_variable_group):
        variable._reorder_sims(order)

    np.testing.assert_array_equal(asnumpy(mask.values), [False, True, False])
    expected = np.where(asnumpy(mask.values)[asnumpy(events.sim_index)], asnumpy(events.values), 0.0)
    np.testing.assert_array_equal(asnumpy(result.values), expected)
    np.testing.assert_array_equal(asnumpy(result.sim_index), asnumpy(events.sim_index))


@pytest.mark.parametrize("failure", ["mask_length", "event_layout"])
def test_mixed_where_failure_does_not_merge_groups_or_change_values(failure):
    events = FreqSevSims([2, 0, 2], [10.0, 20.0, 30.0], 3)
    mask = StochasticScalar([True, False] if failure == "mask_length" else [True, False, False])
    other = FreqSevSims([0, 1, 2] if failure == "event_layout" else [2, 0, 2], [-1.0] * 3, 3)
    groups = [variable.coupled_variable_group for variable in [events, mask, other]]

    with pytest.raises(ValueError):
        np.where(mask, events, other)

    assert all(
        variable.coupled_variable_group is group for variable, group in zip([events, mask, other], groups, strict=True)
    )
    np.testing.assert_array_equal(asnumpy(events.values), [10.0, 20.0, 30.0])
    np.testing.assert_array_equal(asnumpy(other.values), [-1.0] * 3)


@pytest.mark.skipif(xp is np, reason="Requires GPU backend")
def test_scenario_mask_where_keeps_device_arrays(monkeypatch):
    events = FreqSevSims([2, 0, 2, 0], [10.0, 20.0, 30.0, 40.0], 3)
    mask = StochasticScalar([True, False, False])

    def reject_copy(*args, **kwargs):
        raise AssertionError("Unexpected device-to-host transfer")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_copy)
        result = np.where(mask, events, 0.0)
        assert isinstance(result.values, xp.ndarray)
    np.testing.assert_array_equal(asnumpy(result.values), [0.0, 20.0, 0.0, 40.0])
