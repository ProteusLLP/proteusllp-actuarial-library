"""Claim imports must preserve discrete scenario identities before coupling."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from pal import ProteusVariable
from pal._maths import asnumpy, xp


def _claim_frame(indices):
    return pd.DataFrame(
        {"LoB": ["Claims"] * len(indices), "Simulation": indices, "Event": [0] * len(indices), "value": [10.0, 20.0]}
    )


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "indices",
    [
        [0.25, 0.75],
        [-0.5, 0.5],
        [0.0, -1.0],
        [0.0, np.inf],
        [0.0, -np.inf],
        [0.0, float(2**63)],
        [0, 2**63],
        pd.Series([0, 2**64 - 1], dtype="UInt64"),
        pd.Series([Decimal("0"), Decimal("1.00000000000000000001")], dtype=object),
        pd.Series([0, 1 + 2j], dtype=object),
        [0j, 1 + 2j],
        ["0", "1.5"],
    ],
)
def test_invalid_claim_indices_rejected_before_casting(indices):
    frame = _claim_frame(indices)
    original = frame.copy(deep=True)
    with pytest.raises(ValueError, match="simulation indices"):
        ProteusVariable.from_dataframe(frame)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    "indices",
    [
        [0, 2],
        [0.0, 2.0],
        np.array([0, 2], dtype=np.float16),
        pd.Series([0, 2], dtype="Int64"),
        pd.Series([0.0, 2.0], dtype="Float64"),
        pd.Series(["0", "2"], dtype="string"),
        pd.Series([" 00 ", "+2"], dtype=object),
        pd.Series([Decimal("0"), Decimal("2")], dtype=object),
    ],
)
def test_valid_indices_preserve_zero_claim_scenarios_and_backend(indices):
    frame = _claim_frame(indices)
    original = frame.copy(deep=True)
    result = ProteusVariable.from_dataframe(frame, n_sims=4)["Claims"]
    assert result.n_sims == 4
    assert isinstance(result.sim_index, xp.ndarray)
    assert isinstance(result.values, xp.ndarray)
    np.testing.assert_array_equal(asnumpy(result.sim_index), [0, 2])
    np.testing.assert_array_equal(asnumpy(result.aggregate().values), [10.0, 0.0, 20.0, 0.0])
    pd.testing.assert_frame_equal(frame, original)


def test_normalized_duplicate_event_identities_rejected():
    frame = _claim_frame(pd.Series(["0", "00"], dtype="string"))
    with pytest.raises(ValueError, match="Event IDs must be unique"):
        ProteusVariable.from_dataframe(frame)


def test_wide_tables_retain_arbitrary_scenario_labels_and_coupling():
    frame = pd.DataFrame({"Simulation": [-0.5, 0.25], "A": [10.0, 20.0], "B": [30.0, 40.0]})
    result = ProteusVariable.from_dataframe(frame)
    np.testing.assert_array_equal(asnumpy(result["A"].values), [10.0, 20.0])
    assert result["A"].coupled_variable_group is result["B"].coupled_variable_group


def test_large_integer_claim_indices_are_not_rounded_through_float():
    frame = _claim_frame(pd.Series([2**53, 2**53 + 1], dtype="Int64"))
    result = ProteusVariable.from_dataframe(frame)["Claims"]
    np.testing.assert_array_equal(asnumpy(result.sim_index), [2**53, 2**53 + 1])
    assert result.n_sims == 2**53 + 2
