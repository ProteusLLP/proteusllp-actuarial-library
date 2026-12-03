"""Declared simulation counts must retain the imported scenario axis exactly."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pal import FreqSevSims, ProteusVariable, StochasticScalar, data_interchange
from pal._maths import asnumpy, xp


def _claims_frame(count=4):
    return pd.DataFrame(
        {
            "LoB": ["Claims", "Claims"],
            "Simulation": [0, 2],
            "Event": [0, 1],
            "value": [10.0, 20.0],
            "N Simulations": [count, count],
        }
    )


@pytest.mark.parametrize("count", [4.5, -1, np.inf, -np.inf, 2**63, "4.5", "inf", "bad"])
@pytest.mark.parametrize("override", [None, 5])
def test_invalid_stored_count_is_rejected_even_with_override(count, override):
    frame = _claims_frame(count)
    original = frame.copy(deep=True)
    with pytest.raises(ValueError, match="N Simulations must be a finite nonnegative integer"):
        ProteusVariable.from_dataframe(frame, n_sims=override)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("count", [4.5, -1, np.inf, -np.inf, np.nan, 2**63, "4.5", [4]])
@pytest.mark.parametrize("empty", [False, True])
def test_invalid_supplied_count_is_rejected_before_claim_construction(monkeypatch, count, empty):
    frame = _claims_frame()
    if empty:
        frame["Simulation"] = None
        frame["Event"] = None
        frame["Kind"] = "frequency_severity"

    def unexpected_construction(*args, **kwargs):
        pytest.fail("Invalid counts must be rejected before allocating claim leaves")

    monkeypatch.setattr(data_interchange, "FreqSevSims", unexpected_construction)
    with pytest.raises(ValueError, match="n_sims must be a finite nonnegative integer"):
        ProteusVariable.from_dataframe(frame, n_sims=count)


@pytest.mark.parametrize("count", [4, 4.0, np.int64(4), np.float64(4), "4", "  +4  "])
def test_integer_representations_keep_trailing_zero_claim_scenarios(count):
    restored = ProteusVariable.from_dataframe(_claims_frame(count))["Claims"]
    assert restored.n_sims == 4
    assert isinstance(restored.sim_index, xp.ndarray)
    assert isinstance(restored.values, xp.ndarray)
    np.testing.assert_array_equal(asnumpy(restored.aggregate().values), [10, 0, 20, 0])
    overridden = ProteusVariable.from_dataframe(_claims_frame(), n_sims=count)["Claims"]
    assert overridden.n_sims == 4


def test_valid_override_and_missing_stored_count_preserve_claims():
    frame = _claims_frame()
    frame["N Simulations"] = np.nan
    restored = ProteusVariable.from_dataframe(frame, n_sims=6)["Claims"]
    assert restored.n_sims == 6
    np.testing.assert_array_equal(asnumpy(restored.aggregate().values), [10, 0, 20, 0, 0, 0])
    assert ProteusVariable.from_dataframe(_claims_frame(), n_sims=5)["Claims"].n_sims == 5


@pytest.mark.parametrize("source", ["stored", "supplied"])
def test_count_must_cover_observed_claim_indices(source):
    frame = _claims_frame(2 if source == "stored" else 4)
    kwargs = {"n_sims": 2} if source == "supplied" else {}
    with pytest.raises(ValueError, match="smaller than the largest simulation index"):
        ProteusVariable.from_dataframe(frame, **kwargs)


def test_inferred_count_must_fit_array_index_range():
    frame = _claims_frame().drop(columns="N Simulations")
    frame["Simulation"] = [0, np.iinfo(np.int64).max]
    with pytest.raises(ValueError, match="array-index range"):
        ProteusVariable.from_dataframe(frame)


def test_large_exact_integer_count_is_not_rounded_through_float():
    count = 2**53 + 1
    frame = pd.DataFrame(
        {
            "LoB": ["Claims"],
            "Simulation": [None],
            "Event": [None],
            "value": [None],
            "Kind": ["frequency_severity"],
            "N Simulations": [count],
        }
    )
    assert ProteusVariable.from_dataframe(frame)["Claims"].n_sims == count


@pytest.mark.parametrize("couple", [False, True])
def test_conflicting_leaf_counts_require_consistent_override(couple):
    first, second = _claims_frame(4), _claims_frame(5)
    second["LoB"] = "Other"
    frame = pd.concat([first, second], ignore_index=True)
    with pytest.raises(ValueError, match="simulations do not match"):
        ProteusVariable.from_dataframe(frame, couple=couple)
    joint = ProteusVariable.from_dataframe(frame, n_sims=6, couple=couple)
    assert joint["Claims"].n_sims == joint["Other"].n_sims == 6
    assert (joint["Claims"].coupled_variable_group is joint["Other"].coupled_variable_group) == couple


@pytest.mark.parametrize("count", [0, 0.0, "0"])
def test_empty_claim_and_stochastic_leaves_keep_zero_count(count):
    original = ProteusVariable(
        "LoB", {"Claims": FreqSevSims([], [], 0), "Annual": StochasticScalar(np.array([], dtype=float))}
    )
    frame = original.to_dataframe(layout="long")
    frame["N Simulations"] = count
    restored = ProteusVariable.from_dataframe(frame, n_sims=count)
    assert restored["Claims"].n_sims == restored["Annual"].n_sims == 0
    assert len(restored["Claims"].values) == len(restored["Annual"].values) == 0
    assert restored["Claims"].coupled_variable_group is restored["Annual"].coupled_variable_group


@pytest.mark.parametrize("empty", [False, True])
def test_stochastic_metadata_is_validated_without_truncation(empty):
    values = np.array([], dtype=float) if empty else np.arange(4)
    model = ProteusVariable("LoB", {"Annual": StochasticScalar(values)})
    frame = model.to_dataframe(layout="long")
    frame["N Simulations"] = 0.5 if empty else 4.5
    with pytest.raises(ValueError, match="N Simulations must be a finite nonnegative integer"):
        ProteusVariable.from_dataframe(frame)


def test_invalid_later_leaf_never_reaches_joint_coupling(monkeypatch):
    original = ProteusVariable(
        "LoB", {"Annual": StochasticScalar([1, 2, 3, 4]), "Claims": FreqSevSims([0, 2], [10, 20], 4)}
    )
    frame = original.to_dataframe(layout="long")
    annual_group = original["Annual"].coupled_variable_group
    claims_group = original["Claims"].coupled_variable_group
    frame["N Simulations"] = frame["N Simulations"].astype(float)
    frame.loc[frame["LoB"] == "Claims", "N Simulations"] = 4.5

    def unexpected_coupling(*args, **kwargs):
        pytest.fail("Malformed count reached joint coupling")

    monkeypatch.setattr(data_interchange, "couple_stochastic_results", unexpected_coupling)
    with pytest.raises(ValueError, match="N Simulations"):
        ProteusVariable.from_dataframe(frame)
    assert original["Annual"].coupled_variable_group is annual_group
    assert original["Claims"].coupled_variable_group is claims_group


@pytest.mark.parametrize("storage", ["dataframe", "csv", "parquet"])
def test_mixed_joint_count_override_retains_backend_and_coupling(tmp_path, storage):
    original = ProteusVariable(
        "LoB", {"Annual": StochasticScalar([1, 2, 3, 4]), "Claims": FreqSevSims([0, 2], [10, 20], 4)}
    )
    frame = original.to_dataframe(layout="long")
    if storage == "dataframe":
        restored = ProteusVariable.from_dataframe(frame, n_sims=np.float64(4))
    elif storage == "csv":
        path = tmp_path / "counts.csv"
        frame.to_csv(path, index=False)
        restored = ProteusVariable.from_csv(path, n_sims=4)
    else:
        pytest.importorskip("pyarrow")
        path = tmp_path / "counts.parquet"
        frame.to_parquet(path, index=False)
        restored = ProteusVariable.from_parquet(path, n_sims=4)
    annual, claims = restored["Annual"], restored["Claims"]
    assert annual.coupled_variable_group is claims.coupled_variable_group
    assert isinstance(annual.values, xp.ndarray)
    assert isinstance(claims.sim_index, xp.ndarray)
    np.testing.assert_array_equal(asnumpy((annual + claims.aggregate()).values), [11, 2, 23, 4])


@pytest.mark.parametrize("storage", ["csv", "parquet"])
def test_file_imports_reject_fractional_metadata(tmp_path, storage):
    frame = _claims_frame(4.5)
    path = tmp_path / f"invalid.{storage}"
    if storage == "csv":
        frame.to_csv(path, index=False)
        importer = ProteusVariable.from_csv
    else:
        pytest.importorskip("pyarrow")
        frame.to_parquet(path, index=False)
        importer = ProteusVariable.from_parquet
    with pytest.raises(ValueError, match="N Simulations"):
        importer(path)
