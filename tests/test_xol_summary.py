"""Contract summary probabilities must count simulated years, not claims."""

import numpy as np
import pytest

from pal import FreqSevSims
from pal._maths import asnumpy, xp
from pal.contracts import XoL, XoLTower


@pytest.mark.parametrize(
    ("limit", "excess", "n_sims", "indices", "losses", "probability"),
    [
        (2500, 1000, 1, [0], [2000.0], 0.0),
        (1000, 10000, 3, [0, 2], [500.0, 10000.0], 0.0),
        (2500, 1000, 4, [2, 0, 2], [3500.0, 5000.0, 6000.0], 0.5),
        (2500, 1000, 4, [0, 0], [4000.0, 5000.0], 0.25),
        (2500, 1000, 5, [1, 2, 3], [np.nextafter(3500.0, 0), 3500.0, np.nextafter(3500.0, np.inf)], 0.4),
        (2500, 1000, 4, [], [], 0.0),
        (2500, 1000, 4, [0, 2], [-100.0, 0.0], 0.0),
        (2500, 1000, 3, [2, 0, 1], [3500.0, 3500.0, 3500.0], 1.0),
    ],
)
def test_vertical_exhaustion_is_an_annual_probability(limit, excess, n_sims, indices, losses, probability):
    claims = FreqSevSims(indices, np.asarray(losses, dtype=float), n_sims)
    linked = claims * 2
    layer = XoL("Layer", limit=limit, excess=excess, premium=100)
    result = layer.apply(claims)
    expected = np.minimum(np.maximum(np.asarray(losses) - excess, 0), limit)
    annual = np.zeros(n_sims)
    np.add.at(annual, indices, expected)

    assert isinstance(layer.summary["prob_vert_exhaust"], float)
    assert layer.summary["prob_vert_exhaust"] == pytest.approx(probability)
    assert float(layer.summary["mean"]) == pytest.approx(annual.mean())
    assert float(layer.summary["std"]) == pytest.approx(annual.std())
    assert float(layer.summary["prob_attach"]) == pytest.approx(np.count_nonzero(annual) / n_sims)
    assert set(layer.summary) == {"mean", "std", "prob_attach", "prob_vert_exhaust", "prob_horizonal_exhaust"}
    np.testing.assert_array_equal(asnumpy(result.recoveries.values), expected)
    np.testing.assert_array_equal(asnumpy(claims.sim_index), indices)
    np.testing.assert_array_equal(asnumpy(claims.values), losses)
    assert isinstance(result.recoveries.values, xp.ndarray)
    assert result.recoveries.coupled_variable_group is claims.coupled_variable_group
    assert linked.coupled_variable_group is claims.coupled_variable_group


def test_adding_nonexhausting_claims_does_not_change_annual_probability():
    first = XoL("Layer", limit=100, excess=50, premium=1)
    second = XoL("Layer", limit=100, excess=50, premium=1)
    first.apply(FreqSevSims([1], [200.0], 5))
    second.apply(FreqSevSims([1, 0, 1, 4, 4], [200.0, 10.0, 60.0, 20.0, 50.0], 5))
    assert float(first.summary["prob_vert_exhaust"]) == 0.2
    assert float(second.summary["prob_vert_exhaust"]) == 0.2


def test_vertical_exhaustion_respects_franchise_eligibility():
    losses = [300.0, 400.0, np.nextafter(600.0, 0), 600.0, 799.0, 800.0, 1000.0]
    layer = XoL("Layer", limit=500, excess=100, premium=1, franchise=400, reverse_franchise=800)
    result = layer.apply(FreqSevSims(list(range(7)), losses, 7))
    assert float(layer.summary["prob_vert_exhaust"]) == pytest.approx(2 / 7)
    expected = [min(max(loss - 100, 0), 500) if 400 <= loss < 800 else 0 for loss in losses]
    np.testing.assert_array_equal(asnumpy(result.recoveries.values), expected)


@pytest.mark.parametrize("options", [{"aggregate_limit": 50}, {"aggregate_deductible": 200}])
def test_vertical_exhaustion_precedes_aggregate_conditions(options):
    layer = XoL("Layer", limit=100, excess=50, premium=1, **options)
    result = layer.apply(FreqSevSims([2], [150.0], 4))
    assert float(layer.summary["prob_vert_exhaust"]) == 0.25
    expected = 50.0 if "aggregate_limit" in options else 0.0
    np.testing.assert_array_equal(asnumpy(result.recoveries.values), [expected])


def test_tower_layers_report_their_own_annual_exhaustion():
    claims = FreqSevSims([0, 0, 2], [2000.0, 3500.0, 6000.0], 4)
    tower = XoLTower(limit=[2500, 2500], excess=[1000, 3500], premium=[100, 100])
    tower.apply(claims)
    assert float(tower.layers[0].summary["prob_vert_exhaust"]) == 0.5
    assert float(tower.layers[1].summary["prob_vert_exhaust"]) == 0.25


@pytest.mark.skipif(xp is np, reason="Requires actual CuPy backend")
def test_contract_summary_does_not_copy_event_arrays_to_host(monkeypatch):
    claims = FreqSevSims([2, 0, 2], [3500.0, 2000.0, 4000.0], 4)

    def reject_host_copy(*args, **kwargs):
        pytest.fail("Contract summary copied event arrays to the host")

    layer = XoL("Layer", limit=2500, excess=1000, premium=1)
    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        result = layer.apply(claims)
        assert isinstance(result.recoveries.values, xp.ndarray)
    assert float(layer.summary["prob_vert_exhaust"]) == 0.25
