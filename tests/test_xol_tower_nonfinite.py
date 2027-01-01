"""Tower accumulators do not contaminate finite capped claim recoveries."""

import numpy as np
import pytest

from pal import FreqSevSims
from pal._maths import asnumpy, xp
from pal.contracts import XoL, XoLTower


@pytest.mark.parametrize("n_layers", [0, 1, 2])
def test_tower_has_finite_capped_recoveries_for_infinite_ground_up_losses(n_layers):
    claims = FreqSevSims([2, 0, 2, 3], [np.inf, 250.0, -np.inf, 50.0], 5)
    tower = XoLTower([100.0] * n_layers, [100.0 * k for k in range(n_layers)], [10.0] * n_layers)

    with np.errstate(invalid="raise"):
        result = tower.apply(claims)

    expected = [[0.0] * 4, [100.0, 100.0, 0.0, 50.0], [200.0, 200.0, 0.0, 50.0]][n_layers]
    np.testing.assert_array_equal(asnumpy(result.recoveries.values), expected)
    np.testing.assert_array_equal(asnumpy(result.recoveries.sim_index), [2, 0, 2, 3])
    assert result.recoveries.n_sims == 5
    assert result.recoveries.coupled_variable_group is claims.coupled_variable_group
    assert isinstance(result.recoveries.values, xp.ndarray)
    np.testing.assert_array_equal(asnumpy(claims.values), [np.inf, 250.0, -np.inf, 50.0])


@pytest.mark.parametrize("franchise", [None, 200.0])
def test_one_layer_tower_matches_standalone_layer_with_aggregate_terms(franchise):
    claims = FreqSevSims([2, 0, 2, 3], [np.inf, 250.0, 300.0, 50.0], 5)
    terms = {
        "limit": 100.0,
        "excess": 0.0,
        "premium": 10.0,
        "aggregate_limit": 150.0,
        "reinstatement_cost": [1.0],
        "franchise": franchise,
    }
    standalone = XoL("single", **terms).apply(claims)
    tower = XoLTower([100.0], [0.0], [10.0], aggregate_limit=[150.0], reinstatement_cost=[[1.0]], franchise=[franchise])

    with np.errstate(invalid="raise"):
        result = tower.apply(claims)

    expected = [75.0, 100.0, 75.0, 50.0] if franchise is None else [0.0, 100.0, 100.0, 0.0]
    np.testing.assert_array_equal(asnumpy(result.recoveries.values), expected)
    np.testing.assert_array_equal(asnumpy(result.recoveries.values), asnumpy(standalone.recoveries.values))
    np.testing.assert_array_equal(
        asnumpy(result.reinstatement_premium.values), asnumpy(standalone.reinstatement_premium.values)
    )
    assert result.reinstatement_premium.coupled_variable_group is claims.coupled_variable_group


@pytest.mark.parametrize(
    "terms",
    [{}, {"franchise": [200.0]}, {"reverse_franchise": [300.0]}, {"franchise": [200.0], "reverse_franchise": [300.0]}],
)
def test_nan_claims_still_propagate_when_a_layer_is_applied(terms):
    result = XoLTower([100.0], [0.0], [10.0], **terms).apply(FreqSevSims([0, 1], [np.nan, 200.0], 3))
    np.testing.assert_array_equal(asnumpy(result.recoveries.values), [np.nan, 100.0])


@pytest.mark.skipif(xp is np, reason="Requires GPU backend")
def test_tower_initialization_does_not_copy_claim_arrays_to_host(monkeypatch):
    claims = FreqSevSims([0, 2], [np.inf, 250.0], 4)

    def reject_host_copy(*args, **kwargs):
        raise AssertionError("Unexpected device-to-host transfer")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_host_copy)
        result = XoLTower([100.0], [0.0], [10.0]).apply(claims)
        assert isinstance(result.recoveries.values, xp.ndarray)
    np.testing.assert_array_equal(asnumpy(result.recoveries.values), [100.0, 100.0])


def test_empty_tower_returns_zero_even_for_nan_claims():
    result = XoLTower([], [], []).apply(FreqSevSims([0, 1], [np.nan, np.inf], 3))
    np.testing.assert_array_equal(asnumpy(result.recoveries.values), [0.0, 0.0])
