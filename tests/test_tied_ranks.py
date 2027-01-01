"""Ranks and risk weights do not depend on the storage order of tied values."""

import itertools
from collections.abc import Callable, Iterator
from functools import partial

import numpy as np
import pytest
import scipy.stats

from pal import FreqSevSims, ProteusVariable, StochasticScalar
from pal.copulas import apply_copula
from pal.risk_measures import (
    RiskMeasureResult,
    dual_power_transform,
    exponential_transform,
    percentile_layer,
    proportional_hazards_transform,
    svar,
    tvar,
    var,
    wang_transform,
)
from tests._assertions import assert_allclose, assert_array_equal, host_values

_Measure = Callable[[StochasticScalar], RiskMeasureResult]
# Three simulations without a loss, and two with the same loss.
_TIED = np.array([0.0, 7.0, 0.0, 12.0, 7.0, 0.0, 3.0])
_RANK_MEASURES = [
    pytest.param(partial(function, **arguments, risk_profile_type=mode), id=f"{name}-{mode}")
    for mode in ("loss", "profit")
    for name, function, arguments in (
        ("ph", proportional_hazards_transform, {"alpha": 0.5}),
        ("wang", wang_transform, {"alpha": 0.5}),
        ("dual", dual_power_transform, {"beta": 2.0}),
        ("exponential", exponential_transform, {"gamma": 2.0}),
        # The boundary of each interval falls within a group of ties.
        ("tvar", tvar, {"percentile": 20.0}),
        ("tvar-upper", tvar, {"percentile": 70.0}),
        ("svar", svar, {"lower": 20.0, "upper": 65.0}),
        ("svar-point", svar, {"lower": 70.0, "upper": 70.0}),
    )
]
_MEASURES = [
    *_RANK_MEASURES,
    pytest.param(partial(var, percentile=20.0), id="var"),
    pytest.param(partial(percentile_layer, capital=10.0), id="percentile-layer"),
]


def _orderings(values: np.ndarray) -> Iterator[np.ndarray]:
    """Rank the values once for every way of ordering those which are tied."""
    groups = [np.flatnonzero(values == value) for value in np.unique(values)]
    for permutation in itertools.product(*(itertools.permutations(group) for group in groups)):
        ranks = np.empty(len(values))
        ranks[np.concatenate(permutation).astype(int)] = np.arange(len(values))
        yield ranks


@pytest.mark.parametrize("values", [_TIED, _TIED[::-1].copy(), np.zeros(4), np.array([2.5]), np.array([3, 1, 2])])
def test_ranks_are_averaged_over_ties(values: np.ndarray) -> None:
    """Zero-based ranks agree with SciPy and with the mean of every ordering."""
    ranks = StochasticScalar(values).ranks
    assert_array_equal(ranks, scipy.stats.rankdata(values) - 1)
    assert_allclose(ranks, np.mean(list(_orderings(values)), axis=0))
    assert host_values(ranks).dtype == float


def test_labels_and_dates_have_ranks() -> None:
    """Values which only have an order can be ranked too."""
    assert_array_equal(StochasticScalar(["B", "AA", "B", "C"]).ranks, [1.5, 0, 1.5, 3])
    dates = np.array(["2026-03-01", "2026-01-01", "2026-03-01"], dtype="datetime64[D]")
    assert_array_equal(StochasticScalar(dates).ranks, [1.5, 0, 1.5])


def test_rank_correlation_of_layers_without_most_losses() -> None:
    """Two independent layers do not appear dependent because they are often zero."""
    rng = np.random.default_rng(21)
    n_sims = 20_000
    layers = [np.where(rng.uniform(size=n_sims) < 0.05, rng.lognormal(size=n_sims), 0.0) for _ in range(2)]
    x, y = (StochasticScalar(layer) for layer in layers)

    correlation = np.corrcoef(host_values(x.ranks), host_values(y.ranks))[0, 1]

    assert abs(correlation) < 5 / np.sqrt(n_sims)
    assert correlation == pytest.approx(scipy.stats.spearmanr(*layers).statistic, abs=1e-12)


def test_ranks_follow_reordering_of_tied_values() -> None:
    """Average ranks remain the ranks of the variable after a copula."""
    source = StochasticScalar(_TIED)
    ranks = source.ranks
    increasing = np.arange(7.0)
    apply_copula(
        [StochasticScalar(increasing), source],
        [StochasticScalar(increasing), StochasticScalar([3, 6, 0, 5, 1, 4, 2])],
    )
    assert not np.array_equal(host_values(source), _TIED)
    assert_array_equal(ranks, scipy.stats.rankdata(host_values(source)) - 1)


@pytest.mark.parametrize("measure", _RANK_MEASURES)
def test_weights_are_the_mean_over_orderings_of_ties(measure: _Measure) -> None:
    """Each tied simulation is equally likely to take any of the tied ranks."""
    # These weights depend only on ranks, so distinct values give each ordering.
    expected = np.mean([host_values(measure(StochasticScalar(r)).weights) for r in _orderings(_TIED)], axis=0)
    result = measure(StochasticScalar(_TIED))
    assert_allclose(result.weights, expected, rtol=1e-12)
    assert result.value == pytest.approx(np.mean(expected * _TIED))


@pytest.mark.parametrize("measure", _MEASURES)
def test_allocation_does_not_depend_on_simulation_order(measure: _Measure) -> None:
    """Reordering joint simulations leaves the measure and its allocation unchanged."""
    component = np.array([5.0, 1.0, 0.0, 9.0, 6.0, 2.0, 3.0])
    reference = measure(StochasticScalar(_TIED))
    allocated = reference.allocate(StochasticScalar(component))
    assert reference.allocate(StochasticScalar(_TIED)) == pytest.approx(reference.value)
    for order in (np.argsort(component), np.argsort(-component), np.roll(np.arange(7), 3)):
        result = measure(StochasticScalar(_TIED[order]))
        assert result.value == pytest.approx(reference.value)
        assert result.allocate(StochasticScalar(component[order])) == pytest.approx(allocated)


def test_value_at_risk_is_shared_between_tied_simulations() -> None:
    """No simulation is chosen arbitrarily when several have the threshold value."""
    result = var(StochasticScalar(_TIED), 80.0)
    assert result.value == pytest.approx(7.0)
    assert_allclose(result.weights, np.where(_TIED == 7.0, 3.5, 0.0))


def test_fractional_ranks_do_not_select_simulations() -> None:
    """A rank between two positions is rejected for scalars and events alike."""
    losses = StochasticScalar(_TIED)
    portfolio = ProteusVariable("line", {"total": losses, "events": FreqSevSims([0, 3], [1.0, 2.0], 7)})
    with pytest.raises(IndexError, match="whole numbers"):
        portfolio.get_value_at_sim(losses.ranks)
    with pytest.raises(IndexError, match="whole numbers"):
        ProteusVariable("line", {"events": portfolio["events"]}).get_value_at_sim(losses.ranks)
