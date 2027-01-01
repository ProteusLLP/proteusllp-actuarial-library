"""Events and scalars are matched by simulation in distributions, divmod and risk measures."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from scipy import stats

from pal import FreqSevSims, FrequencySeverityModel, ProteusVariable, StochasticScalar
from pal._maths import xp
from pal.distributions import Burr, DistributionBase, Gamma, InverseBurr, InverseWeibull, Poisson, Weibull
from pal.risk_measures import percentile_layer, standard_deviation_principle, tvar
from tests._assertions import assert_allclose, assert_array_equal, host_values

# As many events as simulations, so that a mismatch does not change any shape.
_SIM_INDEX = np.array([0, 0, 2, 3])
_LOSSES = np.array([1.0, 2.0, 4.0, 3.0])
_SHAPE = np.array([1.5, 2.0, 2.5, 3.0])
_SCALE = np.array([1.0, 10.0, 100.0, 5.0])

# Gamma is evaluated by a special function, and the others by array operations.
_FAMILIES = [
    pytest.param(
        lambda shape, scale: Gamma(shape, scale), lambda shape, scale: stats.gamma(shape, scale=scale), id="gamma"
    ),
    pytest.param(
        lambda shape, scale: Weibull(shape, scale),
        lambda shape, scale: stats.weibull_min(shape, scale=scale),
        id="weibull",
    ),
    pytest.param(
        lambda shape, scale: InverseWeibull(shape, scale),
        lambda shape, scale: stats.invweibull(shape, scale=scale),
        id="inverse weibull",
    ),
    pytest.param(
        lambda shape, scale: Burr(shape, 2.0, scale, 0.0),
        lambda shape, scale: stats.burr12(shape, 2.0, scale=scale),
        id="burr",
    ),
    pytest.param(
        lambda shape, scale: InverseBurr(shape, 2.0, scale, 0.0),
        lambda shape, scale: stats.burr(shape, 2.0, scale=scale),
        id="inverse burr",
    ),
]


@pytest.mark.parametrize(("family", "reference"), _FAMILIES)
def test_events_use_the_parameters_of_their_simulation(
    family: Callable[..., DistributionBase], reference: Callable[..., Any]
) -> None:
    """Probabilities and quantiles of events follow events and parameters."""
    shape, scale = StochasticScalar(_SHAPE), StochasticScalar(_SCALE)
    events = FreqSevSims(_SIM_INDEX, _LOSSES, 4)
    expected = reference(_SHAPE[_SIM_INDEX], _SCALE[_SIM_INDEX])

    probability = family(shape, scale).cdf(events)
    quantile = family(shape, scale).invcdf(events / 5)

    assert isinstance(probability, FreqSevSims)
    assert_allclose(probability.values, expected.cdf(_LOSSES), rtol=1e-9)
    assert_allclose(quantile.values, expected.ppf(_LOSSES / 5), rtol=1e-9)
    assert_array_equal(probability.sim_index, _SIM_INDEX)
    group = events.coupled_variable_group
    assert all(item.coupled_variable_group is group for item in (shape, scale, probability, quantile))
    # Parameters by event are temporary, and must not be reordered as simulations.
    assert len(group) == 5
    assert_array_equal(shape, _SHAPE)


@pytest.mark.parametrize(("family", "reference"), _FAMILIES)
def test_probabilities_of_each_entry_follow_the_parameters(
    family: Callable[..., DistributionBase], reference: Callable[..., Any]
) -> None:
    """A ProteusVariable is evaluated entry by entry, whatever the entries are."""
    shape = StochasticScalar(_SHAPE)
    losses = ProteusVariable(
        "line", {"a": StochasticScalar(_LOSSES), "b": FreqSevSims(_SIM_INDEX, _LOSSES, 4), "c": 2.0}
    )
    result = family(shape, 10.0).cdf(x=losses)

    assert result.dim_name == "line"
    assert_allclose(result["a"], reference(_SHAPE, 10.0).cdf(_LOSSES), rtol=1e-9)
    assert_allclose(result["b"].values, reference(_SHAPE[_SIM_INDEX], 10.0).cdf(_LOSSES), rtol=1e-9)
    assert_allclose(result["c"], reference(_SHAPE, 10.0).cdf(2.0), rtol=1e-9)
    assert all(item.coupled_variable_group is shape.coupled_variable_group for item in (*result, losses["a"]))


@pytest.mark.parametrize("n_events", [0, 1])
def test_few_events(n_events: int) -> None:
    """No event, or one, gives a result for each event."""
    shape = StochasticScalar(_SHAPE)
    events = FreqSevSims(np.arange(n_events) + 2, _LOSSES[:n_events], 4)
    for distribution in (Gamma(shape, 1.0), Gamma(2.5, 1.0)):
        result = distribution.cdf(events)
        assert_allclose(result.values, stats.gamma(2.5).cdf(_LOSSES[:n_events]), rtol=1e-9)
        assert result.coupled_variable_group is events.coupled_variable_group


def test_events_of_other_simulations_are_rejected() -> None:
    """Nothing is coupled if the parameters have another number of simulations."""
    shape = StochasticScalar(_SHAPE)
    events = FreqSevSims(_SIM_INDEX, _LOSSES, 5)
    with pytest.raises(ValueError, match="matching n_sims"):
        Gamma(shape, 1.0).cdf(events)
    assert shape.coupled_variable_group is not events.coupled_variable_group


@pytest.mark.parametrize("family", [InverseBurr, InverseWeibull])
def test_severities_use_the_parameters_of_their_simulation(family: type[DistributionBase]) -> None:
    """Every claim in a simulation has the scale of the simulation."""
    n_sims = 200
    scale = StochasticScalar(np.where(np.arange(n_sims) % 2, 1e6, 1.0))
    parameters: dict[str, Any] = {"shape": 8.0, "scale": scale, "loc": 0.0}
    if family is InverseBurr:
        parameters["power"] = 8.0
    random = np.random.default_rng(3) if xp is np else xp.random.RandomState(3)

    claims = FrequencySeverityModel(Poisson(3.0), family(**parameters)).generate(n_sims, random)

    ratio = host_values(claims.values) / host_values(scale)[host_values(claims.sim_index)]
    assert len(ratio) > n_sims
    assert 0.1 < ratio.min() < ratio.max() < 100
    assert claims.coupled_variable_group is scale.coupled_variable_group


def test_divmod_matches_events_with_their_simulation() -> None:
    """The quotient and remainder agree with the separate operators."""
    scalar = StochasticScalar([7.0, 8.0, 9.0, 11.0])
    events = FreqSevSims(_SIM_INDEX, _LOSSES, 4)
    by_event = np.array([7.0, 7.0, 9.0, 11.0])
    for result, expected in (
        (divmod(scalar, events), divmod(by_event, _LOSSES)),
        (divmod(events, scalar), divmod(_LOSSES, by_event)),
        (divmod(events, 2.0), divmod(_LOSSES, 2.0)),
        (divmod(9.0, events), divmod(9.0, _LOSSES)),
    ):
        for value, reference in zip(result, expected, strict=True):
            assert isinstance(value, FreqSevSims)
            assert_array_equal(value.values, reference)
            assert value.coupled_variable_group is events.coupled_variable_group


@pytest.mark.parametrize("measure", [tvar, standard_deviation_principle, percentile_layer])
def test_risk_measures_reject_events(measure: Callable[..., Any]) -> None:
    """Event losses are not outcomes of simulations, even if there are as many."""
    events = FreqSevSims(_SIM_INDEX, _LOSSES, 4)
    with pytest.raises(TypeError, match="one value per simulation.*aggregate"):
        measure(events, 0.5)
    assert measure(events.aggregate(), 0.5).weights.n_sims == 4


def test_loading_factor_must_be_a_number() -> None:
    """Weights would not be coupled to a stochastic loading factor."""
    profile = StochasticScalar(_LOSSES)
    with pytest.raises(TypeError):
        standard_deviation_principle(profile, StochasticScalar(_SHAPE))  # type: ignore[arg-type]
