"""Rejected copula applications leave variables, groups and random state unchanged."""

from collections.abc import Callable

import pytest

from pal import FreqSevSims, ProteusVariable, StochasticScalar, config
from pal._maths import create_random_generator
from pal.copulas import Copula, GaussianCopula, GumbelCopula, PairCopula, VineCopula, apply_copula
from pal.distributions import Normal
from tests._assertions import assert_array_equal, host_values

_COPULAS = [
    pytest.param(lambda: GaussianCopula([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]]), id="gaussian"),
    pytest.param(lambda: GumbelCopula(1.5), id="gumbel-inferred-dimension"),
    pytest.param(lambda: VineCopula([[PairCopula(), PairCopula()], [PairCopula()]]), id="vine"),
]


def _scalars() -> list[StochasticScalar]:
    return [StochasticScalar([4.0, 2.0, 3.0, 1.0]), StochasticScalar([1.0, 5.0, 2.0, 7.0])]


def _events_last() -> list:
    # One event for each simulation, so array lengths alone cannot reveal the mistake.
    return [*_scalars(), FreqSevSims([0, 1, 2, 3], [3.0, 1.0, 2.0, 4.0], 4)]


def _more_events_than_simulations() -> list:
    return [*_scalars(), FreqSevSims([0, 0, 1, 1, 2, 3], [3.0, 1.0, 2.0, 4.0, 6.0, 5.0], 4)]


def _nested_variable() -> list:
    return [*_scalars(), ProteusVariable("line", {"a": StochasticScalar([1.0, 2.0, 3.0, 4.0])})]


def _plain_list() -> list:
    return [*_scalars(), [1.0, 2.0, 3.0, 4.0]]


def _mismatched_simulations() -> list:
    return [*_scalars(), StochasticScalar([1.0, 2.0, 3.0])]


def _already_coupled() -> list:
    first, second = _scalars()
    return [first, second, first * 2.0]


_INVALID = [
    pytest.param(_events_last, TypeError, "position 2 is FreqSevSims.*aggregate", id="one-event-per-simulation"),
    pytest.param(_more_events_than_simulations, TypeError, "position 2 is FreqSevSims.*aggregate", id="events"),
    pytest.param(_nested_variable, TypeError, "position 2 is ProteusVariable", id="nested-variable"),
    pytest.param(_plain_list, TypeError, "position 2 is list", id="plain-list"),
    pytest.param(_mismatched_simulations, ValueError, "same number of simulations", id="simulation-count"),
    pytest.param(_already_coupled, ValueError, "positions 0 and 2 are not independent", id="coupled"),
]


@pytest.mark.parametrize(("build", "error", "message"), _INVALID)
@pytest.mark.parametrize("make_copula", _COPULAS)
def test_rejected_apply_changes_no_variables_groups_or_random_state(
    make_copula: Callable[[], Copula],
    build: Callable[[], list],
    error: type[Exception],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validation finishes before the copula draws samples or reorders anything."""
    variables = build()
    copula = make_copula()
    dimension = getattr(copula, "dimension", None)
    before = [host_values(variable).copy() for variable in variables[:2]]
    groups = [variable.coupled_variable_group for variable in variables[:2]]

    # Replace only the generator, so the configured seed is left for other tests.
    monkeypatch.setattr(config, "rng", create_random_generator(123))
    expected_draw = Normal(0.0, 1.0).generate(5)
    monkeypatch.setattr(config, "rng", create_random_generator(123))
    with pytest.raises(error, match=message):
        copula.apply(variables)
    actual_draw = Normal(0.0, 1.0).generate(5)

    assert_array_equal(actual_draw, expected_draw)
    assert getattr(copula, "dimension", None) == dimension
    for variable, values, group in zip(variables[:2], before, groups, strict=True):
        assert_array_equal(variable, values)
        assert variable.coupled_variable_group is group


@pytest.mark.parametrize(("build", "error", "message"), _INVALID)
def test_apply_copula_rejects_invalid_marginals_before_reordering(
    build: Callable[[], list], error: type[Exception], message: str
) -> None:
    """The second marginal must not be reordered when the third is invalid."""
    variables = build()
    before = [host_values(variable).copy() for variable in variables[:2]]
    samples = [StochasticScalar([0.1, 0.2, 0.3, 0.4]) for _ in variables]

    with pytest.raises(error, match=message):
        apply_copula(variables, samples)

    assert_array_equal(variables[0], before[0])
    assert_array_equal(variables[1], before[1])
    assert variables[0].coupled_variable_group is not variables[1].coupled_variable_group


def test_apply_copula_rejects_event_samples_before_reordering() -> None:
    """Copula samples also need one value for every simulation."""
    variables = _scalars()
    before = host_values(variables[1]).copy()
    samples = [StochasticScalar([0.1, 0.2, 0.3, 0.4]), FreqSevSims([0, 1, 2, 3], [0.4, 0.3, 0.2, 0.1], 4)]

    with pytest.raises(TypeError, match="Copula sample at position 1 is FreqSevSims"):
        apply_copula(variables, samples)

    assert_array_equal(variables[1], before)


def test_apply_without_variables_does_not_fix_the_dimension() -> None:
    """An empty call must not leave the copula with a dimension of zero."""
    copula = GumbelCopula(1.5)
    with pytest.raises(ValueError, match="at least one variable"):
        copula.apply([])
    assert getattr(copula, "dimension", None) is None
