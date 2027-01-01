"""Tied values are ordered at random when a copula is applied."""

from collections.abc import Iterator

import numpy as np
import pytest
import scipy.stats

from pal import FreqSevSims, ProteusVariable, StochasticScalar, config, set_random_seed
from pal.config import SamplingMethod, set_sampling_method
from pal.copulas import GaussianCopula, GumbelCopula, apply_copula
from tests._assertions import assert_array_equal, host_values

_N_SIMS = 20_000
# Five standard errors of a rank correlation between independent variables.
_TOLERANCE = 5 / np.sqrt(_N_SIMS)


@pytest.fixture(autouse=True)
def _restore_sampling() -> Iterator[None]:
    """Leave the shared configuration as it was for other tests."""
    seed, rng, method, dimensions = config.seed, config.rng, config.sampling_method, config.qmc_dimensions
    set_random_seed(20260101)
    yield
    config.seed, config.rng, config.sampling_method, config.qmc_dimensions = seed, rng, method, dimensions


def _spearman(x: StochasticScalar, y: StochasticScalar) -> float:
    return float(scipy.stats.spearmanr(host_values(x), host_values(y)).statistic)


def _table(order: str) -> ProteusVariable:
    """Import independent attritional and catastrophe losses, 95% of the latter being zero."""
    rng = np.random.default_rng(7)
    attritional = rng.lognormal(size=_N_SIMS)
    catastrophe = np.where(rng.uniform(size=_N_SIMS) < 0.05, rng.lognormal(size=_N_SIMS), 0.0)
    rows = {"random": slice(None), "ascending": np.argsort(attritional), "descending": np.argsort(-attritional)}[order]
    table = ProteusVariable(
        "line",
        {"attritional": StochasticScalar(attritional[rows]), "catastrophe": StochasticScalar(catastrophe[rows])},
    )
    # Columns of an imported table describe the same simulations.
    _ = table["attritional"] + table["catastrophe"]
    return table


def _check_driver_is_independent_of_attritional_losses(order: str, tied_position: int) -> None:
    """Link a driver to catastrophe losses, which are independent of attritional losses."""
    table = _table(order)
    driver = StochasticScalar(np.random.default_rng(8).normal(size=_N_SIMS))
    margins = [driver, table["catastrophe"]] if tied_position else [table["catastrophe"], driver]

    GaussianCopula([[1.0, 0.8], [0.8, 1.0]]).apply(margins)

    assert abs(_spearman(driver, table["attritional"])) < _TOLERANCE
    # A Gaussian copula with rho = 0.8 remains visible through the 95% of ties.
    assert _spearman(driver, table["catastrophe"]) > 0.25


@pytest.mark.parametrize("tied_position", [0, 1])
@pytest.mark.parametrize("order", ["random", "ascending", "descending"])
def test_row_order_of_a_table_does_not_create_dependence(order: str, tied_position: int) -> None:
    """Sorting the rows of an imported table must not change the model."""
    _check_driver_is_independent_of_attritional_losses(order, tied_position)


@pytest.mark.parametrize("tied_position", [0, 1])
@pytest.mark.parametrize("order", ["random", "ascending", "descending"])
def test_row_order_does_not_create_dependence_with_quasi_monte_carlo(order: str, tied_position: int) -> None:
    """Randomized Sobol draws order ties independently of the rows too."""
    set_sampling_method(SamplingMethod.RQMC)
    _check_driver_is_independent_of_attritional_losses(order, tied_position)


@pytest.mark.parametrize("tied_position", [0, 1])
def test_constant_variable_passes_no_dependence_to_its_group(tied_position: int) -> None:
    """With every value tied, the copula carries no information about the variable."""
    constant = StochasticScalar(np.zeros(_N_SIMS))
    trend = StochasticScalar(np.arange(_N_SIMS, dtype=float))
    _ = constant + trend
    driver = StochasticScalar(np.random.default_rng(9).normal(size=_N_SIMS))
    margins = [driver, constant] if tied_position else [constant, driver]

    GaussianCopula([[1.0, 0.99], [0.99, 1.0]]).apply(margins)

    assert abs(_spearman(driver, trend)) < _TOLERANCE


@pytest.mark.parametrize("descending", [False, True])
def test_random_ties_do_not_change_the_ranking_of_distinct_values(descending: bool) -> None:
    """Fully dependent samples pair the sorted margins exactly, however ties are placed."""
    rng = np.random.default_rng(10)
    raw = [rng.integers(0, 6, 500).astype(float), rng.integers(0, 4, 500).astype(float)]
    first, second = StochasticScalar(raw[0]), StochasticScalar(raw[1])
    uniforms = rng.uniform(size=500)
    samples = [StochasticScalar(uniforms), StochasticScalar(1 - uniforms if descending else uniforms)]

    apply_copula([first, second], samples)

    expected_second = np.sort(raw[1])[::-1] if descending else np.sort(raw[1])
    expected = sorted(zip(np.sort(raw[0]).tolist(), expected_second.tolist(), strict=True))
    assert sorted(zip(host_values(first).tolist(), host_values(second).tolist(), strict=True)) == expected
    assert_array_equal(first, raw[0])


def test_events_follow_their_tied_aggregate() -> None:
    """Every coupled variable receives the same random placement of ties."""
    rng = np.random.default_rng(11)
    counts = rng.poisson(0.5, 1_000)
    events = FreqSevSims(np.repeat(np.arange(1_000), counts), np.ones(counts.sum()), 1_000)
    aggregate = events.aggregate()
    doubled = aggregate * 2

    GaussianCopula([[1.0, 0.5], [0.5, 1.0]]).apply([StochasticScalar(rng.normal(size=1_000)), aggregate])

    assert_array_equal(events.aggregate(), aggregate)
    assert_array_equal(doubled, 2 * host_values(aggregate))
    assert_array_equal(np.sort(host_values(aggregate)), np.sort(counts))


def _tied_application(seed: int) -> np.ndarray:
    """Return the simulations placed by a copula applied to a variable with ties."""
    set_random_seed(seed)
    tied = StochasticScalar([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0])
    simulation = tied * 0 + StochasticScalar(list(range(10)))
    samples = [StochasticScalar(list(range(10))), StochasticScalar(list(range(10)))]
    apply_copula([StochasticScalar(list(range(10))), tied], samples)
    return host_values(simulation)


def test_tie_order_is_reproducible_with_the_random_seed() -> None:
    """The configured seed determines the order; different seeds give different orders."""
    first = _tied_application(1)
    assert_array_equal(_tied_application(1), first)
    assert any(not np.array_equal(_tied_application(seed), first) for seed in range(2, 6))
    # The two untied simulations keep the ranks the samples give them.
    assert_array_equal(first[-2:], [8, 9])


def _next_uniform_after(values: list[float]) -> float:
    """Apply fixed samples to a variable and return the following random draw."""
    set_random_seed(1)
    apply_copula(
        [StochasticScalar([3.0, 1.0, 2.0]), StochasticScalar(values)],
        [StochasticScalar([0.1, 0.2, 0.3]), StochasticScalar([0.3, 0.1, 0.2])],
    )
    return float(config.rng.uniform())


def test_variables_without_ties_draw_no_random_numbers() -> None:
    """Seeded results only change for models which contain ties."""
    set_random_seed(1)
    expected = float(config.rng.uniform())
    assert _next_uniform_after([5.0, 4.0, 6.0]) == expected
    assert _next_uniform_after([5.0, 5.0, 6.0]) != expected


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_saturated_copula_samples_keep_their_tail_dependence() -> None:
    """Tied samples of a very strong copula must not become independent in the tail."""
    n_sims = 50_000
    copula = GumbelCopula(200, 2)
    x, y = (StochasticScalar(np.random.default_rng(seed).normal(size=n_sims)) for seed in (12, 13))

    copula.apply([x, y])

    both = (host_values(x.ranks) >= 0.99 * n_sims) & (host_values(y.ranks) >= 0.99 * n_sims)
    assert both.sum() / (0.01 * n_sims) == pytest.approx(copula.upper_tail_dependence(), abs=0.02)
