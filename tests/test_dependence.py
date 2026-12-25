"""Empirical dependence measures of simulated variables.

Small examples are checked against direct counts. Large samples from copulas
are checked against the copulas' own theoretical measures, including their
CDFs, which are independent of the estimators.
"""

import math
import time

import numpy as np
import pytest

import pal
from pal import ProteusVariable, StochasticScalar, config, dependence
from pal._maths import create_random_generator
from pal.copulas import ClaytonCopula, GaussianCopula, GumbelCopula
from tests._assertions import host_values


@pytest.fixture(autouse=True)
def _reset_config_rng() -> None:
    """Reset PAL's global RNG so Monte Carlo checks do not depend on test order."""
    config.rng = create_random_generator(config.seed)


def _columns(variable: ProteusVariable) -> np.ndarray:
    return np.column_stack([host_values(variable[i]) for i in range(len(variable.values))])


def _random_data(d: int = 4, n: int = 2000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shared = rng.standard_normal(n)
    return np.array([0.5 * shared + rng.standard_normal(n) for _ in range(d)])


# ---------------------------------------------------------------------------
# Joint exceedance probability
# ---------------------------------------------------------------------------


def test_jep_counts_the_simulations_in_which_every_variable_exceeds_its_threshold():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    z = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0])
    assert dependence.jep([x, y], [2.0, 2.0]) == pytest.approx(2 / 6)  # simulations 3 and 4 of 6
    assert dependence.jep([x, y, z], [1.0, 1.0, 1.0]) == pytest.approx(4 / 6)
    assert dependence.jep([x, y, z], [3.0, 0.0, 4.0]) == pytest.approx(2 / 6)
    assert dependence.jep([x, y], [6.0, 6.0]) == 0


def test_jep_upper_tail_is_strict_and_lower_tail_includes_the_threshold():
    x = np.array([1.0, 2.0, 2.0, 3.0])
    y = np.array([3.0, 2.0, 2.0, 1.0])
    assert dependence.jep([x, y], 2.0) == 0
    assert dependence.jep([x, y], 1.5) == pytest.approx(2 / 4)  # the two ties
    assert dependence.jep([x, y], 2.0, tail="lower") == pytest.approx(2 / 4)
    assert dependence.jep([x, y], [1.0, 3.0], tail="lower") == pytest.approx(1 / 4)
    # Every simulation is either above the threshold or at or below it, for each variable.
    assert dependence.jep([x, x], 2.0) + dependence.jep([x, x], 2.0, tail="lower") == pytest.approx(1 / 4 + 3 / 4)


def test_jep_accepts_one_threshold_for_every_variable_or_one_each():
    data = _random_data(3)
    assert dependence.jep(data, 0.5) == dependence.jep(data, [0.5, 0.5, 0.5])
    assert dependence.jep(data, 0.5) == dependence.jep(data, np.array([0.5, 0.5, 0.5]))
    assert dependence.jep(data, [0.0, 0.5, 1.0]) == pytest.approx(
        np.mean((data[0] > 0) & (data[1] > 0.5) & (data[2] > 1))
    )


def test_jep_needs_at_least_two_variables():
    data = _random_data(1)
    scalar = StochasticScalar(data[0])
    for call in (dependence.jep, dependence.jep_matrix):
        with pytest.raises(ValueError, match="At least 2 variables"):
            call(scalar, 0.3)
        with pytest.raises(ValueError, match="At least 2 variables"):
            call(data, 0.3)
        with pytest.raises(ValueError, match="At least 2 variables"):
            call([scalar], tail_probability=0.1)


def test_jep_accepts_any_number_of_variables_from_two():
    data = _random_data(6, n=1500)
    for count in range(2, 7):
        expected = np.mean((data[:count] > 0.3).all(axis=0))
        assert dependence.jep(data[:count], 0.3) == pytest.approx(expected)


def test_jep_accepts_every_form_of_input():
    data = _random_data(3, n=500)
    scalars = [StochasticScalar(row) for row in data]
    variable = ProteusVariable[StochasticScalar]("dim1", {f"v{i}": s for i, s in enumerate(scalars)})
    expected = dependence.jep(data, 0.2)
    assert dependence.jep(scalars, 0.2) == expected
    assert dependence.jep(variable, 0.2) == expected
    assert dependence.jep(list(data), 0.2) == expected
    assert dependence.jep(tuple(scalars), 0.2) == expected
    np.testing.assert_array_equal(dependence.jep_matrix(variable, 0.2), dependence.jep_matrix(data, 0.2))


def test_tail_probability_puts_the_requested_number_of_simulations_in_each_tail():
    data = _random_data(3, n=1000)
    upper = dependence.jep_matrix(data, tail_probability=0.1)
    lower = dependence.jep_matrix(data, tail_probability=0.1, tail="lower")
    np.testing.assert_allclose(np.diag(upper), 0.1)
    np.testing.assert_allclose(np.diag(lower), 0.1)
    # The upper tail holds the largest values of each variable.
    thresholds = [np.sort(row)[-101] for row in data]
    assert upper[0, 1] == pytest.approx(np.mean((data[0] > thresholds[0]) & (data[1] > thresholds[1])))
    # At least one simulation is always in the tail.
    assert dependence.jep_matrix(data, tail_probability=1e-9)[0, 0] == pytest.approx(1 / 1000)


def test_jep_matrix_agrees_with_jep_for_every_pair():
    data = _random_data(5, n=1500)
    thresholds = np.linspace(-0.5, 1.0, 5)
    matrix = dependence.jep_matrix(data, thresholds)
    assert matrix.shape == (5, 5)
    np.testing.assert_array_equal(matrix, matrix.T)
    for i in range(5):
        assert matrix[i, i] == pytest.approx(np.mean(data[i] > thresholds[i]))
        for j in range(i):
            assert matrix[i, j] == pytest.approx(dependence.jep([data[i], data[j]], [thresholds[i], thresholds[j]]))


def test_jep_matrix_is_independent_of_the_block_size(monkeypatch):
    data = _random_data(4, n=1000)
    expected = dependence.jep_matrix(data, tail_probability=0.2)
    monkeypatch.setattr(dependence, "_BLOCK", 7)
    np.testing.assert_array_equal(dependence.jep_matrix(data, tail_probability=0.2), expected)
    np.testing.assert_array_equal(dependence.blomqvist_beta_matrix(data), _beta_matrix_blocks(data))


_LEVELS = [0.2, 0.001, 0.05, 0.01, 0.4]  # deliberately not sorted


@pytest.mark.parametrize("tail", ["upper", "lower"])
def test_jep_matrix_with_several_tail_probabilities_matches_one_call_per_level(tail):
    data = _random_data(5, n=3000)
    stacked = dependence.jep_matrix(data, tail_probability=_LEVELS, tail=tail)
    assert stacked.shape == (len(_LEVELS), 5, 5)
    for level, probability in enumerate(_LEVELS):
        np.testing.assert_array_equal(
            stacked[level], dependence.jep_matrix(data, tail_probability=probability, tail=tail)
        )
    values = dependence.jep(data, tail_probability=_LEVELS, tail=tail)
    assert values.shape == (len(_LEVELS),)
    for level, probability in enumerate(_LEVELS):
        assert values[level] == dependence.jep(data, tail_probability=probability, tail=tail)


@pytest.mark.parametrize("tail", ["upper", "lower"])
def test_several_levels_match_a_direct_count_of_the_indicators(tail):
    data = _random_data(4, n=2500, seed=3)
    levels = np.array(_LEVELS)
    count = np.maximum(np.floor(data.shape[1] * levels + 0.5), 1).astype(int)
    for stacked_call, single_call in ((dependence.jep_matrix, False), (dependence.jep, True)):
        result = stacked_call(data, tail_probability=levels, tail=tail)
        for level, k in enumerate(count):
            ordered = np.sort(data, axis=1)
            limits = ordered[:, -k - 1] if tail == "upper" else ordered[:, k - 1]
            hit = data > limits[:, None] if tail == "upper" else data <= limits[:, None]
            if single_call:
                assert result[level] == pytest.approx(hit.all(axis=0).mean())
            else:
                np.testing.assert_allclose(result[level], hit.astype(float) @ hit.T / data.shape[1], atol=1e-15)


def test_several_threshold_rows_give_one_result_per_level():
    data = _random_data(3, n=2000)
    rows = np.array([[0.0, 0.5, 1.0], [1.0, 1.0, 1.0], [-1.0, -1.0, 2.0]])
    matrices = dependence.jep_matrix(data, rows)
    values = dependence.jep(data, rows)
    assert matrices.shape == (3, 3, 3)
    assert values.shape == (3,)
    for level, row in enumerate(rows):
        np.testing.assert_array_equal(matrices[level], dependence.jep_matrix(data, row))
        assert values[level] == dependence.jep(data, row)
    # A one-row array is still one level, with a leading axis.
    assert dependence.jep_matrix(data, rows[:1]).shape == (1, 3, 3)
    assert dependence.jep(data, rows[:1]).shape == (1,)


@pytest.mark.parametrize("tail", ["upper", "lower"])
def test_threshold_levels_that_are_not_nested_are_still_exact(tail):
    """The speed-up for nested tails must not change results when one variable tightens as another loosens."""
    data = _random_data(4, n=2000, seed=5)
    rows = np.array([[0.0, 1.0, 0.0, 0.5], [1.0, 0.0, 0.5, 0.0], [0.5, 0.5, -0.5, 1.5], [-1.0, 2.0, 0.0, 0.0]])
    for call in (dependence.jep_matrix, dependence.jep):
        result = call(data, rows, tail=tail)
        for level, row in enumerate(rows):
            np.testing.assert_array_equal(result[level], call(data, row, tail=tail))


def test_several_levels_are_independent_of_the_block_size(monkeypatch):
    data = _random_data(4, n=1000, seed=2)
    matrices = dependence.jep_matrix(data, tail_probability=_LEVELS)
    values = dependence.jep(data, tail_probability=_LEVELS, tail="lower")
    monkeypatch.setattr(dependence, "_BLOCK", 13)
    np.testing.assert_array_equal(dependence.jep_matrix(data, tail_probability=_LEVELS), matrices)
    np.testing.assert_array_equal(dependence.jep(data, tail_probability=_LEVELS, tail="lower"), values)


def test_several_levels_with_tied_values_and_tiny_samples():
    data = np.array([[0.0, 0.0, 0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 1.0, 1.0, 2.0, 5.0]])
    levels = [0.2, 0.5, 0.9]
    matrices = dependence.jep_matrix(data, tail_probability=levels)
    for level, probability in enumerate(levels):
        np.testing.assert_array_equal(matrices[level], dependence.jep_matrix(data, tail_probability=probability))
    single = np.array([[1.0], [2.0]])
    assert dependence.jep_matrix(single, tail_probability=[0.3, 0.6]).shape == (2, 2, 2)


def test_tail_dependence_matrix_levels_agree_with_the_joint_probabilities():
    data = _random_data(4, n=4000)
    stacked = dependence.tail_dependence_matrix(data, _LEVELS)
    for level, probability in enumerate(_LEVELS):
        np.testing.assert_array_equal(stacked[level], dependence.tail_dependence_matrix(data, probability))


def test_many_levels_of_a_large_matrix_cost_little_more_than_one():
    """One call for 30 small tail probabilities must be much cheaper than 30 separate calls."""
    data = _random_data(20, n=200_000)
    levels = np.geomspace(1e-4, 0.02, 30)
    dependence.jep_matrix(data, tail_probability=levels)  # warm-up
    start = time.perf_counter()
    stacked = dependence.jep_matrix(data, tail_probability=levels)
    together = time.perf_counter() - start
    start = time.perf_counter()
    separate = [dependence.jep_matrix(data, tail_probability=float(q)) for q in levels]
    apart = time.perf_counter() - start
    np.testing.assert_array_equal(stacked, np.stack(separate))
    assert together < 0.5 * apart


def _beta_matrix_blocks(data: np.ndarray) -> np.ndarray:
    signs = np.sign(data - np.median(data, axis=1, keepdims=True))
    result = signs @ signs.T / data.shape[1]
    np.fill_diagonal(result, 1.0)
    return result


@pytest.mark.parametrize(
    "copula",
    [GaussianCopula([[1, 0.6], [0.6, 1]]), ClaytonCopula(2.0, 2), GumbelCopula(1.8, 2)],
    ids=lambda c: type(c).__name__,
)
def test_jep_of_uniform_margins_is_the_copula_survival_function(copula):
    """P(U > u, V > v) = 1 - u - v + C(u, v), which uses the copula's CDF."""
    uniforms = copula.generate(300_000)
    for u, v in ((0.5, 0.5), (0.9, 0.8), (0.95, 0.95), (0.2, 0.7)):
        expected = 1 - u - v + copula.cdf([u, v])
        assert dependence.jep(uniforms, [u, v]) == pytest.approx(expected, abs=0.003)
        lower = dependence.jep(uniforms, [u, v], tail="lower")
        assert lower == pytest.approx(copula.cdf([u, v]), abs=0.003)


def test_jep_of_the_gaussian_copula_at_the_median_has_a_closed_form():
    rho = 0.6
    uniforms = GaussianCopula([[1, rho], [rho, 1]]).generate(400_000)
    assert dependence.jep(uniforms, 0.5) == pytest.approx(0.25 + math.asin(rho) / (2 * math.pi), abs=0.003)


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"thresholds": 1.0, "tail_probability": 0.1},
        {"tail_probability": 0.0},
        {"tail_probability": 1.0},
        {"tail_probability": -0.1},
        {"tail_probability": [0.1, 1.0]},
        {"tail_probability": []},
        {"tail_probability": [[0.1, 0.2]]},
        {"thresholds": [[1.0, 2.0, 3.0]]},
        {"thresholds": np.zeros((2, 2, 2))},
        {"thresholds": np.zeros((0, 2))},
        {"thresholds": [1.0, 2.0, 3.0]},
        {"thresholds": 1.0, "tail": "middle"},
        {"tail_probability": 0.1, "tail": "both"},
    ],
)
def test_jep_rejects_invalid_arguments(arguments):
    data = _random_data(2, n=100)
    with pytest.raises(ValueError):
        dependence.jep(data, **arguments)
    with pytest.raises(ValueError):
        dependence.jep_matrix(data, **arguments)


def test_input_validation():
    with pytest.raises(ValueError, match="same number of simulations"):
        dependence.jep([np.arange(5.0), np.arange(6.0)], 0.0)
    with pytest.raises(ValueError, match="at least one simulation"):
        dependence.jep([np.array([]), np.array([])], 0.0)
    with pytest.raises(TypeError, match="one value per simulation"):
        dependence.jep([np.zeros((3, 3)), np.zeros((3, 3))], 0.0)
    with pytest.raises(TypeError, match="one value per simulation"):
        dependence.jep([1.0, 2.0, 3.0], 0.0)  # a list of numbers is a list of scalar variables
    nested = ProteusVariable[ProteusVariable[StochasticScalar]](
        "outer", {"a": ProteusVariable[StochasticScalar]("inner", {"x": StochasticScalar([1.0, 2.0])})}
    )
    with pytest.raises(TypeError, match="Nested"):
        dependence.jep(nested, 0.0)
    for function in (dependence.tail_dependence_matrix, dependence.blomqvist_beta_matrix):
        with pytest.raises(ValueError, match="At least 2"):
            function([np.arange(5.0)])


def test_measures_do_not_change_the_variables_or_their_coupling():
    uniforms = GaussianCopula([[1, 0.5], [0.5, 1]]).generate(5000)
    before = [host_values(uniforms[i]).copy() for i in range(2)]
    groups = [uniforms[i].coupled_variable_group for i in range(2)]
    dependence.jep_matrix(uniforms, tail_probability=0.1)
    dependence.tail_dependence_matrix(uniforms, 0.1)
    dependence.blomqvist_beta_matrix(uniforms)
    dependence.empirical_copula(uniforms, [[0.5, 0.5]])
    for i in range(2):
        np.testing.assert_array_equal(host_values(uniforms[i]), before[i])
        assert uniforms[i].coupled_variable_group is groups[i]


# ---------------------------------------------------------------------------
# Tail dependence
# ---------------------------------------------------------------------------


def test_tail_dependence_is_the_conditional_probability_of_a_joint_tail_event():
    data = _random_data(3, n=4000)
    estimate = dependence.tail_dependence_matrix(data, 0.05)
    joint = dependence.jep_matrix(data, tail_probability=0.05)
    np.testing.assert_allclose(estimate[~np.eye(3, dtype=bool)], joint[~np.eye(3, dtype=bool)] / 0.05)
    np.testing.assert_array_equal(np.diag(estimate), 1.0)
    np.testing.assert_array_equal(estimate, estimate.T)


def test_tail_dependence_of_identical_and_opposite_variables():
    x = np.random.default_rng(1).standard_normal(10_000)
    assert dependence.tail_dependence(x, x, 0.01) == pytest.approx(1.0)
    assert dependence.tail_dependence(x, x, 0.01, tail="lower") == pytest.approx(1.0)
    assert dependence.tail_dependence(x, -x, 0.01) == 0
    assert dependence.tail_dependence(x, 2 * x**3 + 1, 0.01) == pytest.approx(1.0)  # invariant to monotone transforms


def test_tail_dependence_of_independent_variables_equals_the_tail_probability():
    x, y = np.random.default_rng(2).standard_normal((2, 400_000))
    for q in (0.2, 0.05):
        assert dependence.tail_dependence(x, y, q) == pytest.approx(q, abs=0.01)


def test_tail_dependence_recovers_upper_tail_dependence_of_the_gumbel_copula():
    copula = GumbelCopula(2.0, 2)
    uniforms = copula.generate(500_000)
    assert copula.upper_tail_dependence() == pytest.approx(2 - math.sqrt(2))
    estimate = dependence.tail_dependence(uniforms[0], uniforms[1], 0.005)
    assert estimate == pytest.approx(copula.upper_tail_dependence(), abs=0.04)
    # The Gumbel copula has no lower tail dependence, so the lower estimate is far smaller.
    assert dependence.tail_dependence(uniforms[0], uniforms[1], 0.005, tail="lower") < 0.25


def test_tail_dependence_recovers_lower_tail_dependence_of_the_clayton_copula():
    copula = ClaytonCopula(2.0, 2)
    uniforms = copula.generate(500_000)
    estimate = dependence.tail_dependence(uniforms[0], uniforms[1], 0.005, tail="lower")
    assert estimate == pytest.approx(copula.lower_tail_dependence(), abs=0.04)


def test_tail_dependence_estimate_of_the_finite_level_matches_the_copula_cdf():
    """At a finite level the estimate is C(q, q) / q for the lower tail, exactly known from the CDF."""
    copula = ClaytonCopula(1.5, 2)
    uniforms = copula.generate(400_000)
    for q in (0.2, 0.05):
        expected = copula.cdf([q, q]) / q
        assert dependence.tail_dependence(uniforms[0], uniforms[1], q, tail="lower") == pytest.approx(
            expected, abs=0.02
        )


def test_tail_dependence_of_the_gaussian_copula_decreases_with_the_tail_probability():
    uniforms = GaussianCopula([[1, 0.6], [0.6, 1]]).generate(1_000_000)
    estimates = dependence.tail_dependence(uniforms[0], uniforms[1], [0.1, 0.01, 0.001])
    assert estimates.shape == (3,)
    assert estimates[0] > estimates[1] > estimates[2]
    assert estimates[2] < 0.3


def test_tail_dependence_with_several_levels_stacks_matrices():
    data = _random_data(3, n=3000)
    stacked = dependence.tail_dependence_matrix(data, [0.2, 0.1])
    assert stacked.shape == (2, 3, 3)
    np.testing.assert_array_equal(stacked[0], dependence.tail_dependence_matrix(data, 0.2))
    np.testing.assert_array_equal(stacked[1], dependence.tail_dependence_matrix(data, 0.1))
    assert dependence.tail_dependence_matrix(data, [0.2]).shape == (1, 3, 3)
    assert dependence.tail_dependence_matrix(data, 0.2).shape == (3, 3)
    assert isinstance(dependence.tail_dependence(data[0], data[1], 0.2), float)
    assert dependence.tail_dependence(data[0], data[1], [0.2, 0.1]).shape == (2,)


def test_tail_dependence_is_nan_for_a_variable_with_nothing_in_its_tail():
    data = np.vstack([_random_data(2, n=500), np.zeros(500)])
    estimate = dependence.tail_dependence_matrix(data, 0.1)
    assert np.all(np.isnan(estimate[2]))
    assert np.all(np.isnan(estimate[:, 2]))
    assert not np.isnan(estimate[0, 1])


def test_tail_dependence_with_tied_values_is_a_conditional_probability():
    rng = np.random.default_rng(4)
    shared = rng.standard_normal(20_000)
    x = np.maximum(shared + rng.standard_normal(20_000), 0)  # about half of the values are zero
    y = np.maximum(shared + rng.standard_normal(20_000), 0)
    estimate = dependence.tail_dependence(x, y, 0.01, tail="lower")
    assert 0 <= estimate <= 1
    # All the zeros are in the lower tail together, so each is conditionally likely to match.
    assert estimate > 0.4


# ---------------------------------------------------------------------------
# Blomqvist's beta
# ---------------------------------------------------------------------------


def test_blomqvist_beta_of_simple_orderings():
    x = np.arange(1.0, 7.0)
    assert dependence.blomqvist_beta(x, x) == 1.0
    assert dependence.blomqvist_beta(x, -x) == -1.0
    assert dependence.blomqvist_beta(x, np.array([1.0, 3.0, 2.0, 6.0, 4.0, 5.0])) == pytest.approx(1.0)
    # With an odd count the median simulation is neither above nor below.
    assert dependence.blomqvist_beta(x[:5], x[:5]) == pytest.approx(4 / 5)
    assert dependence.blomqvist_beta(x[:5], -x[:5]) == pytest.approx(-4 / 5)


def test_blomqvist_beta_is_a_function_of_the_copula_only():
    x, y = _random_data(2, n=3000)
    assert dependence.blomqvist_beta(np.exp(x), y**3) == dependence.blomqvist_beta(x, y)


def test_blomqvist_beta_matrix_recovers_the_gaussian_copula_value():
    correlation = np.array([[1, 0.6, 0.2], [0.6, 1, -0.4], [0.2, -0.4, 1]])
    uniforms = GaussianCopula(correlation).generate(300_000)
    matrix = dependence.blomqvist_beta_matrix(uniforms)
    np.testing.assert_allclose(matrix, 2 / math.pi * np.arcsin(correlation), atol=0.01)
    assert dependence.blomqvist_beta(uniforms[0], uniforms[1]) == matrix[0, 1]
    np.testing.assert_array_equal(np.diag(matrix), 1.0)
    np.testing.assert_array_equal(matrix, matrix.T)


def test_blomqvist_beta_matches_the_copula_cdf_at_the_centre():
    """Blomqvist's beta is 4 C(1/2, 1/2) - 1 for the copula, so the CDF gives the expected value."""
    copula = GumbelCopula(1.8, 2)
    uniforms = copula.generate(300_000)
    assert dependence.blomqvist_beta(uniforms[0], uniforms[1]) == pytest.approx(
        4 * copula.cdf([0.5, 0.5]) - 1, abs=0.01
    )
    assert dependence.blomqvist_beta(uniforms[0], uniforms[1]) == pytest.approx(copula.blomqvist_beta(), abs=0.01)


# ---------------------------------------------------------------------------
# Empirical copula
# ---------------------------------------------------------------------------


def test_empirical_copula_follows_its_definition():
    rng = np.random.default_rng(6)
    data = rng.standard_normal((3, 50))
    lower = np.array([np.mean(row[:, None] > row, axis=1) for row in data])
    widths = np.array([np.mean(row[:, None] == row, axis=1) for row in data])
    points = rng.uniform(size=(20, 3))
    expected = np.array([np.mean(np.prod(np.clip((p[:, None] - lower) / widths, 0, 1), axis=0)) for p in points])
    np.testing.assert_allclose(dependence.empirical_copula(data, points), expected, atol=1e-12)


def test_empirical_copula_shapes():
    data = _random_data(2, n=200)
    assert isinstance(dependence.empirical_copula(data, [0.5, 0.5]), float)
    assert dependence.empirical_copula(data, np.full((7, 2), 0.5)).shape == (7,)
    assert dependence.empirical_copula(data, np.full((2, 3, 2), 0.5)).shape == (2, 3)
    with pytest.raises(ValueError, match="2 coordinates"):
        dependence.empirical_copula(data, [0.5, 0.5, 0.5])
    with pytest.raises(ValueError):
        dependence.empirical_copula(data, 0.5)


def test_empirical_copula_boundary_and_independence_values():
    x, y = np.random.default_rng(7).standard_normal((2, 100_000))
    assert dependence.empirical_copula([x, y], [1.0, 0.3]) == pytest.approx(0.3, abs=1e-4)
    assert dependence.empirical_copula([x, y], [0.0, 0.3]) == 0
    assert dependence.empirical_copula([x, y], [0.4, 0.5]) == pytest.approx(0.2, abs=0.005)


@pytest.mark.parametrize(
    "copula",
    [ClaytonCopula(2.0, 2), GumbelCopula(1.8, 3), GaussianCopula([[1, -0.5], [-0.5, 1]])],
    ids=lambda c: type(c).__name__,
)
def test_empirical_copula_of_a_simulation_matches_the_copula_cdf(copula):
    uniforms = copula.generate(200_000)
    points = np.random.default_rng(8).uniform(0.05, 0.95, size=(15, copula.dimension))
    np.testing.assert_allclose(
        dependence.empirical_copula(uniforms, points), host_values(copula.cdf(points)), atol=0.006
    )


def test_empirical_copula_is_the_same_when_points_are_processed_in_several_blocks():
    data = _random_data(2, n=50_000)
    points = np.random.default_rng(9).uniform(size=(1500, 2))  # more points than one block holds
    whole = dependence.empirical_copula(data, points)
    halves = np.concatenate(
        [dependence.empirical_copula(data, points[:700]), dependence.empirical_copula(data, points[700:])]
    )
    np.testing.assert_array_equal(whole, halves)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def test_dependence_module_is_part_of_the_public_namespace():
    from pal import dependence as imported

    assert imported is pal.dependence
    assert "pal.dependence" in pal.api.modules()
    assert sorted(dependence.__all__) == sorted(
        name
        for name in dir(dependence)
        if not name.startswith("_")
        and callable(getattr(dependence, name))
        and getattr(getattr(dependence, name), "__module__", "") == "pal.dependence"
    )
