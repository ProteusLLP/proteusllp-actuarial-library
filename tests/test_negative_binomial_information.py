"""Negative-binomial uncertainty checked with high-precision count recurrences."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from pal._maths import asnumpy, create_random_generator
from pal.distributions import NegBinomial


def _reference_covariance(parameters, counts, weights):
    """Differentiate the integer-count likelihood in 70-digit arithmetic."""
    with localcontext() as context:
        context.prec = 70
        size, p = Decimal(str(parameters["n"])), Decimal(str(parameters["p"]))
        total = Decimal(int(sum(weights)))
        count_sum = Decimal(int(np.dot(counts, weights)))
        reciprocal = Decimal(0)
        reciprocal_squared = Decimal(0)
        for count, weight in zip(counts, weights, strict=True):
            for k in range(int(count)):
                term = Decimal(1) / (size + k)
                reciprocal += int(weight) * term
                reciprocal_squared += int(weight) * term**2
        a = size**2 * reciprocal_squared - size * (reciprocal + total * p.ln())
        b = -total * size * (1 - p)
        d = p * (1 - p) * (total * size + count_sum)
        determinant = a * d - b**2
        transformed = np.array(
            [[float(d / determinant), float(-b / determinant)], [float(-b / determinant), float(a / determinant)]]
        )
        jacobian = np.array([float(size), float(p * (1 - p))])
        return transformed * np.outer(jacobian, jacobian), transformed


@pytest.mark.parametrize(
    ("counts", "weights"),
    [
        (np.arange(1, 9), [3, 4, 8, 6, 4, 5, 1, 5]),
        (np.arange(16), [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 1, 1]),
        ([0, 1, 3, 10, 20], [20, 10, 5, 3, 2]),
    ],
    ids=["weak", "moderate", "strong"],
)
@pytest.mark.parametrize("repeat", [1, 3, 30])
@pytest.mark.parametrize("replicated", [False, True])
def test_negative_binomial_information_matches_count_recurrence(counts, weights, repeat, replicated):
    """Frequency weights and repeated samples retain the exact local information."""
    counts, weights = np.asarray(counts), np.asarray(weights) * repeat
    observations = np.repeat(counts, weights) if replicated else counts
    fitting_weights = None if replicated else weights
    point = NegBinomial.fit(observations, weights=fitting_weights)
    fit = NegBinomial.fit(observations, weights=fitting_weights, uncertainty_method="asymptotic")
    assert fit.parameters == point.parameters
    natural, transformed = _reference_covariance(fit.parameters, counts, weights)
    np.testing.assert_allclose(fit.uncertainty.covariance, natural, rtol=2e-6)
    np.testing.assert_allclose(fit.uncertainty.transformed_covariance, transformed, rtol=2e-6)
    assert np.linalg.eigvalsh(fit.uncertainty.transformed_covariance).min() > 0


def test_negative_binomial_information_keeps_predictive_coupling():
    """Joint parameter uncertainty remains usable in a stochastic count model."""
    counts = np.array([0, 1, 3, 10, 20])
    weights = np.array([20, 10, 5, 3, 2])
    fit = NegBinomial.fit(counts, weights=weights, uncertainty_method="asymptotic")
    _, covariance = _reference_covariance(fit.parameters, counts, weights)
    distribution = fit.uncertainty.sample_distribution(8192, rng=create_random_generator(731))
    size, probability = distribution._params["n"], distribution._params["p"]
    transformed_draws = np.stack(
        [np.log(asnumpy(size.values)), np.log(asnumpy(probability.values) / (1 - asnumpy(probability.values)))]
    )
    correlation = covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1])
    assert np.corrcoef(transformed_draws)[0, 1] == pytest.approx(correlation, abs=0.015)
    generated = distribution.generate(8192, rng=create_random_generator(732))
    assert generated.coupled_variable_group is size.coupled_variable_group
    assert generated.coupled_variable_group is probability.coupled_variable_group
    assert np.all(asnumpy(generated.values) >= 0)


@pytest.mark.parametrize("repeat", [1, 7])
def test_high_size_negative_binomial_information_avoids_special_function_cancellation(repeat):
    """A finite near-Poisson MLE retains high-precision covariance at size 24,000."""
    counts = np.array([0, 1, 3])
    weights = np.array([8001, 12000, 4000]) * repeat
    fit = NegBinomial.fit(counts, weights=weights, uncertainty_method="asymptotic")
    natural, transformed = _reference_covariance(fit.parameters, counts, weights)
    np.testing.assert_allclose(fit.uncertainty.covariance, natural, rtol=2e-6)
    np.testing.assert_allclose(fit.uncertainty.transformed_covariance, transformed, rtol=2e-6)


def test_negative_binomial_information_with_large_counts():
    """Large observations do not require a count-sized recurrence allocation."""
    counts = np.array([0, 10, 8193])
    weights = np.array([12, 8, 3])
    fit = NegBinomial.fit(counts, weights=weights, uncertainty_method="asymptotic")
    natural, transformed = _reference_covariance(fit.parameters, counts, weights)
    np.testing.assert_allclose(fit.uncertainty.covariance, natural, rtol=2e-6)
    np.testing.assert_allclose(fit.uncertainty.transformed_covariance, transformed, rtol=2e-6)


def test_large_counts_and_size_negative_binomial_information():
    """The near-Poisson covariance remains accurate beyond the recurrence cutoff."""
    from pal.fitting_uncertainty_likelihood import _negative_binomial_information

    counts = np.array([4000, 4097, 4194])
    weights = np.array([1000, 2584, 1000])
    # Fix the interior fitted point so optimiser tolerances across SciPy versions
    # cannot move this information regression to a non-positive-definite point.
    size = 2_059_642.0
    parameters = {"n": size, "p": size / (size + 4097)}
    _, expected = _reference_covariance(parameters, counts, weights)
    actual = np.linalg.inv(_negative_binomial_information(parameters, counts, weights))
    np.testing.assert_allclose(actual, expected, rtol=2e-6)


@pytest.mark.parametrize("size", [0.25, 16.0, 4096.0, 2_000_000.0, 1e10])
def test_negative_binomial_tail_matches_decimal_sum(size):
    """Bounded endpoint evaluation matches direct sums across size/count ratios."""
    from pal.fitting_uncertainty_likelihood import _negative_binomial_tail_sum

    counts = np.array([4097, 10_000, 50_000])
    with localcontext() as context:
        context.prec = 70
        n = Decimal(str(size))
        expected = [float(sum(n * k / (n + k) ** 2 for k in range(4096, int(count)))) for count in counts]
    np.testing.assert_allclose(_negative_binomial_tail_sum(size, counts), expected, rtol=2e-14)
