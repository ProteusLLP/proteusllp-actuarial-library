"""Discrete CDF support boundaries and exact finite-sum references."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from pal import StochasticScalar
from pal._maths import xp
from pal.copulas import apply_copula
from pal.distributions import Binomial, NegBinomial, Poisson, discrete
from tests._assertions import assert_allclose, host_values


def test_negative_binomial_infinite_points_do_not_reach_beta_kernel(monkeypatch) -> None:
    original = discrete.special.betainc

    def finite_beta(a, b, p):
        assert np.all(np.isfinite(host_values(b)))
        return original(a, b, p)

    monkeypatch.setattr(discrete.special, "betainc", finite_beta)
    points = StochasticScalar([-np.inf, -0.1, 0.0, np.inf, np.nan])
    assert_allclose(NegBinomial(2, 0.25).cdf(points), [0, 0, 0.0625, 1, np.nan], rtol=0, atol=0)


@pytest.mark.parametrize("family", [Binomial, Poisson, NegBinomial])
@pytest.mark.parametrize("x", [-np.inf, -10.0, -0.1, np.inf, np.nan, 1e100])
def test_count_cdf_support_and_nonfinite_inputs(family, x) -> None:
    if family is Binomial:
        distribution, reference = Binomial(4, 0.5), stats.binom(4, 0.5)
    elif family is Poisson:
        distribution, reference = Poisson(2.0), stats.poisson(2.0)
    else:
        distribution, reference = NegBinomial(0.5, 0.25), stats.nbinom(0.5, 0.25)
    assert_allclose(distribution.cdf(x), reference.cdf(x), rtol=1e-14, atol=0)


@pytest.mark.parametrize("family", [Binomial, Poisson, NegBinomial])
def test_count_cdf_matches_independent_probability_sums(family) -> None:
    counts = np.arange(5)
    if family is Binomial:
        distribution = Binomial(4, 0.5)
        masses = np.array([math.comb(4, k) / 16 for k in counts])
    elif family is Poisson:
        distribution = Poisson(2.0)
        masses = np.array([math.exp(-2) * 2 ** int(k) / math.factorial(k) for k in counts])
    else:
        distribution = NegBinomial(0.5, 0.25)
        probabilities = [0.5]
        for k in range(4):
            probabilities.append(probabilities[-1] * (k + 0.5) / (k + 1) * 0.75)
        masses = np.array(probabilities)
    source = StochasticScalar(counts + 0.25)
    actual = distribution.cdf(source)
    assert_allclose(actual, np.cumsum(masses), rtol=2e-14, atol=0)
    previous = distribution.cdf(StochasticScalar(counts - 1))
    assert_allclose(host_values(actual) - host_values(previous), masses, rtol=2e-13, atol=0)
    assert actual.coupled_variable_group is source.coupled_variable_group


@pytest.mark.parametrize("family", [Binomial, Poisson, NegBinomial])
def test_stochastic_parameters_and_cdf_outputs_follow_copula(family) -> None:
    parameter = StochasticScalar([1.0, 2.0, 3.0, 4.0])
    points = StochasticScalar([-1.0, 0.0, 3.0, np.inf])
    if family is Binomial:
        distribution = Binomial(parameter, 0.5)
        expected = stats.binom.cdf([-1, 0, 3, np.inf], [1, 2, 3, 4], 0.5)
    elif family is Poisson:
        distribution = Poisson(parameter)
        expected = stats.poisson.cdf([-1, 0, 3, np.inf], [1, 2, 3, 4])
    else:
        distribution = NegBinomial(parameter, 0.25)
        expected = stats.nbinom.cdf([-1, 0, 3, np.inf], [1, 2, 3, 4], 0.25)
    result = distribution.cdf(points)
    assert_allclose(result, expected, rtol=2e-14, atol=0)
    assert result.coupled_variable_group is parameter.coupled_variable_group
    assert result.coupled_variable_group is points.coupled_variable_group
    apply_copula(
        [StochasticScalar([0, 1, 2, 3]), parameter],
        [StochasticScalar([0, 1, 2, 3]), StochasticScalar([3, 0, 2, 1])],
    )
    assert_allclose(result, expected[[3, 0, 2, 1]], rtol=2e-14, atol=0)


@pytest.mark.parametrize(
    "distribution",
    [Binomial(-1, 0.5), Binomial(4, -0.1), Binomial(4, 1.1), Poisson(-1), NegBinomial(-1, 0.5), NegBinomial(2, 1.1)],
)
def test_support_masks_do_not_make_invalid_parameters_valid(distribution) -> None:
    points = StochasticScalar([-np.inf, -1.0, 0.0, np.inf, np.nan])
    assert np.all(np.isnan(host_values(distribution.cdf(points))))


@pytest.mark.parametrize(
    "distribution", [Binomial(0, 0.5), Binomial(4, 0), Binomial(4, 1), Poisson(0), NegBinomial(2, 1)]
)
def test_degenerate_count_laws_at_support_boundaries(distribution) -> None:
    location = 4 if isinstance(distribution, Binomial) and distribution._params["p"] == 1 else 0
    result = distribution.cdf(StochasticScalar([-np.inf, -0.1, location, np.inf]))
    assert_allclose(result, [0, 0, 1, 1], rtol=0, atol=0)


@pytest.mark.parametrize("family", [Binomial, Poisson, NegBinomial])
def test_cdf_axis_failure_does_not_merge_sources(family) -> None:
    parameter = StochasticScalar([2.0, 3.0, 4.0])
    points = StochasticScalar([-1.0, 0.0, 1.0, np.inf])
    distribution = (
        Binomial(parameter, 0.5)
        if family is Binomial
        else Poisson(parameter)
        if family is Poisson
        else NegBinomial(parameter, 0.5)
    )
    with pytest.raises(ValueError):
        distribution.cdf(points)
    assert parameter.coupled_variable_group is not points.coupled_variable_group


@pytest.mark.skipif(xp is np, reason="Requires device backend")
def test_cdf_boundary_evaluation_does_not_copy_device_values(monkeypatch: pytest.MonkeyPatch) -> None:
    points = StochasticScalar([-1.0, 0.0, np.inf, np.nan])

    def reject_copy(*args: object, **kwargs: object) -> None:
        raise AssertionError("unexpected host copy")

    with monkeypatch.context() as patcher:
        patcher.setattr(xp, "asnumpy", reject_copy)
        for distribution in (Binomial(4, 0.5), Poisson(2), NegBinomial(0.5, 0.25)):
            assert isinstance(distribution.cdf(points).values, xp.ndarray)
