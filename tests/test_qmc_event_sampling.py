"""Packed event-indexed RQMC must equal the full Sobol claim-ordinal design."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from pal._maths import asnumpy, xp
from pal.distributions import DistributionBase, Gamma, HyperExponential, InverseGaussian, Poisson, Uniform
from pal.frequency_severity import FrequencySeverityModel
from pal.model_averaging import WeightedDistribution
from pal.qmc import RandomizedQMCGenerator
from pal.stochastic_scalar import StochasticScalar


@pytest.mark.parametrize("dimensions", [3, 8, 32])
def test_event_coordinates_match_full_draws_across_blocks(dimensions: int) -> None:
    """A packed lookup must preserve every sampled coordinate and next RNG state."""
    n = 128
    counts_host = np.random.default_rng(391).poisson(6.0, size=n).astype(np.int64)
    counts = xp.asarray(counts_host)
    paths = xp.repeat(xp.arange(n), counts)
    starts = xp.cumsum(counts) - counts
    ordinals = xp.arange(len(paths)) - starts[paths]
    maximum = int(counts_host.max())

    sequential = RandomizedQMCGenerator(seed=812, dimensions=dimensions)
    packed = RandomizedQMCGenerator(seed=812, dimensions=dimensions)
    np.testing.assert_array_equal(asnumpy(sequential.random(n)), asnumpy(packed.random(n)))

    expected = np.empty(len(paths))
    path_ids = asnumpy(paths)
    claim_ids = asnumpy(ordinals)
    for ordinal in range(maximum):
        coordinate = asnumpy(sequential.random(n))
        active = claim_ids == ordinal
        expected[active] = coordinate[path_ids[active]]

    actual = asnumpy(packed._event_uniforms(n, paths, ordinals, maximum))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(asnumpy(sequential.random(n)), asnumpy(packed.random(n)))


@pytest.mark.parametrize("stochastic_scale", [False, True])
def test_packed_frequency_severity_matches_original_ordinal_sampling(stochastic_scale: bool) -> None:
    """Packed Gamma severities match full-scenario generation claim for claim."""
    n = 512
    scale = StochasticScalar(xp.linspace(30, 50, n)) if stochastic_scale else 40.0
    frequency = Poisson(2.0)
    severity = Gamma(alpha=2.5, theta=scale)
    model = FrequencySeverityModel(frequency, severity)
    packed = RandomizedQMCGenerator(seed=2026, dimensions=32)
    reference = RandomizedQMCGenerator(seed=2026, dimensions=32)

    result = model.generate(n, rng=packed)
    counts = asnumpy(frequency.generate(n, rng=reference).values).astype(int)
    offsets = np.cumsum(counts) - counts
    expected = np.empty(int(counts.sum()))
    for ordinal in range(int(counts.max())):
        draws = asnumpy(severity.generate(n, rng=reference).values)
        active = counts > ordinal
        expected[offsets[active] + ordinal] = draws[active]

    np.testing.assert_allclose(asnumpy(result.values), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(asnumpy(packed.random(n)), asnumpy(reference.random(n)))
    if stochastic_scale:
        assert scale.coupled_variable_group is result.coupled_variable_group


def test_frequency_severity_legacy_inverse_gaussian_fallback() -> None:
    """Severities without an inverse CDF retain the established generator."""
    model = FrequencySeverityModel(Poisson(2.0), InverseGaussian(mu=2.0, lambda_=4.0))
    result = model.generate(128, rng=RandomizedQMCGenerator(seed=31, dimensions=8))
    assert len(result.values) == len(result.sim_index)
    assert np.all(np.isfinite(asnumpy(result.values)))


def test_packed_date_severity_and_no_claims() -> None:
    """Non-numeric severity types and the zero-event result remain supported."""
    from datetime import date

    severity = Uniform(date(2026, 1, 1), date(2026, 1, 31))
    result = FrequencySeverityModel(Poisson(2.0), severity).generate(
        128, rng=RandomizedQMCGenerator(seed=100, dimensions=8)
    )
    assert result.values.dtype.kind == "M"
    empty = FrequencySeverityModel(Poisson(0), severity).generate(
        128, rng=RandomizedQMCGenerator(seed=100, dimensions=8)
    )
    assert len(empty.values) == 0
    assert empty.values.dtype.kind == "M"


class _FixedHyperFrequency(DistributionBase):
    def _generate(self, n_sims, rng):
        return StochasticScalar([2, 0, 3])


@pytest.mark.parametrize("dimensions", [2, 8])
@pytest.mark.parametrize("mode", ["rates", "weights", "both"])
@pytest.mark.parametrize("selection", [None, [0], [1], [0, 1, 0]])
def test_hyperexponential_rqmc_compound_matches_full_ordinal_roots(dimensions, mode, selection):
    """Packed RQMC claims match independent roots from full scenario coordinates."""
    weight = StochasticScalar([0.2, 0.5, 0.8]) if mode != "rates" else 0.4
    rate = StochasticScalar([0.5, 1.0, 2.0]) if mode != "weights" else 0.5
    hyper = HyperExponential([weight, 1 - weight], [rate, 3.0], loc=1.0)
    weights = np.array([0.2, 0.5, 0.8]) if mode != "rates" else np.full(3, 0.4)
    rates = np.array([0.5, 1.0, 2.0]) if mode != "weights" else np.full(3, 0.5)
    sources = [value for value in (weight, rate) if isinstance(value, StochasticScalar)]
    choices = None if selection is None else StochasticScalar(selection)
    model = hyper if choices is None else WeightedDistribution([hyper, Uniform(10, 20)], [1, 1], model_indices=choices)
    packed = RandomizedQMCGenerator(seed=631, dimensions=dimensions)
    reference = RandomizedQMCGenerator(seed=631, dimensions=dimensions)
    result = FrequencySeverityModel(_FixedHyperFrequency(), model).generate(3, rng=packed)

    counts = np.array([2, 0, 3])
    offsets = np.array([0, 2, 2])
    selected = np.zeros(3, dtype=int) if selection is None else np.broadcast_to(selection, (3,))
    expected = np.empty(5)
    for ordinal in range(3):
        probabilities = asnumpy(reference.random(3))
        for scenario in np.flatnonzero(counts > ordinal):
            p = probabilities[scenario]
            w, rate = weights[scenario], rates[scenario]
            expected[offsets[scenario] + ordinal] = (
                brentq(
                    lambda x, w=w, rate=rate, p=p: (
                        w * -np.expm1(-rate * (x - 1)) + (1 - w) * -np.expm1(-3 * (x - 1)) - p
                    ),
                    1,
                    100,
                )
                if selected[scenario] == 0
                else 10 + 10 * p
            )

    np.testing.assert_allclose(asnumpy(result.values), expected, rtol=1e-11, atol=1e-11)
    np.testing.assert_array_equal(asnumpy(result.sim_index), [0, 0, 2, 2, 2])
    np.testing.assert_array_equal(asnumpy(packed.random(3)), asnumpy(reference.random(3)))
    assert all(result.coupled_variable_group is source.coupled_variable_group for source in sources)
    for source, expected_source in zip(
        sources, [weights, rates] if mode == "both" else [rates if mode == "rates" else weights], strict=True
    ):
        np.testing.assert_array_equal(asnumpy(source.values), expected_source)
    if choices is not None:
        assert model.model_indices is choices
        np.testing.assert_array_equal(asnumpy(choices.values), selection)
        if choices.n_sims > 1:
            assert result.coupled_variable_group is choices.coupled_variable_group
