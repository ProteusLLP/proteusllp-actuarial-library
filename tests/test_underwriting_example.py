"""The underwriting model inflates gross losses and calculates claim-only recoveries."""

from __future__ import annotations

import runpy

import numpy as np
import pytest

from pal import FreqSevSims, FrequencySeverityModel, StochasticScalar, config, set_random_seed
from pal.config import set_sampling_method
from pal.distributions import Gamma, Normal
from tests._assertions import assert_allclose, host_values


@pytest.mark.parametrize("inflation_rates", [[0.0, 0.0, 0.0, 0.0], [-0.2, 0.1, 0.5, 1.0]])
def test_underwriting_example_inflates_gross_before_subtracting_recoveries(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    inflation_rates: list[float],
) -> None:
    """Use fixed four-scenario margins with the real copulas and XoL tower."""
    previous = config.n_sims, config.seed, config.rng, config.sampling_method

    def large_losses(self: FrequencySeverityModel, *args: object, **kwargs: object) -> FreqSevSims:
        # The first claim crosses the lowest attachment only when LAE is included at zero inflation.
        return FreqSevSims([0, 1, 1, 3, 3], [990_000.0, 2_500_000.0, 10_000_000.0, 12_000_000.0, 20_000_000.0], 4)

    def attritional_losses(self: Gamma, *args: object, **kwargs: object) -> StochasticScalar:
        return StochasticScalar([100_000.0, 200_000.0, 300_000.0, 400_000.0])

    def inflation(self: Normal, *args: object, **kwargs: object) -> StochasticScalar:
        return StochasticScalar(inflation_rates)

    monkeypatch.setattr(FrequencySeverityModel, "generate", large_losses)
    monkeypatch.setattr(Gamma, "generate", attritional_losses)
    monkeypatch.setattr(Normal, "generate", inflation)
    try:
        set_random_seed(20261212)
        set_sampling_method("mc")
        namespace = runpy.run_module("pal.examples.example_underwriting_risk", run_name="__main__")
        multiplier = 1 + np.asarray(inflation_rates)
        total_expected = np.zeros(4)
        for lob in namespace["lobs"]:
            events = namespace["individual_large_losses_by_lob"][lob]
            claims = host_values(events)
            indices = host_values(events.sim_index)
            attritional = host_values(namespace["attritional_losses_by_lob"][lob])
            inflated_claims = claims * multiplier[indices]
            recoveries = np.zeros(4)
            for excess, limit, aggregate_limit in zip(
                [1e6, 2e6, 3e6, 4e6, 5e6],
                [1e6, 1e6, 1e6, 1e6, 10e6],
                [3e6, 2e6, 1e6, 1e6, 10e6],
                strict=True,
            ):
                recovery_by_claim = np.clip(inflated_claims - excess, 0, limit)
                layer_recoveries = np.bincount(indices, weights=recovery_by_claim, minlength=4)
                recoveries += np.minimum(layer_recoveries, aggregate_limit)
            gross_large_losses = np.bincount(indices, weights=1.05 * inflated_claims, minlength=4)
            expected = gross_large_losses + attritional * multiplier - recoveries
            actual = namespace["total_net_losses_by_lob"][lob]
            assert_allclose(actual, expected, rtol=2e-15, atol=1e-8)
            assert actual.coupled_variable_group is events.coupled_variable_group
            assert actual.coupled_variable_group is namespace["stochastic_inflation"].coupled_variable_group
            total_expected += expected
        assert_allclose(namespace["total_net_losses"], total_expected, rtol=2e-15, atol=1e-6)
        assert "TVAR:" in capsys.readouterr().out
    finally:
        config.n_sims, config.seed, config.rng, config.sampling_method = previous
