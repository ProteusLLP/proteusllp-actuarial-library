"""Analytical exponential fits retain finite scales across observation units."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from pal.distributions import Exponential


@pytest.mark.parametrize("unit", [1e-300, 1.0, 1e308])
@pytest.mark.parametrize("weights", [[1.0, 1.0, 1.0], [0.25, 0.5, 0.75], [1e200, 2e200, 3e200]])
@pytest.mark.parametrize("truncated", [False, True])
def test_exponential_fit_matches_decimal_likelihood(unit, weights, truncated):
    x = np.array([0.9, 1.1, 1.3]) * unit
    threshold = 0.5 * unit if truncated else 0.0
    censored = [False, False, True] if truncated else [False, False, False]
    with localcontext() as context:
        context.prec = 100
        amounts = [Decimal.from_float(float(v)) for v in x]
        frequency = [Decimal.from_float(w) for w in weights]
        event_weight = sum(w for w, c in zip(frequency, censored, strict=True) if not c)
        exposure = sum(w * (v - Decimal.from_float(threshold)) for w, v in zip(frequency, amounts, strict=True))
        expected_scale = exposure / event_weight
        expected_ll = -event_weight * (expected_scale.ln() + 1)
    fitted = Exponential.fit(x, threshold=threshold, censored=censored, weights=weights)
    assert fitted.converged
    assert fitted.parameters["scale"] == pytest.approx(float(expected_scale), rel=5e-13, abs=0)
    assert fitted.log_likelihood == pytest.approx(float(expected_ll), rel=5e-13, abs=0)
    assert np.isfinite(fitted.aic)


def test_exponential_fit_original_overflow_reproduction():
    fitted = Exponential.fit([1e308, 1.2e308])
    assert fitted.parameters["scale"] == pytest.approx(1.1e308, rel=2e-13)
    assert np.isfinite(fitted.log_likelihood)


@pytest.mark.parametrize(
    "observations,weights,censored",
    [
        ([1e308, 1e308], [1e-300, 1.0], [False, True]),
        ([1.0, 2.0], [1e308, 1e308], [False, False]),
    ],
)
def test_exponential_fit_rejects_unrepresentable_optimum_or_diagnostics(observations, weights, censored):
    with pytest.raises(ValueError, match="representable"):
        Exponential.fit(observations, weights=weights, censored=censored)
