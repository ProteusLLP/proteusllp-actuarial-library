"""Check the analytical exponential MLE without overflowing weighted exposures."""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np
import pytest

from pal.distributions import Exponential


def _decimal_fit_reference(losses, weights, censored, threshold):
    """Evaluate the weighted censored exponential likelihood in high precision."""
    with localcontext() as context:
        context.prec = 80
        x = [Decimal.from_float(float(v)) for v in losses]
        w = [Decimal.from_float(float(v)) for v in weights]
        d = Decimal.from_float(float(threshold))
        events = sum((v for v, capped in zip(w, censored, strict=True) if not capped), Decimal(0))
        exposure = sum((v * (value - d) for value, v in zip(x, w, strict=True)), Decimal(0))
        scale = exposure / events
        # Evaluate the density/survival likelihood at the representable fitted scale.
        rounded_scale = Decimal.from_float(float(scale))
        log_likelihood = -events * rounded_scale.ln() - exposure / rounded_scale
        return float(scale), float(log_likelihood)


@pytest.mark.parametrize(
    ("losses", "weights", "censored", "threshold"),
    [
        ([1e308, 1.2e308], [1.0, 1.0], [False, False], 0.0),
        ([8e307, 1.2e308, 1.3e308], [1.0, 3.0, 2.0], [False, True, False], 5e307),
        ([8e307, 1.2e308, 1.3e308], [0.25, 0.75, 0.5], [False, True, False], 5e307),
        ([8e307, 1.2e308, 1.3e308], [2.5e149, 7.5e149, 5e149], [False, True, False], 5e307),
        ([2e-300, 3e-300], [1e-100, 2e-100], [False, False], 0.0),
        ([1e-300, 2e-300], [1e-20, 1e-20], [False, False], 0.0),
        ([1e100, 3e100], [1e-310, 3e-310], [False, False], 0.0),
        ([5e307, 1.2e308], [1e200, 1e200], [True, False], 5e307),
        ([1.0, 1e-308, 1e-308], [1.0, 1e308, 1e308], [False, True, True], 0.0),
        ([float(np.nextafter(0.0, 1.0))] * 2, [1.0, 1.0], [False, False], 0.0),
    ],
)
def test_exponential_fit_matches_high_precision_weighted_censored_mle(losses, weights, censored, threshold):
    expected_scale, expected_ll = _decimal_fit_reference(losses, weights, censored, threshold)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = Exponential.fit(losses, weights=weights, censored=censored, threshold=threshold)
    assert result.converged
    assert np.isfinite(result.parameters["scale"])
    assert result.parameters["scale"] > 0
    assert result.parameters["scale"] == pytest.approx(expected_scale, rel=5e-13, abs=0.0)
    assert result.log_likelihood == pytest.approx(expected_ll, rel=5e-13, abs=0.0)
    assert result.aic == pytest.approx(2 - 2 * expected_ll, rel=5e-13, abs=1e-14)
    if all(weight == np.floor(weight) for weight in weights) and sum(weights) > 2:
        assert result.aicc == pytest.approx(result.aic + 4 / (sum(weights) - 2), rel=5e-13)
    else:
        assert np.isnan(result.aicc)


@pytest.mark.parametrize(
    ("losses", "weights", "censored"),
    [
        ([1e308, 1.2e308], [1.0, 1.0], [False, True]),
        ([1e308, 1.2e308], [5e307, 5e307], [False, False]),
        ([1.0, 2.0], [1e308, 1e308], [False, False]),
    ],
)
def test_exponential_fit_rejects_unrepresentable_results(losses, weights, censored):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        with pytest.raises(ValueError, match="Exponential"):
            Exponential.fit(losses, weights=weights, censored=censored)
