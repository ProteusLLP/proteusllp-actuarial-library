"""Normal MLE and observed information must respect observation units."""

import numpy as np
import pytest
from scipy import stats

from pal._maths import asnumpy, create_random_generator, xp
from pal.distributions import Normal


@pytest.mark.parametrize("unit", [1e-15, 1e-12, 1e-8, 1e-6, 1.0, 1e6])
@pytest.mark.parametrize("weight_kind", ["none", "frequency", "fractional"])
def test_normal_mle_respects_units(unit: float, weight_kind: str) -> None:
    sample = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 5.0, 7.0, 9.0]) * unit
    weights = None if weight_kind == "none" else np.array([1, 2, 3, 1, 4, 2, 1, 2], dtype=float)
    if weight_kind == "fractional":
        weights = weights / 3
    frequency = np.ones(sample.size) if weights is None else weights
    total = frequency.sum()
    mean = np.average(sample, weights=frequency)
    sigma = np.sqrt(np.average((sample - mean) ** 2, weights=frequency))
    expected_ll = total * (-np.log(sigma) - 0.5 * np.log(2 * np.pi) - 0.5)

    fitted = Normal.fit(sample, weights=weights)
    assert fitted.converged
    assert fitted.method == "analytic_mle"
    assert fitted.parameters["mu"] / unit == pytest.approx(mean / unit, rel=1e-12)
    assert fitted.parameters["sigma"] / unit == pytest.approx(sigma / unit, rel=1e-12)
    assert fitted.log_likelihood == pytest.approx(expected_ll, rel=1e-12)
    assert fitted.aic == pytest.approx(4 - 2 * expected_ll, rel=1e-12)
    if weight_kind != "fractional":
        expanded = np.repeat(sample, frequency.astype(int))
        np.testing.assert_allclose(
            np.array([fitted.parameters["mu"], fitted.parameters["sigma"]]) / unit,
            np.array(stats.norm.fit(expanded)) / unit,
            rtol=1e-12,
        )


@pytest.mark.parametrize("unit", [1e-15, 1e-12, 1e-8, 1.0, 1e6])
def test_normal_information_and_coupling_respect_units(unit: float) -> None:
    sample = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 5.0, 7.0, 9.0]) * unit
    weights = np.array([1, 2, 3, 1, 4, 2, 1, 2])
    sigma2 = np.average((sample - np.average(sample, weights=weights)) ** 2, weights=weights)
    expected = np.diag([sigma2 / weights.sum(), sigma2 / (2 * weights.sum())])
    fit = Normal.fit(sample, weights=weights, uncertainty_method="asymptotic")
    uncertainty = fit.uncertainty
    np.testing.assert_allclose(uncertainty.covariance / unit**2, expected / unit**2, rtol=0.002, atol=1e-5)
    deferred = Normal.fit(sample, weights=weights).asymptotic_uncertainty(sample, weights=weights)
    np.testing.assert_allclose(deferred.covariance / unit**2, uncertainty.covariance / unit**2, rtol=1e-12)

    distribution = uncertainty.sample_distribution(128, rng=create_random_generator(123))
    simulated = distribution.generate(128, rng=create_random_generator(124))
    assert isinstance(simulated.values, xp.ndarray)
    assert np.all(np.isfinite(asnumpy(simulated.values)))
    assert distribution._params["mu"].coupled_variable_group is simulated.coupled_variable_group
    assert distribution._params["sigma"].coupled_variable_group is simulated.coupled_variable_group
