"""Student t likelihood fits must preserve observation units and translations."""

import numpy as np
import pytest
from scipy import optimize, stats

from pal._maths import asnumpy, create_random_generator, xp
from pal.distributions import StudentsT


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
@pytest.mark.parametrize("offset", [0.0, -100.0, 100.0])
def test_student_fit_matches_independent_reference(unit, offset):
    sample = stats.gamma(2).ppf((np.arange(100) + 0.5) / 100)
    expected = stats.t.fit(sample)
    fit = StudentsT.fit((sample + offset) * unit)
    pars = fit.parameters
    actual = [pars["nu"], pars["mu"] / unit - offset, pars["sigma"] / unit]
    np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=1e-5)
    assert fit.converged
    expected_ll = np.sum(stats.t.logpdf(sample, *expected)) - sample.size * np.log(unit)
    assert fit.log_likelihood == pytest.approx(expected_ll, abs=2e-6)
    assert fit.aic == pytest.approx(6 - 2 * expected_ll, abs=4e-6)
    z = (sample - actual[1]) / actual[2]
    location_score = np.sum((actual[0] + 1) * z / (actual[0] + z**2))
    assert abs(location_score) < 1e-4


@pytest.mark.parametrize("unit", [1e-6, 1e6])
@pytest.mark.parametrize("mode", ["weighted", "censored", "truncated"])
def test_student_conditional_fit_and_natural_starts_respect_units(unit, mode):
    sample = stats.gamma(2).ppf((np.arange(150) + 0.5) / 150)
    if mode == "truncated":
        sample = sample[sample > 0.5]
    censored = sample >= 4.5 if mode == "censored" else np.zeros(sample.size, dtype=bool)
    sample = np.minimum(sample, 4.5) if mode == "censored" else sample
    weights = 1 + np.arange(sample.size) % 3 if mode == "weighted" else np.ones(sample.size)
    options = {"weights": weights, "censored": censored}
    if mode == "truncated":
        options["threshold"] = 0.5
    baseline = StudentsT.fit(sample, **options)
    if mode == "truncated":
        options["threshold"] *= unit
    fit = StudentsT.fit(sample * unit, initial_parameters={"nu": 6, "mu": 2 * unit, "sigma": unit}, **options)
    assert fit.converged
    np.testing.assert_allclose(
        [fit.parameters["nu"], fit.parameters["mu"] / unit, fit.parameters["sigma"] / unit],
        [baseline.parameters[name] for name in ("nu", "mu", "sigma")],
        rtol=5e-4,
        atol=2e-5,
    )
    p = fit.parameters
    terms = np.where(
        censored,
        stats.t.logsf(sample * unit, p["nu"], loc=p["mu"], scale=p["sigma"]),
        stats.t.logpdf(sample * unit, p["nu"], loc=p["mu"], scale=p["sigma"]),
    )
    if mode == "truncated":
        terms -= stats.t.logsf(0.5 * unit, p["nu"], loc=p["mu"], scale=p["sigma"])
    assert fit.log_likelihood == pytest.approx(np.dot(weights, terms), abs=1e-7)


def test_student_natural_location_start_is_primary_optimizer_start(monkeypatch):
    sample = stats.gamma(2).ppf((np.arange(100) + 0.5) / 100) * 1e6
    original = optimize.minimize
    starts = []

    def tracked(objective, start, *args, **kwargs):
        starts.append(np.array(start))
        return original(objective, start, *args, **kwargs)

    monkeypatch.setattr(optimize, "minimize", tracked)
    StudentsT.fit(sample, initial_parameters={"nu": 6, "mu": 2e6, "sigma": 1e6})
    expected_location = (2e6 - np.mean(sample)) / np.std(sample)
    np.testing.assert_allclose(starts[0], [np.log(6), expected_location, np.log(1e6)], rtol=1e-12)


def test_student_information_and_simulation_coupling_respect_units():
    sample = stats.gamma(2).ppf((np.arange(100) + 0.5) / 100)
    baseline = StudentsT.fit(sample, uncertainty_method="asymptotic")
    fitted = StudentsT.fit(sample * 1e6, uncertainty_method="asymptotic")
    unit_vector = np.array([1, 1e6, 1e6])
    np.testing.assert_allclose(
        fitted.uncertainty.covariance / np.outer(unit_vector, unit_vector),
        baseline.uncertainty.covariance,
        rtol=0.003,
        atol=1e-5,
    )
    distribution = fitted.uncertainty.sample_distribution(128, rng=create_random_generator(123))
    simulated = distribution.generate(128, rng=create_random_generator(124))
    assert isinstance(simulated.values, xp.ndarray)
    assert np.all(np.isfinite(asnumpy(simulated.values)))
    for name in ("nu", "mu", "sigma"):
        assert distribution._params[name].coupled_variable_group is simulated.coupled_variable_group
