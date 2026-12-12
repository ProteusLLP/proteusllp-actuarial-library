"""Analytical posterior predictive checks for the public ODP reserving example."""

from importlib.resources import files

import numpy as np

from pal import config, set_random_seed
from pal._maths import asnumpy
from pal.config import set_sampling_method


def _predictive_moments(triangle, phi):
    """Use inverse-Beta moments and total variance, integrating out Gamma means."""
    n = len(triangle)
    observed = np.nan_to_num(triangle)
    cumulative = observed.cumsum(axis=1)
    origin_shape = observed.sum(axis=1) / phi
    inverse_moments = {}
    for j in range(1, n):
        a = observed[:, j].sum() / phi
        b = 1 + cumulative[: n - j, j - 1].sum() / phi
        assert b > 2
        inverse_moments[j] = (
            (a + b - 1) / (b - 1),
            (a + b - 1) * (a + b - 2) / ((b - 1) * (b - 2)),
        )
    missing = [set(range(n - i, n)) for i in range(n)]
    first = np.array([np.prod([inverse_moments[j][0] for j in s]) for s in missing])
    second = np.array([np.prod([inverse_moments[j][1] for j in s]) for s in missing])
    covariance = np.empty((n, n))
    for i, s in enumerate(missing):
        for k, t in enumerate(missing):
            joint = np.prod([inverse_moments[j][1 if j in s & t else 0] for j in s | t])
            covariance[i, k] = joint - first[i] * first[k]
    mean = phi * np.dot(origin_shape, first - 1)
    # Conditional Gamma-Poisson variance plus variance of the conditional mean.
    variance = phi**2 * (np.dot(origin_shape, second - first) + origin_shape @ covariance @ origin_shape)
    return mean, variance


def test_odp_predictive_moments_and_monetary_scaling():
    """Posterior simulation preserves analytical moments, origin totals and units."""
    previous = config.n_sims, config.seed, config.rng, config.sampling_method
    try:
        # The example sets its simulation count when first imported.
        from pal.examples.example_odp_reserve_risk import ODPModel

        with files("pal").joinpath("data", "reserve_risk", "claims_triangle.csv").open() as stream:
            triangle = np.genfromtxt(stream, delimiter=",", skip_header=1)[:, 1:]
        config.n_sims = 32768
        set_sampling_method("mc")
        baseline = None
        for unit in (1.0, 2.0):
            set_random_seed(9371)
            model = ODPModel(triangle * unit)
            result = model.simulate_reserves()
            samples = asnumpy(result.values)
            mean, variance = _predictive_moments(triangle * unit, model.phi)
            assert abs(samples.mean() - mean) < 6 * np.sqrt(variance / len(samples))
            np.testing.assert_allclose(samples.var(), variance, rtol=0.1)
            patterns = np.stack([asnumpy(model.betas[str(j + 1)].values) for j in range(model.n)])
            np.testing.assert_allclose(patterns.sum(axis=0), 1.0, atol=2e-15)
            assert np.all(patterns >= 0)
            by_origin = sum(asnumpy(v.values) for v in model.total_future_claims_by_origin)
            np.testing.assert_allclose(samples, by_origin, rtol=2e-15)
            assert np.all(samples >= 0)
            if baseline is None:
                baseline = samples.copy()
            else:
                np.testing.assert_array_equal(samples, 2 * baseline)
    finally:
        config.n_sims, config.seed, config.rng, config.sampling_method = previous
