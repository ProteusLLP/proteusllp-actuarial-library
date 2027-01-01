"""Direct Monte Carlo sampling of the inverse-Gamma and log-Gamma distributions."""

import numpy as np
import pytest
from scipy import stats

from pal import StochasticScalar
from pal._maths import asnumpy, create_random_generator, xp
from pal.distributions import InverseGamma, LogGamma, Poisson, gamma_family
from pal.frequency_severity import FrequencySeverityModel
from pal.qmc import RandomizedQMCGenerator

N = 200_000


@pytest.mark.parametrize("alpha", [0.3, 1.0, 3.5, 40.0])
def test_inverse_gamma_samples_follow_the_distribution(alpha: float) -> None:
    draws = asnumpy(InverseGamma(alpha, 2.0, 5.0).generate(N, create_random_generator(61)).values)
    assert stats.kstest(draws, stats.invgamma(alpha, loc=5.0, scale=2.0).cdf).pvalue > 1e-3


@pytest.mark.parametrize("alpha", [0.3, 1.0, 3.5, 40.0])
def test_log_gamma_samples_follow_the_distribution(alpha: float) -> None:
    beta = 0.2
    draws = asnumpy(LogGamma(alpha, beta).generate(N, create_random_generator(62)).values)
    assert np.all(draws >= 1)
    assert stats.kstest(np.log(draws), stats.gamma(alpha, scale=beta).cdf).pvalue > 1e-3
    # E[X**r] = (1 - r beta)**(-alpha), which is finite here with finite variance.
    expected = (1 - beta) ** -alpha
    standard_error = np.sqrt(((1 - 2 * beta) ** -alpha - expected**2) / N)
    if alpha < 10:
        assert np.mean(draws) == pytest.approx(expected, abs=5 * standard_error)


@pytest.mark.parametrize("distribution", [InverseGamma, LogGamma])
def test_stochastic_parameters_stay_aligned_and_coupled(distribution) -> None:
    """Each simulation uses its own parameters, and the result keeps their coupling."""
    n = 50_000
    alpha = StochasticScalar(np.where(np.arange(n) % 2 == 0, 3.0, 12.0))
    scale = StochasticScalar(np.where(np.arange(n) % 2 == 0, 0.05, 0.02))
    result = distribution(alpha, scale).generate(n, create_random_generator(63))

    assert result.coupled_variable_group is alpha.coupled_variable_group
    assert scale.coupled_variable_group is alpha.coupled_variable_group
    values = asnumpy(result.values)
    for start, shape, size in ((0, 3.0, 0.05), (1, 12.0, 0.02)):
        subset = values[start::2]
        if distribution is InverseGamma:
            assert stats.kstest(subset, stats.invgamma(shape, scale=size).cdf).pvalue > 1e-3
        else:
            assert stats.kstest(np.log(subset), stats.gamma(shape, scale=size).cdf).pvalue > 1e-3


@pytest.mark.parametrize("distribution", [InverseGamma(3.0, 2.0, 1.0), LogGamma(3.0, 0.2)])
def test_rqmc_keeps_the_increasing_inverse_transform(distribution) -> None:
    """RQMC draws remain quantiles of a single Sobol coordinate, in the same order."""
    n = 1024
    draws = asnumpy(distribution.generate(n, RandomizedQMCGenerator(seed=64)).values)
    uniforms = RandomizedQMCGenerator(seed=64).random(n)
    expected = asnumpy(distribution.invcdf(StochasticScalar(uniforms)).values)
    np.testing.assert_allclose(draws, expected, rtol=1e-14)
    assert np.all(np.diff(draws[np.argsort(asnumpy(uniforms))]) >= 0)


@pytest.mark.parametrize("severity", [InverseGamma(4.0, 3.0), LogGamma(2.0, 0.2)])
def test_compound_mean_matches_theory(severity) -> None:
    n = 100_000
    losses = FrequencySeverityModel(Poisson(2.0), severity).generate(n, create_random_generator(65))
    # Means are theta / (alpha - 1) and (1 - beta)**(-alpha).
    severity_mean = 1.0 if isinstance(severity, InverseGamma) else 0.8**-2.0
    totals = asnumpy(losses.aggregate().values)
    assert np.mean(totals) == pytest.approx(2.0 * severity_mean, abs=5 * np.std(totals) / np.sqrt(n))


@pytest.mark.parametrize("beta", [0.0, -0.2, 0.2])
def test_log_gamma_rqmc_preserves_zero_coordinate_and_scale_validation(monkeypatch, beta) -> None:
    """The inverse transform maps zero to one, or NaN for invalid scales."""
    generator = RandomizedQMCGenerator(seed=64)
    monkeypatch.setattr(generator, "_uniform_values", lambda shape, scenario_axis=None: xp.zeros(shape))
    draws = asnumpy(LogGamma(1000.0, beta).generate(4, generator).values)
    if beta <= 0:
        assert np.all(np.isnan(draws))
    else:
        np.testing.assert_array_equal(draws, np.ones(4))


@pytest.mark.parametrize("distribution", [InverseGamma(3.0, 2.0), LogGamma(3.0, 0.2)])
@pytest.mark.parametrize("n_sims", [0, -1])
@pytest.mark.parametrize("rqmc", [False, True])
def test_direct_gamma_samplers_reject_nonpositive_counts_without_rng_use(
    distribution, n_sims, rqmc, monkeypatch
) -> None:
    """Both sampling modes retain the inverse-transform simulation-count contract."""
    generator = RandomizedQMCGenerator(17) if rqmc else create_random_generator(17)

    def reject_rng_use(*args, **kwargs):
        pytest.fail("sampling occurred before count validation")

    monkeypatch.setattr(gamma_family, "_sample_rng", reject_rng_use)
    if rqmc:
        monkeypatch.setattr(generator, "_uniform_values", reject_rng_use)
    with pytest.raises(ValueError, match="n_sims must be >= 1"):
        distribution.generate(n_sims, generator)


@pytest.mark.parametrize("distribution", [InverseGamma, LogGamma])
@pytest.mark.parametrize("stochastic", [False, True])
def test_direct_gamma_samplers_keep_zero_shape_scenarios_nan(distribution, stochastic) -> None:
    """A zero shape is invalid and must not turn into an infinite or unit loss."""
    shape = StochasticScalar([0.0, 3.0, 0.0, 4.0]) if stochastic else 0.0
    result = distribution(shape, 0.2).generate(4, create_random_generator(18))
    values = asnumpy(result.values)
    assert np.all(np.isnan(values[[0, 2]] if stochastic else values))
    if stochastic:
        assert np.all(np.isfinite(values[[1, 3]]))
        assert result.coupled_variable_group is shape.coupled_variable_group


def test_log_gamma_zero_mc_scale_remains_nan() -> None:
    assert np.all(np.isnan(asnumpy(LogGamma(3.0, 0.0).generate(4, create_random_generator(18)).values)))


@pytest.mark.parametrize("distribution", [InverseGamma(3.0, 2.0, 1.0), LogGamma(3.0, 0.2)])
def test_fixed_parameters_sample_on_the_generators_backend(distribution) -> None:
    """Fixed parameters give a single validity flag, which CuPy's where cannot accept."""
    for generator in (create_random_generator(19), np.random.default_rng(19)):
        draws = distribution.generate(16, generator)
        assert isinstance(draws.values, xp.ndarray)
        assert np.all(asnumpy(draws.values) > 1)
