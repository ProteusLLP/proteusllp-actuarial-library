"""Statistical and integration tests for PAL's randomized QMC mode."""

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy import stats

from pal import StochasticScalar, config, set_random_seed
from pal import qmc as pal_qmc
from pal._maths import asnumpy, create_random_generator, xp
from pal.config import SamplingMethod, set_sampling_method, start_new_sampling_block
from pal.copulas import FrankCopula, GaussianCopula
from pal.distributions import Binomial, Exponential, Gamma, GeneralizedInverseGaussian, Normal, Poisson, Uniform
from pal.frequency_severity import FrequencySeverityModel
from pal.qmc import _LOGSERIES_TABLE_SIZE, LOGSERIES_INVERSION_MAX_THETA, RandomizedQMCGenerator


@pytest.fixture(autouse=True)
def restore_rng():
    """Do not change the RNG or sampling settings for other tests."""
    previous = (config.seed, config.sampling_method, config.qmc_dimensions, config.rng)
    yield
    config.seed, config.sampling_method, config.qmc_dimensions, config.rng = previous


def _assert_sobol_stratification(values):
    """A scrambled 2**m Sobol coordinate visits each 1/n stratum once."""
    values = asnumpy(values)
    n = len(values)
    assert np.array_equal(np.sort(np.floor(values * n).astype(int)), np.arange(n))


def test_independent_scrambled_blocks_and_dimension_recycling():
    rng = RandomizedQMCGenerator(seed=143, dimensions=2)
    x = rng.random(1024)
    y = rng.random(1024)
    z = rng.random(1024)  # First coordinate of the next block.
    for values in (x, y, z):
        _assert_sobol_stratification(values)
    assert not np.array_equal(asnumpy(x), asnumpy(z))
    assert abs(np.corrcoef(asnumpy(x), asnumpy(y))[0, 1]) < 0.08
    assert abs(np.corrcoef(asnumpy(x), asnumpy(z))[0, 1]) < 0.08

    rng2 = RandomizedQMCGenerator(seed=143, dimensions=2)
    assert np.array_equal(asnumpy(x), asnumpy(rng2.random(1024)))
    assert np.array_equal(asnumpy(y), asnumpy(rng2.random(1024)))
    assert np.array_equal(asnumpy(z), asnumpy(rng2.random(1024)))


def test_manual_block_reset_and_non_power_of_two():
    rng = RandomizedQMCGenerator(seed=7, dimensions=4)
    first = asnumpy(rng.uniform(size=1000))
    rng.new_block()
    second = asnumpy(rng.uniform(size=1000))
    assert first.shape == (1000,)
    assert np.all((first >= 0) & (first < 1))
    assert not np.array_equal(first, second)
    assert np.unique(first).size == 1000


def test_matrix_draw_uses_one_coordinate_per_component():
    rng = RandomizedQMCGenerator(seed=11, dimensions=4)
    draws = asnumpy(rng.standard_normal(size=(3, 1024)))
    assert draws.shape == (3, 1024)
    for row in draws:
        _assert_sobol_stratification(stats.norm.cdf(row))
    assert abs(np.corrcoef(draws[0], draws[1])[0, 1]) < 0.08
    matrices = asnumpy(rng.random(size=(1024, 2, 2)))
    assert matrices.shape == (1024, 2, 2)
    for i in range(2):
        for j in range(2):
            _assert_sobol_stratification(matrices[:, i, j])


def test_scipy_quantile_marginals_with_stochastic_parameters():
    rng = RandomizedQMCGenerator(seed=9, dimensions=3)
    n = 4096
    shape = np.linspace(1.0, 3.0, n)
    gamma_draws = asnumpy(rng.gamma(shape, 2.0, size=n))
    assert gamma_draws.shape == (n,)
    assert np.all(gamma_draws > 0)
    # PIT with varying shape parameters tests the inverse transform elementwise.
    probabilities = stats.gamma.cdf(gamma_draws, a=shape, scale=2.0)
    assert np.max(np.abs(probabilities - asnumpy(rng2_uniform_reference(9, n)))) < 1e-12


def rng2_uniform_reference(seed, n):
    """Recreate the first coordinate from the same scrambled block."""
    return RandomizedQMCGenerator(seed=seed, dimensions=3).uniform(size=n)


def test_distribution_moments_and_seed_api():
    set_sampling_method(SamplingMethod.RQMC, dimensions=3)
    set_random_seed(451)
    n = 4096
    normal = Normal(mu=2, sigma=3).generate(n)
    gamma = Gamma(alpha=3, theta=4).generate(n)
    poisson = Poisson(mean=2.5).generate(n)
    assert abs(float(np.mean(asnumpy(normal.values))) - 2.0) < 0.03
    assert abs(float(np.mean(asnumpy(gamma.values))) - 12.0) < 0.10
    assert abs(float(np.mean(asnumpy(poisson.values))) - 2.5) < 0.05

    first = asnumpy(normal.values).copy()
    set_random_seed(451)
    assert np.array_equal(first, asnumpy(Normal(mu=2, sigma=3).generate(n).values))
    start_new_sampling_block()
    assert not np.array_equal(first, asnumpy(Normal(mu=2, sigma=3).generate(n).values))


def test_stochastic_parameter_coupling_and_explicit_rng_override():
    set_sampling_method(SamplingMethod.RQMC, dimensions=2)
    set_random_seed(53)
    n = 1024
    base = Normal(mu=0, sigma=1).generate(n)
    parameter = np.exp(base)
    result = Gamma(alpha=2.0, theta=parameter).generate(n)
    assert result.n_sims == n
    assert base in result.coupled_variable_group
    assert parameter in result.coupled_variable_group
    assert np.all(asnumpy(result.values) > 0)

    ordinary = create_random_generator(7)
    expected = asnumpy(create_random_generator(7).normal(size=n))
    actual = Normal(mu=0, sigma=1).generate(n, rng=ordinary)
    # Exact equality of raw normal draws is not assumed because PAL samples by inverse CDF.
    assert np.isfinite(asnumpy(actual.values)).all()
    assert abs(np.mean(asnumpy(actual.values)) - np.mean(expected)) < 0.2


def test_qmc_frequency_severity_and_copula():
    set_sampling_method(SamplingMethod.RQMC, dimensions=4)
    set_random_seed(24)
    n = 2048
    sims = FrequencySeverityModel(Poisson(mean=1.5), Exponential(scale=100)).generate(n)
    counts = asnumpy(xp.bincount(sims.sim_index, minlength=n))
    assert counts.shape == (n,)
    assert abs(np.mean(counts) - 1.5) < 0.05
    assert np.all(asnumpy(sims.values) >= 0)
    assert abs(np.mean(asnumpy(sims.aggregate().values)) - 150) < 15

    copula = GaussianCopula([[1.0, 0.6], [0.6, 1.0]])
    generated = list(copula.generate(n))
    left = asnumpy(generated[0].values)
    right = asnumpy(generated[1].values)
    assert np.all((left > 0) & (left < 1))
    assert np.all((right > 0) & (right < 1))
    assert abs(np.corrcoef(stats.norm.ppf(left), stats.norm.ppf(right))[0, 1] - 0.6) < 0.05


def test_frequency_severity_qmc_uses_a_dimension_per_claim_ordinal():
    """Claims in a simulation must not use unrelated Sobol path rows."""
    rng = RandomizedQMCGenerator(seed=352, dimensions=3)
    n = 1024
    model = FrequencySeverityModel(Binomial(n=2, p=1), Uniform(a=0.0, b=1.0))
    samples = model.generate(n_sims=n, rng=rng)

    assert np.array_equal(asnumpy(samples.sim_index), np.repeat(np.arange(n), 2))
    first_claim = asnumpy(samples.values)[0::2]
    second_claim = asnumpy(samples.values)[1::2]
    _assert_sobol_stratification(first_claim)
    _assert_sobol_stratification(second_claim)
    assert abs(np.corrcoef(first_claim, second_claim)[0, 1]) < 0.08


def test_qmc_frequency_severity_preserves_scenario_parameter_coupling():
    rng = RandomizedQMCGenerator(seed=514, dimensions=3)
    n = 256
    scale = StochasticScalar(np.linspace(10.0, 20.0, n))
    model = FrequencySeverityModel(Binomial(n=2, p=1), Exponential(scale=scale))
    result = model.generate(n_sims=n, rng=rng)

    assert result.n_sims == n
    assert scale in result.coupled_variable_group
    assert np.all(asnumpy(result.values) >= 0)
    assert np.isclose(np.mean(asnumpy(result.values)), 15.0, rtol=0.1)


def test_generalized_inverse_gaussian_uses_sobol():
    if xp.__name__ != "numpy":
        pytest.skip("The GIG distribution itself is CPU-only.")
    set_sampling_method(SamplingMethod.RQMC, dimensions=2)
    draw = GeneralizedInverseGaussian(p=-0.5, chi=2, psi=3).generate(128)
    assert np.all(np.isfinite(asnumpy(draw.values)))
    assert np.all(asnumpy(draw.values) > 0)


def test_invalid_dimensions_and_mode():
    with pytest.raises(ValueError, match="dimensions"):
        RandomizedQMCGenerator(dimensions=0)
    with pytest.raises(ValueError, match="method"):
        set_sampling_method("halton")


def test_sampling_method_enum_and_string_compatibility():
    """The readable enum is canonical; earlier string inputs still work."""
    assert SamplingMethod.MC.value == "pseudo"
    assert SamplingMethod.RQMC.value == "rqmc"
    set_sampling_method(SamplingMethod.RQMC, dimensions=5)
    assert config.sampling_method is SamplingMethod.RQMC
    assert config.qmc_dimensions == 5
    assert isinstance(config.rng, RandomizedQMCGenerator)
    set_random_seed(42)
    assert isinstance(config.rng, RandomizedQMCGenerator)

    set_sampling_method(SamplingMethod.MC)
    assert config.sampling_method is SamplingMethod.MC
    assert isinstance(config.rng, type(create_random_generator(42)))
    set_sampling_method("rqmc")
    assert config.sampling_method is SamplingMethod.RQMC
    set_sampling_method("pseudo")
    assert config.sampling_method is SamplingMethod.MC


def test_beta_rqmc_quantiles_match_scipy_on_cpu_and_gpu():
    """The inverse incomplete beta function takes (alpha, beta, probability)."""
    rng = RandomizedQMCGenerator(seed=91, dimensions=3)
    reference = RandomizedQMCGenerator(seed=91, dimensions=3)
    alpha, beta, n_sims = 2.0, 5.0, 4096
    uniforms = asnumpy(reference.random(n_sims))
    expected = stats.beta.ppf(uniforms, alpha, beta)
    actual = asnumpy(rng.beta(alpha, beta, size=n_sims))
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-12)
    assert np.all(np.isfinite(actual))
    assert np.mean(actual) == pytest.approx(alpha / (alpha + beta), abs=0.004)


def test_qmc_memory_cache_eviction_and_reproducibility():
    """Memory-based eviction keeps only the active oversized Sobol block."""
    rng = RandomizedQMCGenerator(seed=981, dimensions=8)
    reference = RandomizedQMCGenerator(seed=981, dimensions=8)
    rng.max_cache_bytes = 1000
    reference.max_cache_bytes = 1000
    for n in (1024, 1025, 1024):
        result = rng.random(n)
        expected = reference.random(n)
        np.testing.assert_array_equal(asnumpy(result), asnumpy(expected))
        assert len(rng._streams) == 1
        block = rng._streams[n]
        assert block.gray.size == n
        assert block.tables.shape == (8, 4, 256)
        assert block.nbytes == block.gray.nbytes + block.tables.nbytes + block.shifts.nbytes
        if n == 1024:
            _assert_sobol_stratification(result)


def test_explicit_scenario_axis_handles_more_components_than_paths():
    """Each component receives a Sobol coordinate even when d exceeds n_sims."""
    n_sims, components = 2, 7
    rng = RandomizedQMCGenerator(seed=1371, dimensions=16)
    draws = asnumpy(rng.random(size=(components, n_sims), scenario_axis=1))
    assert draws.shape == (components, n_sims)
    for component in draws:
        _assert_sobol_stratification(component)

    matrices = asnumpy(rng.random(size=(n_sims, 3, 3), scenario_axis=0))
    assert matrices.shape == (n_sims, 3, 3)
    for i in range(3):
        for j in range(3):
            _assert_sobol_stratification(matrices[:, i, j])


def test_multivariate_gaussian_rqmc_with_more_components_than_sims():
    """The Gaussian copula must preserve the scenario axis for tiny path counts."""
    rng = RandomizedQMCGenerator(seed=113, dimensions=16)
    copula = GaussianCopula(np.eye(5))
    generated = list(copula.generate(2, rng=rng))
    assert len(generated) == 5
    for component in generated:
        _assert_sobol_stratification(component.values)


def test_invalid_scenario_axis():
    """Reject out-of-range scenario-axis declarations."""
    rng = RandomizedQMCGenerator(seed=12, dimensions=2)
    with pytest.raises(ValueError, match="scenario_axis"):
        rng.random(size=(2, 4), scenario_axis=2)


def test_lazy_sobol_coordinates_match_scipy_full_design():
    """Lazy CPU coordinates must match SciPy LMS+shift Sobol exactly."""
    if xp is not np:
        pytest.skip("NVIDIA cuRAND uses different scrambled direction vectors from SciPy")
    from scipy.stats import qmc

    seed, dimensions, n = 814, 4, 1024
    generator = RandomizedQMCGenerator(seed=seed, dimensions=dimensions)
    actual = np.column_stack([asnumpy(generator.random(n)) for _ in range(dimensions)])
    random = np.random.default_rng(seed)
    sobol_seed = int(random.integers(0, 2**32, dtype=np.uint64))
    expected = qmc.Sobol(d=dimensions, scramble=True, bits=32, seed=sobol_seed).random_base2(10)
    expected = expected[random.permutation(n)]
    np.testing.assert_array_equal(actual, expected)


def test_sobol_memory_is_linear_in_paths_not_dimensions():
    """Retained memory is O(n + dimensions), not O(n * dimensions)."""
    n = 4096
    rng = RandomizedQMCGenerator(seed=51, dimensions=32)
    rng.random(n)
    block = rng._streams[n]
    assert block.nbytes < 6 * n + 32 * 4096
    assert not hasattr(block, "points")


COUNT_DISTRIBUTIONS = [
    pytest.param("poisson", (mean,), stats.poisson(mean), id=f"poisson-{mean}") for mean in (0.0, 1e-3, 3.0, 900.0)
] + [
    pytest.param("negative_binomial", (5, 0.4), stats.nbinom(5, 0.4), id="negative-binomial"),
    pytest.param("negative_binomial", (0.2, 0.01), stats.nbinom(0.2, 0.01), id="negative-binomial-heavy"),
    pytest.param("binomial", (10, 0.3), stats.binom(10, 0.3), id="binomial"),
    pytest.param("binomial", (10, 1.0), stats.binom(10, 1.0), id="binomial-certain"),
    pytest.param("hypergeometric", (20, 30, 10), stats.hypergeom(50, 20, 10), id="hypergeometric"),
    # At least one success is certain, so the support does not start at zero.
    pytest.param("hypergeometric", (8, 2, 5), stats.hypergeom(10, 8, 5), id="hypergeometric-positive-minimum"),
    pytest.param("logseries", (0.6,), stats.logser(0.6), id="logarithmic-series"),
]


@pytest.mark.parametrize("n", [4, 4096])
@pytest.mark.parametrize(("method", "parameters", "reference"), COUNT_DISTRIBUTIONS)
def test_count_quantiles_match_scipy(method, parameters, reference, n):
    """Fixed-parameter counts equal SciPy's quantiles whether or not a table is worthwhile."""
    draws = asnumpy(getattr(RandomizedQMCGenerator(seed=19), method)(*parameters, size=n))
    uniforms = asnumpy(RandomizedQMCGenerator(seed=19).random(n))
    assert np.issubdtype(draws.dtype, np.integer)
    np.testing.assert_array_equal(draws, reference.ppf(np.clip(uniforms, np.nextafter(0.0, 1.0), None)))


@pytest.mark.parametrize(("method", "parameters", "reference"), COUNT_DISTRIBUTIONS)
def test_count_quantiles_at_extreme_sobol_coordinates(monkeypatch, method, parameters, reference):
    """The end points of the Sobol grid give the same counts as SciPy's quantiles."""
    if xp is not np:
        pytest.skip("cuRAND coordinates are midpoints and never reach these end points")
    uniforms = np.repeat([0.0, 2.0**-32, 0.5, 1 - 2.0**-32], 1024)
    generator = RandomizedQMCGenerator(seed=1)
    monkeypatch.setattr(generator, "_uniform_values", lambda shape, scenario_axis=None: uniforms)
    draws = getattr(generator, method)(*parameters, size=len(uniforms))
    expected = reference.ppf(np.clip(uniforms, np.nextafter(0.0, 1.0), None))
    if method == "poisson" and parameters == (900.0,):
        # Older SciPy versions give 21 here; direct high-precision summation gives 38.
        expected[uniforms == 0] = 38
    np.testing.assert_array_equal(draws, expected)


def test_poisson_zero_coordinate_matches_high_precision_quantile(monkeypatch):
    """A tabulated CDF underflows at 47 claims; summing 60-digit terms gives a quantile of 38."""
    if xp is not np:
        pytest.skip("cuRAND coordinates are midpoints and never equal zero")
    generator = RandomizedQMCGenerator(seed=1)
    monkeypatch.setattr(generator, "_uniform_values", lambda shape, scenario_axis=None: np.zeros(shape))
    assert np.all(generator.poisson(900.0, size=4096) == 38)


def test_fixed_parameter_counts_do_not_search_quantiles_per_simulation(monkeypatch):
    """The CPU cost of fixed-parameter counts must not include one SciPy search per draw."""
    if xp is not np:
        pytest.skip("concerns the CPU implementation")
    sizes = []
    original = stats.poisson.ppf
    monkeypatch.setattr(stats.poisson, "ppf", lambda q, *args: sizes.append(np.size(q)) or original(q, *args))
    RandomizedQMCGenerator(seed=3).poisson(3.0, size=4096)
    assert max(sizes) == 1
    # Scenario-dependent parameters have no common table.
    RandomizedQMCGenerator(seed=3).poisson(np.linspace(1.0, 5.0, 4096), size=4096)
    assert max(sizes) == 4096


@pytest.mark.parametrize("theta", [3.0, 8.0, 8.5, 12.0, 20.0, 30.0, 50.0])
def test_frank_copula_under_rqmc(theta):
    """Every positive theta samples, although SciPy's quantile search fails near one."""
    set_sampling_method(SamplingMethod.RQMC)
    set_random_seed(5)
    copula = FrankCopula(theta, dimension=2)
    first, second = (asnumpy(margin.values) for margin in copula.generate(2**15))
    for margin in (first, second):
        assert np.mean(margin) == pytest.approx(0.5, abs=0.001)
        assert stats.kstest(margin, "uniform").statistic < 0.005
    assert stats.kendalltau(first, second).statistic == pytest.approx(copula.kendall_tau(), abs=0.003)
    for level in (0.1, 0.5, 0.9):
        joint = np.mean((first <= level) & (second <= level))
        assert joint == pytest.approx(float(copula.cdf([level, level])), abs=0.003)


def test_logarithmic_series_table_reaches_every_draw_up_to_its_stated_limit():
    """The largest Sobol coordinate must be covered at the theta where Frank changes sampler."""
    p = -np.expm1(-LOGSERIES_INVERSION_MAX_THETA)
    # The mass beyond k is at most p**(k + 1) / ((k + 1) (1 - p) theta).
    k = _LOGSERIES_TABLE_SIZE
    omitted = p ** (k + 1) / ((k + 1) * (1 - p) * LOGSERIES_INVERSION_MAX_THETA)
    assert omitted < 2.0**-33


@pytest.mark.parametrize("size", [1, 4, 4096])
def test_zero_poisson_coordinate_does_not_depend_on_subnormal_scipy_ppf(monkeypatch, size):
    """Older SciPy inverses are inaccurate at the smallest positive probability."""
    if xp is not np:
        pytest.skip("CPU Sobol coordinates may equal zero")
    original = stats.poisson.ppf
    monkeypatch.setattr(
        stats.poisson, "ppf", lambda q, *args: np.where(q == np.nextafter(0.0, 1.0), 21, original(q, *args))
    )
    generator = RandomizedQMCGenerator(seed=1)
    monkeypatch.setattr(generator, "_uniform_values", lambda shape, scenario_axis=None: np.zeros(shape))
    assert np.all(generator.poisson(900.0, size=size) == 38)


@pytest.mark.parametrize("size", [1, 4096])
@pytest.mark.parametrize("family", ["poisson", "binomial", "negative_binomial", "hypergeometric"])
def test_zero_count_coordinates_against_decimal_mass_sums(monkeypatch, family, size):
    """Direct 90-digit mass sums establish the subnormal quantile independently."""
    if xp is not np:
        pytest.skip("CPU Sobol coordinates may equal zero")
    with localcontext() as context:
        context.prec = 90
        target = Decimal(2) ** -1074
        if family == "poisson":
            parameters = (900.0,)
            mass = (-Decimal(900)).exp()

            def ratio(k):
                return Decimal(900) / (k + 1)
        elif family == "binomial":
            parameters = (1000, 0.8)
            p = Decimal.from_float(0.8)
            mass = (1 - p) ** 1000

            def ratio(k):
                return Decimal(1000 - k) * p / ((k + 1) * (1 - p))
        elif family == "negative_binomial":
            parameters = (1000, 0.1)
            p = Decimal.from_float(0.1)
            mass = p**1000

            def ratio(k):
                return Decimal(1000 + k) * (1 - p) / (k + 1)
        else:
            parameters = (1000, 1000, 1000)
            mass = 1 / Decimal(math.comb(2000, 1000))

            def ratio(k):
                return Decimal(1000 - k) ** 2 / Decimal(k + 1) ** 2

        expected, cumulative = 0, mass
        while cumulative < target:
            mass *= ratio(expected)
            cumulative += mass
            expected += 1
    generator = RandomizedQMCGenerator(seed=1)
    monkeypatch.setattr(generator, "_uniform_values", lambda shape, scenario_axis=None: np.zeros(shape))
    np.testing.assert_array_equal(getattr(generator, family)(*parameters, size=size), np.full(size, expected))


@pytest.mark.parametrize(
    "parameters, expected",
    [
        # P(X = 0) = p**n already exceeds the smallest positive probability.
        pytest.param((1, 1e-8), 0, id="certain-minimum"),
        # P(X = 0) underflows, and the tail spans hundreds of millions of counts.
        pytest.param((1000, 1e-6), None, id="wide-tail"),
    ],
)
def test_zero_coordinate_of_a_wide_distribution_evaluates_few_probabilities(monkeypatch, parameters, expected):
    """A zero coordinate must not sum the mass function over an enormous range."""
    if xp is not np:
        pytest.skip("CPU Sobol coordinates may equal zero")
    generator = RandomizedQMCGenerator(seed=1)
    monkeypatch.setattr(generator, "_uniform_values", lambda shape, scenario_axis=None: np.zeros(shape))
    evaluated = []
    original = stats.nbinom.logpmf

    def recording_logpmf(counts, *args):
        evaluated.append(np.size(counts))
        assert sum(evaluated) < 10_000, "summed too many probabilities"
        return original(counts, *args)

    monkeypatch.setattr(stats.nbinom, "logpmf", recording_logpmf)
    draw = int(generator.negative_binomial(*parameters, size=1)[0])
    if expected is None:
        # Any count below the quantile of the next Sobol coordinate is in the right stratum.
        assert 0 < draw <= stats.nbinom.ppf(2.0**-32, *parameters)
    else:
        assert draw == expected


def test_logseries_small_calls_reuse_a_small_bounded_table(monkeypatch):
    """Repeated scalar sampling reuses the table on the active backend."""
    generator = RandomizedQMCGenerator(seed=1)
    monkeypatch.setattr(generator, "_uniform_values", lambda shape, scenario_axis=None: xp.full(shape, 0.5))
    sizes = []
    original = stats.logser.pmf
    monkeypatch.setattr(stats.logser, "pmf", lambda k, p: sizes.append(len(k)) or original(k, p))
    assert int(asnumpy(generator.logseries(0.6, size=1))[0]) == 1
    calls = len(sizes)
    first_table = generator._logseries_tables[0.6]
    generator.logseries(0.6, size=1)
    assert len(sizes) == calls
    assert generator._logseries_tables[0.6] is first_table
    assert max(sizes) < 128
    for p in np.linspace(0.1, 0.9, 12):
        generator.logseries(float(p), size=1)
    assert len(generator._logseries_tables) <= 8
    assert all(isinstance(table, xp.ndarray) for table in generator._logseries_tables.values())


def test_zero_count_correction_broadcasts_scenario_parameters(monkeypatch):
    """Only zero-coordinate scenarios use the log-PMF correction."""
    if xp is not np:
        pytest.skip("CPU Sobol coordinates may equal zero")
    generator = RandomizedQMCGenerator(seed=1)
    uniforms = np.array([0.0, 0.5, 0.0, 0.25])
    monkeypatch.setattr(generator, "_uniform_values", lambda shape, scenario_axis=None: uniforms)
    np.testing.assert_array_equal(generator.poisson(np.array([900.0, 3.0, 900.0, 2.0]), size=4), [38, 3, 38, 1])


def test_hypergeometric_downloads_each_gpu_parameter_only_once(monkeypatch):
    """SciPy reuses the good counts already downloaded to form population sizes."""
    if xp is np:
        pytest.skip("requires device parameters")
    good, bad, draws = (xp.asarray([10, 20, 30]) for _ in range(3))
    generator = RandomizedQMCGenerator(seed=1)
    monkeypatch.setattr(generator, "_uniform_values", lambda shape, scenario_axis=None: xp.full(shape, 0.5))
    transfers = []
    original = pal_qmc.asnumpy

    def recording_host(value):
        if isinstance(value, xp.ndarray):
            transfers.append(id(value))
        return original(value)

    monkeypatch.setattr(pal_qmc, "asnumpy", recording_host)
    result = generator.hypergeometric(good, bad, draws, size=3)
    np.testing.assert_array_equal(asnumpy(result), stats.hypergeom.ppf(0.5, [20, 40, 60], [10, 20, 30], [10, 20, 30]))
    assert all(transfers.count(id(parameter)) == 1 for parameter in (good, bad, draws))
