"""Accuracy and array semantics of the GPU inverse incomplete beta and gamma kernels.

On a GPU the kernels run as PAL uses them. Elsewhere their source is compiled by
the host C++ compiler, so that the algorithm is tested without CUDA.
"""

import types

import numpy as np
import pytest
from scipy import special, stats

from pal import StochasticScalar, _quantile_kernels
from pal._maths import asnumpy, xp
from pal._quantile_kernels import betaincinv, gammainccinv, gammaincinv
from pal.copulas import PairCopula
from pal.copulas._numerics import _student_t_ppf_from_beta
from pal.distributions import (
    Beta,
    Gamma,
    GeneralizedBetaPrime,
    InverseGamma,
    InverseTransformedGamma,
    StudentsT,
    TransformedGamma,
)
from tests._host_kernel import HostKernel, find_compiler

# Each x is the correctly rounded solution for these exact double-precision inputs, from root
# finding in interval arithmetic (FLINT/Arb) checked against an MPFR series or mpmath quadrature.
# SciPy is not a substitute: in SciPy 1.18, betaincinv(2, 5, 1e-300) is NaN, betaincinv(1e12, 1e3, 0.5)
# has a complement 15 times too large and gammaincinv(1e8, 1e-8) is wrong in the sixth digit.
BETA_REFERENCES = [  # a, b, p, x
    (0.001, 0.001, 0.3, 1.4142853421408587e-222),
    (0.001, 5.0, 0.7, 1.5615964264381672e-156),
    (0.01, 1000000.0, 0.95, 3.3626256569206267e-09),
    (0.1, 0.1, 1e-30, 8.869280655550558e-298),
    (0.1, 1000.0, 0.05, 5.933381068032776e-17),
    (0.5, 0.5, 0.001, 2.467399070916944e-06),
    (0.5, 0.5, 0.7, 0.7938926261462365),
    (0.5, 1000000.0, 0.999, 5.413769784272166e-06),
    (1.0, 20.0, 0.5, 0.03406367107515445),
    (2.0, 5.0, 1e-300, 2.5819888974716112e-151),
    (2.0, 5.0, 1e-08, 2.582077791429194e-05),
    (2.0, 5.0, 0.05, 0.06284989170835438),
    (2.0, 5.0, 0.7, 0.36035769038002025),
    (2.0, 5.0, 1 - 2.0**-50, 0.999317473983861),
    (2.0, 100000000.0, 0.3, 1.0973491991958692e-08),
    (5.0, 0.1, 0.05, 0.8805715735586175),
    (5.0, 2.0, 0.95, 0.9371501082916456),
    (20.0, 100.0, 1e-100, 7.594467683449977e-07),
    (20.0, 10000.0, 0.999, 0.0036599024345899873),
    (100.0, 20.0, 0.3, 0.8168967153825163),
    (100.0, 1000.0, 1 - 1e-8, 0.14694401722729838),
    (1000.0, 2.0, 1e-15, 0.9625313716236477),
    (1000.0, 1000.0, 1e-300, 0.14764444133469024),
    (1000.0, 1000.0, 0.5, 0.5),
    (1000.0, 100000000.0, 1e-30, 6.796249504321927e-06),
    (10000.0, 100.0, 0.95, 0.991662404919864),
    (1000000.0, 0.5, 1e-08, 0.999983579504032),
    (1000000.0, 10000.0, 1 - 2.0**-50, 0.9908627823527898),
    (100000000.0, 1000.0, 0.3, 0.9999898367198985),
    (100000000.0, 100000000.0, 0.05, 0.49994184564244015),
    (1000000000000.0, 1000.0, 0.5, 0.9999999990003333),
    (1000000000000.0, 1000000000000.0, 0.7, 0.5000001854035793),
    # Quantiles too small for the general method, a small shape that rounding distorts or loses when it
    # is added to the other, the smallest positive probability and the normal limit.
    (0.25, 4.0, 2e-77, 2.9704443180526317e-308),
    (0.5, 5.0, 3e-153, 1.486077097505669e-306),
    (0.1, 20.0, 3e-31, 1.834111248113664e-307),
    (0.001, 1000000.0, 0.5, 5.24420902776017e-308),
    (7.262436538678523e-05, 1048990741397.6865, 0.9991844524171741, 7.072987188374807e-18),
    (5e-05, 1000000000000.0, 0.9668, 3.035085943326082e-306),
    (2.0, 3.0, 5e-324, 9.074374595908768e-163),
    (1e24, 3e24, 0.3, 0.24999999999988645),
    (3e24, 1e24, 0.3, 0.7499999999998864),
]
GAMMA_REFERENCES = [  # a, p, x
    (0.001, 0.5, 5.244206408277979e-302),
    (0.01, 0.7, 1.8309524563808333e-16),
    (0.1, 1e-30, 6.0730483624081206e-301),
    (0.1, 0.95, 0.5804351053231345),
    (0.5, 0.001, 7.85398574631245e-07),
    (0.5, 1 - 1e-8, 16.420626675734425),
    (1.0, 0.3, 0.35667494393873234),
    (2.0, 1e-300, 1.4142135623730952e-150),
    (2.0, 0.05, 0.35536151069866206),
    (2.0, 0.999, 9.233413476451585),
    (5.0, 1e-15, 0.002606302939560587),
    (20.0, 1e-100, 8.304394043176424e-05),
    (20.0, 0.5, 19.667672423305667),
    (100.0, 0.05, 84.13927721831419),
    (100.0, 1 - 2.0**-50, 201.4282642020339),
    (1000.0, 1e-300, 233.92836429052844),
    (1000.0, 0.3, 983.1784467578987),
    (10000.0, 1e-08, 9448.926148935248),
    (1000000.0, 0.95, 1001645.42194519),
    (100000000.0, 1e-08, 99943890.15202902),
    (1000000000000.0, 1e-300, 999962953360.8617),
    (1000000000000.0, 0.3, 999999475599.2456),
    (0.25, 2e-77, 1.0799516628978765e-307),
    (0.5, 3e-153, 7.068583470577035e-306),
    (2.5, 5e-324, 7.693861180581285e-130),
    (1e24, 0.3, 9.999999999994756e23),
    (1e30, 0.3, 9.999999999999995e29),
]
COMPLEMENTARY_GAMMA_REFERENCES = [  # a, q, x
    (0.001, 1e-08, 9.201539817496142),
    (0.01, 0.05, 0.003362623998074705),
    (0.1, 1e-300, 682.6481180665244),
    (0.1, 0.5, 0.0005933911044602261),
    (0.5, 1e-30, 66.39994635250711),
    (1.0, 1e-100, 230.25850929940458),
    (2.0, 0.7, 1.0973492107034917),
    (2.0, 1 - 2.0**-50, 4.214684910301299e-08),
    (5.0, 1e-15, 46.83439580741419),
    (20.0, 0.999, 8.958213267626014),
    (100.0, 1e-300, 1017.3104288547139),
    (1000.0, 1e-08, 1187.7488134679807),
    (1000.0, 1 - 1e-8, 832.5730406166733),
    (10000.0, 0.05, 10165.051911966126),
    (1000000.0, 1e-100, 1021424.2360360718),
    (100000000.0, 1 - 1e-8, 99943890.15203771),
    (1000000000000.0, 1e-15, 1000007941366.0145),
]


@pytest.fixture(autouse=True)
def kernels(monkeypatch):
    """Evaluate the GPU kernels, on the host compiler when there is no GPU."""
    if xp is not np:
        yield
        return
    if find_compiler() is None:
        pytest.skip("Testing the GPU kernels on a CPU requires a C++ compiler")
    backend = types.SimpleNamespace(
        ndarray=np.ndarray,
        asarray=np.asarray,
        float32=np.float32,
        float64=np.float64,
        result_type=np.result_type,
        ElementwiseKernel=HostKernel,
    )
    monkeypatch.setattr(_quantile_kernels, "_USE_GPU", True)
    monkeypatch.setattr(_quantile_kernels, "xp", backend)
    _quantile_kernels._gpu_kernel.cache_clear()
    yield
    _quantile_kernels._gpu_kernel.cache_clear()


def _evaluate(function, *args):
    """Evaluate a kernel on backend arrays and return the result on the host."""
    return asnumpy(function(*(xp.asarray(np.asarray(arg, dtype=float)) for arg in args)))


def _shapes(rng, low, high, size):
    return 10 ** rng.uniform(np.log10(low), np.log10(high), size)


@pytest.mark.parametrize(
    "function, references",
    [
        (betaincinv, BETA_REFERENCES),
        (gammaincinv, GAMMA_REFERENCES),
        (gammainccinv, COMPLEMENTARY_GAMMA_REFERENCES),
    ],
)
def test_kernels_match_certified_references(function, references):
    """All parameters are evaluated in one call, as they are for stochastic parameters."""
    *args, expected = np.array(references).T
    # Rounding errors, including that of the probability, are magnified by 1 / shape for small shapes.
    smallest_shape = np.min(args[:-1], axis=0)
    error = np.abs(_evaluate(function, *args) / expected - 1)
    assert np.all(error <= 2e-13 / np.minimum(smallest_shape, 1))


def test_kernels_match_scipy_for_varying_parameters():
    """SciPy's independent implementation is accurate over this range of shapes and probabilities."""
    rng = np.random.default_rng(2024)
    n = 20_000
    a, b, p = _shapes(rng, 0.1, 1000, n), _shapes(rng, 0.1, 1000, n), rng.random(n)
    np.testing.assert_allclose(_evaluate(betaincinv, a, b, p), special.betaincinv(a, b, p), rtol=1e-12)
    np.testing.assert_allclose(_evaluate(gammaincinv, a, p), special.gammaincinv(a, p), rtol=1e-12)
    np.testing.assert_allclose(_evaluate(gammainccinv, a, p), special.gammainccinv(a, p), rtol=1e-12)


def test_kernels_are_finite_and_ordered_over_extreme_parameters():
    """No combination of shapes and probabilities may fail or reverse the order of two quantiles."""
    rng = np.random.default_rng(2025)
    n = 50_000
    a, b = _shapes(rng, 1e-10, 1e13, n), _shapes(rng, 1e-10, 1e13, n)
    tail = 10.0 ** -rng.uniform(0, 300, n)
    low = np.where(rng.random(n) < 0.5, rng.random(n), tail)
    high = low + (1 - low) * rng.uniform(0.01, 1, n)
    for function, args in ((betaincinv, (a, b)), (gammaincinv, (a,))):
        below, above = _evaluate(function, *args, low), _evaluate(function, *args, high)
        assert np.all(np.isfinite(below) & (below >= 0))
        assert np.all(np.isfinite(above[high < 1]))
        assert np.all(above >= below)
    assert np.all(_evaluate(betaincinv, a, b, high) <= 1)


def test_methods_for_moderate_and_large_shapes_agree():
    """The continued fraction and the quadrature are independent, and meet at a shape of 500."""
    below, above = 500.0, np.nextafter(500.0, 501.0)
    p = np.concatenate([np.linspace(0.001, 0.999, 999), 10.0 ** -np.arange(5, 300, 7), 1 - 10.0 ** -np.arange(4, 15)])
    for other in (600.0, 1e5, 1e9):
        for args in ((below, other), (other, below)):
            shifted = tuple(above if arg == below else arg for arg in args)
            np.testing.assert_allclose(_evaluate(betaincinv, *args, p), _evaluate(betaincinv, *shifted, p), rtol=2e-14)
    np.testing.assert_allclose(_evaluate(gammaincinv, below, p), _evaluate(gammaincinv, above, p), rtol=2e-14)
    np.testing.assert_allclose(_evaluate(gammainccinv, below, p), _evaluate(gammainccinv, above, p), rtol=2e-14)


def test_kernels_follow_scipy_at_boundaries_and_for_invalid_arguments():
    shapes = np.array([-1.0, 0.0, 2.5, 800.0, np.inf, np.nan])
    probabilities = np.array([-0.1, 0.0, 0.5, 1.0, 1.1, np.nan])
    a, b, p = (grid.ravel() for grid in np.meshgrid(shapes, shapes, probabilities))
    np.testing.assert_allclose(_evaluate(betaincinv, a, b, p), special.betaincinv(a, b, p), rtol=1e-13)
    a, p = (grid.ravel() for grid in np.meshgrid(shapes, probabilities))
    np.testing.assert_allclose(_evaluate(gammaincinv, a, p), special.gammaincinv(a, p), rtol=1e-13)
    np.testing.assert_allclose(_evaluate(gammainccinv, a, p), special.gammainccinv(a, p), rtol=1e-13)


def test_kernels_broadcast_and_convert_types_like_scipy():
    a = np.array([[0.5], [2.0], [700.0]])
    p = np.linspace(0.1, 0.9, 5)
    result = betaincinv(xp.asarray(a), 3.0, xp.asarray(p))
    assert isinstance(result, xp.ndarray)
    assert result.dtype == np.float64
    np.testing.assert_allclose(asnumpy(result), special.betaincinv(a, 3.0, p), rtol=1e-13)

    integers = gammaincinv(xp.asarray(np.array([1, 2, 3])), 0.3)
    assert integers.dtype == np.float64
    np.testing.assert_allclose(asnumpy(integers), special.gammaincinv([1.0, 2.0, 3.0], 0.3), rtol=1e-13)

    single = gammainccinv(xp.asarray(np.array([1.5, 4.0], dtype=np.float32)), xp.asarray(np.float32([0.2, 0.7])))
    assert single.dtype == np.float32
    np.testing.assert_allclose(asnumpy(single), special.gammainccinv([1.5, 4.0], np.float32([0.2, 0.7])), rtol=1e-6)

    assert float(betaincinv(2.0, 5.0, 0.7)) == pytest.approx(0.36035769038002025, rel=1e-14)
    assert gammaincinv(xp.asarray(np.empty(0)), 0.5).shape == (0,)


def test_beta_quantiles_that_underflow_stay_positive():
    """Callers divide by the quantile, so like SciPy the kernel returns the smallest normal number."""
    smallest = np.finfo(float).tiny
    np.testing.assert_array_equal(_evaluate(betaincinv, [0.3, 0.05], [2000.0, 0.5], [1e-310, 1e-20]), smallest)


@pytest.mark.parametrize("dof", [0.5, 1.5, 4.0])
def test_student_t_scores_stay_finite_at_the_smallest_probability(dof):
    """Pair copulas clip a probability of zero to this value and then need a finite score."""
    score = asnumpy(_student_t_ppf_from_beta(xp.asarray(np.array([np.finfo(float).tiny])), dof))
    assert np.all(np.isfinite(score) & (score < 0))

    # As the given variable tends to minus infinity the conditional distribution has this limit.
    rho = 0.5
    limit = stats.t.cdf(rho * np.sqrt((dof + 1) / (1 - rho**2)), dof + 1)
    copula = PairCopula.StudentsT(rho, dof)
    conditional = copula._conditional(xp.asarray(np.array([0.3])), xp.asarray(np.array([0.0])), first=True)
    np.testing.assert_allclose(asnumpy(conditional), limit, rtol=1e-9)


@pytest.mark.parametrize(
    "distribution, expected",
    [
        (Beta(2.0, 5.0), stats.beta(2, 5)),
        (Gamma(2.0, 3.0), stats.gamma(2, scale=3)),
        (InverseGamma(3.0, 2.0), stats.invgamma(3, scale=2)),
        (StudentsT(4.0, 1.0, 2.0), stats.t(4, 1, 2)),
        (TransformedGamma(2.0, 1.0, 1.5), stats.gengamma(2, 1.5)),
        (InverseTransformedGamma(3.0, 1.0, 1.5), stats.gengamma(3, -1.5)),
    ],
)
def test_fixed_distributions_give_scalar_quantiles(distribution, expected):
    """No operand is an array here, which CuPy's elementwise kernels do not accept."""
    quantile = distribution.invcdf(0.995)
    assert isinstance(quantile, float)
    # SciPy 1.15, the last release for Python 3.10, gives the t quantile only to about 1e-11.
    assert quantile == pytest.approx(expected.ppf(0.995), rel=1e-10)


@pytest.mark.parametrize("family", ["beta", "gamma", "inverse_gamma", "generalized_beta_prime", "students_t"])
def test_distributions_with_stochastic_parameters_stay_aligned_and_coupled(family):
    """Each simulation inverts its own distribution, and keeps its dependence on the parameters."""
    rng = np.random.default_rng(2026)
    n = 2000
    first, second = _shapes(rng, 0.3, 2000, n), _shapes(rng, 0.3, 2000, n)
    u = rng.uniform(0.001, 0.999, n)
    parameters = [StochasticScalar(xp.asarray(values)) for values in (first, second)]
    probability = StochasticScalar(xp.asarray(u))
    if family == "beta":
        result = Beta(*parameters).invcdf(probability)
        expected = special.betaincinv(first, second, u)
    elif family == "gamma":
        result = Gamma(*parameters).invcdf(probability)
        expected = special.gammaincinv(first, u) * second
    elif family == "inverse_gamma":
        result = InverseGamma(*parameters).invcdf(probability)
        expected = second / special.gammainccinv(first, u)
    elif family == "generalized_beta_prime":
        result = GeneralizedBetaPrime(1.5, 100.0, *parameters).invcdf(probability)
        # B has the same distribution as 1 - B' with its shapes exchanged, which avoids cancellation.
        odds = special.betaincinv(first, second, u) / special.betaincinv(second, first, 1 - u)
        expected = 100.0 * odds ** (1 / 1.5)
    else:
        result = StudentsT(parameters[0], parameters[1], 1.0).invcdf(probability)
        expected = second + special.stdtrit(first, u)

    assert isinstance(result, StochasticScalar)
    assert isinstance(result.values, xp.ndarray)
    assert result.coupled_variable_group is parameters[0].coupled_variable_group
    assert result.coupled_variable_group is probability.coupled_variable_group
    np.testing.assert_allclose(asnumpy(result.values), expected, rtol=1e-9)


@pytest.mark.skipif(find_compiler() is None, reason="Counting evaluations requires a C++ compiler")
@pytest.mark.parametrize("name, parameters", [("betaincinv", "abp"), ("gammaincinv", "ap"), ("gammainccinv", "ap")])
@pytest.mark.parametrize("low, high", [(0.1, 500), (500, 1e9)])
def test_one_evaluation_in_double_precision_is_normally_enough(name, parameters, low, high):
    """The speed of the kernels rests on this, and the accuracy tests do not notice a worse search."""
    start = "        // This close to zero the power law is exact"
    source = _quantile_kernels._KERNEL_SOURCE
    assert source.count(start) == 1
    count = HostKernel(
        ", ".join(f"float64 {parameter}" for parameter in parameters),
        "float64 x",
        f"pal_count = 0; pal_{name}({', '.join(parameters)}); x = pal_count;",
        preamble="static int pal_count;\n" + source.replace(start, "        pal_count++;\n" + start),
    )
    rng = np.random.default_rng(2027)
    n = 5000
    shapes = [_shapes(rng, low, high, n) for _ in parameters[1:]]
    assert np.mean(count(*shapes, rng.random(n))) < 1.01
    assert np.max(count(*shapes, 10.0 ** -rng.uniform(0, 100, n))) <= 2
