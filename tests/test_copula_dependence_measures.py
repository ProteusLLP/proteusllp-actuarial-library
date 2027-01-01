"""Dependence measures, CDFs and parameter conversions of copulas.

The measures are checked against independent routes wherever possible: Kendall's
tau and Spearman's rho are recomputed from the copula's CDF, the tail
dependence coefficients are the limits of the CDF, and closed forms are
compared with their textbook formulas written out in plain NumPy.
"""

import functools
import itertools
import math

import numpy as np
import pytest
import scipy.integrate
import scipy.special
import scipy.stats

from pal import config, copulas
from pal._maths import create_random_generator, xp
from pal.copulas import (
    ClaytonCopula,
    ExtremalTCopula,
    FrankCopula,
    GalambosCopula,
    GaussianCopula,
    GumbelCopula,
    HuslerReissCopula,
    JoeCopula,
    MM1Copula,
    PairCopula,
    PlackettCopula,
    StudentsTCopula,
    VineCopula,
)
from pal.copulas._measures import PairSpec, pair_measure
from pal.copulas.extreme_value import _conditional_probability
from tests._assertions import assert_allclose, host_values
from tests._reference_cache import reference_value


@pytest.fixture(autouse=True)
def _reset_config_rng() -> None:
    """Reset PAL's global RNG so Monte Carlo checks do not depend on test order."""
    config.rng = create_random_generator(config.seed)


def _corr(rho: float) -> list[list[float]]:
    return [[1.0, rho], [rho, 1.0]]


# One bivariate copula of every family, with the expected sign of its dependence.
BIVARIATE = {
    "clayton": lambda: ClaytonCopula(2.0, 2),
    "gumbel": lambda: GumbelCopula(1.8, 2),
    "frank": lambda: FrankCopula(4.0, 2),
    "frank_negative": lambda: FrankCopula(-3.0, 2),
    "joe": lambda: JoeCopula(2.5, 2),
    "galambos": lambda: GalambosCopula(1.2, 2),
    "husler_reiss": lambda: HuslerReissCopula([[0, 0.9], [0.9, 0]]),
    "extremal_t": lambda: ExtremalTCopula(np.array(_corr(0.5)), 3.0),
    "plackett": lambda: PlackettCopula(5.0),
    "plackett_negative": lambda: PlackettCopula(0.2),
    "gaussian": lambda: GaussianCopula(_corr(0.6)),
    "gaussian_negative": lambda: GaussianCopula(_corr(-0.7)),
    "students_t": lambda: StudentsTCopula(_corr(0.5), 4.0),
    "mm1": lambda: MM1Copula([[1, 1.5], [1.5, 1]], 1.3),
}
bivariate = pytest.mark.parametrize("factory", BIVARIATE.values(), ids=BIVARIATE.keys())


def _sample(copula: copulas.Copula, n: int) -> np.ndarray:
    uniforms = copula.generate(n)
    return np.column_stack([host_values(uniforms[i]) for i in range(copula.dimension)])


# ---------------------------------------------------------------------------
# Measures against independent routes
# ---------------------------------------------------------------------------


@bivariate
def test_kendall_tau_equals_four_expected_cdf_minus_one(factory):
    """Kendall's tau is 4 E[C(U, V)] - 1, which uses only the CDF and simulation."""
    copula = factory()
    estimate = 4 * np.mean(host_values(copula.cdf(_sample(copula, 100_000)))) - 1
    assert copula.kendall_tau() == pytest.approx(estimate, abs=0.01)


@bivariate
def test_spearman_rho_equals_twelve_integral_of_cdf_minus_three(factory):
    """Spearman's rho is 12 times the integral of C over the unit square, minus 3."""
    copula = factory()
    midpoints = (np.arange(300) + 0.5) / 300
    grid = np.array(list(itertools.product(midpoints, midpoints)))
    estimate = 12 * np.mean(host_values(copula.cdf(grid))) - 3
    assert copula.spearman_rho() == pytest.approx(estimate, abs=3e-3)


@bivariate
def test_blomqvist_beta_is_four_c_half_half_minus_one(factory):
    copula = factory()
    assert copula.blomqvist_beta() == pytest.approx(4 * copula.cdf([0.5, 0.5]) - 1, abs=1e-9)


@bivariate
def test_tail_dependence_is_the_limit_of_the_cdf(factory):
    """The coefficients are limits of C(q, q) / q and of the survival probability."""
    copula = factory()
    lower_probability = 1e-12
    lower = copula.cdf([lower_probability, lower_probability]) / lower_probability
    upper_gap = 1e-7
    upper = (copula.cdf([1 - upper_gap, 1 - upper_gap]) - 1 + 2 * upper_gap) / upper_gap
    # Without tail dependence the finite-level ratio still falls only slowly,
    # as a small power of the probability, and is merely small.
    for coefficient, limit in ((copula.lower_tail_dependence(), lower), (copula.upper_tail_dependence(), upper)):
        assert coefficient == pytest.approx(limit, abs=5e-3 if coefficient > 0 else 2e-2)


@bivariate
# The rank estimates' standard errors are about 0.002 here, so the 0.01 tolerance is about 5 sigma on any stream.
@pytest.mark.parametrize("sample_size", [250_000])
def test_rank_correlations_match_simulation(factory, sample_size):
    copula = factory()
    samples = _sample(copula, sample_size)
    assert copula.kendall_tau() == pytest.approx(scipy.stats.kendalltau(*samples.T).statistic, abs=0.01)
    assert copula.spearman_rho() == pytest.approx(scipy.stats.spearmanr(*samples.T).statistic, abs=0.01)
    beta = np.mean(np.sign(samples[:, 0] - 0.5) * np.sign(samples[:, 1] - 0.5))
    assert copula.blomqvist_beta() == pytest.approx(beta, abs=0.01)


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


def test_clayton_gumbel_gaussian_closed_forms():
    assert ClaytonCopula(3.0, 2).kendall_tau() == pytest.approx(3 / 5)
    assert ClaytonCopula(3.0, 2).lower_tail_dependence() == pytest.approx(2 ** (-1 / 3))
    assert ClaytonCopula(3.0, 2).upper_tail_dependence() == 0
    assert ClaytonCopula(3.0, 2).blomqvist_beta() == pytest.approx(4 * (2**4 - 1) ** (-1 / 3) - 1)
    assert GumbelCopula(2.5, 2).kendall_tau() == pytest.approx(1 - 1 / 2.5)
    assert GumbelCopula(2.5, 2).upper_tail_dependence() == pytest.approx(2 - 2 ** (1 / 2.5))
    assert GumbelCopula(2.5, 2).blomqvist_beta() == pytest.approx(2 ** (2 - 2 ** (1 / 2.5)) - 1)
    gaussian = GaussianCopula(_corr(0.6))
    assert gaussian.kendall_tau() == pytest.approx(2 / math.pi * math.asin(0.6))
    assert gaussian.spearman_rho() == pytest.approx(6 / math.pi * math.asin(0.3))
    assert gaussian.blomqvist_beta() == pytest.approx(2 / math.pi * math.asin(0.6))
    assert gaussian.upper_tail_dependence() == 0
    assert pair_measure("upper_tail_dependence", PairSpec("gaussian", 1.0)) == 1


@pytest.mark.parametrize("theta", [1.5, 2.0, 2.5, 5.0, 12.0])
def test_joe_kendall_tau_matches_its_series(theta):
    """Kendall's tau of Joe's copula is 1 - 4 sum 1 / (k (theta k + 2)(theta (k - 1) + 2))."""
    k = np.arange(1, 4_000_000, dtype=float)
    series = 1 - 4 * np.sum(1 / (k * (theta * k + 2) * (theta * (k - 1) + 2)))
    series += 4 / (2 * theta**2 * 4_000_000**2)
    assert JoeCopula(theta, 2).kendall_tau() == pytest.approx(series, abs=1e-12)


@pytest.mark.parametrize("theta", [0.005, 0.5, 4.0, 40.0])
def test_frank_measures_match_debye_integrals(theta):
    """Kendall's tau and Spearman's rho of Frank's copula in terms of Debye functions."""
    d1 = scipy.integrate.quad(lambda x: x / np.expm1(x), 0, theta)[0] / theta
    d2 = 2 * scipy.integrate.quad(lambda x: x * x / np.expm1(x), 0, theta)[0] / theta**2
    copula = FrankCopula(theta, 2)
    assert copula.kendall_tau() == pytest.approx(1 - 4 / theta * (1 - d1), rel=1e-9)
    assert copula.spearman_rho() == pytest.approx(1 - 12 / theta * (d1 - d2), rel=1e-9)
    assert FrankCopula(-theta, 2).kendall_tau() == pytest.approx(-copula.kendall_tau())
    assert FrankCopula(-theta, 2).spearman_rho() == pytest.approx(-copula.spearman_rho())


def test_frank_measures_vanish_at_independence_and_are_continuous_near_it():
    assert FrankCopula(0.0, 2).kendall_tau() == 0
    assert FrankCopula(1e-3, 2).kendall_tau() == pytest.approx(1e-3 / 9, rel=1e-5)
    assert FrankCopula(0.0099999, 2).spearman_rho() == pytest.approx(FrankCopula(0.0100001, 2).spearman_rho(), rel=1e-4)


@pytest.mark.parametrize("delta", [0.1, 0.5, 0.999, 1.001, 2.0, 30.0])
def test_plackett_spearman_rho_and_blomqvist_beta_closed_forms(delta):
    copula = PlackettCopula(delta)
    expected_rho = (delta + 1) / (delta - 1) - 2 * delta * math.log(delta) / (delta - 1) ** 2
    assert copula.spearman_rho() == pytest.approx(expected_rho, abs=1e-6)
    assert copula.blomqvist_beta() == pytest.approx((math.sqrt(delta) - 1) / (math.sqrt(delta) + 1))
    assert PlackettCopula(1 / delta).kendall_tau() == pytest.approx(-copula.kendall_tau())


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (1.000001, 2.222221111e-7),
        (1.01, 0.0022111817150071156),
        (1.2, 0.040497947296550096),
        (2.0, 0.15304849863518855),
        (5.0, 0.3454998686389342),
        (50.0, 0.7149860198134612),
        (500.0, 0.8970564772953491),
        (1000.0, 0.9257569247896564),
    ],
)
def test_plackett_kendall_tau_matches_double_quadrature_reference(delta, expected):
    """Compare the reduced integral against the original two-dimensional SciPy integral."""
    assert PlackettCopula(delta).kendall_tau() == pytest.approx(expected, rel=1e-9, abs=2e-14)
    assert PlackettCopula(1 / delta).kendall_tau() == pytest.approx(-expected, rel=1e-9, abs=2e-14)


def test_plackett_kendall_tau_near_independence_and_perfect_dependence():
    assert PlackettCopula(1.0).kendall_tau() == 0
    for delta in (1 - 1e-12, 1 + 1e-12):
        assert PlackettCopula(delta).kendall_tau() == pytest.approx(2 * math.log(delta) / 9, rel=1e-10, abs=0)
    assert PlackettCopula(1e20).kendall_tau() == pytest.approx(0.9999999997532599, abs=2e-14)
    assert PlackettCopula(1e-100).kendall_tau() == -1
    assert PlackettCopula(1e100).kendall_tau() == 1


def test_plackett_spearman_series_agrees_with_closed_form_at_the_switch():
    assert PlackettCopula(1.0099999).spearman_rho() == pytest.approx(PlackettCopula(1.0100001).spearman_rho(), abs=1e-6)
    assert PlackettCopula(1.0).spearman_rho() == 0


def test_extreme_value_tail_dependence_closed_forms():
    assert GalambosCopula(1.2, 2).upper_tail_dependence() == pytest.approx(2 ** (-1 / 1.2))
    husler_reiss = HuslerReissCopula([[0, 0.9], [0.9, 0]])
    assert husler_reiss.upper_tail_dependence() == pytest.approx(2 * (1 - scipy.stats.norm.cdf(0.9)))
    assert_allclose(husler_reiss.upper_tail_dependence_matrix(), husler_reiss.tail_dependence_matrix, atol=1e-12)
    nu, rho = 3.0, 0.5
    expected = 2 * scipy.stats.t.cdf(-math.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1)
    assert ExtremalTCopula(np.array(_corr(rho)), nu).upper_tail_dependence() == pytest.approx(expected)
    assert StudentsTCopula(_corr(rho), nu).upper_tail_dependence() == pytest.approx(expected)
    assert StudentsTCopula(_corr(rho), nu).lower_tail_dependence() == pytest.approx(expected)
    assert ExtremalTCopula(np.array(_corr(rho)), nu).lower_tail_dependence() == 0


def test_extreme_value_blomqvist_beta_is_two_to_the_tail_dependence_minus_one():
    for copula in (GumbelCopula(1.7, 2), GalambosCopula(0.9, 2), ExtremalTCopula(np.array(_corr(0.3)), 2.0)):
        assert copula.blomqvist_beta() == pytest.approx(2 ** copula.upper_tail_dependence() - 1)


@pytest.mark.parametrize("theta", [1.2, 3.0, 8.0])
def test_extreme_value_pickands_integrals_reproduce_the_gumbel_copula(theta):
    """MM1 with theta = 1 is a Gumbel copula, whose rank correlations are known."""
    copula = MM1Copula([[1, theta], [theta, 1]], 1.0)
    assert copula.kendall_tau() == pytest.approx(1 - 1 / theta, abs=1e-10)
    assert copula.spearman_rho() == pytest.approx(GumbelCopula(theta, 2).spearman_rho(), abs=1e-10)


def test_mm1_pairwise_tail_dependence_follows_its_documented_formula():
    deltas = [[1, 1.5, 1.2, 2.0], [1.5, 1, 1.8, 1.1], [1.2, 1.8, 1, 3.0], [2.0, 1.1, 3.0, 1]]
    theta, d = 1.3, 4
    copula = MM1Copula(deltas, theta)
    matrix = copula.upper_tail_dependence_matrix()
    for i in range(d):
        for j in range(d):
            if i != j:
                expected = 2 - (2 ** (1 / deltas[i][j]) / (d - 1) + 2 * (d - 2) / (d - 1)) ** (1 / theta)
                assert matrix[i, j] == pytest.approx(expected)
    assert copula.upper_tail_dependence(0, 2) == pytest.approx(matrix[0, 2])


def test_mm1_pairwise_rank_correlations_match_simulation():
    deltas = [[1, 1.5, 1.2], [1.5, 1, 1.8], [1.2, 1.8, 1]]
    copula = MM1Copula(deltas, 1.3)
    samples = _sample(copula, 100_000)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert copula.kendall_tau(i, j) == pytest.approx(
            scipy.stats.kendalltau(samples[:, i], samples[:, j]).statistic, abs=0.01
        )
        assert copula.spearman_rho(i, j) == pytest.approx(
            scipy.stats.spearmanr(samples[:, i], samples[:, j]).statistic, abs=0.01
        )


def test_students_t_spearman_rho_tends_to_the_gaussian_value_for_large_dof():
    assert StudentsTCopula(_corr(0.5), 1e6).spearman_rho() == pytest.approx(6 / math.pi * math.asin(0.25), abs=1e-4)


def test_independence_parameters_give_zero_dependence():
    for copula in (
        ClaytonCopula(0.0, 2),
        FrankCopula(0.0, 2),
        GumbelCopula(1.0, 2),
        JoeCopula(1.0, 2),
        PlackettCopula(1.0),
    ):
        assert copula.kendall_tau() == pytest.approx(0, abs=1e-12)
        assert copula.spearman_rho() == pytest.approx(0, abs=1e-12)
        assert copula.blomqvist_beta() == pytest.approx(0, abs=1e-12)
        assert copula.lower_tail_dependence() == 0 and copula.upper_tail_dependence() == 0


def test_comonotone_limits_of_extreme_value_matrices():
    """A zero Hüsler-Reiss lambda or a unit extremal-t correlation is comonotonicity."""
    pair = PairCopula("husler_reiss", 1e-9)
    assert pair.kendall_tau() == pytest.approx(1, abs=1e-5)
    comonotone = ExtremalTCopula(np.array(_corr(1.0)), 2.0)
    assert comonotone.kendall_tau() == 1 and comonotone.upper_tail_dependence() == 1
    assert ExtremalTCopula(np.array(_corr(-1.0)), 2.0).kendall_tau() == 0


# ---------------------------------------------------------------------------
# Matrices and pair selection
# ---------------------------------------------------------------------------


def test_matrix_methods_for_gaussian_copula():
    correlation = np.array([[1, 0.6, 0.2], [0.6, 1, -0.4], [0.2, -0.4, 1]])
    copula = GaussianCopula(correlation)
    tau = copula.kendall_tau_matrix()
    assert_allclose(tau, 2 / math.pi * np.arcsin(correlation), atol=1e-12)
    assert_allclose(copula.blomqvist_beta_matrix(), tau, atol=1e-12)
    assert_allclose(copula.spearman_rho_matrix(), 6 / math.pi * np.arcsin(correlation / 2), atol=1e-12)
    assert_allclose(copula.upper_tail_dependence_matrix(), np.eye(3))
    assert_allclose(copula.lower_tail_dependence_matrix(), np.eye(3))
    assert copula.kendall_tau(2, 1) == tau[1, 2]


def test_matrix_methods_for_exchangeable_copula_have_one_off_diagonal_value():
    matrix = ClaytonCopula(2.0, 4).kendall_tau_matrix()
    assert matrix.shape == (4, 4)
    assert_allclose(matrix[~np.eye(4, dtype=bool)], 0.5)
    np.testing.assert_array_equal(np.diag(matrix), 1)


def test_pairwise_methods_need_no_dimension_but_matrices_do():
    copula = ClaytonCopula(2.0)
    assert copula.kendall_tau() == pytest.approx(0.5)
    with pytest.raises(ValueError, match="dimension"):
        copula.kendall_tau_matrix()


@pytest.mark.parametrize("pair", [(0, 0), (0, 2), (-1, 1)])
def test_pair_indices_are_validated(pair):
    with pytest.raises(ValueError):
        GaussianCopula(_corr(0.5)).kendall_tau(*pair)


def test_copulas_without_measures_say_so():
    vine = VineCopula([[PairCopula.Gaussian(0.4)]], structure="c")
    with pytest.raises(NotImplementedError):
        vine.kendall_tau()
    with pytest.raises(NotImplementedError):
        vine.cdf([0.5, 0.5])


# ---------------------------------------------------------------------------
# Conversions between parameters and measures
# ---------------------------------------------------------------------------

SINGLE_PARAMETER = {
    "clayton": ClaytonCopula,
    "gumbel": GumbelCopula,
    "frank": FrankCopula,
    "joe": JoeCopula,
    "galambos": GalambosCopula,
    "plackett": PlackettCopula,
}


@pytest.mark.parametrize("name", SINGLE_PARAMETER)
@pytest.mark.parametrize("value", [0.15, 0.5, 0.85])
def test_single_parameter_constructors_round_trip(name, value):
    cls = SINGLE_PARAMETER[name]
    assert cls.from_kendall_tau(value).kendall_tau() == pytest.approx(value, abs=1e-9)
    assert cls.from_spearman_rho(value).spearman_rho() == pytest.approx(value, abs=1e-8)
    assert cls.from_blomqvist_beta(value).blomqvist_beta() == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize("name", ["frank", "plackett"])
@pytest.mark.parametrize("value", [-0.7, -0.2])
def test_families_with_negative_dependence_round_trip_negative_values(name, value):
    cls = SINGLE_PARAMETER[name]
    assert cls.from_kendall_tau(value).kendall_tau() == pytest.approx(value, abs=1e-9)
    assert cls.from_spearman_rho(value).spearman_rho() == pytest.approx(value, abs=1e-8)
    assert cls.from_blomqvist_beta(value).blomqvist_beta() == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize(
    ("cls", "value", "tail"),
    [
        (ClaytonCopula, 0.4, "lower"),
        (GumbelCopula, 0.4, "upper"),
        (JoeCopula, 0.4, "upper"),
        (GalambosCopula, 0.4, "upper"),
    ],
)
def test_from_tail_dependence_round_trips(cls, value, tail):
    copula = cls.from_tail_dependence(value)
    assert getattr(copula, f"{tail}_tail_dependence")() == pytest.approx(value, abs=1e-12)


def test_closed_form_parameter_values():
    assert ClaytonCopula.from_kendall_tau(0.5).theta == pytest.approx(2.0)
    assert GumbelCopula.from_kendall_tau(0.5).theta == pytest.approx(2.0)
    assert ClaytonCopula.from_tail_dependence(0.5).theta == pytest.approx(1.0)
    assert GumbelCopula.from_tail_dependence(2 - math.sqrt(2)).theta == pytest.approx(2.0)
    assert PlackettCopula.from_blomqvist_beta(1 / 3).delta == pytest.approx(4.0)
    assert ClaytonCopula.from_kendall_tau(0.0).theta == 0
    assert GumbelCopula.from_spearman_rho(0.0).theta == 1
    assert FrankCopula.from_kendall_tau(0.0).theta == 0


def test_constructors_pass_the_dimension_on():
    assert ClaytonCopula.from_kendall_tau(0.3, dimension=5).dimension == 5
    assert GumbelCopula.from_tail_dependence(0.3, dimension=3).dimension == 3
    assert PlackettCopula.from_kendall_tau(0.3, dimension=2).dimension == 2


def test_constructor_errors():
    with pytest.raises(ValueError, match="negative"):
        ClaytonCopula.from_kendall_tau(-0.2)
    with pytest.raises(ValueError, match="negative"):
        GumbelCopula.from_spearman_rho(-0.2)
    with pytest.raises(ValueError, match="cannot be attained"):
        FrankCopula.from_kendall_tau(0.999)
    with pytest.raises(ValueError, match="cannot be attained"):
        GumbelCopula.from_kendall_tau(1.0)
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        ClaytonCopula.from_kendall_tau(1.5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ClaytonCopula.from_tail_dependence(-0.1)
    with pytest.raises(ValueError, match="only defined for two variables"):
        FrankCopula.from_kendall_tau(-0.3, dimension=3)
    with pytest.raises(ValueError, match="bivariate"):
        PlackettCopula.from_kendall_tau(0.3, dimension=3)
    with pytest.raises(NotImplementedError, match="no tail dependence"):
        FrankCopula.from_tail_dependence(0.3)
    with pytest.raises(NotImplementedError, match="no tail dependence"):
        PlackettCopula.from_tail_dependence(0.3)


def test_gaussian_constructors_from_rank_correlations():
    tau = np.array([[1, 0.4, 0.2], [0.4, 1, 0.3], [0.2, 0.3, 1]])
    copula = GaussianCopula.from_kendall_tau_matrix(tau)
    assert_allclose(copula.correlation_matrix, np.sin(math.pi * tau / 2), atol=1e-12)
    assert_allclose(copula.kendall_tau_matrix(), tau, atol=1e-12)
    spearman = GaussianCopula.from_spearman_rho_matrix(tau)
    assert_allclose(spearman.spearman_rho_matrix(), tau, atol=1e-12)


def test_rank_correlation_constructors_repair_matrices_that_are_not_valid():
    invalid = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    with pytest.warns(UserWarning):
        copula = GaussianCopula.from_kendall_tau_matrix(invalid)
    assert copula.was_repaired
    with pytest.raises(ValueError):
        GaussianCopula.from_kendall_tau_matrix(invalid, repair="none")


def test_matrix_constructors_validate_their_input():
    with pytest.raises(ValueError, match="symmetric"):
        GaussianCopula.from_kendall_tau_matrix([[1, 0.3], [0.1, 1]])
    with pytest.raises(ValueError, match="square"):
        GaussianCopula.from_kendall_tau_matrix([[1, 0.3, 0.1], [0.3, 1, 0.2]])


def test_students_t_constructors():
    tau = np.array([[1, 0.4], [0.4, 1]])
    copula = StudentsTCopula.from_kendall_tau_matrix(tau, 5.0)
    assert copula.dof == 5.0
    assert_allclose(copula.kendall_tau_matrix(), tau, atol=1e-12)
    tail = np.array([[1, 0.25, 0.1], [0.25, 1, 0.3], [0.1, 0.3, 1]])
    from_tail = StudentsTCopula.from_tail_dependence_matrix(tail, 4.0)
    assert_allclose(from_tail.upper_tail_dependence_matrix(), tail, atol=1e-9)
    assert_allclose(from_tail.lower_tail_dependence_matrix(), tail, atol=1e-9)


def test_extreme_value_matrix_constructors():
    tau = np.array([[1, 0.4, 0.2], [0.4, 1, 0.3], [0.2, 0.3, 1]])
    husler_reiss = HuslerReissCopula.from_kendall_tau_matrix(tau)
    assert husler_reiss.is_adjusted == (not np.allclose(husler_reiss.kendall_tau_matrix(), tau))
    assert_allclose(husler_reiss.kendall_tau_matrix()[0, 1], tau[0, 1], atol=0.05)
    extremal = ExtremalTCopula.from_kendall_tau_matrix(tau, nu=3.0)
    assert extremal.nu == 3.0
    assert_allclose(extremal.kendall_tau_matrix(), tau, atol=1e-9)
    two = HuslerReissCopula.from_kendall_tau_matrix(np.array([[1, 0.4], [0.4, 1]]))
    assert two.kendall_tau() == pytest.approx(0.4, abs=1e-9)
    with pytest.raises(ValueError, match="negative"):
        HuslerReissCopula.from_kendall_tau_matrix(np.array([[1, -0.4], [-0.4, 1]]))


def test_pair_copula_from_kendall_tau_and_rotations():
    assert PairCopula.from_kendall_tau("clayton", 0.5).parameter == pytest.approx(2.0)
    rotated = PairCopula.from_kendall_tau("gumbel", -0.5, rotation=90)
    assert rotated.parameter == pytest.approx(2.0)
    assert rotated.kendall_tau() == pytest.approx(-0.5)
    assert PairCopula.from_kendall_tau("students_t", 0.3, parameter2=4.0).parameter2 == 4.0
    assert PairCopula.from_kendall_tau("independence", 0.0) == PairCopula.Independence()
    with pytest.raises(ValueError):
        PairCopula.from_kendall_tau("independence", 0.2)
    with pytest.raises(ValueError):
        PairCopula.from_kendall_tau("gumbel", -0.5)
    with pytest.raises(NotImplementedError):
        PairCopula.from_kendall_tau("mm1", 0.3, parameter2=1.5)


@pytest.mark.parametrize(
    ("pair", "tau", "lower", "upper"),
    [
        (PairCopula.Clayton(2.0), 0.5, 2 ** (-1 / 2), 0.0),
        (PairCopula.Clayton(2.0, rotation=180), 0.5, 0.0, 2 ** (-1 / 2)),
        (PairCopula.Clayton(2.0, rotation=90), -0.5, 0.0, 0.0),
        (PairCopula.Clayton(2.0, rotation=270), -0.5, 0.0, 0.0),
        (PairCopula.Gumbel(2.0, rotation=180), 0.5, 2 - math.sqrt(2), 0.0),
    ],
)
def test_pair_copula_measures_follow_rotations(pair, tau, lower, upper):
    assert pair.kendall_tau() == pytest.approx(tau)
    assert pair.lower_tail_dependence() == pytest.approx(lower)
    assert pair.upper_tail_dependence() == pytest.approx(upper)
    assert pair.spearman_rho() * tau > 0
    assert pair.blomqvist_beta() * tau > 0


# ---------------------------------------------------------------------------
# The CDF
# ---------------------------------------------------------------------------


def _clayton(u, theta):
    return (np.sum(u ** (-theta), axis=-1) - u.shape[-1] + 1) ** (-1 / theta)


def _gumbel(u, theta):
    return np.exp(-(np.sum((-np.log(u)) ** theta, axis=-1) ** (1 / theta)))


def _frank(u, theta):
    d = u.shape[-1]
    ratio = np.prod(np.expm1(-theta * u), axis=-1) / np.expm1(-theta) ** (d - 1)
    return -np.log1p(ratio) / theta


def _joe(u, theta):
    return 1 - (1 - np.prod(1 - (1 - u) ** theta, axis=-1)) ** (1 / theta)


def _galambos(u, theta):
    a = -np.log(u)
    total = np.zeros(u.shape[:-1])
    d = u.shape[-1]
    for size in range(1, d + 1):
        for subset in itertools.combinations(range(d), size):
            total += (-1) ** size * np.sum(a[..., list(subset)] ** (-theta), axis=-1) ** (-1 / theta)
    return np.exp(total)


def _plackett(u, delta):
    x, y = u[..., 0], u[..., 1]
    s = 1 + (x + y) * (delta - 1)
    return (s - np.sqrt(s * s - 4 * x * y * delta * (delta - 1))) / (2 * (delta - 1))


def _husler_reiss(u, lam):
    a, b = -np.log(u[..., 0]), -np.log(u[..., 1])
    ncdf = scipy.stats.norm.cdf
    return np.exp(-a * ncdf(lam + np.log(a / b) / (2 * lam)) - b * ncdf(lam + np.log(b / a) / (2 * lam)))


def _extremal_t(u, rho, nu):
    a, b = -np.log(u[..., 0]), -np.log(u[..., 1])
    scale = math.sqrt((nu + 1) / (1 - rho**2))
    tcdf = scipy.stats.t(nu + 1).cdf
    return np.exp(-a * tcdf(scale * ((a / b) ** (1 / nu) - rho)) - b * tcdf(scale * ((b / a) ** (1 / nu) - rho)))


def _mm1(u, deltas, theta):
    d = u.shape[-1]
    x = (-np.log(u)) ** theta / (d - 1)
    total = np.zeros(u.shape[:-1])
    for i in range(d):
        for j in range(i):
            total += (x[..., i] ** deltas[i][j] + x[..., j] ** deltas[i][j]) ** (1 / deltas[i][j])
    return np.exp(-(total ** (1 / theta)))


_POINTS = np.random.default_rng(3).uniform(0.02, 0.98, size=(40, 3))


@pytest.mark.parametrize("dimension", [2, 3])
def test_cdf_matches_textbook_formulas_for_multivariate_families(dimension):
    points = _POINTS[:, :dimension]
    cases = [
        (ClaytonCopula(2.3, dimension), _clayton(points, 2.3)),
        (GumbelCopula(1.9, dimension), _gumbel(points, 1.9)),
        (FrankCopula(3.5, dimension), _frank(points, 3.5)),
        (JoeCopula(2.2, dimension), _joe(points, 2.2)),
        (GalambosCopula(1.1, dimension), _galambos(points, 1.1)),
    ]
    for copula, expected in cases:
        assert_allclose(copula.cdf(points), expected, rtol=1e-10, atol=1e-14, err_msg=type(copula).__name__)


def test_cdf_matches_textbook_formulas_for_bivariate_families():
    points = _POINTS[:, :2]
    cases = [
        (FrankCopula(-3.0, 2), _frank(points, -3.0)),
        (PlackettCopula(5.0), _plackett(points, 5.0)),
        (PlackettCopula(0.2), _plackett(points, 0.2)),
        (HuslerReissCopula([[0, 0.9], [0.9, 0]]), _husler_reiss(points, 0.9)),
        (ExtremalTCopula(np.array(_corr(0.5)), 3.0), _extremal_t(points, 0.5, 3.0)),
        (MM1Copula([[1, 1.5], [1.5, 1]], 1.3), _mm1(points, [[1, 1.5], [1.5, 1]], 1.3)),
    ]
    for copula, expected in cases:
        assert_allclose(copula.cdf(points), expected, rtol=1e-9, atol=1e-13, err_msg=type(copula).__name__)


def test_cdf_matches_the_mm1_formula_in_three_dimensions():
    deltas = [[1, 1.5, 1.2], [1.5, 1, 1.8], [1.2, 1.8, 1]]
    assert_allclose(MM1Copula(deltas, 1.3).cdf(_POINTS), _mm1(_POINTS, deltas, 1.3), rtol=1e-10)


def test_cdf_of_elliptical_copulas_matches_scipy():
    points = _POINTS[:6, :2]
    for rho in (-0.8, -0.2, 0.0, 0.5, 0.95):
        scores = scipy.stats.norm.ppf(points)
        expected = scipy.stats.multivariate_normal.cdf(scores, mean=[0, 0], cov=_corr(rho), abseps=1e-12, releps=1e-12)
        assert_allclose(GaussianCopula(_corr(rho)).cdf(points), expected, atol=2e-6)
    for rho, dof in ((-0.6, 1.5), (0.3, 4.0), (0.9, 30.0)):
        scores = scipy.stats.t.ppf(points[:4], dof)
        expected = scipy.stats.multivariate_t(shape=_corr(rho), df=dof).cdf(scores, maxpts=300_000)
        assert_allclose(StudentsTCopula(_corr(rho), dof).cdf(points[:4]), expected, atol=5e-5)


def test_cdf_of_elliptical_copulas_in_three_dimensions_matches_scipy():
    correlation = np.array([[1, 0.5, 0.3], [0.5, 1, 0.4], [0.3, 0.4, 1]])
    points = _POINTS[:8]
    expected = reference_value(
        "elliptical-3d-gaussian",
        (points.tolist(), correlation.tolist()),
        lambda: scipy.stats.multivariate_normal.cdf(
            scipy.stats.norm.ppf(points), mean=np.zeros(3), cov=correlation, abseps=1e-9, releps=1e-9
        ).tolist(),
    )
    assert_allclose(GaussianCopula(correlation).cdf(points), expected, atol=1e-5)
    t_expected = reference_value(
        "elliptical-3d-student",
        (points.tolist(), correlation.tolist(), 5.0),
        lambda: (
            scipy.stats.multivariate_t(shape=correlation, df=5.0)
            .cdf(scipy.stats.t.ppf(points, 5.0), maxpts=500_000, random_state=123)
            .tolist()
        ),
    )
    assert_allclose(StudentsTCopula(correlation, 5.0).cdf(points), t_expected, atol=2e-5)


def test_bivariate_gaussian_cdf_keeps_relative_accuracy_in_the_joint_lower_tail():
    """At zero correlation the CDF is exactly the product of the margins."""
    u, v = 1e-12, 3e-15
    assert GaussianCopula(_corr(0.0)).cdf([u, v]) == pytest.approx(u * v, rel=1e-9)
    # With negative correlation the tail is far below the product of the margins.
    value = GaussianCopula(_corr(-0.5)).cdf([1e-8, 1e-9])
    assert 0 < value < 1e-17
    reference = scipy.stats.multivariate_normal.cdf(
        scipy.stats.norm.ppf([1e-8, 1e-9]), cov=_corr(-0.5), abseps=1e-30, releps=1e-8
    )
    assert value == pytest.approx(reference, rel=1e-4)


def test_clayton_cdf_is_evaluated_in_logarithms_for_strong_dependence():
    """(2 u^-theta - 1)^(-1/theta) overflows a double for u = 1e-10, theta = 50."""
    theta, u = 50.0, 1e-10
    expected = math.exp(-math.log(2 - u**theta) / theta + math.log(u))
    assert ClaytonCopula(theta, 2).cdf([u, u]) == pytest.approx(expected, rel=1e-9)
    assert ClaytonCopula(theta, 2).cdf([u, u]) > 0


def test_frank_cdf_is_exact_for_extreme_parameters():
    """At theta = 700 the copula is the comonotone copula to within rounding."""
    assert FrankCopula(700.0, 2).cdf([0.3, 0.6]) == pytest.approx(0.3, abs=1e-12)
    assert FrankCopula(700.0, 2).cdf([1.0, 1.0]) == pytest.approx(1.0)
    assert FrankCopula(-700.0, 2).cdf([0.3, 0.6]) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("factory", [f for k, f in BIVARIATE.items()], ids=BIVARIATE.keys())
def test_cdf_is_a_copula(factory):
    """Boundary values, Frechet bounds, monotonicity and 2-increasing, at random points."""
    copula = factory()
    rng = np.random.default_rng(1)
    u = rng.uniform(0.01, 0.99, size=(300, 2))
    values = host_values(copula.cdf(u))
    assert np.all(values >= np.maximum(u.sum(axis=1) - 1, 0) - 1e-12)
    assert np.all(values <= u.min(axis=1) + 1e-12)
    for column in (0, 1):
        assert_allclose(copula.cdf(np.where(np.arange(2) == column, u, 1.0)), u[:, column], atol=1e-9)
        assert np.all(host_values(copula.cdf(np.where(np.arange(2) == column, u, 0.0))) == 0)
    # The mass of a rectangle is non-negative.
    lower, upper = u, np.minimum(u + 0.05, 1.0)
    mass = (
        copula.cdf(upper)
        - copula.cdf(np.column_stack([lower[:, 0], upper[:, 1]]))
        - copula.cdf(np.column_stack([upper[:, 0], lower[:, 1]]))
        + copula.cdf(lower)
    )
    assert np.all(host_values(mass) > -1e-9)


@pytest.mark.parametrize(
    "factory",
    [
        BIVARIATE[k]
        for k in (
            "clayton",
            "gumbel",
            "frank_negative",
            "joe",
            "galambos",
            "husler_reiss",
            "extremal_t",
            "plackett",
            "gaussian_negative",
            "students_t",
            "mm1",
        )
    ],
)
def test_cdf_matches_the_empirical_copula_of_a_simulation(factory):
    copula = factory()
    samples = _sample(copula, 100_000)
    points = np.random.default_rng(5).uniform(0.05, 0.95, size=(15, 2))
    empirical = np.array([np.mean(np.all(samples <= p, axis=1)) for p in points])
    assert_allclose(copula.cdf(points), empirical, atol=0.008)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ClaytonCopula(1.5, 3),
        lambda: GumbelCopula(2.5, 3),
        lambda: FrankCopula(3.0, 3),
        lambda: JoeCopula(1.7, 3),
        lambda: GalambosCopula(0.8, 3),
        lambda: MM1Copula([[1, 1.5, 1.2], [1.5, 1, 1.8], [1.2, 1.8, 1]], 1.3),
        lambda: GaussianCopula([[1, 0.5, 0.3], [0.5, 1, 0.4], [0.3, 0.4, 1]]),
    ],
)
def test_trivariate_cdf_matches_the_empirical_copula_of_a_simulation(factory):
    copula = factory()
    samples = _sample(copula, 100_000)
    points = np.random.default_rng(6).uniform(0.1, 0.9, size=(12, 3))
    empirical = np.array([np.mean(np.all(samples <= p, axis=1)) for p in points])
    assert_allclose(copula.cdf(points), empirical, atol=0.008)


def test_cdf_shapes_and_input_validation():
    copula = ClaytonCopula(2.0, 3)
    assert isinstance(copula.cdf([0.5, 0.5, 0.5]), float)
    assert host_values(copula.cdf(np.full((4, 3), 0.5))).shape == (4,)
    assert host_values(copula.cdf(np.full((2, 5, 3), 0.5))).shape == (2, 5)
    with pytest.raises(ValueError, match="dimension 3"):
        copula.cdf([0.5, 0.5])
    with pytest.raises(ValueError, match="unit hypercube"):
        copula.cdf([0.5, 0.5, 1.5])
    with pytest.raises(ValueError, match="unit hypercube"):
        copula.cdf([0.5, 0.5, float("nan")])
    with pytest.raises(ValueError):
        copula.cdf(0.5)


def test_cdf_infers_dimension_when_the_copula_has_none():
    copula = ClaytonCopula(2.0)
    assert copula.cdf([0.5, 0.5]) == pytest.approx(ClaytonCopula(2.0, 2).cdf([0.5, 0.5]))
    assert copula.cdf([0.5, 0.5, 0.5, 0.5]) == pytest.approx(ClaytonCopula(2.0, 4).cdf([0.5, 0.5, 0.5, 0.5]))


def test_cdf_at_zero_and_independence():
    assert ClaytonCopula(2.0, 2).cdf([0.0, 0.7]) == 0
    assert ClaytonCopula(0.0, 3).cdf([0.5, 0.4, 0.3]) == pytest.approx(0.06)
    assert FrankCopula(0.0, 2).cdf([0.5, 0.4]) == pytest.approx(0.2)
    assert PlackettCopula(1.0).cdf([0.5, 0.4]) == pytest.approx(0.2)
    assert GumbelCopula(1.0, 2).cdf([0.5, 0.4]) == pytest.approx(0.2)


@pytest.mark.parametrize("theta", [0.02, 0.1, 0.5, 1.0, 3.0, 10.0, 100.0])
def test_galambos_spectral_integral_matches_subset_formula(theta):
    points = np.random.default_rng(42).uniform(0.05, 0.98, size=(9, 5))
    # Stable subset formula is an independent reference, including large theta.
    x = -np.log(points)
    exponent = np.zeros(points.shape[0])
    for size in range(1, 6):
        for subset in itertools.combinations(range(5), size):
            exponent += (-1) ** (size + 1) * np.exp(
                -scipy.special.logsumexp(-theta * np.log(x[:, subset]), axis=1) / theta
            )
    assert_allclose(GalambosCopula(theta, 5).cdf(points), np.exp(-exponent), rtol=2e-11, atol=1e-14)


@pytest.mark.parametrize("dimension", [13, 50, 100, 500])
def test_galambos_exponential_spectral_maximum_has_harmonic_mean(dimension):
    # At theta=1, the spectral weights are independent standard exponentials.
    # The expected maximum of d exponentials is the dth harmonic number.
    points = np.full(dimension, 0.75)
    expected = 0.75 ** sum(1 / k for k in range(1, dimension + 1))
    assert GalambosCopula(1.0, dimension).cdf(points) == pytest.approx(expected, rel=2e-11)


@pytest.mark.parametrize("theta", [1e-10, 1e10])
def test_galambos_high_dimensional_dependence_limits(theta):
    points = np.linspace(0.7, 0.99, 40)
    expected = np.prod(points) if theta < 1 else np.min(points)
    assert GalambosCopula(theta, len(points)).cdf(points) == pytest.approx(expected, abs=2e-9)


@pytest.mark.parametrize("family", ["husler_reiss", "extremal_t"])
def test_trivariate_extreme_value_cdf_matches_conditional_quadrature(family):
    x = -np.log(np.array([0.5, 0.7, 0.85]))
    matrix = np.array([[1.0, 0.4, 0.2], [0.4, 1.0, 0.5], [0.2, 0.5, 1.0]])
    lam = np.sqrt(1 - matrix)
    nu = 3.0
    exponent = 0.0
    for i in range(3):
        j, k = [index for index in range(3) if index != i]
        if family == "husler_reiss":
            a = lam[i, j] + math.log(x[i] / x[j]) / (2 * lam[i, j])
            b = lam[i, k] + math.log(x[i] / x[k]) / (2 * lam[i, k])
            r = (lam[i, j] ** 2 + lam[i, k] ** 2 - lam[j, k] ** 2) / (2 * lam[i, j] * lam[i, k])

            def integrand(z, b=b, r=r):
                return scipy.stats.norm.pdf(z) * scipy.stats.norm.cdf((b - r * z) / math.sqrt(1 - r**2))

        else:
            a = math.sqrt((nu + 1) / (1 - matrix[i, j] ** 2)) * ((x[i] / x[j]) ** (1 / nu) - matrix[i, j])
            b = math.sqrt((nu + 1) / (1 - matrix[i, k] ** 2)) * ((x[i] / x[k]) ** (1 / nu) - matrix[i, k])
            r = (matrix[j, k] - matrix[i, j] * matrix[i, k]) / math.sqrt(
                (1 - matrix[i, j] ** 2) * (1 - matrix[i, k] ** 2)
            )

            def integrand(z, b=b, r=r):
                scale = math.sqrt((nu + 1 + z**2) * (1 - r**2) / (nu + 2))
                return scipy.stats.t.pdf(z, nu + 1) * scipy.stats.t.cdf((b - r * z) / scale, nu + 2)

        exponent += x[i] * scipy.integrate.quad(integrand, -np.inf, a, epsabs=1e-11)[0]
    copula = HuslerReissCopula(lam) if family == "husler_reiss" else ExtremalTCopula(matrix, nu)
    assert copula.cdf(np.exp(-x)) == pytest.approx(math.exp(-exponent), abs=2e-5)


@pytest.mark.parametrize("family", ["husler_reiss", "extremal_t"])
def test_multivariate_extreme_value_margins_and_max_stability(family):
    rho = np.full((4, 4), 0.4)
    np.fill_diagonal(rho, 1)
    copula = HuslerReissCopula(np.sqrt(1 - rho)) if family == "husler_reiss" else ExtremalTCopula(rho, 3)
    pair = PairCopula.HuslerReiss(math.sqrt(0.6)) if family == "husler_reiss" else PairCopula.ExtremalT(0.4, 3)
    assert_allclose(
        copula.cdf([[0.6, 0.7, 1, 1], [1, 0.7, 1, 1], [1, 1, 1, 1], [0, 0.7, 1, 1]]),
        [pair.cdf(0.6, 0.7), 0.7, 1, 0],
        atol=2e-10,
    )
    u = np.array([0.7, 0.6, 0.8, 0.9])
    assert copula.cdf(u**2) == pytest.approx(copula.cdf(u) ** 2, abs=5e-5)


def test_extremal_t_perfect_positive_and_negative_dependence():
    matrix = np.array([[1, 1, -1], [1, 1, -1], [-1, -1, 1]], dtype=float)
    copula = ExtremalTCopula(matrix, 3)
    assert copula.cdf([0.6, 0.7, 0.8]) == pytest.approx(0.6 * 0.8, abs=1e-14)
    assert ExtremalTCopula(np.ones((3, 3)), 3).cdf([0.6, 0.7, 0.8]) == pytest.approx(0.6, abs=1e-14)


def test_singular_conditional_t_probabilities():
    thresholds = np.array([[0.0, 0.0], [1.0, 2.0], [0.0, 1.0]])
    for rho in (-1.0, 1.0):
        matrix = np.array([[1.0, rho], [rho, 1.0]])
        if rho == 1:
            expected = scipy.special.stdtr(3.0, thresholds.min(axis=1))
        else:
            expected = np.maximum(
                0, scipy.special.stdtr(3.0, thresholds[:, 0]) - scipy.special.stdtr(3.0, -thresholds[:, 1])
            )
        assert_allclose(_conditional_probability(thresholds, matrix, 3.0), expected, atol=1e-14)


@pytest.mark.parametrize("dof", [None, 1.0, 3.0, 20.0])
def test_higher_dimensional_singular_conditional_t_probabilities(dof):
    # All three coordinates are the same t variate. This exercises the
    # higher-dimensional singular path rather than the bivariate limits.
    thresholds = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-2.0, -1.0, 1.0]])
    cdf = scipy.special.ndtr if dof is None else functools.partial(scipy.special.stdtr, dof)
    expected = cdf(thresholds.min(axis=1))
    assert_allclose(_conditional_probability(thresholds, np.ones((3, 3)), dof), expected, atol=1e-12)

    # Signed copies give an interval probability, including empty intervals.
    thresholds = np.array([[1.0, 2.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 1.0, 2.0]])
    signs = np.array([1.0, 1.0, -1.0])
    expected = np.maximum(0, cdf(thresholds[:, :2].min(axis=1)) - cdf(-thresholds[:, 2]))
    assert_allclose(_conditional_probability(thresholds, np.outer(signs, signs), dof), expected, atol=1e-12)
    assert_allclose(
        _conditional_probability(np.array([[12.0, 13.0, -10.0]]), np.outer(signs, signs), dof),
        [cdf(-10.0) - cdf(-12.0)],
        rtol=1e-12,
        atol=0,
    )


def test_custom_archimedean_copula_without_a_cdf_says_so():
    class Custom(copulas.ArchimedeanCopula):
        dimension = 2

        def generator_inv(self, t):
            return np.exp(-t)

        def generate_latent_distribution(self, n_sims, rng):
            return np.ones(n_sims)

    with pytest.raises(NotImplementedError, match="CDF"):
        Custom().cdf([0.5, 0.5])


# ---------------------------------------------------------------------------
# Pair copula CDF
# ---------------------------------------------------------------------------

PAIR_FAMILIES = [
    PairCopula.Gaussian(0.6),
    PairCopula.StudentsT(0.5, 4.0),
    PairCopula.Clayton(2.0),
    PairCopula.Gumbel(1.8),
    PairCopula.Frank(4.0),
    PairCopula.Joe(2.5),
    PairCopula.Galambos(1.2),
    PairCopula.Plackett(5.0),
    PairCopula.HuslerReiss(0.9),
    PairCopula.ExtremalT(0.5, 3.0),
    PairCopula.MM1(1.3, 1.5),
]


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("pair", PAIR_FAMILIES, ids=lambda pair: pair.family)
def test_pair_copula_cdf_differentiates_to_the_conditional_distribution(pair, rotation):
    """dC/dv is the conditional CDF of the first margin, which vine simulation already uses."""
    pair = PairCopula(pair.family, pair.parameter, rotation, pair.parameter2)  # type: ignore[arg-type]
    rng = np.random.default_rng(9)
    u, v = rng.uniform(0.05, 0.95, size=(2, 25))
    step = 1e-5
    derivative_v = (pair.cdf(u, v + step) - pair.cdf(u, v - step)) / (2 * step)
    derivative_u = (pair.cdf(u + step, v) - pair.cdf(u - step, v)) / (2 * step)
    assert_allclose(derivative_v, pair._conditional(xp.asarray(u), xp.asarray(v), first=True), atol=2e-6)
    assert_allclose(derivative_u, pair._conditional(xp.asarray(v), xp.asarray(u), first=False), atol=2e-6)


@pytest.mark.parametrize("pair", PAIR_FAMILIES, ids=lambda pair: pair.family)
def test_rotated_pair_copula_cdf_follows_the_documented_identities(pair):
    u, v = np.random.default_rng(2).uniform(0.05, 0.95, size=(2, 20))
    base = PairCopula(pair.family, pair.parameter, 0, pair.parameter2)  # type: ignore[arg-type]

    def rotated(degrees):
        return PairCopula(pair.family, pair.parameter, degrees, pair.parameter2)  # type: ignore[arg-type]

    assert_allclose(rotated(90).cdf(u, v), v - host_values(base.cdf(1 - u, v)), atol=1e-12)
    assert_allclose(rotated(270).cdf(u, v), u - host_values(base.cdf(u, 1 - v)), atol=1e-12)
    assert_allclose(rotated(180).cdf(u, v), u + v - 1 + host_values(base.cdf(1 - u, 1 - v)), atol=1e-12)


def test_pair_copula_cdf_broadcasts_and_validates():
    pair = PairCopula.Clayton(2.0)
    assert host_values(pair.cdf(np.linspace(0.1, 0.9, 5), 0.5)).shape == (5,)
    assert host_values(pair.cdf(np.full((3, 4), 0.5), np.full((3, 4), 0.5))).shape == (3, 4)
    assert isinstance(pair.cdf(0.5, 0.5), float)
    assert pair.cdf(0.0, 0.5) == 0
    assert PairCopula.Independence().cdf(0.5, 0.4) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="unit interval"):
        pair.cdf(1.2, 0.5)
