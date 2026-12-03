"""GPU results of copula CDFs and empirical dependence measures match the CPU."""

import numpy as np
import pytest
import scipy.stats

from pal import StochasticScalar, dependence
from pal._maths import asnumpy, xp
from pal.copulas import ClaytonCopula, GaussianCopula, GumbelCopula, StudentsTCopula

pytestmark = pytest.mark.skipif(xp.__name__ != "cupy", reason="requires a CuPy backend")


def test_copula_cdfs_agree_with_host_references() -> None:
    points = np.random.default_rng(0).uniform(0.02, 0.98, size=(50, 2))
    clayton = asnumpy(ClaytonCopula(2.0, 2).cdf(points))
    np.testing.assert_allclose(clayton, (np.sum(points**-2.0, axis=1) - 1) ** -0.5, rtol=1e-10)
    gumbel = asnumpy(GumbelCopula(1.8, 2).cdf(points))
    np.testing.assert_allclose(gumbel, np.exp(-(np.sum((-np.log(points)) ** 1.8, axis=1) ** (1 / 1.8))), rtol=1e-10)
    correlation = [[1.0, -0.5], [-0.5, 1.0]]
    expected = scipy.stats.multivariate_normal.cdf(
        scipy.stats.norm.ppf(points), cov=correlation, abseps=1e-12, releps=1e-12
    )
    np.testing.assert_allclose(asnumpy(GaussianCopula(correlation).cdf(points)), expected, atol=1e-6)
    t_expected = scipy.stats.multivariate_t(shape=correlation, df=4.0).cdf(
        scipy.stats.t.ppf(points[:5], 4.0), maxpts=300_000
    )
    np.testing.assert_allclose(asnumpy(StudentsTCopula(correlation, 4.0).cdf(points[:5])), t_expected, atol=5e-5)


def test_copula_dependence_measures_do_not_depend_on_the_backend() -> None:
    copula = StudentsTCopula([[1.0, 0.5], [0.5, 1.0]], 4.0)
    assert copula.kendall_tau() == pytest.approx(1 / 3)
    assert copula.spearman_rho() == pytest.approx(0.4690, abs=1e-3)


def test_empirical_measures_match_a_host_calculation() -> None:
    data = np.random.default_rng(1).standard_normal((4, 20_000))
    data[1] += 0.6 * data[0]
    data[0, :4000] = 0.0  # tied zero losses
    variables = [StochasticScalar(row) for row in data]
    thresholds = np.quantile(data, 0.95, axis=1)
    exceed = data > thresholds[:, None]
    np.testing.assert_allclose(
        dependence.jep_matrix(variables, thresholds), exceed.astype(float) @ exceed.T / data.shape[1]
    )
    assert dependence.jep(variables, thresholds) == pytest.approx(np.mean(exceed.all(axis=0)))
    levels = [0.2, 0.02]
    stacked = dependence.jep_matrix(variables, tail_probability=levels)
    for level, probability in enumerate(levels):
        np.testing.assert_array_equal(stacked[level], dependence.jep_matrix(variables, tail_probability=probability))
    np.testing.assert_array_equal(
        dependence.jep(variables, tail_probability=levels),
        [dependence.jep(variables, tail_probability=probability) for probability in levels],
    )
    signs = np.sign(data - np.median(data, axis=1, keepdims=True))
    expected = signs @ signs.T / data.shape[1]
    np.fill_diagonal(expected, 1.0)
    np.testing.assert_allclose(dependence.blomqvist_beta_matrix(variables), expected)
    tail = dependence.tail_dependence_matrix(variables, 0.05)
    assert tail.shape == (4, 4) and tail[0, 1] > tail[0, 2]
    points = np.array([[0.30001, 0.40002, 0.50003, 0.60004], [0.90002, 0.90003, 0.90004, 0.90005]])
    lower = (scipy.stats.rankdata(data, method="min", axis=1) - 1) / data.shape[1]
    upper = scipy.stats.rankdata(data, method="max", axis=1) / data.shape[1]
    brute = [np.mean(np.prod(np.clip((p[:, None] - lower) / (upper - lower), 0, 1), axis=0)) for p in points]
    np.testing.assert_allclose(dependence.empirical_copula(variables, points), brute, atol=1e-12)
