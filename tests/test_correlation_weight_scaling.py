"""Finite correlation weights must retain their common-scale invariance."""

import numpy as np
import pytest
from scipy import optimize

from pal._maths import asnumpy, xp
from pal._weighted_correlation import _row_weights
from pal.correlation import near_corr, nearest_correlation


@pytest.mark.parametrize("weight", [1e-308, 1.0, 1e308])
@pytest.mark.parametrize("floor", [0.0, 0.02])
def test_equal_weight_repair_matches_analytic_equicorrelation(weight, floor):
    source = np.full((3, 3), -0.9)
    np.fill_diagonal(source, 1)
    original = source.copy()
    actual = nearest_correlation(source, weights=[weight] * 3, minimum_eigenvalue=floor)
    expected = np.full((3, 3), (floor - 1) / 2)
    np.fill_diagonal(expected, 1)
    np.testing.assert_allclose(asnumpy(actual), expected, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(source, original)
    assert isinstance(actual, xp.ndarray)
    assert np.linalg.eigvalsh(asnumpy(actual))[0] >= floor - 1e-9


@pytest.mark.parametrize("pattern", [None, [(0, 1)]])
def test_large_unequal_weights_match_independent_constrained_reference(pattern):
    source = np.array([[1, 0.9, 0.9], [0.9, 1, -0.5], [0.9, -0.5, 1]])
    weights = np.array([1.0, 2.0, 4.0])

    def matrix(entries):
        a, b, c = entries
        return np.array([[1, a, b], [a, 1, c], [b, c, 1]])

    def objective(entries):
        difference = matrix(entries) - source
        return np.sum(weights[:, None] * weights[None, :] * difference**2)

    constraints = [{"type": "ineq", "fun": lambda entries: np.linalg.eigvalsh(matrix(entries))}]
    if pattern:
        constraints.append({"type": "eq", "fun": lambda entries: entries[0] - 0.9})
    reference = optimize.minimize(
        objective,
        [0.9, 0.3, 0.0] if pattern else [0, 0, 0],
        method="SLSQP",
        bounds=[(-1, 1)] * 3,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    assert reference.success
    for scale in [1e-308, 1.0, 4e307]:
        result = near_corr(source, weights=weights * scale, pattern=pattern)
        host = asnumpy(result)
        np.testing.assert_allclose(host, matrix(reference.x), rtol=0, atol=2e-6)
        np.testing.assert_array_equal(np.diag(host), np.ones(3))
        if pattern:
            np.testing.assert_allclose([host[0, 1], host[1, 0]], source[0, 1], rtol=0, atol=2e-15)
        assert np.linalg.eigvalsh(host)[0] >= 1e-8 - 1e-9
        assert isinstance(result, xp.ndarray)


def test_normalization_retains_representable_subnormal_weight():
    tiny = np.nextafter(0.0, 1.0)
    result = _row_weights([tiny, 2.0], 2)
    np.testing.assert_array_equal(asnumpy(result), [tiny, 2.0])
    assert isinstance(result, xp.ndarray)
