"""Regression tests for Anderson acceleration of nearest-correlation repair."""

import numpy as np
import pytest

from pal._maths import xp
from pal.correlation import near_corr, nearest_correlation
from pal.maths import asnumpy


@pytest.mark.parametrize("weights", [None, [1.0, 20.0, 4.0]])
@pytest.mark.parametrize("pattern", [None, [(0, 1), (1, 0), (2, 2)]])
@pytest.mark.parametrize("floor", [0.0, 0.02])
def test_acceleration_preserves_nearest_solution(
    weights: list[float] | None, pattern: list[tuple[int, int]] | None, floor: float
) -> None:
    matrix = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.8], [0.9, -0.8, 1.0]])
    original = matrix.copy()
    options = {"weights": weights, "pattern": pattern, "minimum_eigenvalue": floor, "max_iterations": 10000}
    plain = asnumpy(nearest_correlation(matrix, anderson_depth=0, **options))
    accelerated = asnumpy(nearest_correlation(matrix, anderson_depth=3, **options))
    np.testing.assert_allclose(accelerated, plain, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(np.diag(accelerated), np.ones(3))
    np.testing.assert_allclose(accelerated, accelerated.T, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(matrix, original)
    assert np.linalg.eigvalsh(accelerated)[0] >= floor - 1e-9
    if pattern:
        for i, j in pattern:
            assert accelerated[i, j] == matrix[i, j]
            assert accelerated[j, i] == matrix[j, i]


def test_acceleration_reduces_projection_budget() -> None:
    matrix = np.full((3, 3), -0.9)
    np.fill_diagonal(matrix, 1.0)
    with pytest.raises(RuntimeError, match="did not converge"):
        nearest_correlation(matrix, anderson_depth=0, max_iterations=5)
    repaired = asnumpy(nearest_correlation(matrix, max_iterations=5))
    expected = np.full((3, 3), -0.5)
    np.fill_diagonal(expected, 1.0)
    np.testing.assert_allclose(repaired, expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize("depth", [-1, 1.5, True])
def test_invalid_anderson_depth(depth: int) -> None:
    with pytest.raises(ValueError, match="anderson_depth"):
        nearest_correlation(np.eye(2), anderson_depth=depth)


def test_infeasible_fixed_entries_do_not_converge() -> None:
    matrix = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.8], [0.9, -0.8, 1.0]])
    with pytest.raises(RuntimeError, match="did not converge"):
        nearest_correlation(matrix, pattern=[(0, 1), (0, 2), (1, 2)], max_iterations=20)


def test_legacy_wrapper_can_disable_acceleration() -> None:
    matrix = [[1.0, 0.9, 0.9], [0.9, 1.0, -0.8], [0.9, -0.8, 1.0]]
    np.testing.assert_allclose(asnumpy(near_corr(matrix)), asnumpy(near_corr(matrix, anderson_depth=0)), atol=1e-8)


def test_least_squares_failure_falls_back_to_plain_projection(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_least_squares(*args: object, **kwargs: object) -> None:
        raise xp.linalg.LinAlgError("least-squares failure")

    monkeypatch.setattr(xp.linalg, "lstsq", fail_least_squares)
    source = np.full((3, 3), -0.9)
    np.fill_diagonal(source, 1)
    result = nearest_correlation(source, anderson_depth=3)
    expected = np.full((3, 3), -0.5)
    np.fill_diagonal(expected, 1)
    np.testing.assert_allclose(asnumpy(result), expected, rtol=0, atol=1e-9)
