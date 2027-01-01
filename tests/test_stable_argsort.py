"""Tests for PAL's stable sorting permutation."""

import numpy as np
import pytest

from pal._maths import asnumpy, stable_argsort, xp


def _samples(kind: str, n: int) -> np.ndarray:
    rng = np.random.default_rng(20)
    losses = rng.lognormal(size=n)
    if kind == "distinct":
        return losses
    if kind == "one tie":
        losses[-1] = losses[0]
        return losses
    if kind == "zero-inflated":
        return np.where(rng.random(n) < 0.3, 0.0, losses)
    if kind == "claim counts":
        return rng.poisson(3, size=n).astype(float)
    if kind == "integers":
        return rng.integers(0, n // 2, size=n)
    if kind == "constant":
        return np.zeros(n)
    if kind == "signed zeros":
        return np.where(rng.random(n) < 0.1, rng.choice([0.0, -0.0], size=n), losses)
    if kind == "nonfinite":
        return np.where(rng.random(n) < 0.1, rng.choice([np.nan, np.inf, -np.inf], size=n), losses)
    raise ValueError(kind)


@pytest.mark.parametrize("n", [100, 5000, 50_001])
@pytest.mark.parametrize(
    "kind",
    ["distinct", "one tie", "zero-inflated", "claim counts", "integers", "constant", "signed zeros", "nonfinite"],
)
def test_matches_numpy_stable_order(kind: str, n: int) -> None:
    """Ties, signed zeros and NaNs keep their input order at every size."""
    values = _samples(kind, n)
    actual = asnumpy(stable_argsort(xp.asarray(values)))
    np.testing.assert_array_equal(actual, np.argsort(values, kind="stable"))


@pytest.mark.parametrize("n", [0, 1, 2])
def test_small_inputs(n: int) -> None:
    np.testing.assert_array_equal(asnumpy(stable_argsort(xp.zeros(n))), np.arange(n))


def test_does_not_modify_its_input() -> None:
    values = _samples("zero-inflated", 5000)
    before = values.copy()
    stable_argsort(xp.asarray(values))
    np.testing.assert_array_equal(values, before)


def test_isolated_tie_sorts_only_the_tied_positions(monkeypatch) -> None:
    """A single tied pair must not trigger a second full-size sort allocation."""
    if xp is not np:
        pytest.skip("concerns NumPy's mostly-distinct optimisation")
    values = np.arange(10_000, dtype=float)
    values[-1] = values[0]
    sizes = []
    original = np.sort

    def recording_sort(array, *args, **kwargs):
        sizes.append(array.size)
        return original(array, *args, **kwargs)

    monkeypatch.setattr(np, "sort", recording_sort)
    np.testing.assert_array_equal(stable_argsort(values), np.argsort(values, kind="stable"))
    assert max(sizes) < 128
