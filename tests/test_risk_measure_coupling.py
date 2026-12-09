"""Allocation weights follow loss scenarios before and after allocation."""

import gc
import weakref
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import asnumpy, xp
from pal.copulas.base import apply_copula
from pal.risk_measures import (
    RiskMeasureResult,
    dual_power_transform,
    exponential_transform,
    percentile_layer,
    proportional_hazards_transform,
    standard_deviation_principle,
    svar,
    tvar,
    var,
    wang_transform,
)
from tests._assertions import assert_allclose

_MEASURES = [
    pytest.param(partial(function, **arguments, risk_profile_type=mode), id=f"{name}-{mode}")
    for mode in ("loss", "profit")
    for name, function, arguments in (
        ("ph", proportional_hazards_transform, {"alpha": 0.5}),
        ("wang", wang_transform, {"alpha": 0.5}),
        ("dual", dual_power_transform, {"beta": 2.0}),
        ("exponential", exponential_transform, {"gamma": 2.0}),
        ("tvar", tvar, {"percentile": 50.0}),
        ("tvar-endpoint", tvar, {"percentile": 100.0}),
        ("svar", svar, {"lower": 25.0, "upper": 75.0}),
        ("svar-point", svar, {"lower": 50.0, "upper": 50.0}),
        ("svar-narrow", svar, {"lower": 12.0, "upper": 13.0}),
    )
] + [
    pytest.param(partial(var, percentile=50.0), id="var"),
    pytest.param(partial(standard_deviation_principle, k=2.0), id="sd"),
    pytest.param(partial(percentile_layer, capital=40.0), id="percentile-layer"),
]


@pytest.mark.parametrize("measure", _MEASURES)
@pytest.mark.parametrize("allocate_before", [False, True])
def test_copula_reordering_preserves_risk_allocations(
    measure: Callable[[StochasticScalar], RiskMeasureResult], allocate_before: bool
) -> None:
    """Reordering preserves each component allocation regardless of call order."""
    first = StochasticScalar([0.0, 2.0, 30.0, 10.0])
    second = StochasticScalar([0.0, 8.0, 70.0, 20.0])
    total = first + second
    result = measure(total)
    weights = asnumpy(result.weights.values).copy()
    first_expected = float(np.mean(asnumpy(first.values) * weights))
    second_expected = float(np.mean(asnumpy(second.values) * weights))
    assert_allclose(first_expected + second_expected, result.value, rtol=1e-12)
    assert result.weights.coupled_variable_group is total.coupled_variable_group
    assert isinstance(result.weights.values, xp.ndarray)
    if allocate_before:
        assert_allclose(result.allocate(first), first_expected)

    # The second marginal is sorted in descending order, with its whole group.
    anchor = StochasticScalar([0.0, 1.0, 2.0, 3.0])
    apply_copula(
        [anchor, total],
        [StochasticScalar([0.0, 1.0, 2.0, 3.0]), StochasticScalar([3.0, 2.0, 1.0, 0.0])],
    )
    permutation = [2, 3, 1, 0]
    assert_allclose(total.values, [100.0, 30.0, 10.0, 0.0])
    assert_allclose(result.weights.values, weights[permutation])
    assert_allclose(result.allocate(first), first_expected, rtol=1e-12)
    assert_allclose(result.allocate(second), second_expected, rtol=1e-12)
    assert_allclose(result.allocate(total), result.value, rtol=1e-12)


def test_weights_are_weakly_held_by_the_profile_group() -> None:
    """Discarding a risk result releases its weight vector from the group."""
    profile = StochasticScalar([0.0, 10.0, 100.0, 30.0])
    original_size = len(profile.coupled_variable_group)
    result = tvar(profile, 50)
    weights = weakref.ref(result.weights)
    assert result.weights.coupled_variable_group is profile.coupled_variable_group
    del result
    gc.collect()
    assert weights() is None
    assert len(profile.coupled_variable_group) == original_size


def test_constant_profile_weights_keep_the_same_group() -> None:
    """The zero-variance branch retains its source scenarios too."""
    profile = StochasticScalar([7.0, 7.0, 7.0, 7.0])
    result = standard_deviation_principle(profile, 2)
    assert result.weights.coupled_variable_group is profile.coupled_variable_group
    assert_allclose(result.weights, 1)
    assert_allclose(result.allocate(profile), 7)
