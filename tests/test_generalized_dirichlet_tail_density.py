"""Independent density references near positive simplex boundaries."""

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.stats import dirichlet

from pal import ProteusVariable, StochasticScalar
from pal._maths import xp
from pal.multivariate_distributions import GeneralizedDirichlet
from tests._assertions import assert_allclose
from tests._reference_cache import stored_float_reference

_TAILS = [1e-6, 1e-12, 1e-16, 1e-20, 1e-100, 1e-300]


@stored_float_reference
def _dirichlet_reference(alpha: tuple[float, ...], point: tuple[float, ...]) -> float:
    """Cache the independent ordinary-Dirichlet special-case density."""
    return float(dirichlet.logpdf(point, alpha))


@stored_float_reference
def _generalized_reference(alpha: tuple[int, ...], beta: tuple[int, ...], point: tuple[float, ...]) -> float:
    """Evaluate independent Beta stick-breaking densities at 400 digits."""
    with localcontext() as context:
        context.prec = 400
        values = [Decimal(value) for value in point]
        total = sum(values)
        values = [value / total for value in values]
        remaining = Decimal(1)
        result = Decimal(0)
        for a, b, value in zip(alpha, beta, values, strict=False):
            proportion = value / remaining
            normalizer = Decimal(math.factorial(a - 1) * math.factorial(b - 1)) / Decimal(math.factorial(a + b - 1))
            result += (a - 1) * proportion.ln() + (b - 1) * (1 - proportion).ln()
            result -= normalizer.ln() + remaining.ln()
            remaining -= value
        return float(result)


@pytest.mark.parametrize("alpha", [(1.0, 1.0, 1.0), (2.0, 3.0, 1.0), (2.0, 3.0, 0.5), (2.0, 3.0, 4.0)])
@pytest.mark.parametrize("small", _TAILS)
@pytest.mark.parametrize("position", [0, 2])
def test_dirichlet_special_case_near_boundaries(alpha: tuple[float, ...], small: float, position: int) -> None:
    """Densities stay finite for positive tiny first or final components."""
    point = (small, 0.25, 0.75 - small) if position == 0 else (0.25, 0.75 - small, small)
    beta = [sum(alpha[index + 1 :]) for index in range(len(alpha) - 1)]
    model = GeneralizedDirichlet(alpha[:-1], beta)
    expected = _dirichlet_reference(alpha, point)
    actual = model.logpdf(point)
    assert np.isfinite(actual)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-11)
    if alpha == (1.0, 1.0, 1.0):
        assert_allclose(model.pdf(point), 2, rtol=1e-12)


@pytest.mark.parametrize("alpha,beta", [((2, 3), (4, 2)), ((1, 2, 3), (2, 4, 1))])
@pytest.mark.parametrize("small", _TAILS)
def test_generalized_density_against_decimal_reference(
    alpha: tuple[int, ...], beta: tuple[int, ...], small: float
) -> None:
    """Non-Dirichlet choices agree with high-precision Beta/Jacobian values."""
    point = (0.25, 0.75 - small, small) if len(alpha) == 2 else (0.1, 0.2, 0.7 - small, small)
    expected = _generalized_reference(alpha, beta, point)
    actual = GeneralizedDirichlet(alpha, beta).logpdf(point)
    assert np.isfinite(actual)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize("point", [(0.0, 0.5, 0.5), (-0.1, 0.5, 0.6), (0.2, 0.3, 0.7), (np.nan, 0.5, 0.5)])
def test_invalid_support_policy_is_preserved(point: tuple[float, ...]) -> None:
    """Invalid points retain zero density under the existing support rule."""
    model = GeneralizedDirichlet([2, 3], [4, 2])
    assert model.logpdf(point) == -np.inf
    assert model.pdf(point) == 0


def test_tail_densities_keep_parameter_and_observation_coupling() -> None:
    """Mixed ordinary/tiny observations stay aligned with stochastic shapes."""
    points = [(0.2, 0.3, 0.5), (0.25, 0.75, 1e-20), (0.25, 0.75, 1e-300)]
    observations = ProteusVariable(
        "component", {index: StochasticScalar([point[index] for point in points]) for index in range(3)}
    )
    alpha = StochasticScalar([1.0, 2.0, 3.0])
    beta = StochasticScalar([4.0, 5.0, 6.0])
    result = GeneralizedDirichlet([alpha, 3.0], [beta, 1.0]).logpdf(observations)
    expected = [_generalized_reference((index + 1, 3), (index + 4, 1), point) for index, point in enumerate(points)]
    assert_allclose(result.values, expected, rtol=1e-12, atol=1e-11)
    assert isinstance(result.values, xp.ndarray)
    assert alpha.coupled_variable_group is beta.coupled_variable_group is result.coupled_variable_group
    assert all(component.coupled_variable_group is result.coupled_variable_group for component in observations)
