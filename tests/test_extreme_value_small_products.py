"""Independent references for underflowing extreme-value shape products."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from pal import StochasticScalar
from pal._maths import asnumpy, xp
from pal.distributions import GEV, GPD
from tests._reference_cache import stored_float_reference


@stored_float_reference
def _reference(family: str, method: str, shape: float, argument: float) -> float:
    """Evaluate the defining formula with enough precision for subnormal products."""
    with localcontext() as context:
        context.prec = 800
        s, value = Decimal.from_float(shape), Decimal.from_float(argument)
        if method == "cdf":
            if 1 + s * value <= 0:
                return 1.0 if s < 0 else 0.0
            log_power = -value if s == 0 else -(1 + s * value).ln() / s
            result = 1 - log_power.exp() if family == "GPD" else (-log_power.exp()).exp()
        else:
            coordinate = -(1 - value).ln() if family == "GPD" else -(-value.ln()).ln()
            result = coordinate if s == 0 else ((s * coordinate).exp() - 1) / s
        return float(result)


@pytest.mark.parametrize("family", [GPD, GEV])
@pytest.mark.parametrize("method", ["cdf", "invcdf"])
@pytest.mark.parametrize(
    "shape",
    [0.0, 5e-324, -5e-324, 1e-320, -1e-320, 1e-300, -1e-300, 0.99e-8, -0.99e-8, 1.01e-8, -1.01e-8],
)
def test_near_zero_shapes_against_decimal(family, method, shape):
    """Both sides of zero retain probabilities and quantiles across the small-product branch."""
    arguments = (
        [5e-324, 1e-200, 0.1, 0.5, 0.9, float(np.nextafter(1.0, 0.0))]
        if method == "invcdf"
        else [5e-324, 1e-200, 0.1, 1.0, 10.0]
    )
    expected = [_reference(family.__name__, method, shape, x) for x in arguments]
    actual = getattr(family(shape, 1.0, 0.0), method)(xp.asarray(arguments))
    np.testing.assert_allclose(asnumpy(actual), expected, rtol=3e-14, atol=0)


@pytest.mark.parametrize("family", [GPD, GEV])
@pytest.mark.parametrize("shape", [-0.4, 0.4])
def test_ordinary_shapes_with_tiny_coordinates(family, shape):
    """The loss of the product also matters for nonzero ordinary shapes."""
    arguments = [5e-324, 1e-320, 1e-200, 1e-8]
    for method in ("cdf", "invcdf"):
        expected = [_reference(family.__name__, method, shape, x) for x in arguments]
        actual = getattr(family(shape, 1.0, 0.0), method)(xp.asarray(arguments))
        np.testing.assert_allclose(asnumpy(actual), expected, rtol=3e-14, atol=0)


@pytest.mark.parametrize("family", [GPD, GEV])
@pytest.mark.parametrize("method", ["cdf", "invcdf"])
def test_small_products_keep_stochastic_parameter_alignment(family, method):
    """Mixed limiting and ordinary scenarios remain coupled after reordering."""
    shapes = np.array([5e-324, -1e-320, 0.0, 0.2])
    shape = StochasticScalar(xp.asarray(shapes))
    scale = StochasticScalar(xp.asarray([1.0, 2.0, 3.0, 4.0]))
    loc = StochasticScalar(xp.asarray([0.0, 1.0, 2.0, 3.0]))
    argument = StochasticScalar(xp.full(4, 0.1))
    model = family(shape, scale, loc)
    result = getattr(model, method)(argument)
    for source in (shape, scale, loc, argument):
        assert result.coupled_variable_group is source.coupled_variable_group
    expected = asnumpy(result.values).copy()[::-1]
    for member in list(result.coupled_variable_group):
        member._reorder_sims(xp.asarray([3, 2, 1, 0]))
    np.testing.assert_array_equal(asnumpy(result.values), expected)
    np.testing.assert_allclose(asnumpy(getattr(model, method)(argument).values), expected, rtol=3e-14, atol=0)
