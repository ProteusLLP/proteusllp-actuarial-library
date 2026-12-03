"""Check Uniform CDF support handling and stochastic alignment."""

import numpy as np
import pytest
from scipy import stats

from pal import StochasticScalar
from pal._maths import asnumpy, to_backend, xp
from pal.distributions import Uniform


@pytest.mark.parametrize(
    ("point", "expected"),
    [(-np.inf, 0.0), (0.0, 0.0), (10.0, 0.0), (12.5, 0.25), (20.0, 1.0), (30.0, 1.0), (np.inf, 1.0)],
)
def test_numeric_uniform_cdf_respects_support(point, expected):
    result = Uniform(10.0, 20.0).cdf(point)
    assert np.isscalar(result)
    assert result == expected


def test_numeric_uniform_cdf_keeps_backend_arrays_and_nan():
    points = np.array([-np.inf, 0.0, 10.0, 12.5, 20.0, 30.0, np.inf, np.nan])
    result = Uniform(10.0, 20.0).cdf(to_backend(points))
    assert isinstance(result, xp.ndarray)
    np.testing.assert_allclose(asnumpy(result), stats.uniform.cdf(points, loc=10.0, scale=10.0), rtol=0, atol=0)


@pytest.mark.parametrize("stochastic_argument", [False, True])
def test_uniform_cdf_preserves_both_bounds_and_evaluation_ancestry(stochastic_argument):
    lower = StochasticScalar([0.0, 10.0, -10.0])
    upper = StochasticScalar([10.0, 20.0, 0.0])
    points = np.array([-5.0, 15.0, 5.0])
    argument = StochasticScalar(points) if stochastic_argument else to_backend(points)
    result = Uniform(lower, upper).cdf(argument)
    assert isinstance(result, StochasticScalar)
    assert isinstance(result.values, xp.ndarray)
    assert result.coupled_variable_group is lower.coupled_variable_group
    assert result.coupled_variable_group is upper.coupled_variable_group
    if stochastic_argument:
        assert result.coupled_variable_group is argument.coupled_variable_group
    np.testing.assert_array_equal(asnumpy(result.values), [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(asnumpy(lower.values), [0.0, 10.0, -10.0])
    np.testing.assert_array_equal(asnumpy(upper.values), [10.0, 20.0, 0.0])


@pytest.mark.parametrize("mismatched_input", ["upper", "point"])
def test_uniform_cdf_rejects_incompatible_axes_before_merging_groups(mismatched_input):
    lower = StochasticScalar([0.0, 1.0, 2.0])
    upper = StochasticScalar([10.0, 20.0] if mismatched_input == "upper" else [10.0, 20.0, 30.0])
    point = StochasticScalar([3.0, 4.0] if mismatched_input == "point" else [3.0, 4.0, 5.0])
    sources = (lower, upper, point)
    original_groups = [source.coupled_variable_group for source in sources]
    with pytest.raises(ValueError):
        Uniform(lower, upper).cdf(point)
    assert all(source.coupled_variable_group is group for source, group in zip(sources, original_groups, strict=True))
