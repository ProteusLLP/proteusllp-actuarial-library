"""Missing or infinite observations must not produce finite dependence estimates."""

import warnings

import numpy as np
import pytest

from pal import ProteusVariable, StochasticScalar, dependence
from pal._maths import xp
from tests._assertions import host_values

OPERATIONS = [
    pytest.param(lambda v: dependence.jep(v, thresholds=1.0), id="jep-threshold"),
    pytest.param(lambda v: dependence.jep(v, tail_probability=0.25), id="jep-tail"),
    pytest.param(lambda v: dependence.jep(v, tail_probability=[0.25, 0.5]), id="jep-batched"),
    pytest.param(lambda v: dependence.jep_matrix(v, thresholds=[[0, 1], [1, 2]]), id="jep-matrix"),
    pytest.param(lambda v: dependence.jep_matrix(v, tail_probability=[0.25, 0.5]), id="jep-matrix-batched"),
    pytest.param(lambda v: dependence.tail_dependence(v[0], v[1], 0.25), id="tail"),
    pytest.param(lambda v: dependence.tail_dependence(v[0], v[1], [0.25, 0.5], tail="lower"), id="tail-batched"),
    pytest.param(lambda v: dependence.tail_dependence_matrix(v, 0.25), id="tail-matrix"),
    pytest.param(
        lambda v: dependence.tail_dependence_matrix(v, [0.25, 0.5], normalization="conditional"),
        id="tail-matrix-conditional",
    ),
    pytest.param(lambda v: dependence.blomqvist_beta(v[0], v[1]), id="blomqvist"),
    pytest.param(dependence.blomqvist_beta_matrix, id="blomqvist-matrix"),
    pytest.param(lambda v: dependence.empirical_copula(v, [[0.25, 0.75], [1, 1]]), id="checkerboard"),
]


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf], ids=["nan", "positive-infinity", "negative-infinity"])
@pytest.mark.parametrize("margins", [(0,), (1,), (0, 1)], ids=["first", "second", "both"])
def test_all_empirical_estimators_reject_nonfinite_observations(operation, invalid, margins):
    values = np.array([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]])
    for margin in margins:
        values[margin, 1] = invalid
    # Turn warnings into errors so a median/cast warning cannot hide a bad result.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="Observations must be finite"):
            operation(xp.asarray(values))


@pytest.mark.parametrize("container", ["lists", "scalars", "variable"])
def test_rejection_supports_each_public_observation_container(container):
    values = [[0.0, np.nan, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]]
    if container == "lists":
        variables = values
    else:
        scalars = [StochasticScalar(row) for row in values]
        variables = scalars if container == "scalars" else ProteusVariable("risk", {"x": scalars[0], "y": scalars[1]})
    with pytest.raises(ValueError, match="Observations must be finite"):
        dependence.jep_matrix(variables, tail_probability=0.25)


@pytest.mark.parametrize("operation", OPERATIONS)
def test_rejection_preserves_samples_and_coupling(operation):
    x = StochasticScalar([0.0, np.nan, 2.0, 3.0])
    variables = [x, 2 * x]
    before = [host_values(value).copy() for value in variables]
    groups = [value.coupled_variable_group for value in variables]
    with pytest.raises(ValueError, match="Observations must be finite"):
        operation(variables)
    for value, expected, group in zip(variables, before, groups, strict=True):
        np.testing.assert_array_equal(host_values(value), expected)
        assert value.coupled_variable_group is group


@pytest.mark.parametrize("function", [dependence.jep, dependence.jep_matrix])
@pytest.mark.parametrize("thresholds", [np.nan, [0.0, np.nan], [[0.0, 1.0], [np.nan, 2.0]]])
def test_nan_thresholds_are_rejected(function, thresholds):
    with pytest.raises(ValueError, match="thresholds must not contain NaN"):
        function([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]], thresholds=thresholds)


def test_infinite_thresholds_keep_their_boundary_probability_meaning():
    values = [[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]]
    assert dependence.jep(values, thresholds=-np.inf) == 1
    assert dependence.jep(values, thresholds=np.inf) == 0
    assert dependence.jep(values, thresholds=np.inf, tail="lower") == 1
    assert dependence.jep(values, thresholds=-np.inf, tail="lower") == 0
    np.testing.assert_array_equal(dependence.jep_matrix(values, [np.inf, -np.inf]), [[0, 0], [0, 1]])


@pytest.mark.skipif(xp.__name__ != "cupy", reason="requires a CuPy backend")
def test_invalid_device_observations_are_rejected_before_host_statistics(monkeypatch):
    values = xp.asarray([[0.0, np.nan, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]])

    def forbid_host_statistics(*args, **kwargs):
        raise AssertionError("Invalid observations reached a host statistics calculation")

    monkeypatch.setattr(dependence, "asnumpy", forbid_host_statistics)
    with pytest.raises(ValueError, match="Observations must be finite"):
        dependence.jep_matrix(values, tail_probability=0.25)
