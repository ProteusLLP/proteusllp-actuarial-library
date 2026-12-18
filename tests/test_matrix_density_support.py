"""Matrix densities mask unsupported points before factorization."""

import numpy as np
import pytest

from pal import ProteusVariable, StochasticScalar
from pal._maths import xp
from pal.multivariate_distributions import InverseWishart, Wishart
from tests._assertions import assert_allclose, assert_array_equal

# Independent scipy.stats wishart/invwishart logpdf references, evaluated once
# for scale = 0.8 I + 0.2 and point = diag(2, ..., p+1) + 0.1 off the diagonal.
_REFERENCES = {
    Wishart: {
        1: (-2.1683618474748823, -4.146883751402387),
        2: (-5.218219401055167, -8.085545729644815),
        3: (-10.036325271781593, -12.858790592121554),
    },
    InverseWishart: {
        1: (-5.230671340554581, -9.635208376441895),
        2: (-13.11893317657085, -22.394456428427148),
        3: (-23.867298335084065, -38.184447173884976),
    },
}


def _scale_and_point(dimension: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the fixed reference scale and a supported observation."""
    scale = np.eye(dimension) * 0.8 + np.ones((dimension, dimension)) * 0.2
    point = np.diag(np.arange(2, dimension + 2, dtype=float)) + 0.1 * (
        np.ones((dimension, dimension)) - np.eye(dimension)
    )
    return scale, point


@pytest.mark.parametrize("family", [Wishart, InverseWishart])
@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("invalid", ["zero", "rank_deficient", "negative", "nan", "inf"])
def test_unsupported_matrix_does_not_abort_valid_batch(family, dimension: int, invalid: str) -> None:
    """Unsupported points have zero density without changing valid neighbors."""
    scale, point = _scale_and_point(dimension)
    bad = {
        "zero": np.zeros((dimension, dimension)),
        "rank_deficient": np.diag([1.0] * (dimension - 1) + [0.0]),
        "negative": -np.eye(dimension),
        "nan": np.full((dimension, dimension), np.nan),
        "inf": np.full((dimension, dimension), np.inf),
    }[invalid]
    model = family(5.5, scale)
    observations = np.stack([point, bad, point])
    before = observations.copy()
    expected = _REFERENCES[family][dimension][0]
    with np.errstate(all="raise"):
        assert model.logpdf(bad) == -np.inf
        assert model.pdf(bad) == 0
        logdensity = model.logpdf(observations)
        density = model.pdf(observations)
    assert_allclose(logdensity, [expected, -np.inf, expected], rtol=1e-12, atol=1e-12)
    assert_allclose(density, [np.exp(expected), 0, np.exp(expected)], rtol=1e-12)
    assert_array_equal(observations, before)
    assert isinstance(logdensity.values, xp.ndarray)


@pytest.mark.parametrize("family", [Wishart, InverseWishart])
@pytest.mark.parametrize("dimension", [2, 3])
def test_asymmetric_singular_observation_has_zero_density(family, dimension: int) -> None:
    """A nonsymmetric singular input is masked before any matrix solve."""
    scale, point = _scale_and_point(dimension)
    point[0] = 0
    point[0, 1] = 1
    point[1:, 0] = 0
    assert family(5.5, scale).logpdf(point) == -np.inf
    assert family(5.5, scale).pdf(point) == 0


@pytest.mark.parametrize("family", [Wishart, InverseWishart])
@pytest.mark.parametrize("dimension", [2, 3])
def test_mixed_matrix_support_preserves_observation_and_df_coupling(family, dimension: int) -> None:
    """Support masking keeps all scenario-indexed density inputs aligned."""
    scale, point = _scale_and_point(dimension)
    points = np.stack([point, np.zeros_like(point), point])
    observations = ProteusVariable(
        "row",
        {
            row: ProteusVariable(
                "column", {column: StochasticScalar(points[:, row, column]) for column in range(dimension)}
            )
            for row in range(dimension)
        },
    )
    df = StochasticScalar([5.5, 7.0, 9.0])
    result = family(df, scale).logpdf(observations)
    first, last = _REFERENCES[family][dimension]
    assert_allclose(result.values, [first, -np.inf, last], rtol=1e-12, atol=1e-12)
    assert result.coupled_variable_group is df.coupled_variable_group
    for row in observations:
        for entry in row:
            assert entry.coupled_variable_group is result.coupled_variable_group
    assert isinstance(result.values, xp.ndarray)
