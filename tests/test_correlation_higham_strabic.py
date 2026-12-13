"""Published nearest-correlation examples from Higham and Strabić (2016).

Inputs transcribed from Appendix A, pp. 1039-1040, of "Anderson acceleration
of the alternating projections method for computing the nearest correlation
matrix", Numerical Algorithms 72, 1021-1042.
https://doi.org/10.1007/s11075-015-0078-3 (CC BY 4.0).
The covariance example is rescaled to unit diagonal as in the paper.
Reference distances are independently computed with Algorithm 3 (full-state
Dykstra iteration, tolerance 1e-13); they are not quoted from the paper.
"""

import numpy as np
import pytest

from pal._maths import xp
from pal.correlation import nearest_correlation
from pal.maths import asnumpy

_TEC03 = np.array(
    [
        [1, -0.55, -0.15, -0.10],
        [-0.55, 1, 0.90, 0.90],
        [-0.15, 0.90, 1, 0.90],
        [-0.10, 0.90, 0.90, 1],
    ],
)
_BHWI01 = np.array(
    [
        [1, -0.50, -0.30, -0.25, -0.70],
        [-0.50, 1, 0.90, 0.30, 0.70],
        [-0.30, 0.90, 1, 0.25, 0.20],
        [-0.25, 0.30, 0.25, 1, 0.75],
        [-0.70, 0.70, 0.20, 0.75, 1],
    ],
)
# The paper's covariance matrix, in units of 1e-6. Do not clip the
# resulting correlations to [-1, 1]: this is intentionally invalid data.
_MMB13_COV = np.array(
    [
        [10712, 654, 2391, 10059, -8321, 1738],
        [654, 4, 2917, 650, 2263, 2913],
        [2391, 2917, 13225, -525, 10834, 10309],
        [10059, 650, -525, 9409, -10584, -1175],
        [-8321, 2263, 10834, -10584, 19155, 8571],
        [1738, 2913, 10309, -1175, 8571, 7396],
    ],
    dtype=float,
)
_MMB13 = _MMB13_COV / np.sqrt(np.outer(_MMB13_COV.diagonal(), _MMB13_COV.diagonal()))
_FING97 = np.array(
    [
        [1, 0.18, -0.13, -0.26, 0.19, -0.25, -0.12],
        [0.18, 1, 0.22, -0.14, 0.31, 0.16, 0.09],
        [-0.13, 0.22, 1, 0.06, -0.08, 0.04, 0.04],
        [-0.26, -0.14, 0.06, 1, 0.85, 0.85, 0.85],
        [0.19, 0.31, -0.08, 0.85, 1, 0.85, 0.85],
        [-0.25, 0.16, 0.04, 0.85, 0.85, 1, 0.85],
        [-0.12, 0.09, 0.04, 0.85, 0.85, 0.85, 1],
    ],
)


@pytest.mark.parametrize(
    ("matrix", "floor", "fixed_block", "reference_distance"),
    [
        # Experiment 1 (Table 1), Experiment 6 (Table 7).
        pytest.param(_TEC03, 0.0, False, 0.037416672638087, id="tec03-psd"),
        pytest.param(_TEC03, 1e-8, False, 0.037416686146490, id="tec03-small-floor"),
        pytest.param(_TEC03, 0.1, False, 0.17859327742615, id="tec03-floor"),
        pytest.param(_BHWI01, 0.0, False, 0.15055422056246, id="bhwi01-psd"),
        pytest.param(_BHWI01, 1e-8, False, 0.15055423239702, id="bhwi01-small-floor"),
        pytest.param(_BHWI01, 0.1, False, 0.26914725242981, id="bhwi01-floor"),
        pytest.param(_MMB13, 0.0, False, 30.332357037067, id="mmb13-psd"),
        pytest.param(_MMB13, 1e-8, False, 30.332357060203, id="mmb13-small-floor"),
        pytest.param(_MMB13, 0.1, False, 30.565230553122, id="mmb13-floor"),
        pytest.param(_FING97, 0.0, False, 0.049078080827218, id="fing97-psd"),
        pytest.param(_FING97, 1e-8, False, 0.049078093680425, id="fing97-small-floor"),
        pytest.param(_FING97, 0.1, False, 0.18138408611090, id="fing97-floor"),
        # Experiments 4 and 8 (Tables 4 and 9): preserve leading 3x3 block.
        pytest.param(_FING97, 0.0, True, 0.049515781147572, id="fing97-fixed"),
        pytest.param(_FING97, 0.1, True, 0.18268701890195, id="fing97-fixed-floor"),
    ],
)
def test_higham_strabic_examples(
    matrix: np.ndarray,
    floor: float,
    fixed_block: bool,
    reference_distance: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Count actual PSD projections (including rejected Anderson trials), not
    # wall-clock time or the paper's MATLAB iteration counts. PAL uses a
    # reduced fixed-point state, safeguards and a different tolerance.
    original_eigh = xp.linalg.eigh
    projections = 0

    def counted_eigh(*args: object, **kwargs: object) -> object:
        nonlocal projections
        projections += 1
        return original_eigh(*args, **kwargs)

    monkeypatch.setattr(xp.linalg, "eigh", counted_eigh)
    pattern = [(i, j) for i in range(3) for j in range(i)] if fixed_block else None
    options = {"pattern": pattern, "minimum_eigenvalue": floor, "tolerance": 1e-10, "max_iterations": 2000}
    plain = asnumpy(nearest_correlation(matrix, anderson_depth=0, **options))
    plain_projections = projections
    projections = 0
    accelerated = asnumpy(nearest_correlation(matrix, anderson_depth=3, **options))

    assert projections < plain_projections
    np.testing.assert_allclose(accelerated, plain, atol=1e-8, rtol=0)
    np.testing.assert_allclose(accelerated, accelerated.T, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(np.diag(accelerated), np.ones(len(matrix)))
    assert np.linalg.eigvalsh(accelerated)[0] >= floor - 1e-9
    assert np.linalg.norm(accelerated - matrix) == pytest.approx(reference_distance, abs=1e-8, rel=0)
    if fixed_block:
        np.testing.assert_array_equal(accelerated[:3, :3], matrix[:3, :3])
