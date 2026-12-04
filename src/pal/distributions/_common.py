"""Definitions shared by all distribution families."""

from __future__ import annotations

import typing as t

from .._maths import scalar_or_array, to_backend
from ..couplings import couple_stochastic_results, validate_stochastic_axes
from ..stochastic_scalar import StochasticScalar

TOLERANCE = 1e-10  # Tolerance for numerical comparisons


# Review whether VectorLike can represent this alias without widening its
# semantics: https://github.com/ProteusLLP/proteusllp-actuarial-library/issues/184.
ReturnType = int | float | StochasticScalar


def _special_call(function: t.Callable[..., t.Any], *args: t.Any) -> t.Any:
    """Call a SciPy-compatible special function on active-backend values.

    Args:
        function: Probability function to evaluate on the active backend.
        *args: Arguments to the probability function, potentially including stochastic values.

    Returns:
        Special-function result as a scalar or array, or a coupled stochastic scalar
        when any input is stochastic.

    Raises:
        ValueError: If a stochastic result has an incompatible simulation count.
    """
    stochastic_args = [arg for arg in args if isinstance(arg, StochasticScalar)]
    target_n_sims = validate_stochastic_axes(stochastic_args)
    processed_args = [arg.values if isinstance(arg, StochasticScalar) else to_backend(arg) for arg in args]
    result = function(*processed_args)
    if stochastic_args and getattr(result, "ndim", None) == 1:
        if target_n_sims not in (None, 1) and len(result) != target_n_sims:
            raise ValueError("Special function result has incompatible n_sims")
        wrapped = StochasticScalar(result)
        couple_stochastic_results((wrapped,), stochastic_args, n_sims=len(result))
        return wrapped
    return scalar_or_array(result)
