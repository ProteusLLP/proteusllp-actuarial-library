"""Static checks for scalar and stochastic indexing of simulation values."""

from __future__ import annotations

import typing as t

import numpy as np

from pal import StochasticScalar

if t.TYPE_CHECKING:
    # assert_type is only imported by the type checker, retaining Python 3.10
    # runtime compatibility for this otherwise inert guardrail module.
    from typing import assert_type

    def _check_indexing(values: StochasticScalar, indices: StochasticScalar) -> None:
        """Keep raw element lookup distinct from stochastic selection.

        Args:
            values: Simulated values to select from.
            indices: Stochastic positional indices or a boolean mask.
        """
        # Scalar dtype depends on the stored data and array backend. The class
        # has no dtype parameter, matching the existing iterator's Any entries.
        assert_type(values[0], t.Any)
        assert_type(values[0.0], t.Any)
        assert_type(values[np.int64(0)], t.Any)
        assert_type(values[indices], StochasticScalar)
