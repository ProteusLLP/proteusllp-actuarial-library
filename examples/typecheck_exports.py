"""Static type-checking guardrail for PAL's documented public imports.

This file exists purely so pyright verifies the imports that users and examples
should rely on from the installed package.
"""

# pyright: reportUnusedImport=false

from __future__ import annotations

import typing as t

import numpy as np

from pal import (
    FreqSevSims,
    FrequencySeverityModel,
    ProteusVariable,
    StochasticScalar,
    config,
    set_default_n_sims,
    set_random_seed,
)
from pal.config import SamplingMethod, set_sampling_method, start_new_sampling_block
from pal.contracts import XoL, XoLTower
from pal.copulas import GaussianCopula
from pal.distributions import Gamma

_ = (
    config,
    set_default_n_sims,
    set_random_seed,
    SamplingMethod,
    set_sampling_method,
    start_new_sampling_block,
    XoL,
    XoLTower,
    GaussianCopula,
    Gamma,
    FreqSevSims,
    FrequencySeverityModel,
    ProteusVariable,
    StochasticScalar,
)


def _typecheck_sampling_method_literals() -> None:
    """Keep literal strings accepted by the public configuration API."""
    set_sampling_method("mc")
    set_sampling_method("pseudo")
    set_sampling_method("rqmc")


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
