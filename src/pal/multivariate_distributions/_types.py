"""Type aliases for multivariate distribution inputs and results."""

from __future__ import annotations

import typing as t

import numpy.typing as npt

from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter
from ..variables import ProteusVariable

MultivariateParameter = t.Sequence[DistributionParameter] | ProteusVariable[t.Any]


MultivariateInput = npt.ArrayLike | ProteusVariable[t.Any]


MultivariateResult = ProteusVariable[StochasticScalar]


MatrixInput = npt.ArrayLike | ProteusVariable[ProteusVariable[t.Any]]


MatrixResult = ProteusVariable[ProteusVariable[StochasticScalar]]


DensityResult = float | StochasticScalar
