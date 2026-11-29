"""Multivariate probability distributions for simulation models.

Vector distributions return a :class:`ProteusVariable` containing one
:class:`StochasticScalar` per component. Matrix distributions return nested
row and column variables with a stochastic scalar at each entry. This preserves
PAL's convention that each stochastic scalar is indexed only by simulation
while giving every distribution dimension a name.
"""

from __future__ import annotations

from ._types import DensityResult as DensityResult
from ._types import MatrixInput as MatrixInput
from ._types import MatrixResult as MatrixResult
from ._types import MultivariateInput as MultivariateInput
from ._types import MultivariateParameter as MultivariateParameter
from ._types import MultivariateResult as MultivariateResult
from .base import MatrixDistributionBase as MatrixDistributionBase
from .base import MultivariateDistributionBase as MultivariateDistributionBase
from .compositional import Dirichlet as Dirichlet
from .compositional import GeneralizedDirichlet as GeneralizedDirichlet
from .compositional import InvertedDirichlet as InvertedDirichlet
from .compositional import InvertedGeneralizedDirichlet as InvertedGeneralizedDirichlet
from .compositional import Multinomial as Multinomial
from .elliptical import MultivariateNormal as MultivariateNormal
from .elliptical import MultivariateStudentsT as MultivariateStudentsT
from .matrix import InverseWishart as InverseWishart
from .matrix import Wishart as Wishart

__all__ = [
    "Dirichlet",
    "GeneralizedDirichlet",
    "InverseWishart",
    "InvertedDirichlet",
    "InvertedGeneralizedDirichlet",
    "MatrixDistributionBase",
    "Multinomial",
    "MultivariateDistributionBase",
    "MultivariateNormal",
    "MultivariateStudentsT",
    "Wishart",
]
