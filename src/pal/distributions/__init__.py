"""Distributions Module.

This module contains classes for simulating statistical distributions.
The implementations follow conventions similar to Klugman. Random number
generation and GPU support are managed via configuration settings.

It's expected that you construct distributions of distributions ie. a distribution can
be created and passed to another distribution as a parameter.

Univariate distributions accept and return only primitives (int, float) or
StochasticScalar, except that probability functions and quantiles are also
evaluated for each event of a FreqSevSims and each entry of a ProteusVariable.
Multivariate distributions return a ProteusVariable containing
one StochasticScalar per named component, keeping the simulation dimension
one-dimensional at each leaf. Matrix distributions return nested row and column
ProteusVariable objects with a StochasticScalar at each named matrix entry.

Type Definitions:
- DistributionParameter: Union[int, float, StochasticScalar]
- ReturnType: Union[int, float, StochasticScalar]
"""

from __future__ import annotations

import typing as t

from ._common import TOLERANCE as TOLERANCE
from ._common import ReturnType as ReturnType
from .base import DiscreteDistributionBase as DiscreteDistributionBase
from .base import DistributionBase as DistributionBase
from .bounded import MBBEFD as MBBEFD
from .bounded import Beta as Beta
from .bounded import Uniform as Uniform
from .burr_family import Burr as Burr
from .burr_family import GeneralizedBetaPrime as GeneralizedBetaPrime
from .burr_family import InverseBurr as InverseBurr
from .burr_family import InverseParalogistic as InverseParalogistic
from .burr_family import LogLogistic as LogLogistic
from .burr_family import Paralogistic as Paralogistic
from .burr_family import Pareto as Pareto
from .discrete import Bernoulli as Bernoulli
from .discrete import Binomial as Binomial
from .discrete import Categorical as Categorical
from .discrete import Geometric as Geometric
from .discrete import HyperGeometric as HyperGeometric
from .discrete import NegBinomial as NegBinomial
from .discrete import Poisson as Poisson
from .extreme_value import GEV as GEV
from .extreme_value import GPD as GPD
from .extreme_value import Frechet as Frechet
from .extreme_value import Gumbel as Gumbel
from .extreme_value import InverseWeibull as InverseWeibull
from .extreme_value import Weibull as Weibull
from .gamma_family import Exponential as Exponential
from .gamma_family import Gamma as Gamma
from .gamma_family import GeneralizedInverseGaussian as GeneralizedInverseGaussian
from .gamma_family import InverseExponential as InverseExponential
from .gamma_family import InverseGamma as InverseGamma
from .gamma_family import InverseGaussian as InverseGaussian
from .gamma_family import InverseTransformedGamma as InverseTransformedGamma
from .gamma_family import LogGamma as LogGamma
from .gamma_family import NonCentralChiSquared as NonCentralChiSquared
from .gamma_family import TransformedGamma as TransformedGamma
from .generators import AVAILABLE_CONTINUOUS_DISTRIBUTIONS as AVAILABLE_CONTINUOUS_DISTRIBUTIONS
from .generators import AVAILABLE_DISCRETE_DISTRIBUTIONS as AVAILABLE_DISCRETE_DISTRIBUTIONS
from .generators import ContinuousDistributionGenerator as ContinuousDistributionGenerator
from .generators import DiscreteDistributionGenerator as DiscreteDistributionGenerator
from .generators import DistributionGeneratorBase as DistributionGeneratorBase
from .location_scale import Logistic as Logistic
from .location_scale import LogNormal as LogNormal
from .location_scale import Normal as Normal
from .location_scale import StudentsT as StudentsT

if t.TYPE_CHECKING:
    from ..multivariate_distributions import Dirichlet as Dirichlet
    from ..multivariate_distributions import GeneralizedDirichlet as GeneralizedDirichlet
    from ..multivariate_distributions import InverseWishart as InverseWishart
    from ..multivariate_distributions import InvertedDirichlet as InvertedDirichlet
    from ..multivariate_distributions import InvertedGeneralizedDirichlet as InvertedGeneralizedDirichlet
    from ..multivariate_distributions import MatrixDistributionBase as MatrixDistributionBase
    from ..multivariate_distributions import Multinomial as Multinomial
    from ..multivariate_distributions import MultivariateDistributionBase as MultivariateDistributionBase
    from ..multivariate_distributions import MultivariateNormal as MultivariateNormal
    from ..multivariate_distributions import MultivariateStudentsT as MultivariateStudentsT
    from ..multivariate_distributions import Wishart as Wishart

# Keep weighted model averaging separate from the individual distribution families.
from ..model_averaging import ModelAveragingResult as ModelAveragingResult  # noqa: E402
from ..model_averaging import WeightedDistribution as WeightedDistribution  # noqa: E402
