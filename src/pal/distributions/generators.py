"""Name-based distribution generators."""

from __future__ import annotations

import typing as t

import numpy as np

from ..qmc import RandomizedQMCGenerator  # noqa: F401  (forward reference in RandomGenerator)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator
from ._common import ReturnType
from .base import DistributionBase
from .bounded import MBBEFD, Beta, Uniform
from .burr_family import Burr, GeneralizedBetaPrime, InverseBurr, InverseParalogistic, LogLogistic, Paralogistic, Pareto
from .discrete import Bernoulli, Binomial, Geometric, HyperGeometric, NegBinomial, Poisson
from .extreme_value import GEV, GPD, Frechet, Gumbel, InverseWeibull, Weibull
from .gamma_family import (
    Exponential,
    Gamma,
    GeneralizedInverseGaussian,
    InverseExponential,
    InverseGamma,
    InverseGaussian,
    InverseTransformedGamma,
    LogGamma,
    NonCentralChiSquared,
    TransformedGamma,
)
from .location_scale import Logistic, LogNormal, Normal, StudentsT

AVAILABLE_DISCRETE_DISTRIBUTIONS: dict[str, t.Any] = {
    "bernoulli": Bernoulli,
    "poisson": Poisson,
    "geometric": Geometric,
    "negbinomial": NegBinomial,
    "binomial": Binomial,
    "hypergeometric": HyperGeometric,
}


AVAILABLE_CONTINUOUS_DISTRIBUTIONS: dict[str, t.Any] = {
    "beta": Beta,
    "burr": Burr,
    "generalizedbetaprime": GeneralizedBetaPrime,
    "exponential": Exponential,
    "gamma": Gamma,
    "transformedgamma": TransformedGamma,
    "gev": GEV,
    "gumbel": Gumbel,
    "frechet": Frechet,
    "gpd": GPD,
    "generalizedinversegaussian": GeneralizedInverseGaussian,
    "inversegaussian": InverseGaussian,
    "logistic": Logistic,
    "lognormal": LogNormal,
    "loglogistic": LogLogistic,
    "loggamma": LogGamma,
    "mbbefd": MBBEFD,
    "noncentralchisquared": NonCentralChiSquared,
    "normal": Normal,
    "paralogistic": Paralogistic,
    "pareto": Pareto,
    "studentst": StudentsT,
    "uniform": Uniform,
    "inverseburr": InverseBurr,
    "inverseexponential": InverseExponential,
    "inversegamma": InverseGamma,
    "inversetransformedgamma": InverseTransformedGamma,
    "inverseparalogistic": InverseParalogistic,
    "inverseweibull": InverseWeibull,
    "weibull": Weibull,
}


class DistributionGeneratorBase:
    """Base class for parameterized distribution generators.

    Wraps a DistributionBase instance.

    Attributes:
        this_distribution: Distribution instance delegated to by the generator.
    """

    def __init__(self, distribution: DistributionBase) -> None:
        """Initialize distribution generator with a distribution instance.

        Args:
            distribution: The distribution to wrap.
        """
        self.this_distribution = distribution

    def mean(self) -> ReturnType:
        """Return the wrapped distribution's mean.

        Returns:
            Population mean of the wrapped distribution.
        """
        return self.this_distribution.mean()

    def variance(self) -> ReturnType:
        """Return the wrapped distribution's variance.

        Returns:
            Population variance of the wrapped distribution.
        """
        return self.this_distribution.variance()

    def sd(self) -> ReturnType:
        """Return the wrapped distribution's sd.

        Returns:
            Population standard deviation of the wrapped distribution.
        """
        return self.this_distribution.sd()

    def skewness(self) -> ReturnType:
        """Return the wrapped distribution's skewness.

        Returns:
            Population skewness of the wrapped distribution.
        """
        return self.this_distribution.skewness()

    def kurtosis(self) -> ReturnType:
        """Return the wrapped distribution's kurtosis.

        Returns:
            Pearson kurtosis of the wrapped distribution.
        """
        return self.this_distribution.kurtosis()

    def lev(self, limit: float | np.ndarray) -> float | np.ndarray:
        """Delegate limited expected value to the wrapped distribution.

        Args:
            limit: Policy limit or array of limits in the same units as the loss.

        Returns:
            Expected capped loss at each supplied limit.
        """
        return self.this_distribution.lev(limit)

    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Delegate to wrapped distribution.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Cumulative probabilities from the wrapped distribution.
        """
        return self.this_distribution.cdf(x)

    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Delegate to wrapped distribution.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Quantiles from the wrapped distribution.
        """
        return self.this_distribution.invcdf(u)

    def generate(
        self,
        n_sims: int | None = None,
        rng: RandomGenerator | None = None,
    ) -> StochasticScalar:
        """Delegate to wrapped distribution.

        Args:
            n_sims: Number of simulations. Uses config.n_sims if None.
            rng: Random number generator. Uses config.rng if None.

        Returns:
            Generated stochastic scalar from the wrapped distribution.
        """
        return self.this_distribution.generate(n_sims, rng)


class DiscreteDistributionGenerator(DistributionGeneratorBase):
    """Discrete distribution generator instantiated by name."""

    def __init__(self, distribution_name: str, parameters: list[DistributionParameter]) -> None:
        """Initialize discrete distribution by name.

        Args:
            distribution_name: Name of the discrete distribution.
            parameters: Distribution parameters.

        Raises:
            ValueError: If the requested discrete distribution name is unsupported.
        """
        distribution_name = distribution_name.lower()
        if distribution_name not in AVAILABLE_DISCRETE_DISTRIBUTIONS:
            raise ValueError(
                f"Distribution {distribution_name} must be one of {list(AVAILABLE_DISCRETE_DISTRIBUTIONS.keys())}"
            )
        distribution_cls = AVAILABLE_DISCRETE_DISTRIBUTIONS[distribution_name]
        super().__init__(distribution_cls(*parameters))


class ContinuousDistributionGenerator(DistributionGeneratorBase):
    """Continuous distribution generator instantiated by name."""

    def __init__(self, distribution_name: str, parameters: list[DistributionParameter]) -> None:
        """Initialize continuous distribution by name.

        Args:
            distribution_name: Name of the continuous distribution.
            parameters: Distribution parameters.

        Raises:
            ValueError: If the requested continuous distribution name is unsupported.
        """
        distribution_name = distribution_name.lower()
        if distribution_name not in AVAILABLE_CONTINUOUS_DISTRIBUTIONS:
            raise ValueError(
                f"Distribution {distribution_name} must be one of {list(AVAILABLE_CONTINUOUS_DISTRIBUTIONS.keys())}"
            )
        distribution_cls = AVAILABLE_CONTINUOUS_DISTRIBUTIONS[distribution_name]
        super().__init__(distribution_cls(*parameters))
