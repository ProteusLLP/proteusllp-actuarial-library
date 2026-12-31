"""Archimedean copulas: Clayton, Gumbel, Frank and Joe."""

from __future__ import annotations

import math
import typing as t
from abc import ABC, abstractmethod

import numpy.typing as npt
from numpy import errstate

from .. import ProteusVariable, StochasticScalar
from .._maths import xp as np
from ..config import config
from ..qmc import LOGSERIES_INVERSION_MAX_THETA, RandomizedQMCGenerator, _draw_scenarios
from ..types import RandomGenerator
from ._measures import PairSpec
from ._numerics import _log1mexp, _log_expm1, _logsumexp, _open_unit
from .base import Copula, _SingleParameterCopula


class ArchimedeanCopula(Copula, ABC):
    """A base class to represent an Archimedean copula."""

    @abstractmethod
    def generator_inv(self, t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """The inverse generator function of the copula.

        Args:
            t: Argument of the inverse Archimedean generator.

        Returns:
            Inverse generator evaluated at t.
        """
        pass

    @abstractmethod
    def generate_latent_distribution(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate samples from the latent distribution of the copula.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            One latent mixing variable per simulation.
        """
        pass

    def _transform_to_uniform(self, unnormalised_samples: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Transform using inverse generator function.

        The result is kept inside the open unit interval. A very large or very
        small latent variable can push a margin to exactly 0 or 1 in double
        precision, and quantile functions of unbounded marginals are infinite
        there.

        Args:
            unnormalised_samples: Latent copula samples before transformation to uniform margins.

        Returns:
            Uniform margins clipped to the open unit interval.
        """
        return _open_unit(self.generator_inv(-unnormalised_samples))

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from the Archimedean copula.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Named variable containing coupled uniform stochastic scalars.
        """
        return self._generate_base(n_sims, rng)

    def _generate_unnormalised(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> npt.NDArray[np.floating]:
        """Generate the latent multivariate samples before uniform transformation.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Array of latent log-uniform ratios with variables in rows and simulations in
            columns.

        Raises:
            RuntimeError: If no random generator or copula dimension is configured.
            AssertionError: If the latent sampler returns an unexpected shape.
        """
        if n_sims is None:
            n_sims = config.n_sims
        if rng is None:
            rng = config.rng
        if rng is None:
            raise RuntimeError("No random number generator is configured")
        n_vars = getattr(self, "dimension", None)
        if n_vars is None:
            raise RuntimeError("Subclasses of ArchimedeanCopula must set self.dimension to the number of variables")
        # Generate samples from a uniform distribution
        u = _draw_scenarios(rng, "uniform", size=(n_vars, n_sims), scenario_axis=1)
        # Generate samples from the latent distribution
        latent_samples = self.generate_latent_distribution(n_sims, rng)

        # Add shape validation
        if not (latent_samples.shape == (n_sims,)):
            raise AssertionError(f"Expected latent_samples shape ({n_sims},), got {latent_samples.shape}")

        # Calculate the copula samples
        return np.log(u) / latent_samples[np.newaxis]


class ClaytonCopula(ArchimedeanCopula, _SingleParameterCopula):
    r"""Clayton Copula.

    The Clayton copula has the cumulative distribution function:

    .. math::

        C(u_1, \ldots, u_d) = \left(\sum_{i=1}^d u_i^{-\theta} - d + 1\right)^{-1/\theta}

    where :math:`\theta \geq 0` is the dependence parameter. The Clayton copula
    exhibits lower tail dependence and is part of the Archimedean family.

    The lower tail dependence coefficient between any pair of variables in the Clayton copula is given by:

    .. math::

        \lambda_L = 2^{-1/\theta}

    The upper tail dependence coefficient is zero for all :math:`\theta > 0`,
    and the copula reduces to the independence copula when :math:`\theta = 0`.

    The generator function is:

    .. math::

        \phi(t) = \frac{1}{\theta}(t^{-\theta} - 1)

    For :math:`\theta = 0`, the copula reduces to the independence copula.

    Kendall's tau is :math:`\theta / (\theta + 2)`. Use :meth:`from_kendall_tau`
    or :meth:`from_tail_dependence` to choose :math:`\theta` from a rank
    correlation or the lower tail dependence coefficient.

    Attributes:
        dimension: Number of uniform margins in the copula.
        theta: Dependence parameter of the copula.
    """

    _pair_family = "clayton"
    _tail = "lower"

    def __init__(self, theta: float, dimension: int | None = None) -> None:
        """Initialize a Clayton copula.

        Args:
            theta: Copula parameter (must be >= 0). When theta=0, represents
                   the independence copula.
            dimension: Number of variables. (Optional)

        Raises:
            ValueError: If theta is negative.
        """
        if theta < 0:
            raise ValueError("Theta cannot be negative")
        self.theta = theta
        if dimension is not None:
            self.dimension = dimension

    @classmethod
    def _from_pair_parameter(cls, parameter: float, dimension: int | None) -> ClaytonCopula:
        """Create the copula from its parameter.

        Args:
            parameter: Value of theta.
            dimension: Number of variables.

        Returns:
            Clayton copula with the supplied parameter and dimension.
        """
        return cls(parameter, dimension)

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the common Clayton dependence parameter.
        """
        return PairSpec("clayton", float(self.theta))

    def _cdf(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Evaluate the copula in logarithms, which keeps small probabilities for large theta.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Clayton joint cumulative probabilities for the supplied points.
        """
        # Below the smallest normal theta, the Gamma frailty shape can overflow.
        # The resulting departure from independence is below double precision.
        if self.theta < np.finfo(np.float64).tiny:
            return np.prod(points, axis=1)
        if self.theta <= 1e-2:
            # Keep small corrections separate from one; at this theta the
            # powers remain finite even for the smallest positive margin.
            increments = np.expm1(-self.theta * np.log(points))
            return np.exp(-np.log1p(np.sum(increments, axis=1)) / self.theta)
        # C = (1 + sum(u_i^-theta - 1))^(-1/theta).
        logs = np.concatenate(
            [np.zeros((points.shape[0], 1)), _log_expm1(t.cast(npt.NDArray[np.float64], -self.theta * np.log(points)))],
            axis=1,
        )
        return np.exp(-_logsumexp(logs, axis=1) / self.theta)

    def _generate_unnormalised(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> npt.NDArray[np.floating]:
        """Generate latent samples, using log-uniform coordinates for extreme theta.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Latent samples, represented as log-uniform coordinates for extreme theta.

        Raises:
            RuntimeError: If no random generator or copula dimension is configured.
        """
        tiny_shape = 0 < self.theta < np.finfo(np.float64).tiny
        if self.theta <= 1 and not tiny_shape:
            return super()._generate_unnormalised(n_sims, rng)
        if n_sims is None:
            n_sims = config.n_sims
        if rng is None:
            rng = config.rng
        if rng is None:
            raise RuntimeError("No random number generator is configured")
        n_vars = getattr(self, "dimension", None)
        if n_vars is None:
            raise RuntimeError("Subclasses of ArchimedeanCopula must set self.dimension to the number of variables")
        uniforms = _open_unit(_draw_scenarios(rng, "uniform", size=(n_vars, n_sims), scenario_axis=1))
        if tiny_shape:
            # The normalised Gamma frailty rounds to one in this regime.
            return np.log(uniforms)
        boosted = rng.gamma(1 + 1 / self.theta, size=n_sims)
        mixing_uniform = _open_unit(_draw_scenarios(rng, "uniform", size=n_sims, scenario_axis=0))
        # If G ~ Gamma(1+a) and V ~ Uniform, then G*V**(1/a) ~ Gamma(a).
        # Keep log(E/S)/theta scaled throughout: S itself can underflow, and
        # E/S can overflow even when S is representable. The scaled softplus
        # also has a finite comonotonic limit as theta becomes very large.
        scaled = (np.log(-np.log(uniforms)) - np.log(boosted)[np.newaxis]) / self.theta
        scaled -= np.log(mixing_uniform)[np.newaxis]
        with errstate(over="ignore", under="ignore"):
            correction = np.log1p(np.exp(-self.theta * np.abs(scaled))) / self.theta
        return -np.maximum(scaled, 0) - correction

    def _transform_to_uniform(self, unnormalised_samples: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Transform the latent samples into open uniform margins.

        Args:
            unnormalised_samples: Log-uniform samples for extreme theta, or
                the usual latent ratios otherwise.

        Returns:
            Uniform margins on the active backend.
        """
        if self.theta <= 1 and self.theta >= np.finfo(np.float64).tiny:
            return super()._transform_to_uniform(unnormalised_samples)
        return _open_unit(np.exp(unnormalised_samples))

    def generator_inv(self, t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Inverse generator function for Clayton copula.

        Args:
            t: Input array values.

        Returns:
            Array of inverse generator values. When theta=0, returns exp(-t),
            corresponding to the independence copula.
        """
        if self.theta == 0:
            return np.exp(-t)
        return np.exp(-np.log1p(t) / self.theta)

    def generate_latent_distribution(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate samples from the latent distribution.

        For Clayton copula, when theta=0, the copula reduces to the independence
        copula, and the latent distribution returns a constant value of 1.0 for
        all simulations.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.


        Returns:
            Array of shape (n_sims,) containing latent distribution samples.
        """
        if self.theta == 0:
            return np.ones(n_sims)
        return rng.gamma(1 / self.theta, size=n_sims)


def levy_stable(
    alpha: float,
    beta: float,
    size: int | tuple[int, ...],
    rng: RandomGenerator,
) -> npt.NDArray[np.floating]:
    """Simulate samples from a Lévy stable distribution using Chambers-Mallows-Stuck.

    Args:
        alpha: Stability parameter in (0, 2].
        beta: Skewness parameter in [-1, 1].
        size: Output shape.
        rng: Random number generator.

    Returns:
        np.ndarray: Samples from the Lévy stable distribution.
    """
    uniform_samples = rng.uniform(-np.pi / 2, np.pi / 2, size)
    exponential_samples = rng.exponential(1, size)

    if alpha != 1:
        theta = np.arctan(beta * np.tan(np.pi * alpha / 2)) / alpha
        factor = (1 + beta**2 * np.tan(np.pi * alpha / 2) ** 2) ** (1 / (2 * alpha))
        part1 = np.sin(alpha * (uniform_samples + theta)) / (np.cos(uniform_samples)) ** (1 / alpha)
        part2 = (np.cos(uniform_samples - alpha * (uniform_samples + theta)) / exponential_samples) ** (
            (1 - alpha) / alpha
        )
        samples = factor * part1 * part2
    else:
        samples = (2 / np.pi) * (
            (np.pi / 2 + beta * uniform_samples) * np.tan(uniform_samples)
            - beta
            * np.log((np.pi / 2 * exponential_samples * np.cos(uniform_samples)) / (np.pi / 2 + beta * uniform_samples))
        )
    return samples


class GumbelCopula(ArchimedeanCopula, _SingleParameterCopula):
    r"""Gumbel Copula.

    The Gumbel copula has the cumulative distribution function:

    .. math::

        C(u_1, \ldots, u_d) = \exp\left(-\left(\sum_{i=1}^d (-\ln u_i)^\theta\right)^{1/\theta}\right)

    where :math:`\theta \geq 1` is the dependence parameter. The Gumbel copula
    exhibits upper tail dependence and is part of the Archimedean family. The upper
    tail dependence coefficient between any pair of variables is given by:

    .. math::

        \lambda_U = 2 - 2^{1/\theta}

    The generator function is:

    .. math::

        \phi(t) = (-\ln t)^\theta

    Kendall's tau is :math:`1 - 1/\theta`. Use :meth:`from_kendall_tau` or
    :meth:`from_tail_dependence` to choose :math:`\theta` from a rank
    correlation or the upper tail dependence coefficient.

    Attributes:
        dimension: Number of uniform margins in the copula.
        theta: Dependence parameter of the copula.
    """

    _pair_family = "gumbel"
    _tail = "upper"

    def __init__(self, theta: float, dimension: int | None = None) -> None:
        """Initialize a Gumbel copula.

        Args:
            theta: Copula parameter (must be >= 1).
            dimension: Number of variables.

        Raises:
            ValueError: If theta is below one.
        """
        if theta < 1:
            raise ValueError("Theta must be at least 1")
        self.theta = theta
        if dimension is not None:
            self.dimension = dimension

    @classmethod
    def _from_pair_parameter(cls, parameter: float, dimension: int | None) -> GumbelCopula:
        """Create the copula from its parameter.

        Args:
            parameter: Value of theta.
            dimension: Number of variables.

        Returns:
            Gumbel copula with the supplied parameter and dimension.
        """
        return cls(parameter, dimension)

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the common Gumbel dependence parameter.
        """
        return PairSpec("gumbel", float(self.theta))

    def _cdf(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Evaluate the copula in logarithms.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Gumbel joint cumulative probabilities for the supplied points.
        """
        # C = exp(-(sum (-ln u_i)^theta)^(1/theta)).
        total = _logsumexp(self.theta * np.log(-np.log(points)), axis=1)
        return np.exp(-np.exp(total / self.theta))

    def generator_inv(self, t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Inverse generator function for Gumbel copula.

        Args:
            t: Argument of the inverse Archimedean generator.

        Returns:
            Inverse Gumbel generator evaluated at t.
        """
        return np.exp(-(t ** (1 / self.theta)))

    def generate_latent_distribution(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate samples from the latent distribution.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Positive stable mixing variables, or ones in the independence case.
        """
        if self.theta == 1:
            return np.ones(n_sims)
        return levy_stable(1 / self.theta, 1, n_sims, rng) * (np.cos(np.pi / (2 * self.theta)) ** self.theta)


class FrankCopula(ArchimedeanCopula, _SingleParameterCopula):
    r"""Frank Copula.

    The Frank copula has the cumulative distribution function:

    .. math::

        C(u_1, \ldots, u_d) = -\frac{1}{\theta}\ln\left(
            1 + \frac{\prod_{i=1}^d (e^{-\theta u_i} - 1)}{(e^{-\theta} - 1)^{d-1}}
        \right)

    where :math:`\theta \in \mathbb{R} \setminus \{0\}` is the dependence parameter.
    The Frank copula is symmetric and does not exhibit tail dependence.
    The limit :math:`\theta = 0` is the independence copula and is accepted.
    A negative :math:`\theta` gives negative dependence and is defined for two
    variables only, because a Frank copula with more variables requires
    :math:`\theta > 0`.

    The generator function is:

    .. math::

        \phi(t) = -\ln\left(\frac{e^{-\theta t} - 1}{e^{-\theta} - 1}\right)

    Kendall's tau and Spearman's rho are odd functions of :math:`\theta`, given
    by Debye functions. Use :meth:`from_kendall_tau` to choose :math:`\theta`
    from a rank correlation, positive or, for two variables, negative.

    Attributes:
        dimension: Number of uniform margins in the copula.
        theta: Dependence parameter of the copula.
    """

    _pair_family = "frank"

    def __init__(self, theta: float, dimension: int | None = None) -> None:
        """Initialize a Frank copula.

        Args:
            theta: Copula parameter, with absolute value at most 700. Zero is
                independence. Negative values are valid for two variables only.
            dimension: Number of variables. (Optional)

        Raises:
            ValueError: If theta is not finite, exceeds 700 in absolute value, or
                is negative with a dimension other than two.
        """
        if not math.isfinite(theta) or abs(theta) > _FRANK_MAX_THETA:
            raise ValueError(f"Theta must be finite with absolute value at most {_FRANK_MAX_THETA:g}")
        if theta < 0 and dimension is not None and dimension != 2:
            raise ValueError("Frank copula with negative theta is only defined for two variables")
        self.theta = theta
        if dimension is not None:
            self.dimension = dimension

    @classmethod
    def _from_pair_parameter(cls, parameter: float, dimension: int | None) -> FrankCopula:
        """Create the copula from its parameter.

        Args:
            parameter: Value of theta.
            dimension: Number of variables.

        Returns:
            Frank copula with the supplied parameter and dimension.
        """
        return cls(parameter, dimension)

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the common Frank dependence parameter.
        """
        return PairSpec("frank", float(self.theta))

    def _cdf(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Evaluate the copula through its generator, using the stable inverse generator.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Frank joint cumulative probabilities for the supplied points.
        """
        if self.theta == 0:
            return np.prod(points, axis=1)
        # phi(u) = -log((e^(-theta u) - 1) / (e^(-theta) - 1)); the ratio is positive for
        # either sign of theta. With a = |theta| u, log|e^(-theta u) - 1| is
        # log(1 - e^-a) for positive theta and a + log(1 - e^-a) for negative
        # theta. log(1 - e^-a) is evaluated directly because for large a the
        # difference of two nearly equal logarithms would round to zero.
        theta = self.theta
        shift = abs(theta) if theta < 0 else 0.0
        log_numerator = shift * points + _log1mexp(-abs(theta) * points)
        log_denominator = shift + float(_log1mexp(np.asarray(-abs(theta))))
        phi = log_denominator - log_numerator
        return self.generator_inv(phi.sum(axis=1))

    def generator_inv(self, t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Inverse generator function for Frank copula.

        Args:
            t: Argument of the inverse Archimedean generator.

        Returns:
            Inverse Frank generator evaluated at t.
        """
        theta = self.theta
        with errstate(divide="ignore", invalid="ignore", over="ignore"):
            # u = -log(1 - e^-t (1 - e^-theta)) / theta. For small t the
            # difference 1 - e^-t (1 - e^-theta) cancels, and 1 - u is then of
            # order t e^theta / theta, which is large for strong dependence. The
            # equivalent sum of positive terms retains it. For large t the first
            # form retains the precision of a small u.
            small_t = -np.log(-np.expm1(-t) + np.exp(-t - theta)) / theta
            large_t = -np.log1p(np.exp(-t) * np.expm1(-theta)) / theta
        return np.where(t < 1, small_t, large_t)

    def generate_latent_distribution(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate samples from the latent distribution.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Logarithmic-series mixing variables for positive theta.
        """
        # Inverting one Sobol coordinate gives smaller RQMC errors than Kemp's sampler,
        # which uses two, but needs a table that grows like exp(theta).
        is_rqmc = isinstance(rng, RandomizedQMCGenerator)
        if self.theta <= (LOGSERIES_INVERSION_MAX_THETA if is_rqmc else _LOGSERIES_NUMPY_MAX_THETA):
            return rng.logseries(1 - np.exp(-self.theta), size=n_sims).astype(np.float64)
        return _logseries_from_log_complement(self.theta, n_sims, rng)

    def _generate_unnormalised(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> npt.NDArray[np.floating]:
        """Generate latent samples, or uniform samples when theta is not positive.

        Independence and, for two variables, negative dependence have no
        Marshall-Olkin representation. Their samples are generated directly
        and are already uniform. Negative dependence uses the conditional
        distribution method with the inverse of the Frank conditional CDF.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Latent ratios for positive theta, or uniform margins for nonpositive theta.

        Raises:
            RuntimeError: If the copula dimension is not configured.
            ValueError: If theta is negative and the dimension is not two.
        """
        if self.theta > 0:
            return super()._generate_unnormalised(n_sims, rng)
        if n_sims is None:
            n_sims = config.n_sims
        if rng is None:
            rng = config.rng
        dimension = getattr(self, "dimension", None)
        if dimension is None:
            raise RuntimeError("Subclasses of ArchimedeanCopula must set self.dimension to the number of variables")
        if self.theta == 0:
            return _draw_scenarios(rng, "uniform", size=(dimension, n_sims), scenario_axis=1)
        if dimension != 2:
            raise ValueError("Frank copula with negative theta is only defined for two variables")
        u, w = _draw_scenarios(rng, "uniform", size=(2, n_sims), scenario_axis=1)
        # Solving dC/du (v | u) = w for v with phi = -theta > 0 gives
        # v = log((e^{phi u}(1 - w) + w e^phi) / (e^{phi u}(1 - w) + w)) / phi,
        # evaluated in logarithms so that no exponential overflows.
        phi = -self.theta
        with errstate(divide="ignore"):
            base = phi * u + np.log1p(-w)
            v = (np.logaddexp(base, phi + np.log(w)) - np.logaddexp(base, np.log(w))) / phi
        return np.vstack((u, v))

    def _transform_to_uniform(self, unnormalised_samples: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Transform latent samples to uniform margins; uniform samples are kept.

        Args:
            unnormalised_samples: Latent samples when theta is positive, otherwise uniform samples.

        Returns:
            Uniform margins on the active backend.
        """
        if self.theta > 0:
            return super()._transform_to_uniform(unnormalised_samples)
        return _open_unit(unnormalised_samples)


class JoeCopula(ArchimedeanCopula, _SingleParameterCopula):
    r"""A class to represent a Joe copula.

    The Joe copula has the cumulative distribution function:

    .. math::

        \begin{aligned}
        C(u_1, \ldots, u_d)
          &= 1 - \left\{
              1 - \prod_{i=1}^d \left[1 - (1-u_i)^\theta\right]
            \right\}^{1/\theta}
        \end{aligned}

    where :math:`\theta \geq 1` is the dependence parameter.

    The Joe copula is an Archimedean copula with generator function:

    .. math::

        \psi(t) = 1 - (1 - e^{-t})^{1/\theta}

    where :math:`\theta \geq 1` is the dependence parameter. The copula exhibits
    upper tail dependence with coefficient :math:`2 - 2^{1/\theta}`.

    Use :meth:`from_kendall_tau` or :meth:`from_tail_dependence` to choose
    :math:`\theta` from a rank correlation or the upper tail dependence
    coefficient.

    Attributes:
        dimension: Number of uniform margins in the copula.
        theta: Dependence parameter of the copula.
    """

    _pair_family = "joe"
    _tail = "upper"

    def __init__(self, theta: float, dimension: int | None = None) -> None:
        """Initialize a Joe copula.

        Args:
            theta: Copula parameter (must be >= 1).
            dimension: Number of variables.

        Raises:
            ValueError: If theta is below one.
        """
        if theta < 1:
            raise ValueError("Theta must be in the range [1, inf)")
        self.theta = theta
        if dimension is not None:
            self.dimension = dimension

    @classmethod
    def _from_pair_parameter(cls, parameter: float, dimension: int | None) -> JoeCopula:
        """Create the copula from its parameter.

        Args:
            parameter: Value of theta.
            dimension: Number of variables.

        Returns:
            Joe copula with the supplied parameter and dimension.
        """
        return cls(parameter, dimension)

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the common Joe dependence parameter.
        """
        return PairSpec("joe", float(self.theta))

    def _cdf(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Evaluate the copula through its generator, using the stable inverse generator.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Joe joint cumulative probabilities for the supplied points.
        """
        # With e_i = 1 - (1 - u_i)^theta the copula is 1 - (1 - prod e_i)^(1/theta). Both
        # 1 - (1 - u)^theta and the final 1 - x are taken without cancellation, which
        # keeps the probability when the points are small.
        log_product = _log1mexp(self.theta * np.log1p(-points)).sum(axis=1)
        return -np.expm1(_log1mexp(log_product) / self.theta)

    def generator_inv(self, t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Inverse generator function for Joe copula.

        Args:
            t: Argument of the inverse Archimedean generator.

        Returns:
            Inverse Joe generator evaluated at t.
        """
        # 1 - (1 - e^-t)^(1/theta) evaluated through logarithms keeps the
        # relative precision of a small result and of 1 - u near one.
        with errstate(divide="ignore"):
            return -np.expm1(np.log(-np.expm1(-t)) / self.theta)

    def generate_latent_distribution(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate samples from the latent distribution.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Sibuya mixing variables, or ones in the independence case.
        """
        if self.theta == 1:
            # Sibuya(1) is degenerate at one. The general sampler draws
            # Gamma(0) and is undefined at this independence boundary.
            return np.ones(n_sims)
        return _sibuya_gen(1 / self.theta, n_sims, rng)


_POISSON_RATE_LIMIT = 1e15


# NumPy's logarithmic series sampler needs p = 1 - exp(-theta) below one in
# double precision, which fails at about theta = 36.7. Beyond this theta a
# sampler working from log(1 - p) = -theta directly is used.
_LOGSERIES_NUMPY_MAX_THETA = 30.0
_FRANK_MAX_THETA = 700.0


def _logseries_from_log_complement(
    theta: float, size: int | tuple[int, ...], rng: RandomGenerator
) -> npt.NDArray[np.floating]:
    """Draw logarithmic series variables with p = 1 - exp(-theta) for any theta > 0.

    This is Kemp's (1981) LK algorithm, as implemented in NumPy, rearranged to
    use theta = -log(1 - p) rather than p. For large theta, p rounds to one in
    double precision, but 1 - p = exp(-theta) is still represented exactly. The
    variables are of order exp(theta) / theta.

    References:
        Kemp, A. W. (1981). Efficient generation of logarithmically distributed
        pseudo-random variables. Journal of the Royal Statistical Society,
        Series C, 30(3), 249-253.

    Args:
        theta: Positive value of -log(1 - p).
        size: Output shape.
        rng: Random number generator.

    Returns:
        Logarithmic-series draws with the requested output shape.
    """
    w = rng.uniform(size=size)
    s = rng.uniform(size=size)
    v = 1 - w
    decay = -theta * s
    q = -np.expm1(decay)
    with errstate(divide="ignore", invalid="ignore", over="ignore"):
        # log(q) = log(1 - e^-theta s) is tiny and negative for large theta s,
        # where q itself rounds to one.
        log_q = np.log1p(-np.exp(decay))
        large = np.floor(1 + np.log(v) / log_q)
    # In the notation of LK, V = 1 - w: V >= p is w <= exp(-theta).
    result = np.where(v <= q * q, large, np.where(v >= q, 1.0, 2.0))
    return np.where(w <= np.exp(-theta), 1.0, result).astype(np.float64)


def _sibuya_gen(alpha: float, size: int | tuple[int, ...], rng: RandomGenerator) -> npt.NDArray[np.floating]:
    """Generate samples from a Sibuya distribution.

    Args:
        alpha: Parameter for the Sibuya distribution.
        size: Output shape.
        rng: Random number generator.

    Returns:
        np.ndarray: Samples from a Sibuya distribution.
    """
    g1 = rng.gamma(alpha, 1, size=size)
    g2 = rng.gamma(1 - alpha, 1, size=size)
    r = g2 / g1
    e = rng.exponential(1, size=size)
    u = r * e
    # The Sibuya tail is heavy, P(N > k) ~ k^-alpha, so the Poisson rate is
    # often huge when alpha is small: 0.014% of rates exceed 9.2e18 for
    # alpha = 0.2 and 1.2% for alpha = 0.1. NumPy's Poisson sampler fails above
    # that limit, so any large simulation with theta >= 4 failed. A Poisson
    # variable with a rate this large is its rate to within a relative
    # fluctuation of order 1/sqrt(rate), below 3e-8 above the limit, so the
    # rate is used directly there. The rate is capped for the draw itself so
    # that the random stream is unchanged for all other rates.
    counts = rng.poisson(np.minimum(u, _POISSON_RATE_LIMIT), size=size)
    return 1 + np.where(u > _POISSON_RATE_LIMIT, u, counts).astype(np.float64)
