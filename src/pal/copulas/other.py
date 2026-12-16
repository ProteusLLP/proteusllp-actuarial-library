"""Further parametric copula families: MM1 and Plackett."""

from __future__ import annotations

import math

import numpy.typing as npt
from numpy import errstate

from .. import ProteusVariable, StochasticScalar
from .._maths import xp as np
from ..qmc import RandomizedQMCGenerator  # noqa: F401  (forward reference in RandomGenerator)
from ..types import RandomGenerator
from ._measures import PairSpec
from .archimedean import GumbelCopula, levy_stable
from .base import Copula, _SingleParameterCopula
from .pair import PairCopula


class MM1Copula(Copula):
    r"""A multivariate max-mixture copula, denoted MM1 by Joe.

    The MM1 copula is a multivariate copula which allows for different upper tail
    dependence structures between each pair of dimensions. It can be regarded as an
    extension of the Gumbel copula to more flexible dependence.

    The cumulative distribution function of the MM1 copula is given by:

    .. math::

        \begin{aligned}
        C(u_1, \ldots, u_d)
          &= \exp\left\{
              -\left[
                  \sum_{i<j}\left\{
                      \begin{aligned}
                      &\left(\frac{(-\ln u_i)^\theta}{d-1}\right)^{\delta_{ij}} \\
                      &\quad+ \left(\frac{(-\ln u_j)^\theta}{d-1}\right)^{\delta_{ij}}
                      \end{aligned}
                  \right\}^{1/\delta_{ij}}
              \right]^{1/\theta}
            \right\}
        \end{aligned}

    for a symmetric matrix :math:`\delta_{ij} \geq 1` and
    :math:`\theta \geq 1`. The MM1 copula reduces to the Gumbel copula when all
    :math:`\delta_{ij} = 1`.

    The upper tail dependence coefficient between any pair of variables :math:`i`
    and :math:`j` in the MM1 copula is given by:

    .. math::

        \lambda_{ij} = 2 - \left(\frac{2^{1/\delta_{ij}}}{d-1} + \frac{2(d-2)}{d-1}\right)^{1/\theta}

    where :math:`\delta_{ij}` is the pairwise parameter from the delta_matrix,
    :math:`d` is the dimension of the copula, and :math:`\theta` is the overall
    mixing parameter.

    The simulation approach uses the max-mixture representation of the MM1 copula,
    detailed in Joe (2015, Chapter 6).

    References:
        Joe, H. (1997). Multivariate Models and Dependence Concepts. Chapman and Hall.
        Joe, H. (2015). Dependence Modeling with Copulas. Chapman and Hall.

    Attributes:
        delta_matrix: Pairwise delta parameters of the MM1 copula.
        dimension: Number of uniform margins in the copula.
        theta: Dependence parameter of the copula.
    """

    delta_matrix: list[list[float]]
    """The matrix of pairwise parameters of the underlying Gumbel copulas"""
    theta: float
    """The theta parameter of the overall mixing variable"""

    def __init__(self, delta_matrix: list[list[float]], theta: float):
        """Initialise the MM1 Copula.

        Args:
            delta_matrix: A matrix of coefficients controlling the tail dependence
                between each pair of dimensions. Must be >= 1. Note that only
                the lower diagonal of this matrix is used.
            theta: Mixing parameter. Controls the overall dependence level.
                Must be greater than one.

        Raises:
            ValueError: If delta_matrix is not square, contains a parameter below one,
                or theta is below one.
        """
        self.dimension = len(delta_matrix)
        for i in range(1, self.dimension):
            if len(delta_matrix[i]) != self.dimension:
                raise ValueError("delta_matrix must be square")
            if min(delta_matrix[i][:i]) < 1:
                raise ValueError("delta_matrix must be greater than or equal to 1")
        self.delta_matrix = delta_matrix
        if theta < 1:
            raise ValueError("Theta must be in the range [1, inf)")
        self.theta = theta

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec describing the selected MM1 bivariate margin.
        """
        return PairSpec("mm1", float(self.theta), float(self.delta_matrix[max(i, j)][min(i, j)]), self.dimension)

    def _cdf(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Evaluate the copula from its closed-form distribution function.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Joint cumulative probability for each input point.
        """
        dimension = points.shape[1]
        log_x = np.log(-np.log(points))
        log_scale = np.max(log_x, axis=1)
        log_total = np.full(points.shape[0], -np.inf)
        # Normalize the global power and each pair's power separately. A pair
        # may exclude the largest marginal and still contribute after summation.
        # Negligible log-norm corrections may underflow before the final CDF.
        with errstate(over="ignore", under="ignore"):
            scaled = self.theta * (log_x - log_scale[:, None])
            for j in range(dimension):
                for i in range(j + 1, dimension):
                    delta = self.delta_matrix[i][j]
                    pair_max = np.maximum(scaled[:, i], scaled[:, j])
                    finite_max = np.where(np.isfinite(pair_max), pair_max, 0.0)
                    difference = np.minimum(scaled[:, i], scaled[:, j]) - finite_max
                    pair = pair_max + np.logaddexp(0.0, delta * difference) / delta
                    log_total = np.logaddexp(log_total, pair)
            log_exponent = log_scale + (log_total - math.log(dimension - 1)) / self.theta
        return np.exp(-np.exp(log_exponent))

    def _transform_to_uniform(self, unnormalised_samples: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Transform max-mixture samples to uniform.

        Args:
            unnormalised_samples: Latent copula samples before transformation to uniform margins.

        Returns:
            Uniform margins obtained from the latent max-mixture samples.
        """
        return np.exp(-((-np.log(unnormalised_samples)) ** (1 / self.theta)))

    def _generate_unnormalised(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate the latent multivariate samples before uniform transformation.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Array of latent multivariate max-mixture samples.
        """
        n = self.dimension
        theta = self.theta
        delta_matrix = self.delta_matrix
        max_u = np.zeros((n, n_sims))
        if theta == 1:
            # The positive stable law with index one is degenerate at one.
            # Chambers-Mallows-Stuck switches to a different branch at index
            # one and, rescaled by cos(pi/2), returns meaningless values.
            mixing_variable = np.ones(n_sims)
        else:
            mixing_variable = levy_stable(alpha=1 / theta, beta=1.0, size=n_sims, rng=rng) * (
                np.cos(np.pi / (2 * theta)) ** theta
            )
        # generate the pairwise Gumbel copulas
        for j in range(n):
            for i in range(j + 1, n):
                uv = GumbelCopula(delta_matrix[i][j], 2).generate(n_sims, rng)
                u = uv[0].values
                v = uv[1].values
                max_u[i] = np.maximum(max_u[i], u)
                max_u[j] = np.maximum(max_u[j], v)
        v = max_u ** ((n - 1) / mixing_variable)
        return v

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from a multivariate max-mixture copula, denoted MM1 by Joe.

        The MM1 copula is a multivariate copula which allows for different tail
        dependence structures between each pair of dimensions. It can be regarded as an
        extension of the Gumbel copula to more general tail dependence.

        The simulation approach uses the max-mixture representation of the MM1 copula,
        detailed in Joe (2015, Chapter 6).

        References:
            Joe, H. (1997). Multivariate Models and Dependence Concepts. Chapman and Hall.
            Joe, H. (2015). Dependence Modeling with Copulas. Chapman and Hall.

        Args:
            n_sims: Number of simulations to generate. Uses config.n_sims if None.
            rng: Random number generator. Uses config.rng if None.

        Returns:
            ProteusVariable containing VectorLike values (typically StochasticScalar)
                with uniform marginal distributions on [0,1] and the copula's
                dependency structure.
        """
        return self._generate_base(n_sims, rng)


class PlackettCopula(_SingleParameterCopula):
    r"""A class to represent a Plackett copula.

    The Plackett copula is a bivariate copula that can model both positive and
    negative dependence between two random variables. It is characterized by a
    single parameter, :math:`\delta > 0`, which controls the strength and
    direction of the dependence.

    The bivariate cumulative distribution function is:

    .. math::

        C(u, v) = \frac{S - \sqrt{S^2 - 4uv\delta(\delta-1)}}{2(\delta-1)}

    where :math:`S = 1 + (u+v)(\delta-1)` and :math:`\delta \neq 1`. When
    :math:`\delta = 1`, the copula reduces to the independence copula.

    Currently, only the bivariate case is implemented for the Plackett copula.
    Spearman's rho has a closed form, and Blomqvist's beta is
    :math:`(\sqrt{\delta} - 1) / (\sqrt{\delta} + 1)`. Use
    :meth:`from_spearman_rho` or :meth:`from_kendall_tau` to choose
    :math:`\delta`; values of :math:`\delta` below one give negative dependence.

    References:
        Plackett, R. L. (1965). A class of bivariate distributions. Journal of the
        American Statistical Association, 60(310), 516-522.

    Attributes:
        delta: Bivariate dependence parameter of the Plackett copula.
        dimension: Number of uniform margins in the copula.
    """

    dimension: int = 2
    _pair_family = "plackett"

    def __init__(self, delta: float) -> None:
        """Initialize a Plackett copula.

        Args:
            delta: Copula parameter (must be > 0).

        Raises:
            ValueError: If delta is not strictly positive.
        """
        if delta <= 0:
            raise ValueError("Delta must be in the range (0, inf)")
        self.delta = delta

    @classmethod
    def _from_pair_parameter(cls, parameter: float, dimension: int | None) -> PlackettCopula:
        """Create the copula from its parameter.

        Args:
            parameter: Value of delta.
            dimension: Number of variables, which must be two if given.

        Returns:
            Bivariate Plackett copula with the specified parameter.

        Raises:
            ValueError: If the requested dimension is not two.
        """
        if dimension not in (None, 2):
            raise ValueError("The Plackett copula is bivariate")
        return cls(parameter)

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the Plackett parameter.
        """
        return PairSpec("plackett", float(self.delta))

    def _cdf(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Evaluate the bivariate copula.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Joint cumulative probability for each bivariate point.
        """
        return PairCopula("plackett", self.delta)._cdf_unrotated(points[:, 0], points[:, 1])

    def _generate_unnormalised(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate samples from the Plackett copula.

        Args:
            n_sims: Number of samples.
            rng: Random generator.

        Returns:
            Samples on (0, 1)^2 from the Plackett copula, with one row per
            dimension and one column per simulation.
        """
        u = rng.uniform(0, 1, size=(n_sims))
        w = rng.uniform(0, 1, size=(n_sims))
        if self.delta == 1:
            v = w
            return np.vstack((u, v))
        # The direct discriminant grows cubically in delta. Keep its ordinary
        # evaluation and random draws, switching before that product overflows.
        if self.delta > np.finfo(float).max ** (1 / 3):
            v = PairCopula("plackett", self.delta)._inverse(w, u, first=True)
            return np.vstack((u, v))
        a = w * (1 - w)
        delta = self.delta
        b = delta + a * (delta - 1) ** 2
        c = 2 * a * (u * delta**2 + 1 - u) + delta * (1 - 2 * a)
        d = np.sqrt(delta * (delta + 4 * a * u * (1 - u) * (1 - delta) ** 2))
        v = (c - (1 - 2 * w) * d) / (2 * b)

        return np.vstack((u, v))

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from the Plackett copula.

        This uses the exact simulation algorithm for the Plackett copula from Johnson
        (1987).

        References:
            Johnson ME (1987) Multivariate Statistical Simulation. J. Wiley & Sons, New York

        Args:
            n_sims: Number of simulations to generate. Uses config.n_sims if None.
            rng: Random number generator. Uses config.rng if None.

        Returns:
            ProteusVariable with StochasticScalar values representing samples from the
            Plackett copula.
        """
        return self._generate_base(n_sims, rng)
