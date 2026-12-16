"""Multinomial and Dirichlet-family distributions."""

from __future__ import annotations

import typing as t

import numpy as np

from .._maths import special, to_backend, xp
from ..qmc import (
    RandomizedQMCGenerator,  # noqa: F401  (forward reference in RandomGenerator)
    _draw_scenarios,
)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator
from ._helpers import (
    _active_parameter_matrix,
    _density_result,
    _is_numpy_rng,
    _observation_matrix,
    _parameter_matrix,
    _parameter_n_sims,
    _rng_value,
    _validate_parameter_vector,
    _validate_positive_parameter_vector,
)
from ._types import DensityResult, MultivariateInput, MultivariateParameter
from .base import MultivariateDistributionBase


class Multinomial(MultivariateDistributionBase):
    r"""Multinomial distribution.

    For :math:`n` independent trials assigned to :math:`d` categories with
    probabilities :math:`p_1,\ldots,p_d`, the probability mass function is

    .. math::

        \Pr(X=x) = \frac{n!}{\prod_{i=1}^d x_i!}
        \prod_{i=1}^d p_i^{x_i},

    for non-negative integer counts satisfying :math:`\sum_i x_i=n`. Its mean
    and covariance are

    .. math::

        \operatorname{E}[X]=np, \qquad
        \operatorname{Cov}(X)=n\left(\operatorname{diag}(p)-pp^\mathsf{T}\right).

    Attributes:
        n: Number of trials per multinomial draw.
    """

    def __init__(
        self,
        n: DistributionParameter,
        p: MultivariateParameter,
        *,
        component_names: t.Sequence[str] | None = None,
        dim_name: str = "category",
    ) -> None:
        """Initialize a multinomial distribution.

        Args:
            n: Number of trials per simulated count vector.
            p: Vector of category probabilities, in component order.
            component_names: Names of the simulated components, in their parameter-vector order.
            dim_name: Name of the dimension indexing the simulated components.

        Raises:
            ValueError: If n contains negative or noninteger values, or p contains invalid
                probabilities or does not sum to one.
        """
        raw_n = n.values if isinstance(n, StochasticScalar) else n
        backend_n = xp.asarray(to_backend(raw_n), dtype=float)
        if (
            bool(xp.any(~xp.isfinite(backend_n)))
            or bool(xp.any(backend_n < 0))
            or bool(xp.any(backend_n != xp.floor(backend_n)))
        ):
            raise ValueError("n must contain non-negative integers.")
        self.n = n
        self.p, parameter_names = _validate_parameter_vector(p, "p", minimum_length=2)
        probabilities = _active_parameter_matrix(self.p, _parameter_n_sims(self.p) or 1)
        if bool(xp.any(probabilities < 0)) or bool(xp.any(probabilities > 1)):
            raise ValueError("p values must lie between zero and one.")
        if not bool(xp.all(xp.isclose(xp.sum(probabilities, axis=0), 1.0))):
            raise ValueError("p values must sum to one.")
        super().__init__(
            len(self.p),
            component_names=parameter_names if component_names is None else component_names,
            dim_name=dim_name,
        )

    @property
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Resolve the parameters needed for joint simulation."""
        return (self.n, *self.p)

    def _generate_matrix(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate joint draws with components in rows and simulations in columns.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Array of count vectors with categories in rows and simulations in columns.
        """
        backend = np if _is_numpy_rng(rng) else xp
        if isinstance(self.n, StochasticScalar):
            n = _rng_value(self.n.values, rng).astype(int)
        else:
            n = backend.full(n_sims, self.n, dtype=int)
        probabilities = _parameter_matrix(self.p, n_sims, rng)
        remaining_n = n.copy()
        remaining_probability = backend.ones(n_sims)
        samples = backend.zeros((self.dimension, n_sims), dtype=int)
        for index in range(self.dimension - 1):
            conditional_probability = backend.where(
                remaining_probability > 0,
                probabilities[index] / remaining_probability,
                0.0,
            )
            conditional_probability = backend.clip(conditional_probability, 0.0, 1.0)
            draw = rng.binomial(remaining_n, conditional_probability)
            samples[index] = draw
            remaining_n = remaining_n - draw
            remaining_probability = remaining_probability - probabilities[index]
        samples[-1] = remaining_n
        return samples

    def logpmf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint log probability mass.

        Args:
            x: Vector or matrix of evaluation points, according to the distribution.

        Returns:
            Joint log probability mass as a scalar or a coupled stochastic scalar.

        Raises:
            ValueError: If observations and stochastic parameters have incompatible simulation
                counts.
        """
        observations, stochastic_inputs = _observation_matrix(x, self.dimension)
        parameter_n_sims = _parameter_n_sims(self._parameters) or 1
        n_sims = max(observations.shape[1], parameter_n_sims)
        if observations.shape[1] not in (1, n_sims):
            raise ValueError("Observations and stochastic parameters must have compatible simulation counts.")
        observations = xp.broadcast_to(observations, (self.dimension, n_sims))
        probabilities = _active_parameter_matrix(self.p, n_sims)
        raw_n = self.n.values if isinstance(self.n, StochasticScalar) else xp.full(n_sims, self.n)
        n = xp.broadcast_to(raw_n, (n_sims,))
        valid = (
            xp.all(observations >= 0, axis=0)
            & xp.all(observations == xp.floor(observations), axis=0)
            & xp.isclose(xp.sum(observations, axis=0), n)
        )
        result = special.gammaln(n + 1) - xp.sum(special.gammaln(observations + 1), axis=0)
        result += xp.sum(special.xlogy(observations, probabilities), axis=0)
        result = xp.where(valid, result, -xp.inf)
        return _density_result(result, (*stochastic_inputs, *self._parameters))

    def pmf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint probability mass.

        Args:
            x: Vector or matrix of evaluation points, according to the distribution.

        Returns:
            Joint probability mass as a scalar or a coupled stochastic scalar.
        """
        result = self.logpmf(x)
        if isinstance(result, StochasticScalar):
            return t.cast(StochasticScalar, np.exp(result))
        return float(np.exp(result))

    def logpdf(self, x: MultivariateInput) -> DensityResult:
        """Alias for :meth:`logpmf` provided by the common multivariate API.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint log probability mass, as returned by logpmf.
        """
        return self.logpmf(x)

    def pdf(self, x: MultivariateInput) -> DensityResult:
        """Alias for :meth:`pmf` provided by the common multivariate API.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint probability mass, as returned by pmf.
        """
        return self.pmf(x)


class Dirichlet(MultivariateDistributionBase):
    r"""Dirichlet distribution on the probability simplex.

    Its density is

    .. math::

        f(x_1,\ldots,x_d) = \frac{\Gamma(\alpha_0)}
        {\prod_{i=1}^d\Gamma(\alpha_i)}
        \prod_{i=1}^d x_i^{\alpha_i-1},
        \qquad \alpha_0=\sum_{i=1}^d\alpha_i,

    for positive components satisfying :math:`\sum_i x_i=1`.
    """

    def __init__(
        self,
        alpha: MultivariateParameter,
        *,
        component_names: t.Sequence[str] | None = None,
        dim_name: str = "component",
    ) -> None:
        """Initialize a Dirichlet distribution.

        Args:
            alpha: First shape vector governing the component proportions.
            component_names: Names of the simulated components, in their parameter-vector order.
            dim_name: Name of the dimension indexing the simulated components.
        """
        self.alpha, parameter_names = _validate_positive_parameter_vector(alpha, "alpha", minimum_length=2)
        super().__init__(
            len(self.alpha),
            component_names=parameter_names if component_names is None else component_names,
            dim_name=dim_name,
        )

    @property
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Resolve the parameters needed for joint simulation."""
        return tuple(self.alpha)

    def _generate_matrix(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate joint draws with components in rows and simulations in columns.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Array of simplex draws with components in rows and simulations in columns.
        """
        alpha = _parameter_matrix(self.alpha, n_sims, rng)
        gamma = _draw_scenarios(rng, "gamma", alpha, 1.0, scenario_axis=1)
        return gamma / gamma.sum(axis=0, keepdims=True)

    def logpdf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint log density as a scalar for a fixed observation or a coupled stochastic
            scalar for simulation-indexed inputs.

        Raises:
            ValueError: If observations and stochastic parameters have incompatible simulation
                counts.
        """
        observations, stochastic_inputs = _observation_matrix(x, self.dimension)
        n_sims = max(observations.shape[1], _parameter_n_sims(self.alpha) or 1)
        if observations.shape[1] not in (1, n_sims):
            raise ValueError("Observations and stochastic parameters must have compatible simulation counts.")
        observations = xp.broadcast_to(observations, (self.dimension, n_sims))
        alpha = _active_parameter_matrix(self.alpha, n_sims)
        valid = xp.all(observations > 0, axis=0) & xp.isclose(xp.sum(observations, axis=0), 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = special.gammaln(xp.sum(alpha, axis=0)) - xp.sum(special.gammaln(alpha), axis=0)
            result += xp.sum((alpha - 1) * xp.log(observations), axis=0)
        result = xp.where(valid, result, -xp.inf)
        return _density_result(result, (*stochastic_inputs, *self._parameters))


class InvertedDirichlet(MultivariateDistributionBase):
    r"""Inverted Dirichlet distribution on the positive orthant.

    For :math:`d` positive components and :math:`d+1` positive parameters,

    .. math::

        f(x) = \frac{\Gamma(\alpha_0)}{\prod_{i=1}^{d+1}\Gamma(\alpha_i)}
        \frac{\prod_{i=1}^d x_i^{\alpha_i-1}}
        {(1+\sum_{i=1}^d x_i)^{\alpha_0}},
        \qquad \alpha_0=\sum_{i=1}^{d+1}\alpha_i.

    It can be generated by dividing the first :math:`d` independent gamma
    variables by the final gamma variable.

    References:
        Tiao, G. G. and Guttman, I. (1965). The Inverted Dirichlet
        Distribution with Applications. Journal of the American Statistical
        Association 60(311), 793--805.
    """

    def __init__(
        self,
        alpha: MultivariateParameter,
        *,
        component_names: t.Sequence[str] | None = None,
        dim_name: str = "component",
    ) -> None:
        """Initialize an inverted Dirichlet distribution.

        Args:
            alpha: First shape vector governing the component proportions.
            component_names: Names of the simulated components, in their parameter-vector order.
            dim_name: Name of the dimension indexing the simulated components.
        """
        self.alpha, parameter_names = _validate_positive_parameter_vector(alpha, "alpha", minimum_length=2)
        names = parameter_names[:-1] if parameter_names is not None else None
        super().__init__(
            len(self.alpha) - 1,
            component_names=names if component_names is None else component_names,
            dim_name=dim_name,
        )

    @property
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Resolve the parameters needed for joint simulation."""
        return tuple(self.alpha)

    def _generate_matrix(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate joint draws with components in rows and simulations in columns.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Array of positive component draws with simulations in columns.
        """
        alpha = _parameter_matrix(self.alpha, n_sims, rng)
        gamma = _draw_scenarios(rng, "gamma", alpha, 1.0, scenario_axis=1)
        return gamma[:-1] / gamma[-1]

    def logpdf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint log density as a scalar for a fixed observation or a coupled stochastic
            scalar for simulation-indexed inputs.

        Raises:
            ValueError: If observations and stochastic parameters have incompatible simulation
                counts.
        """
        observations, stochastic_inputs = _observation_matrix(x, self.dimension)
        n_sims = max(observations.shape[1], _parameter_n_sims(self.alpha) or 1)
        if observations.shape[1] not in (1, n_sims):
            raise ValueError("Observations and stochastic parameters must have compatible simulation counts.")
        observations = xp.broadcast_to(observations, (self.dimension, n_sims))
        alpha = _active_parameter_matrix(self.alpha, n_sims)
        valid = xp.all(observations > 0, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = special.gammaln(xp.sum(alpha, axis=0)) - xp.sum(special.gammaln(alpha), axis=0)
            result += xp.sum((alpha[:-1] - 1) * xp.log(observations), axis=0)
            result -= xp.sum(alpha, axis=0) * xp.log1p(xp.sum(observations, axis=0))
        result = xp.where(valid, result, -xp.inf)
        return _density_result(result, (*stochastic_inputs, *self._parameters))


class GeneralizedDirichlet(MultivariateDistributionBase):
    r"""Connor--Mosimann generalized Dirichlet distribution.

    Let :math:`V_i` be independent beta variables with parameters
    :math:`(\alpha_i,\beta_i)`. The simplex components are constructed by

    .. math::

        X_i = V_i\prod_{j<i}(1-V_j), \qquad
        X_{d+1}=\prod_{j=1}^d(1-V_j).

    This parameterisation permits a richer covariance structure than the
    Dirichlet distribution. The generated result includes the final remainder,
    so its :math:`d+1` components sum to one.

    References:
        Connor, R. J. and Mosimann, J. E. (1969). Concepts of Independence for
        Proportions with a Generalization of the Dirichlet Distribution.
        Journal of the American Statistical Association 64(325), 194--206.
    """

    def __init__(
        self,
        alpha: MultivariateParameter,
        beta: MultivariateParameter,
        *,
        component_names: t.Sequence[str] | None = None,
        dim_name: str = "component",
    ) -> None:
        """Initialize a generalized Dirichlet distribution.

        Args:
            alpha: First shape vector governing the component proportions.
            beta: Second beta-shape vector for the successive stick-breaking proportions.
            component_names: Names of the simulated components, in their parameter-vector order.
            dim_name: Name of the dimension indexing the simulated components.

        Raises:
            ValueError: If alpha and beta have different lengths.
        """
        self.alpha, _ = _validate_positive_parameter_vector(alpha, "alpha")
        self.beta, _ = _validate_positive_parameter_vector(beta, "beta")
        if len(self.alpha) != len(self.beta):
            raise ValueError("alpha and beta must have the same length.")
        super().__init__(len(self.alpha) + 1, component_names=component_names, dim_name=dim_name)

    @property
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Resolve the parameters needed for joint simulation."""
        return (*self.alpha, *self.beta)

    def _generate_matrix(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate joint draws with components in rows and simulations in columns.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Array of simplex draws, including the remainder component, with simulations in
            columns.
        """
        alpha = _parameter_matrix(self.alpha, n_sims, rng)
        beta = _parameter_matrix(self.beta, n_sims, rng)
        breaks = _draw_scenarios(rng, "beta", alpha, beta, scenario_axis=1)
        components = []
        backend = np if _is_numpy_rng(rng) else xp
        remainder = backend.ones(n_sims)
        for index in range(len(self.alpha)):
            component = remainder * breaks[index]
            components.append(component)
            remainder = remainder - component
        components.append(remainder)
        return backend.stack(components, axis=0)

    def logpdf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint log density as a scalar for a fixed observation or a coupled stochastic
            scalar for simulation-indexed inputs.

        Raises:
            ValueError: If observations and stochastic parameters have incompatible simulation
                counts.
        """
        observations, stochastic_inputs = _observation_matrix(x, self.dimension)
        parameter_n_sims = _parameter_n_sims(self._parameters) or 1
        n_sims = max(observations.shape[1], parameter_n_sims)
        if observations.shape[1] not in (1, n_sims):
            raise ValueError("Observations and stochastic parameters must have compatible simulation counts.")
        observations = xp.broadcast_to(observations, (self.dimension, n_sims))
        alpha = _active_parameter_matrix(self.alpha, n_sims)
        beta = _active_parameter_matrix(self.beta, n_sims)
        valid = xp.all(observations > 0, axis=0) & xp.isclose(xp.sum(observations, axis=0), 1.0)
        # Positive suffix sums retain tiny remaining components that disappear
        # when the preceding component masses are subtracted from one.
        tails = xp.cumsum(observations[::-1], axis=0)[::-1]
        remainder = xp.ones(n_sims)
        result = xp.zeros(n_sims)
        with np.errstate(divide="ignore", invalid="ignore"):
            for index in range(len(self.alpha)):
                tail = tails[index + 1]
                result += (alpha[index] - 1) * xp.log(observations[index])
                result += (beta[index] - 1) * xp.log(tail)
                result -= (alpha[index] + beta[index] - 1) * xp.log(remainder)
                result -= special.betaln(alpha[index], beta[index])
                remainder = tail
        result = xp.where(valid, result, -xp.inf)
        return _density_result(result, (*stochastic_inputs, *self._parameters))


class InvertedGeneralizedDirichlet(MultivariateDistributionBase):
    r"""Inverted generalized Dirichlet distribution.

    Let :math:`R_i` be independent beta-prime variables with parameters
    :math:`(\alpha_i,\beta_i)`. The positive components are constructed by

    .. math::

        X_1=R_1, \qquad
        X_i=R_i\left(1+\sum_{j<i}X_j\right), \quad i=2,\ldots,d.

    Equivalently, its density is

    .. math::

        f(x)=\prod_{i=1}^d\frac{x_i^{\alpha_i-1}}{B(\alpha_i,\beta_i)}
        \left(1+\sum_{j=1}^i x_j\right)^{-\gamma_i},
        \qquad \gamma_i=\alpha_i+\beta_i-\beta_{i+1},

    with :math:`\beta_{d+1}=0`. It reduces to an inverted Dirichlet when
    :math:`\gamma_i=0` for :math:`i<d`.

    References:
        Lingappaiah, G. S. (1976). On the Generalized Inverted Dirichlet
        Distribution. Demonstratio Mathematica 9(2), 423--433.
    """

    def __init__(
        self,
        alpha: MultivariateParameter,
        beta: MultivariateParameter,
        *,
        component_names: t.Sequence[str] | None = None,
        dim_name: str = "component",
    ) -> None:
        """Initialize an inverted generalized Dirichlet distribution.

        Args:
            alpha: First shape vector governing the component proportions.
            beta: Second shape or scale parameter of the distribution.
            component_names: Names of the simulated components, in their parameter-vector order.
            dim_name: Name of the dimension indexing the simulated components.

        Raises:
            ValueError: If alpha and beta have different lengths.
        """
        self.alpha, parameter_names = _validate_positive_parameter_vector(alpha, "alpha")
        self.beta, _ = _validate_positive_parameter_vector(beta, "beta")
        if len(self.alpha) != len(self.beta):
            raise ValueError("alpha and beta must have the same length.")
        super().__init__(
            len(self.alpha),
            component_names=parameter_names if component_names is None else component_names,
            dim_name=dim_name,
        )

    @property
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Resolve the parameters needed for joint simulation."""
        return (*self.alpha, *self.beta)

    def _generate_matrix(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate joint draws with components in rows and simulations in columns.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Array of positive component draws with simulations in columns.
        """
        alpha = _parameter_matrix(self.alpha, n_sims, rng)
        beta = _parameter_matrix(self.beta, n_sims, rng)
        ratios = _draw_scenarios(rng, "gamma", alpha, 1.0, scenario_axis=1) / _draw_scenarios(
            rng, "gamma", beta, 1.0, scenario_axis=1
        )
        components = []
        backend = np if _is_numpy_rng(rng) else xp
        cumulative = backend.ones(n_sims)
        for index in range(self.dimension):
            component = ratios[index] * cumulative
            components.append(component)
            cumulative = cumulative + component
        return backend.stack(components, axis=0)

    def logpdf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint log density as a scalar for a fixed observation or a coupled stochastic
            scalar for simulation-indexed inputs.

        Raises:
            ValueError: If observations and stochastic parameters have incompatible simulation
                counts.
        """
        observations, stochastic_inputs = _observation_matrix(x, self.dimension)
        parameter_n_sims = _parameter_n_sims(self._parameters) or 1
        n_sims = max(observations.shape[1], parameter_n_sims)
        if observations.shape[1] not in (1, n_sims):
            raise ValueError("Observations and stochastic parameters must have compatible simulation counts.")
        observations = xp.broadcast_to(observations, (self.dimension, n_sims))
        alpha = _active_parameter_matrix(self.alpha, n_sims)
        beta = _active_parameter_matrix(self.beta, n_sims)
        valid = xp.all(observations > 0, axis=0)
        cumulative = xp.ones(n_sims)
        result = xp.zeros(n_sims)
        with np.errstate(divide="ignore", invalid="ignore"):
            for index in range(self.dimension):
                ratio = observations[index] / cumulative
                result += (alpha[index] - 1) * xp.log(ratio)
                result -= (alpha[index] + beta[index]) * xp.log1p(ratio)
                result -= special.betaln(alpha[index], beta[index]) + xp.log(cumulative)
                cumulative = cumulative + observations[index]
        result = xp.where(valid, result, -xp.inf)
        return _density_result(result, (*stochastic_inputs, *self._parameters))
