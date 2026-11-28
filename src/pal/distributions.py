"""Distributions Module.

This module contains classes for simulating statistical distributions.
The implementations follow conventions similar to Klugman. Random number
generation and GPU support are managed via configuration settings.

It's expected that you construct distributions of distributions ie. a distribution can
be created and passed to another distribution as a parameter.

Univariate distributions accept and return only primitives (int, float) or
StochasticScalar. Multivariate distributions return a ProteusVariable containing
one StochasticScalar per named component, keeping the simulation dimension
one-dimensional at each leaf. Matrix distributions return nested row and column
ProteusVariable objects with a StochasticScalar at each named matrix entry.

Type Definitions:
- DistributionParameter: Union[int, float, StochasticScalar]
- ReturnType: Union[int, float, StochasticScalar]
"""

# Standard library imports
from __future__ import annotations

import datetime as dt
import typing as t
from abc import ABC

import numpy as np
import scipy.stats as scipy_stats
from scipy.stats import geninvgauss

# Local imports
from ._beta import betainc, betaincinv
from ._compat import override
from ._gig import _gig_log_probabilities
from ._maths import asnumpy, scalar_or_array, special, to_backend, xp
from ._severity_probability import _burr_terms, _inverse_weibull_terms
from ._value_arrays import stochastic_array
from .config import config
from .couplings import couple_stochastic_results, validate_stochastic_axes
from .fitting import OptimizerMethod, UncertaintyMethod, fit_distribution, mean_excess
from .fitting_remaining import fit_remaining, mean_excess_remaining
from .qmc import (
    _inverse_transform_uniforms,
    _sample_generalized_beta_prime,
    _sample_generalized_inverse_gaussian,
    _sample_inverse_gaussian,
    _sample_rng,
    _sample_scaled_beta,
    _sample_shifted_gamma,
    _sample_students_t,
    _scipy_on_backend,
)
from .stochastic_scalar import StochasticScalar
from .types import DistributionParameter, RandomGenerator

if t.TYPE_CHECKING:
    from .fitting import FitResult
    from .multivariate_distributions import Dirichlet as Dirichlet
    from .multivariate_distributions import GeneralizedDirichlet as GeneralizedDirichlet
    from .multivariate_distributions import InverseWishart as InverseWishart
    from .multivariate_distributions import InvertedDirichlet as InvertedDirichlet
    from .multivariate_distributions import InvertedGeneralizedDirichlet as InvertedGeneralizedDirichlet
    from .multivariate_distributions import MatrixDistributionBase as MatrixDistributionBase
    from .multivariate_distributions import Multinomial as Multinomial
    from .multivariate_distributions import MultivariateDistributionBase as MultivariateDistributionBase
    from .multivariate_distributions import MultivariateNormal as MultivariateNormal
    from .multivariate_distributions import MultivariateStudentsT as MultivariateStudentsT
    from .multivariate_distributions import Wishart as Wishart

TOLERANCE = 1e-10  # Tolerance for numerical comparisons
# Review whether VectorLike can represent this alias without widening its
# semantics: https://github.com/ProteusLLP/proteusllp-actuarial-library/issues/184.
ReturnType = int | float | StochasticScalar


def _special_call(function: t.Callable[..., t.Any], *args: t.Any) -> t.Any:
    """Call a SciPy-compatible special function on active-backend values.

    Args:
        *args: Arguments to the probability function, potentially including stochastic values.
        function: Probability function to evaluate on the active backend.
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


def _negative_binomial_cdf(x: t.Any, n: t.Any, p: t.Any) -> t.Any:
    """Evaluate the negative binomial CDF for real, not only integer, sizes.

    SciPy's nbdtr truncates n to an integer, but fitted and parameter-uncertain
    sizes are real. P(X <= k) = I_p(n, floor(k) + 1) for k >= 0, where I is the
    regularised incomplete beta function.

    Args:
        x: Evaluation points on the active backend.
        n: Positive size parameter.
        p: Success probability.
    """
    count = xp.floor(x)
    return xp.where(count >= 0, special.betainc(n, xp.maximum(count, 0) + 1, p), 0.0)


def _discrete_count_ppf(
    function: t.Callable[..., t.Any], u: DistributionParameter, *params: DistributionParameter
) -> ReturnType:
    """Return a nonnegative count quantile, preserving stochastic coupling.

    SciPy's count PPF is used because the available special-function inverses
    solve for a distribution parameter, not for the count. For CuPy inputs this
    calculation transfers the arguments to the host and the result back to the
    active backend. The zero-probability quantile is the minimum count, zero.

    Args:
        function: Probability function to evaluate on the active backend.
        *params: Distribution parameters supplied in the order required by the probability function.
        u: Cumulative probability in the interval from zero to one.
    """
    arguments = (u, *params)
    stochastic_args = [arg for arg in arguments if isinstance(arg, StochasticScalar)]
    validate_stochastic_axes(stochastic_args)
    values = (arg.values if isinstance(arg, StochasticScalar) else arg for arg in arguments)
    result = _scipy_on_backend(function, *values)
    if isinstance(u, StochasticScalar):
        result = xp.where(u.values == 0, 0, result)
    elif u == 0:
        result = xp.zeros_like(result)
    if stochastic_args:
        if getattr(result, "ndim", None) != 1 or len(result) != stochastic_args[0].n_sims:
            raise ValueError("Discrete quantile result has incompatible n_sims")
        wrapped = StochasticScalar(result)
        couple_stochastic_results((wrapped,), stochastic_args)
        return wrapped
    return t.cast(ReturnType, scalar_or_array(result))


class DistributionBase:
    """Abstract base class for statistical distributions."""

    def __init__(self, **params: DistributionParameter) -> None:
        """Initialize distribution with parameters.

        Args:
            **params: Named distribution parameters, including stochastic parameter values.
        """
        # Store parameters in a private dictionary.
        self._params: dict[str, DistributionParameter] = params

    def _validate_probability_inputs(self, argument: DistributionParameter) -> None:
        """Reject incompatible scenario-indexed inputs before intermediate calculations.

        Args:
            argument: Probability-function input used to preserve simulation coupling.
        """
        validate_stochastic_axes(
            value for value in (argument, *self._params.values()) if isinstance(value, StochasticScalar)
        )

    def lev(self, limit: float | np.ndarray) -> float | np.ndarray:
        """Return the limited expected value of the numeric loss.

        This is the expected value of the minimum of the loss and the
        supplied limit, without a lower clamp at zero. Non-finite limits
        return NaN. Scalar parameters
        are required. Array limits retain their shape and order. Evaluation
        is deterministic on the CPU, including when simulation uses a GPU.

        Args:
            limit: Policy limit or array of limits in the same units as the loss.
        """
        from ._lev import limited_expected_value

        return limited_expected_value(self, limit)

    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative distribution function at x.

        Args:
            x: Single value or sequence of values to evaluate.

        Returns:
            CDF value(s) - same type as input (Numeric -> Numeric,
            Sequence -> Sequence).
        """
        raise NotImplementedError

    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute the inverse cumulative distribution function at u.

        Args:
            u: Single probability or sequence of probabilities to evaluate.

        Returns:
            Quantile value(s) - same type as input (Numeric -> Numeric,
            Sequence -> Sequence).
        """
        raise NotImplementedError

    def generate(self, n_sims: int | None = None, rng: RandomGenerator | None = None) -> StochasticScalar:
        """Generate random samples from the distribution.

        Parameters:
            n_sims (optional): Number of simulations. Uses config.n_sims if None.
            rng (optional): Random number generator.

        Returns:
            StochasticScalar: Generated samples.
        """
        if n_sims is None:
            n_sims = config.n_sims

        stochastic_params = [param for param in self._params.values() if isinstance(param, StochasticScalar)]
        validate_stochastic_axes(stochastic_params, n_sims=n_sims)

        if rng is None:
            rng = config.rng
        if rng is None:
            raise RuntimeError("No random number generator is configured")

        result = self._generate(n_sims, rng)
        if result.n_sims != n_sims:
            raise ValueError("Generated result has incompatible n_sims")
        couple_stochastic_results((result,), stochastic_params, n_sims=n_sims)
        return result

    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate random samples using the inverse CDF technique.

        Args:
            n_sims: Number of simulations to generate. Must be >= 1.
            rng: Random number generator to use.

        Returns:
            StochasticScalar containing the generated random samples.

        Raises:
            ValueError: If n_sims < 1.
        """
        if n_sims < 1:
            raise ValueError(f"n_sims must be >= 1, got {n_sims}")

        # Generate uniform random numbers and transform via inverse CDF
        # When n_sims >= 1, rng.uniform(size=n_sims) returns an array,
        # so invcdf also returns an array (SequenceLike) due to overload typing
        uniform_samples = _inverse_transform_uniforms(rng, n_sims)
        result = self.invcdf(StochasticScalar(uniform_samples))
        return StochasticScalar(result)

    @property
    def _param_values(
        self,
    ) -> t.Generator[t.Any, None, None]:
        """Yield parameters with stochastic values resolved to their simulation arrays."""
        # Yields parameter values; if a parameter is a StochasticScalar, its
        # 'values' are returned - which will be a numpy array otherwise we just yield
        # the parameter value directly.
        for param in self._params.values():
            yield param.values if isinstance(param, StochasticScalar) else param


class DiscreteDistributionBase(DistributionBase, ABC):
    """Abstract base class for discrete distributions."""

    # Inherits __init__, cdf, and invcdf abstract methods from DistributionBase.
    pass


# --- Discrete Distributions ---


class Poisson(DiscreteDistributionBase):
    r"""Poisson Distribution.

    The probability mass function (PMF) is:

    .. math::

        P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}, \quad k = 0, 1, 2, \ldots

    where :math:`\lambda > 0` is the mean (and variance) of the distribution.

    The cumulative distribution function is:

    .. math::

        F(k) = e^{-\lambda} \sum_{i=0}^{\lfloor k \rfloor} \frac{\lambda^i}{i!}

    Parameters:
        mean: Mean number of events :math:`\lambda`.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Poisson]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed values used to estimate the distribution parameters.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
        """
        return fit_remaining(cls, observations, weights=weights, uncertainty_method=uncertainty_method)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(self, mean: DistributionParameter) -> None:
        """Initialize Poisson distribution with mean parameter.

        Args:
            mean: Expected value of the distribution.
        """
        super().__init__(mean=mean)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        # scipy.special functions support array inputs despite restrictive type stubs
        (mean,) = self._params.values()
        return _special_call(special.pdtr, x, mean)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Return the smallest nonnegative count whose cumulative probability reaches u.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        (mean,) = self._params.values()
        return _discrete_count_ppf(scipy_stats.poisson.ppf, u, mean)

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        (mean,) = self._param_values
        return StochasticScalar(_sample_rng(rng, "poisson", n_sims, mean))


class NegBinomial(DiscreteDistributionBase):
    r"""Negative Binomial Distribution.

    The probability mass function (PMF) is:

    .. math::

        P(X = k) = \binom{k + r - 1}{k} p^r (1-p)^k, \quad k = 0, 1, 2, \ldots

    where :math:`r > 0` is the number of failures until stop and :math:`0 < p < 1`
    is the probability of success.

    Often used to model overdispersed count data.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[NegBinomial]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed values used to estimate the distribution parameters.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
        """
        return fit_remaining(cls, observations, weights=weights, uncertainty_method=uncertainty_method)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(
        self,
        n: DistributionParameter,
        p: DistributionParameter,
    ) -> None:
        """Initialize negative binomial distribution.

        Args:
            n: Number of failures until stop.
            p: Probability of success.
        """
        super().__init__(n=n, p=p)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        n, p = self._params.values()
        return _special_call(_negative_binomial_cdf, x, n, p)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Return the smallest count whose cumulative probability reaches u.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        n, p = self._params.values()
        return _discrete_count_ppf(scipy_stats.nbinom.ppf, u, n, p)

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        n, p = self._param_values
        return StochasticScalar(_sample_rng(rng, "negative_binomial", n_sims, n, p))


class Binomial(DiscreteDistributionBase):
    r"""Binomial Distribution.

    The probability mass function (PMF) is:

    .. math::

        P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}, \quad k = 0, 1, \ldots, n

    where :math:`n` is the number of trials and :math:`0 \leq p \leq 1` is the
    probability of success on each trial.

    Models the number of successes in a fixed number of independent Bernoulli trials.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        n: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Binomial]:
        """Estimate distribution parameters from observed values.

        Args:
            n: Known number of trials per observed count.
            observations: Observed values used to estimate the distribution parameters.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
        """
        return fit_remaining(cls, observations, weights=weights, n=n, uncertainty_method=uncertainty_method)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(self, n: DistributionParameter, p: DistributionParameter) -> None:
        """Initialize binomial distribution.

        Args:
            n: Number of trials.
            p: Probability of success.
        """
        super().__init__(n=n, p=p)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        n, p = self._params.values()
        return _special_call(special.bdtr, x, n, p)  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Return the smallest count whose cumulative probability reaches u.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        n, p = self._params.values()
        return _discrete_count_ppf(scipy_stats.binom.ppf, u, n, p)

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        n, p = self._param_values
        return StochasticScalar(_sample_rng(rng, "binomial", n_sims, n, p))


class HyperGeometric(DiscreteDistributionBase):
    r"""Hypergeometric Distribution.

    The probability mass function (PMF) is:

    .. math::

        P(X = k) = \frac{\binom{K}{k}\binom{N-K}{n-k}}{\binom{N}{n}}

    where :math:`N` is the population size, :math:`K` is the number of success
    states in the population, :math:`n` is the number of draws, and :math:`k`
    is the number of observed successes.

    Models the number of successes in draws without replacement from a finite population.

    Parameters:
        ngood: Number of good items :math:`K`.
        nbad: Number of bad items :math:`N-K`.
        n_draws: Number of items drawn :math:`n`.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        population_size: int | None = None,
        n_draws: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[HyperGeometric]:
        """Estimate distribution parameters from observed values.

        Args:
            n_draws: Number of draws from the finite population.
            observations: Observed values used to estimate the distribution parameters.
            population_size: Total number of items in the population.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
        """
        return fit_remaining(
            cls,
            observations,
            weights=weights,
            population_size=population_size,
            n_draws=n_draws,
            uncertainty_method=uncertainty_method,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(
        self,
        ngood: int,
        nbad: int,
        n_draws: int,
    ) -> None:
        """Initialize hypergeometric distribution.

        Args:
            ngood: Number of good items.
            nbad: Number of bad items.
            n_draws: Number of items drawn.
        """
        # Note: n_draws is stored with key 'n'
        super().__init__(ngood=ngood, nbad=nbad, n=n_draws)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        # Use scipy.stats because scipy.special does not expose hypergeom CDF directly
        from scipy.stats import hypergeom

        self._validate_probability_inputs(x)
        ngood, nbad, n_draws = self._param_values
        m = ngood + nbad
        n = ngood
        n_total = n_draws
        x_values = x.values if isinstance(x, StochasticScalar) else x
        result = _scipy_on_backend(hypergeom.cdf, x_values, m, n, n_total)
        stochastic_inputs = [value for value in (x, *self._params.values()) if isinstance(value, StochasticScalar)]
        if stochastic_inputs:
            wrapped = StochasticScalar(result)
            couple_stochastic_results((wrapped,), stochastic_inputs)
            return wrapped
        return scalar_or_array(result)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        from scipy.stats import hypergeom

        self._validate_probability_inputs(u)
        ngood, nbad, n_draws = self._param_values
        m = ngood + nbad
        n = ngood
        u_values = u.values if isinstance(u, StochasticScalar) else u
        result = _scipy_on_backend(hypergeom.ppf, u_values, m, n, n_draws)
        stochastic_inputs = [value for value in (u, *self._params.values()) if isinstance(value, StochasticScalar)]
        if stochastic_inputs:
            wrapped = StochasticScalar(result)
            couple_stochastic_results((wrapped,), stochastic_inputs)
            return wrapped
        return scalar_or_array(result)

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        ngood, nbad, n_draws = self._param_values
        return StochasticScalar(
            _sample_rng(rng, "hypergeometric", n_sims, t.cast(int, ngood), t.cast(int, nbad), t.cast(int, n_draws))
        )


class Bernoulli(Binomial):
    r"""Bernoulli Distribution.

    The probability mass function (PMF) is:

    .. math::

        P(X = k) = p^k (1-p)^{1-k}, \quad k = 0, 1

    where :math:`0 \leq p \leq 1` is the probability of success.

    Models a single trial with two possible outcomes: success (1) or failure (0).
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        n: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Bernoulli]:
        """Estimate distribution parameters from observed values.

        Args:
            n: Number of trials; Bernoulli fitting requires one trial.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
        """
        if n not in (None, 1):
            raise ValueError("Bernoulli has exactly one trial")
        return fit_remaining(cls, observations, weights=weights, uncertainty_method=uncertainty_method)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(self, p: DistributionParameter) -> None:
        """Initialize Bernoulli distribution.

        Args:
            p: Probability of success.
        """
        super().__init__(n=1, p=p)


# --- Continuous Distributions ---


class GPD(DistributionBase):
    r"""Generalized Pareto Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \begin{cases}
        1 - \left(1 + \frac{\xi(x-\mu)}{\sigma}\right)^{-1/\xi} & \text{for } \xi \neq 0 \\
        1 - \exp\left(-\frac{x-\mu}{\sigma}\right) & \text{for } \xi = 0
        \end{cases}

    where :math:`\xi` is the shape parameter, :math:`\sigma` is the scale parameter,
    and :math:`\mu` is the location parameter.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        free_location: bool = False,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
    ) -> FitResult[GPD]:
        """Fit a GPD with the location fixed at threshold or estimated.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            free_location: Estimate the GPD location rather than fixing it at the reporting threshold.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            free_location=free_location,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        shape: DistributionParameter,
        scale: DistributionParameter,
        loc: DistributionParameter,
    ) -> None:
        """Initialize GPD distribution.

        Args:
            shape: Shape parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(shape=shape, scale=scale, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """

        def evaluate(x, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            x, shape, scale, loc = (xp.asarray(value) for value in (x, shape, scale, loc))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                z = (x - loc) / scale
                safe_shape = xp.where(shape == 0, 1.0, shape)
                product = xp.where(shape == 0, 0.0, shape * z)
                log_survival = xp.where(shape == 0, -z, -xp.log1p(product) / safe_shape)
                result = -xp.expm1(log_survival)
                result = xp.where((shape < 0) & (product <= -1), 1.0, result)
                result = xp.where(z < 0, 0.0, result)
                return xp.where(scale > 0, result, xp.nan)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """

        def evaluate(u, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                u: Resolved cumulative probability or array of probabilities.
            """
            u, shape, scale, loc = (xp.asarray(value) for value in (u, shape, scale, loc))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                y = -xp.log1p(-u)
                safe_shape = xp.where(shape == 0, 1.0, shape)
                z = xp.where(shape == 0, y, xp.expm1(safe_shape * y) / safe_shape)
                return xp.where((scale > 0) & (u >= 0) & (u <= 1), loc + scale * z, xp.nan)

        return _special_call(evaluate, u, *self._params.values())


class Burr(DistributionBase):
    r"""Burr Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = 1 - \left[1 + \left(\frac{x-\mu}{\sigma}\right)^c\right]^{-k}, \quad x > \mu

    where :math:`c` is the power parameter, :math:`k` is the shape parameter,
    :math:`\sigma` is the scale parameter, and :math:`\mu` is the location parameter.

    Parameters:
        power: The power parameter :math:`c`.
        shape: The shape parameter :math:`k`.
        scale: The scale parameter :math:`\sigma`.
        loc: The location parameter :math:`\mu`.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Burr]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        power: DistributionParameter,
        shape: DistributionParameter,
        scale: DistributionParameter,
        loc: DistributionParameter,
    ) -> None:
        """Initialize Burr distribution.

        Args:
            power: Power parameter.
            shape: Shape parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(power=power, shape=shape, scale=scale, loc=loc)

    def _probability_terms(self, x: t.Any, index: int, *, logarithmic: bool) -> t.Any:
        """Evaluate the selected probability kernel while preserving stochastic coupling.

        Args:
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.
            x: Value at which to evaluate the probability or density.
        """

        def evaluate(x, power, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                power: Positive exponent of the scaled loss.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            result = _burr_terms(x, power, shape, scale, loc, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """

        def evaluate(u, power, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                power: Positive exponent of the scaled loss.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                u: Resolved cumulative probability or array of probabilities.
            """
            u, power, shape, scale, loc = (xp.asarray(v) for v in (u, power, shape, scale, loc))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                y = -xp.log1p(-u) / shape
                # log(expm1(y)) without overflow for large y.
                log_term = y + xp.log(-xp.expm1(-y))
                result = loc + scale * xp.exp(log_term / power)
                valid = (power > 0) & (shape > 0) & (scale > 0) & (u >= 0) & (u <= 1)
                return xp.where(valid, result, xp.nan)

        return _special_call(evaluate, u, *self._params.values())


class GeneralizedBetaPrime(DistributionBase):
    r"""Generalized beta prime distribution (GB2).

    This is a flexible positive severity distribution with separate control over
    the shape near zero and the heaviness of the upper tail. Its CDF is

    .. math::

        F(x) = I_{z(x)}(p,q), \qquad
        z(x) = \frac{(x/b)^a}{1+(x/b)^a}, \qquad x > 0,

    where I is the regularized incomplete beta function. Its density is

    .. math::

        f(x) = \frac{a}{b B(p,q)}
        \frac{(x/b)^{ap-1}}{[1+(x/b)^a]^{p+q}}, \qquad x > 0.

    The r-th moment exists when -ap < r < aq and equals

    .. math::

        E[X^r] = b^r \frac{B(p+r/a,\ q-r/a)}{B(p,q)}.

    Burr XII is the special case p=1, and the log-logistic distribution
    has p=q=1. The upper-tail power exponent is aq.

    Parameters:
        a: Positive power parameter.
        b: Positive scale parameter.
        p: Positive first beta shape parameter.
        q: Positive second beta shape parameter.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[GeneralizedBetaPrime]:
        """Fit positive severity observations by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Calculate the theoretical expected severity above the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        a: DistributionParameter,
        b: DistributionParameter,
        p: DistributionParameter,
        q: DistributionParameter,
    ) -> None:
        """Initialize a generalized beta prime severity distribution.

        Args:
            a: Positive power of the scaled loss.
            b: Positive scale of the loss.
            p: Positive lower-tail beta shape parameter.
            q: Upper-tail beta-prime shape parameter.
        """
        for name, value in (("a", a), ("b", b), ("p", p), ("q", q)):
            raw = value.values if isinstance(value, StochasticScalar) else value
            values = xp.asarray(raw)
            if not bool(xp.all(xp.isfinite(values) & (values > 0))):
                raise ValueError(f"{name} must be positive and finite")
        super().__init__(a=a, b=b, p=p, q=q)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability of a claim severity not exceeding x.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        a, b, p, q = self._params.values()
        # Avoid division by zero outside the positive support. Evaluate the
        # complementary beta tail above the scale to avoid rounding z to one.
        positive = np.greater(x, 0)
        safe_x = np.where(positive, x, b)
        z = 1 / (1 + (b / safe_x) ** a)
        w = 1 / (1 + (safe_x / b) ** a)
        lower = _special_call(special.betainc, p, q, z)
        upper = _special_call(special.betainc, q, p, w)
        return t.cast(ReturnType, np.where(positive, np.where(np.greater(x, b), 1 - upper, lower), 0.0))

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute the severity quantile at probability u.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        a, b, p, q = self._params.values()
        # Invert the smaller beta tail to retain accuracy for high severity quantiles.
        upper_tail = np.greater(u, 0.5)
        probability = np.minimum(u, 1 - u)
        first_shape = np.where(upper_tail, q, p)
        second_shape = np.where(upper_tail, p, q)
        z = _special_call(special.betaincinv, first_shape, second_shape, probability)
        ratio = np.where(upper_tail, np.divide(1 - z, z), np.divide(z, 1 - z))
        result = b * np.power(ratio, 1 / a)
        return t.cast(ReturnType, scalar_or_array(result))

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Sample via a ratio of independent unit-scale gamma variates.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        a, b, p, q = self._param_values
        return StochasticScalar(_sample_generalized_beta_prime(rng, n_sims, a, b, p, q))


class Beta(DistributionBase):
    r"""Beta Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = I_{(x-\mu)/\sigma}(\alpha, \beta) =
            \frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}
            \int_0^{(x-\mu)/\sigma} t^{\alpha-1}(1-t)^{\beta-1} dt

    where :math:`I_x(\alpha, \beta)` is the regularized incomplete beta function,
    :math:`\Gamma` is the gamma function, :math:`\alpha` and :math:`\beta` are shape parameters,
    :math:`\sigma` is the scale parameter, and :math:`\mu` is the location parameter.

    Parameters:
        alpha: Alpha shape parameter :math:`\alpha > 0`.
        beta: Beta shape parameter :math:`\beta > 0`.
        scale: Scale parameter :math:`\sigma` (default 1.0).
        loc: Location parameter :math:`\mu` (default 0.0).
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> FitResult[Beta]:
        """Estimate distribution parameters from observed values.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            loc: Location shift applied to the distribution.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            scale: Positive scale parameter of the distribution.
            threshold: Optional left-truncation level; None uses the complete lower support.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_remaining(
            cls,
            observations,
            weights=weights,
            censored=censored,
            threshold=threshold,
            loc=loc,
            scale=scale,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(
        self,
        alpha: DistributionParameter,
        beta: DistributionParameter,
        scale: DistributionParameter = 1.0,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize beta distribution.

        Args:
            alpha: Alpha parameter.
            beta: Beta parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(alpha=alpha, beta=beta, scale=scale, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        alpha, beta, scale, loc = self._params.values()
        return _special_call(betainc, alpha, beta, (x - loc) / scale)  # type: ignore[return-type]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        alpha, beta, scale, loc = self._params.values()
        return _special_call(betaincinv, alpha, beta, u) * scale + loc  # type: ignore[return-type]

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        alpha, beta, scale, loc = self._param_values
        return StochasticScalar(_sample_scaled_beta(rng, n_sims, alpha, beta, scale, loc))


class MBBEFD(DistributionBase):
    r"""Bernegger's MBBEFD distribution on the interval :math:`[0,1]`.

    This is the :math:`(g,b)` parameterisation of the Maxwell-Boltzmann,
    Bose-Einstein and Fermi-Dirac distribution class introduced by Bernegger
    for exposure rating. For finite :math:`g>1`, :math:`b>0`, :math:`b\ne1`
    and :math:`gb\ne1`, its cumulative distribution function is

    .. math::

        F(x) =
        \begin{cases}
        0, & x \leq 0, \\
        1 - \dfrac{(1-b)b^x}
        {(g-1)b + (1-gb)b^x}, & 0 < x < 1, \\
        1, & x \geq 1.
        \end{cases}

    The density of the continuous part on :math:`(0,1)` is

    .. math::

        f(x) = -\frac{(1-b)(g-1)\log(b)b^{1+x}}
        {\left((g-1)b+(1-gb)b^x\right)^2}.

    There is also an atom at total loss:

    .. math::

        \Pr(X=1)=\frac{1}{g},
        \qquad F(1^-)=1-\frac{1}{g}.

    Consequently, the quantile function in the main parameter region is

    .. math::

        F^{-1}(u) =
        \begin{cases}
        1 - \dfrac{\log\left(
        \dfrac{gb-1}{g-1}+
        \dfrac{1-b}{(1-u)(g-1)}
        \right)}{\log(b)}, & 0 \leq u < 1-1/g, \\
        1, & 1-1/g \leq u \leq 1.
        \end{cases}

    The limiting CDFs used when the main expression is indeterminate are

    .. math::

        F(x) = \frac{(g-1)x}{1+(g-1)x}
        \quad (b=1),
        \qquad
        F(x) = 1-b^x
        \quad (gb=1),

    for :math:`0<x<1`. If :math:`g=1` or :math:`b=0`, the distribution is a
    point mass at one.

    Its exposure curve is the normalized limited expected value

    .. math::

        G(x) = \frac{E[\min(X,x)]}{E[X]}
        = \frac{\log\left(
        \dfrac{(g-1)b+(1-gb)b^x}{1-b}
        \right)}{\log(gb)},
        \qquad 0 \leq x \leq 1.

    The corresponding mean is

    .. math::

        E[X] = \frac{(1-b)\log(gb)}{(1-gb)\log(b)}.

    The parameters satisfy :math:`g \geq 1` and :math:`b \geq 0` and are
    required to be finite by this implementation.

    Parameters:
        g: Reciprocal of the total-loss probability.
        b: Shape parameter.

    References:
        Bernegger, S. (1997). The Swiss Re Exposure Curves and the MBBEFD
        Distribution Class. ASTIN Bulletin 27(1), 99--111.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[MBBEFD]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_remaining(
            cls,
            observations,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(
        self,
        g: DistributionParameter,
        b: DistributionParameter,
    ) -> None:
        """Initialize the MBBEFD distribution.

        Args:
            g: Reciprocal of the total-loss probability.
            b: Shape parameter.
        """
        super().__init__(g=g, b=b)

    @classmethod
    def from_c(cls, c: DistributionParameter) -> MBBEFD:
        r"""Construct the one-parameter Swiss Re curve associated with :math:`c`.

        The conversion is :math:`g=\exp((0.78+0.12c)c)` and
        :math:`b=\exp(3.1-0.15(1+c)c)`.

        Args:
            c: Swiss Re curve parameter.

        Returns:
            MBBEFD distribution with the corresponding ``g`` and ``b`` values.
        """
        g = t.cast(DistributionParameter, np.exp((0.78 + 0.12 * c) * c))
        b = t.cast(DistributionParameter, np.exp(3.1 - 0.15 * (1 + c) * c))
        return cls(g=g, b=b)

    def _validated_params(self) -> tuple[t.Any, t.Any]:
        """Return parameters after checking the admissible region."""
        g, b = self._param_values
        g = xp.asarray(g)
        b = xp.asarray(b)
        if bool(xp.any(~xp.isfinite(g))) or bool(xp.any(g < 1)):
            raise ValueError("g must be finite and greater than or equal to 1.")
        if bool(xp.any(~xp.isfinite(b))) or bool(xp.any(b < 0)):
            raise ValueError("b must be finite and greater than or equal to 0.")
        return g, b

    def _wrap_result(
        self,
        result: t.Any,
        argument: DistributionParameter,
    ) -> ReturnType:
        """Preserve stochastic coupling for array-valued results.

        Args:
            argument: Probability-function input used to preserve simulation coupling.
            result: Calculated probability or quantile, before wrapping with stochastic metadata.
        """
        candidates = (argument, *self._params.values())
        stochastic_inputs = [value for value in candidates if isinstance(value, StochasticScalar)]
        if not stochastic_inputs:
            return t.cast(ReturnType, scalar_or_array(result))

        wrapped = StochasticScalar(result)
        couple_stochastic_results((wrapped,), stochastic_inputs)
        return wrapped

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative distribution function, including the atom at one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        g, b = self._validated_params()
        values = xp.asarray(x.values if isinstance(x, StochasticScalar) else x)
        degenerate = (g == 1) | (b == 0)
        b_one = xp.isclose(b, 1, rtol=TOLERANCE, atol=TOLERANCE)
        bg_one = xp.isclose(b * g, 1, rtol=TOLERANCE, atol=TOLERANCE)

        safe_g = xp.where(degenerate, 2.0, g)
        safe_b = xp.where(degenerate | b_one | bg_one, 2.0, b)
        limit_b = xp.where(degenerate | b_one, 0.5, b)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            main = 1 - (1 - safe_b) * safe_b**values / ((safe_g - 1) * safe_b + (1 - safe_g * safe_b) * safe_b**values)
            b_limit = 1 - 1 / (1 + (g - 1) * values)
            bg_limit = 1 - limit_b**values

        interior = xp.where(
            degenerate,
            0.0,
            xp.where(b_one, b_limit, xp.where(bg_one, bg_limit, main)),
        )
        result = xp.where(values <= 0, 0.0, xp.where(values >= 1, 1.0, interior))
        return self._wrap_result(result, x)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute the inverse CDF, returning one across the total-loss atom.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        g, b = self._validated_params()
        probabilities = xp.asarray(u.values if isinstance(u, StochasticScalar) else u)
        degenerate = (g == 1) | (b == 0)
        b_one = xp.isclose(b, 1, rtol=TOLERANCE, atol=TOLERANCE)
        bg_one = xp.isclose(b * g, 1, rtol=TOLERANCE, atol=TOLERANCE)

        safe_g = xp.where(degenerate, 2.0, g)
        safe_b = xp.where(degenerate | b_one | bg_one, 2.0, b)
        limit_b = xp.where(degenerate | b_one, 0.5, b)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            main_argument = (safe_g * safe_b - 1) / (safe_g - 1) + ((1 - safe_b) / ((1 - probabilities) * (safe_g - 1)))
            main = 1 - xp.log(main_argument) / xp.log(safe_b)
            b_limit = probabilities / ((1 - probabilities) * (safe_g - 1))
            bg_limit = xp.log1p(-probabilities) / xp.log(limit_b)

        below_atom = xp.where(
            degenerate,
            1.0,
            xp.where(b_one, b_limit, xp.where(bg_one, bg_limit, main)),
        )
        result = xp.where(
            (probabilities < 0) | (probabilities > 1),
            xp.nan,
            xp.where(
                degenerate | (probabilities >= 1 - 1 / g),
                1.0,
                xp.where(probabilities == 0, 0.0, below_atom),
            ),
        )
        return self._wrap_result(result, u)

    def exposure_curve(self, x: DistributionParameter) -> ReturnType:
        r"""Compute the normalized limited expected value curve.

        The exposure curve is :math:`G(x)=E[\min(X,x)]/E[X]`.

        Args:
            x: Policy limit as a proportion of the maximum loss.

        Returns:
            Proportion of expected loss below the policy limit.
        """
        g, b = self._validated_params()
        values = xp.asarray(x.values if isinstance(x, StochasticScalar) else x)
        degenerate = (g == 1) | (b == 0)
        b_one = xp.isclose(b, 1, rtol=TOLERANCE, atol=TOLERANCE)
        bg_one = xp.isclose(b * g, 1, rtol=TOLERANCE, atol=TOLERANCE)

        safe_g = xp.where(degenerate, 2.0, g)
        safe_b = xp.where(degenerate | b_one | bg_one, 2.0, b)
        limit_b = xp.where(degenerate | b_one, 0.5, b)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            numerator = (safe_g - 1) * safe_b + (1 - safe_g * safe_b) * safe_b**values
            main = xp.log(numerator / (1 - safe_b)) / xp.log(safe_g * safe_b)
            b_limit = xp.log1p((safe_g - 1) * values) / xp.log(safe_g)
            bg_limit = (1 - limit_b**values) / (1 - limit_b)

        interior = xp.where(
            degenerate,
            values,
            xp.where(b_one, b_limit, xp.where(bg_one, bg_limit, main)),
        )
        result = xp.where(values <= 0, 0.0, xp.where(values >= 1, 1.0, interior))
        return self._wrap_result(result, x)

    def mean(self) -> ReturnType:
        r"""Return the expected damage ratio :math:`E[X]`.

        For the main parameter region,

        .. math::

            E[X] = \frac{(1-b)\log(gb)}{(1-gb)\log(b)}.

        The corresponding continuous limits are used for ``b=1`` and
        ``gb=1``. The degenerate boundary ``g=1`` or ``b=0`` has mean one.
        """
        g, b = self._validated_params()
        degenerate = (g == 1) | (b == 0)
        b_one = xp.isclose(b, 1, rtol=TOLERANCE, atol=TOLERANCE)
        bg_one = xp.isclose(b * g, 1, rtol=TOLERANCE, atol=TOLERANCE)

        safe_g = xp.where(degenerate, 2.0, g)
        safe_b = xp.where(degenerate | b_one | bg_one, 2.0, b)
        limit_g = xp.where(degenerate, 2.0, g)
        limit_b = xp.where(degenerate | b_one, 0.5, b)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            main = (1 - safe_b) * xp.log(safe_g * safe_b) / ((1 - safe_g * safe_b) * xp.log(safe_b))
            b_limit = xp.log(limit_g) / (limit_g - 1)
            bg_limit = (1 - limit_b) / (-xp.log(limit_b))

        result = xp.where(
            degenerate,
            1.0,
            xp.where(b_one, b_limit, xp.where(bg_one, bg_limit, main)),
        )
        return self._wrap_result(result, 0.0)


class LogLogistic(DistributionBase):
    r"""Log-Logistic Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \frac{y}{1 + y}, \quad \text{where } y = \left(\frac{x-\mu}{\sigma}\right)^\alpha, \quad x > \mu

    where :math:`\alpha` is the shape parameter, :math:`\sigma` is the scale parameter,
    and :math:`\mu` is the location parameter.

    Parameters:
        shape: Shape parameter :math:`\alpha`.
        scale: Scale parameter :math:`\sigma`.
        loc: Location parameter :math:`\mu` (default 0.0).
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[LogLogistic]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        shape: DistributionParameter,
        scale: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize log-logistic distribution.

        Args:
            shape: Shape parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(shape=shape, scale=scale, loc=loc)

    def _probability_terms(self, x: t.Any, index: int, *, logarithmic: bool) -> t.Any:
        """Evaluate the selected probability kernel while preserving stochastic coupling.

        Args:
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.
            x: Value at which to evaluate the probability or density.
        """

        def evaluate(x, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            result = _burr_terms(x, shape, 1.0, scale, loc, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        shape, scale, loc = self._params.values()
        result = scale * ((u / (1 - u)) ** (1 / shape)) + loc
        return result


class Normal(DistributionBase):
    r"""Normal (Gaussian) Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \Phi\left(\frac{x - \mu}{\sigma}\right) =
            \frac{1}{2}\left[1 + \text{erf}\left(
            \frac{x - \mu}{\sigma\sqrt{2}}\right)\right]

    where :math:`\Phi` is the standard normal CDF, :math:`\mu` is the mean,
    and :math:`\sigma > 0` is the standard deviation.

    The probability density function is:

    .. math::

        f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
    ) -> FitResult[Normal]:
        """Estimate distribution parameters from observed values.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Optional left-truncation level; None uses the complete lower support.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_remaining(
            cls,
            observations,
            weights=weights,
            censored=censored,
            threshold=threshold,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(self, mu: DistributionParameter, sigma: DistributionParameter) -> None:
        """Initialize normal distribution.

        Args:
            mu: Mean parameter.
            sigma: Standard deviation parameter.
        """
        super().__init__(mu=mu, sigma=sigma)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        self._validate_probability_inputs(x)
        mu, sigma = self._params.values()
        arg = (x - mu) / sigma
        return _special_call(special.ndtr, arg)  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        self._validate_probability_inputs(u)
        mu, sigma = self._params.values()
        return _special_call(special.ndtri, u) * sigma + mu


class Logistic(DistributionBase):
    r"""Logistic Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \frac{1}{1 + e^{-(x-\mu)/\sigma}}

    where :math:`\mu` is the location parameter and :math:`\sigma > 0` is the
    scale parameter.

    The logistic distribution has heavier tails than the normal distribution.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
    ) -> FitResult[Logistic]:
        """Estimate distribution parameters from observed values.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Optional left-truncation level; None uses the complete lower support.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_remaining(
            cls,
            observations,
            weights=weights,
            censored=censored,
            threshold=threshold,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(self, mu: DistributionParameter, sigma: DistributionParameter) -> None:
        """Initialize logistic distribution.

        Args:
            mu: Location parameter.
            sigma: Scale parameter.
        """
        super().__init__(mu=mu, sigma=sigma)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        self._validate_probability_inputs(x)
        mu, sigma = self._params.values()
        return t.cast(ReturnType, 1 / (1 + np.exp(-(x - mu) / sigma)))

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        self._validate_probability_inputs(u)
        mu, sigma = self._params.values()
        return t.cast(ReturnType, mu + sigma * np.log(u / (1 - u)))


class LogNormal(DistributionBase):
    r"""Log-Normal Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \Phi\left(\frac{\ln(x) - \mu}{\sigma}\right)

    where :math:`\Phi` is the standard normal CDF, :math:`\mu` is the mean of
    the logarithm of the variable, and :math:`\sigma > 0` is the standard deviation
    of the logarithm.

    If :math:`Y = \ln(X)` is normally distributed with mean :math:`\mu` and
    standard deviation :math:`\sigma`, then :math:`X` follows a log-normal distribution.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[LogNormal]:
        """Fit this distribution by maximum likelihood, with truncation and censoring.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(self, mu: DistributionParameter, sigma: DistributionParameter) -> None:
        """Initialize log-normal distribution.

        Args:
            mu: Mean of the logged variable.
            sigma: Standard deviation of the logged variable.
        """
        super().__init__(mu=mu, sigma=sigma)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        self._validate_probability_inputs(x)
        mu, sigma = self._params.values()
        result = _special_call(special.ndtr, (np.log(x) - mu) / sigma)
        return result

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        self._validate_probability_inputs(u)
        mu, sigma = self._params.values()
        return np.exp(_special_call(special.ndtri, u) * sigma + mu)


class Gamma(DistributionBase):
    r"""Gamma Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \frac{1}{\Gamma(\alpha)} \gamma\left(\alpha, \frac{x-\mu}{\theta}\right), \quad x > \mu

    where :math:`\Gamma(\alpha)` is the gamma function, :math:`\gamma(\alpha, z)` is the
    lower incomplete gamma function, :math:`\alpha` is the shape parameter,
    :math:`\theta` is the scale parameter, and :math:`\mu` is the location parameter.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Gamma]:
        """Fit this distribution by maximum likelihood, with truncation and censoring.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        alpha: DistributionParameter,
        theta: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize gamma distribution.

        Args:
            alpha: Shape parameter.
            theta: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(alpha=alpha, theta=theta, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        self._validate_probability_inputs(x)
        alpha, theta, loc = self._params.values()
        return _special_call(special.gammainc, alpha, (x - loc) / theta)  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        self._validate_probability_inputs(u)
        alpha, theta, loc = self._params.values()
        result = _special_call(special.gammaincinv, alpha, u) * theta + loc
        return result

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        alpha, theta, loc = self._param_values
        return StochasticScalar(_sample_shifted_gamma(rng, n_sims, alpha, theta, loc))


class NonCentralChiSquared(DistributionBase):
    r"""Noncentral chi-squared distribution.

    The noncentral chi-squared distribution with degrees of freedom
    :math:`\nu>0` and noncentrality parameter :math:`\lambda\geq0` has density

    .. math::

        f(x) = \frac{1}{2}\exp\left(-\frac{x+\lambda}{2}\right)
        \left(\frac{x}{\lambda}\right)^{\nu/4-1/2}
        I_{\nu/2-1}\left(\sqrt{\lambda x}\right),
        \qquad x>0,

    for :math:`\lambda>0`, where :math:`I_a` is the modified Bessel function
    of the first kind. Equivalently, its CDF can be written as the Poisson
    mixture

    .. math::

        F(x) = \exp\left(-\frac{\lambda}{2}\right)
        \sum_{j=0}^{\infty}
        \frac{(\lambda/2)^j}{j!}
        P\left(\frac{\nu}{2}+j,\frac{x}{2}\right),

    where :math:`P(a,z)` is the regularized lower incomplete gamma function.
    When :math:`\lambda=0`, this reduces to the central chi-squared
    distribution. Its first two moments are

    .. math::

        E[X]=\nu+\lambda,
        \qquad
        \operatorname{Var}(X)=2(\nu+2\lambda).

    Parameters:
        df: Degrees of freedom :math:`\nu>0`.
        nonc: Noncentrality parameter :math:`\lambda\geq0`.

    Notes:
        Random generation supports both CPU and GPU execution. CDF and inverse
        CDF evaluation are currently supported on the CPU only.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
    ) -> FitResult[NonCentralChiSquared]:
        """Estimate distribution parameters from observed values.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Optional left-truncation level; None uses the complete lower support.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_remaining(
            cls,
            observations,
            weights=weights,
            censored=censored,
            threshold=threshold,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(
        self,
        df: DistributionParameter,
        nonc: DistributionParameter,
    ) -> None:
        """Initialize a noncentral chi-squared distribution.

        Args:
            df: Positive degrees of freedom.
            nonc: Non-negative noncentrality parameter.
        """
        super().__init__(df=df, nonc=nonc)

    def _validated_params(self) -> tuple[t.Any, t.Any]:
        """Return parameters after checking the admissible region."""
        df, nonc = self._param_values
        if bool(xp.any(xp.asarray(df) <= 0)):
            raise ValueError("df must be strictly positive.")
        if bool(xp.any(xp.asarray(nonc) < 0)):
            raise ValueError("nonc must be greater than or equal to 0.")
        return df, nonc

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        if xp.__name__ == "cupy":
            raise NotImplementedError("NonCentralChiSquared CDF is not supported on GPU.")
        self._validated_params()
        return _special_call(
            special.chndtr,
            x,
            self._params["df"],
            self._params["nonc"],
        )  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        if xp.__name__ == "cupy":
            raise NotImplementedError("NonCentralChiSquared inverse CDF is not supported on GPU.")
        self._validated_params()
        return _special_call(
            special.chndtrix,
            u,
            self._params["df"],
            self._params["nonc"],
        )  # type: ignore[return-value]

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate random samples on the backend used by the random generator.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        df, nonc = self._validated_params()
        return StochasticScalar(_sample_rng(rng, "noncentral_chisquare", n_sims, df, nonc))


class InverseGamma(DistributionBase):
    r"""Inverse Gamma Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = 1 - \frac{1}{\Gamma(\alpha)} \gamma\left(\alpha,
            \frac{\theta}{x-\mu}\right), \quad x > \mu

    where :math:`\Gamma(\alpha)` is the gamma function,
    :math:`\gamma(\alpha, z)` is the lower incomplete gamma function,
    :math:`\alpha > 0` is the shape parameter, :math:`\theta > 0` is the
    scale parameter, and :math:`\mu` is the location parameter.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseGamma]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        alpha: DistributionParameter,
        theta: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize inverse gamma distribution.

        Args:
            alpha: Shape parameter.
            theta: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(alpha=alpha, theta=theta, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        alpha, theta, loc = self._params.values()
        return _special_call(special.gammaincc, alpha, np.divide(theta, (x - loc)))  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        alpha, theta, loc = self._params.values()
        return t.cast(ReturnType, np.divide(theta, _special_call(special.gammainccinv, alpha, u)) + loc)


class Pareto(DistributionBase):
    r"""Pareto Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = 1 - \left(\frac{x_m}{x}\right)^\alpha, \quad x \geq x_m

    where :math:`\alpha > 0` is the shape parameter (tail index) and
    :math:`x_m > 0` is the scale parameter (minimum value).

    The Pareto distribution is a power-law probability distribution often used
    to model heavy-tailed phenomena in actuarial science and economics.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Pareto]:
        """Fit this distribution by maximum likelihood, with truncation and censoring.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(self, shape: DistributionParameter, scale: DistributionParameter) -> None:
        """Initialize Pareto distribution.

        Args:
            shape: Shape parameter.
            scale: Scale parameter.
        """
        super().__init__(shape=shape, scale=scale)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        shape, scale = self._params.values()
        return 1 - (x / scale) ** (-shape)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        shape, scale = self._params.values()
        return (1 - u) ** (-1 / shape) * scale


class Paralogistic(DistributionBase):
    r"""ParaLogistic Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = 1 - \left[1 + \left(\frac{x-\mu}{\sigma}\right)^\alpha\right]^{-\alpha},
            \quad x > \mu

    where :math:`\alpha > 0` is the shape parameter, :math:`\sigma > 0` is the
    scale parameter, and :math:`\mu` is the location parameter.

    Parameters:
        shape: Shape parameter :math:`\alpha`.
        scale: Scale parameter :math:`\sigma`.
        loc: Location parameter :math:`\mu` (default 0).
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Paralogistic]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        shape: DistributionParameter,
        scale: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize paralogistic distribution.

        Args:
            shape: Shape parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(shape=shape, scale=scale, loc=loc)

    def _probability_terms(self, x: t.Any, index: int, *, logarithmic: bool) -> t.Any:
        """Evaluate the selected probability kernel while preserving stochastic coupling.

        Args:
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.
            x: Value at which to evaluate the probability or density.
        """

        def evaluate(x, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            result = _burr_terms(x, shape, shape, scale, loc, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        shape, scale, loc = self._params.values()
        return loc + scale * (((1 - u) ** (-1 / shape)) - 1) ** (1 / shape)


class InverseBurr(DistributionBase):
    r"""Inverse Burr Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \left[\frac{\left(\frac{x-\mu}{\sigma}\right)^\tau}
            {1 + \left(\frac{x-\mu}{\sigma}\right)^\tau}\right]^\alpha

    where :math:`\tau > 0` is the power parameter, :math:`\alpha > 0` is the shape
    parameter, :math:`\sigma > 0` is the scale parameter, and :math:`\mu` is the
    location parameter.

    Parameters:
        power: Power parameter :math:`\tau`.
        shape: Shape parameter :math:`\alpha`.
        scale: Scale parameter :math:`\sigma`.
        loc: Location parameter :math:`\mu`.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseBurr]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        power: DistributionParameter,
        shape: DistributionParameter,
        scale: DistributionParameter,
        loc: DistributionParameter,
    ) -> None:
        """Initialize inverse Burr distribution.

        Args:
            power: Power parameter.
            shape: Shape parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(power=power, shape=shape, scale=scale, loc=loc)
        self._power = power
        self._shape = shape
        self._scale = scale
        self._loc = loc

    def _probability_terms(self, x: t.Any, index: int, *, logarithmic: bool) -> t.Any:
        """Evaluate the selected probability kernel while preserving stochastic coupling.

        Args:
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.
            x: Value at which to evaluate the probability or density.
        """

        def evaluate(x, power, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                power: Positive exponent of the scaled loss.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            result = _burr_terms(x, power, shape, scale, loc, inverse=True, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        # Transform quantile u using shape parameter
        u_transformed = np.float_power(u, (-1 / self._shape))

        # Calculate intermediate term for power transformation
        power_base = u_transformed - 1

        # Apply inverse power transformation
        power_transformed = np.float_power(power_base, (-1 / self._power))

        # Scale and translate the result
        return self._scale * power_transformed + self._loc  # type: ignore[no-any-return]


class InverseParalogistic(DistributionBase):
    r"""Inverse ParaLogistic Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \left[\frac{\left(\frac{x-\mu}{\sigma}\right)^\alpha}
            {1 + \left(\frac{x-\mu}{\sigma}\right)^\alpha}\right]^\alpha,
            \quad x > \mu

    where :math:`\alpha > 0` is the shape parameter, :math:`\sigma > 0` is the
    scale parameter, and :math:`\mu` is the location parameter.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseParalogistic]:
        """Fit the distribution using right-censored, left-truncated observations.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Compute the mean residual loss above the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        shape: DistributionParameter,
        scale: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize inverse paralogistic distribution.

        Args:
            shape: Shape parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(shape=shape, scale=scale, loc=loc)

    def _probability_terms(self, x: t.Any, index: int, *, logarithmic: bool) -> t.Any:
        """Evaluate the selected probability kernel while preserving stochastic coupling.

        Args:
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.
            x: Value at which to evaluate the probability or density.
        """

        def evaluate(x, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            result = _burr_terms(x, shape, shape, scale, loc, inverse=True, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        params = tuple(self._params.values())
        shape_val = params[0]
        scale_val = params[1]
        loc_val = params[2]
        y = u ** (1 / shape_val)
        return loc_val + scale_val * (y / (1 - y)) ** (1 / shape_val)


class Weibull(DistributionBase):
    r"""Weibull Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = 1 - \exp\left[-\left(\frac{x-\mu}{\sigma}\right)^\alpha\right], \quad x > \mu

    where :math:`\alpha > 0` is the shape parameter, :math:`\sigma > 0` is the
    scale parameter, and :math:`\mu` is the location parameter.

    The Weibull distribution is widely used in reliability engineering and
    failure analysis.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Weibull]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(self, shape: float, scale: float, loc: float = 0) -> None:
        """Initialize Weibull distribution.

        Args:
            shape: Shape parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(shape=shape, scale=scale, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """

        def evaluate(x, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            x, shape, scale, loc = (xp.asarray(v) for v in (x, shape, scale, loc))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                z = xp.maximum((x - loc) / scale, 0.0)
                result = -xp.expm1(-(z**shape))
                return xp.where((shape > 0) & (scale > 0), result, xp.nan)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """

        def evaluate(u, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                u: Resolved cumulative probability or array of probabilities.
            """
            u, shape, scale, loc = (xp.asarray(v) for v in (u, shape, scale, loc))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = loc + scale * (-xp.log1p(-u)) ** (1 / shape)
                return xp.where((shape > 0) & (scale > 0) & (u >= 0) & (u <= 1), result, xp.nan)

        return _special_call(evaluate, u, *self._params.values())


class InverseWeibull(DistributionBase):
    r"""Inverse Weibull Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \exp\left[-\left(\frac{x-\mu}{\sigma}\right)^{-\alpha}\right],
            \quad x > \mu

    where :math:`\alpha > 0` is the shape parameter, :math:`\sigma > 0` is the
    scale parameter, and :math:`\mu` is the location parameter.

    Also known as the Fréchet distribution.

    Parameters:
        shape: Shape parameter :math:`\alpha`.
        scale: Scale parameter :math:`\sigma`.
        loc: Location parameter :math:`\mu`.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseWeibull]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(self, shape: float, scale: float, loc: float = 0) -> None:
        """Initialize inverse Weibull distribution.

        Args:
            shape: Shape parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(shape=shape, scale=scale, loc=loc)
        self._shape = shape
        self._scale = scale
        self._loc = loc

    def _probability_terms(self, x: t.Any, index: int, *, logarithmic: bool) -> t.Any:
        """Evaluate the selected probability kernel while preserving stochastic coupling.

        Args:
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.
            x: Value at which to evaluate the probability or density.
        """

        def evaluate(x, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            result = _inverse_weibull_terms(x, shape, scale, loc, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        return self._loc + self._scale * (-1 / np.log(u)) ** (1 / self._shape)  # type: ignore[return-value]


class LogGamma(DistributionBase):
    r"""Log-gamma severity distribution, with log(X) gamma distributed.

    For X >= 1, F(x) = P(Y <= log(x)) where Y follows a Gamma
    distribution with shape alpha and scale beta. When beta >= 1,
    the expectation of X is infinite.
    """

    def __init__(self, alpha: DistributionParameter, beta: DistributionParameter) -> None:
        """Initialise a log-gamma distribution with positive parameters.

        Args:
            alpha: First shape parameter of the distribution.
            beta: Positive scale of the underlying log-loss gamma variable.
        """
        super().__init__(alpha=alpha, beta=beta)

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[LogGamma]:
        """Estimate a log-gamma distribution by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the expected loss in excess of the given threshold.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log-gamma cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """

        def evaluate(values: t.Any, alpha: t.Any, beta: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                alpha: First shape parameter of the distribution.
                beta: Positive scale of the underlying log-loss gamma variable.
                values: Values of the categories in their specified order.
            """
            values, alpha, beta = (xp.asarray(v) for v in (values, alpha, beta))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                z = xp.log(xp.maximum(values, 1.0)) / beta
                result = special.gammainc(alpha, z)
                return xp.where((alpha > 0) & (beta > 0), xp.where(values >= 1.0, result, 0.0), xp.nan)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute log-gamma quantiles from the inverse incomplete gamma.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """

        def evaluate(values: t.Any, alpha: t.Any, beta: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                alpha: First shape parameter of the distribution.
                beta: Positive scale of the underlying log-loss gamma variable.
                values: Values of the categories in their specified order.
            """
            values, alpha, beta = (xp.asarray(v) for v in (values, alpha, beta))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = xp.exp(beta * special.gammaincinv(alpha, values))
                valid = (alpha > 0) & (beta > 0) & (values >= 0) & (values <= 1)
                return xp.where(valid, result, xp.nan)

        return _special_call(evaluate, u, *self._params.values())


class GEV(DistributionBase):
    r"""Generalized Extreme Value Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \begin{cases}
        \exp\left[-\left(1 + \xi\frac{x-\mu}{\sigma}\right)^{-1/\xi}\right]
            & \text{for } \xi \neq 0 \\
        \exp\left[-\exp\left(-\frac{x-\mu}{\sigma}\right)\right]
            & \text{for } \xi = 0
        \end{cases}

    where :math:`\xi` is the shape parameter, :math:`\sigma > 0` is the scale
    parameter, and :math:`\mu` is the location parameter.

    The GEV distribution unifies the Gumbel (:math:`\xi = 0`),
    Fréchet (:math:`\xi > 0`), and Weibull (:math:`\xi < 0`) families.
    Essential for extreme value analysis in catastrophe modeling.

    Parameters:
        shape: Shape parameter :math:`\xi`.
        scale: Scale parameter :math:`\sigma`.
        loc: Location parameter :math:`\mu` (default 0).
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[GEV]:
        """Fit parameters by maximum likelihood with truncation and censoring.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Calculate the theoretical mean residual loss above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        shape: DistributionParameter,
        scale: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize GEV distribution.

        Args:
            shape: Shape parameter.
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(shape=shape, scale=scale, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """

        def evaluate(x, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            x, shape, scale, loc = (xp.asarray(value) for value in (x, shape, scale, loc))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                z = (x - loc) / scale
                safe_shape = xp.where(shape == 0, 1.0, shape)
                product = xp.where(shape == 0, 0.0, shape * z)
                log_power = xp.where(shape == 0, -z, -xp.log1p(product) / safe_shape)
                result = xp.exp(-xp.exp(log_power))
                result = xp.where((shape != 0) & (product <= -1), xp.where(shape > 0, 0.0, 1.0), result)
                return xp.where(scale > 0, result, xp.nan)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """

        def evaluate(u, shape, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                shape: Shape parameter of the distribution.
                u: Resolved cumulative probability or array of probabilities.
            """
            u, shape, scale, loc = (xp.asarray(value) for value in (u, shape, scale, loc))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                y = -xp.log(-xp.log(u))
                safe_shape = xp.where(shape == 0, 1.0, shape)
                z = xp.where(shape == 0, y, xp.expm1(safe_shape * y) / safe_shape)
                return xp.where((scale > 0) & (u >= 0) & (u <= 1), loc + scale * z, xp.nan)

        return _special_call(evaluate, u, *self._params.values())


class StudentsT(DistributionBase):
    r"""Student's t Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \frac{1}{2} + \frac{x\Gamma\left(\frac{\nu+1}{2}\right)}
            {\sqrt{\pi\nu}\Gamma\left(\frac{\nu}{2}\right)}
            \,_2F_1\left(\frac{1}{2}, \frac{\nu+1}{2}; \frac{3}{2};
            -\frac{x^2}{\nu}\right)

    where :math:`\nu > 0` is the degrees of freedom parameter,
    :math:`\Gamma` is the gamma function, and :math:`_2F_1` is the
    hypergeometric function.

    For the non-standardized version with location :math:`\mu` and
    scale :math:`\sigma`, substitute :math:`x \to (x-\mu)/\sigma`.

    The Student's t distribution has heavier tails than the normal distribution,
    making it useful for modeling extreme events in financial and operational risk.

    Parameters:
        nu: Degrees of freedom :math:`\nu`.
        mu: Location parameter :math:`\mu` (default 0).
        sigma: Scale parameter :math:`\sigma` (default 1).
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
    ) -> FitResult[StudentsT]:
        """Estimate distribution parameters from observed values.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Optional left-truncation level; None uses the complete lower support.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_remaining(
            cls,
            observations,
            weights=weights,
            censored=censored,
            threshold=threshold,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(
        self,
        nu: DistributionParameter,
        mu: DistributionParameter = 0.0,
        sigma: DistributionParameter = 1.0,
    ) -> None:
        """Initialize Student's t distribution.

        Args:
            nu: Degrees of freedom.
            mu: Location parameter.
            sigma: Scale parameter.
        """
        super().__init__(nu=nu, mu=mu, sigma=sigma)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        nu, mu, sigma = self._params.values()
        z = (x - mu) / sigma
        # Use the relationship between t CDF and incomplete beta function
        # F(t; ν) = 1/2 + t * Γ((ν+1)/2) / (√(νπ) * Γ(ν/2)) * 2F1(...)
        # Or equivalently: F(t; ν) = 1 - 1/2 * I_{ν/(ν+t²)}(ν/2, 1/2) for t > 0
        x_pos = np.abs(z)
        p = _special_call(betainc, nu / 2, 0.5, nu / (nu + x_pos**2)) / 2
        result = np.where(z >= 0, 1 - p, p)
        return result  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        nu, mu, sigma = self._params.values()

        # Use the relationship between t-distribution and Beta distribution
        # to support GPU execution via betaincinv.
        # For X ~ t(nu), let Y = 2 * min(u, 1-u).
        # Then |X| = sqrt(nu * (1 / I^{-1}_Y(nu/2, 1/2) - 1))

        p_tilde = np.minimum(u, 1 - u)
        y = 2 * p_tilde
        x_beta = _special_call(betaincinv, nu / 2, 0.5, y)
        x_sq = nu * (1 / x_beta - 1)
        x = np.sqrt(x_sq)
        sign = np.sign(u - 0.5)

        return mu + sigma * sign * x

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the active backend's Student's t sampler.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        nu, mu, sigma = self._param_values
        return StochasticScalar(_sample_students_t(rng, n_sims, nu, mu, sigma))


class InverseGaussian(DistributionBase):
    r"""Inverse Gaussian (Wald) Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \Phi\left(\sqrt{\frac{\lambda}{x}}
            \left(\frac{x}{\mu}-1\right)\right)
            + \exp\left(\frac{2\lambda}{\mu}\right)
            \Phi\left(-\sqrt{\frac{\lambda}{x}}
            \left(\frac{x}{\mu}+1\right)\right)

    where :math:`\Phi` is the standard normal CDF, :math:`\mu > 0` is the mean
    parameter, and :math:`\lambda > 0` is the shape parameter.

    The inverse Gaussian distribution is widely used in operational risk modeling
    (Basel II) and for first passage time problems.

    Parameters:
        mu: Mean parameter :math:`\mu`.
        lambda_: Shape parameter :math:`\lambda`.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseGaussian]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        mu: DistributionParameter,
        lambda_: DistributionParameter,
    ) -> None:
        """Initialize inverse Gaussian distribution.

        Args:
            mu: Mean parameter.
            lambda_: Shape parameter.
        """
        super().__init__(mu=mu, lambda_=lambda_)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        mu, lambda_ = self._params.values()
        sqrt_lambda_x = np.sqrt(lambda_ / x)
        term1 = _special_call(special.ndtr, sqrt_lambda_x * (x / mu - 1))
        term2 = np.exp(2 * lambda_ / mu) * _special_call(special.ndtr, -sqrt_lambda_x * (x / mu + 1))
        return term1 + term2

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Uses numerical root finding since there is no closed form.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        # For inverse Gaussian, there's no closed-form inverse CDF
        # We'll need to use numerical methods or approximations
        # This is a simplified implementation that may need scipy optimize
        raise NotImplementedError(
            "Inverse CDF for InverseGaussian requires numerical methods. "
            "Use the generate() method for sampling instead."
        )

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the algorithm from Michael, Schucany, and Haas.

        Reference:
            Michael, J. R., Schucany, W. R. and Haas, R. W. (1976).
            Generating random variates using transformations with multiple roots.
            The American Statistician 30, 88-90.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        mu, lambda_ = self._param_values
        return StochasticScalar(_sample_inverse_gaussian(rng, n_sims, mu, lambda_))


class GeneralizedInverseGaussian(DistributionBase):
    r"""Generalized inverse Gaussian distribution.

    Let :math:`Y=X-\mu`, where :math:`\mu` is the location parameter. The
    probability density function is

    .. math::

        f_X(x) =
        \begin{cases}
        \dfrac{(\psi / \chi)^{p / 2}}
        {2K_p(\sqrt{\chi\psi})}
        y^{p-1}
        \exp\left[-\dfrac{1}{2}\left(
        \dfrac{\chi}{y}+\psi y
        \right)\right], & y>0, \\
        0, & y\leq0,
        \end{cases}

    where :math:`p\in\mathbb{R}`, :math:`\chi>0`, :math:`\psi>0`, and
    :math:`K_\nu` is the modified Bessel function of the second kind. All
    power moments of :math:`Y` exist and satisfy

    .. math::

        E[Y^r] =
        \left(\frac{\chi}{\psi}\right)^{r/2}
        \frac{K_{p+r}(\sqrt{\chi\psi})}
        {K_p(\sqrt{\chi\psi})}.

    In particular,

    .. math::

        E[X] = \mu +
        \sqrt{\frac{\chi}{\psi}}
        \frac{K_{p+1}(\sqrt{\chi\psi})}
        {K_p(\sqrt{\chi\psi})},

    and

    .. math::

        \operatorname{Var}(X) = \frac{\chi}{\psi}
        \left[
        \frac{K_{p+2}(\sqrt{\chi\psi})}
        {K_p(\sqrt{\chi\psi})}
        -
        \left(
        \frac{K_{p+1}(\sqrt{\chi\psi})}
        {K_p(\sqrt{\chi\psi})}
        \right)^2
        \right].

    This parameterisation includes the inverse Gaussian distribution with
    mean :math:`m` and shape :math:`\lambda_{IG}` when

    .. math::

        p=-\frac{1}{2},
        \qquad \chi=\lambda_{IG},
        \qquad \psi=\frac{\lambda_{IG}}{m^2}.

    Parameters:
        p: Index parameter :math:`p`.
        chi: Reciprocal scale parameter :math:`\chi`.
        psi: Scale parameter :math:`\psi`.
        loc: Location parameter :math:`\mu` (default 0).

    Notes:
        CDF evaluation, inverse CDF evaluation, and random generation are
        currently supported on the CPU only.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[GeneralizedInverseGaussian]:
        """Fit parameters by maximum likelihood with truncation and censoring.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Calculate the theoretical mean residual loss above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        p: DistributionParameter,
        chi: DistributionParameter,
        psi: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize generalized inverse Gaussian distribution.

        Args:
            p: Index parameter.
            chi: Positive reciprocal scale parameter.
            psi: Positive scale parameter.
            loc: Location parameter.
        """
        super().__init__(p=p, chi=chi, psi=psi, loc=loc)

    def _scipy_params(self) -> tuple[t.Any, t.Any, t.Any, t.Any]:
        """Convert the GIG parameters to SciPy's parameterisation."""
        if xp.__name__ == "cupy":
            raise NotImplementedError("GeneralizedInverseGaussian is not supported on GPU.")

        p, chi, psi, loc = self._param_values
        if bool(np.any(chi <= 0)):
            raise ValueError("chi must be strictly positive.")
        if bool(np.any(psi <= 0)):
            raise ValueError("psi must be strictly positive.")
        scipy_shape = np.sqrt(chi * psi)
        scipy_scale = np.sqrt(chi / psi)
        return p, scipy_shape, scipy_scale, loc

    def _wrap_result(
        self,
        result: t.Any,
        argument: DistributionParameter | np.ndarray,
    ) -> ReturnType | np.ndarray:
        """Preserve array shape and stochastic coupling.

        Args:
            argument: Probability-function input used to preserve simulation coupling.
            result: Calculated probability or quantile, before wrapping with stochastic metadata.
        """
        candidates = (argument, *self._params.values())
        stochastic_inputs = [value for value in candidates if isinstance(value, StochasticScalar)]
        if not stochastic_inputs:
            return scalar_or_array(result)

        wrapped = StochasticScalar(result)
        couple_stochastic_results((wrapped,), stochastic_inputs)
        return wrapped

    @t.overload
    def cdf(self, x: DistributionParameter) -> ReturnType: ...

    @t.overload
    def cdf(self, x: np.ndarray) -> np.ndarray | StochasticScalar: ...

    @override
    def cdf(self, x: DistributionParameter | np.ndarray) -> ReturnType | np.ndarray:
        """Compute cumulative probabilities, reusing intervals for fixed parameters.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        p, scipy_shape, scipy_scale, loc = self._scipy_params()
        validate_stochastic_axes(value for value in (x, *self._params.values()) if isinstance(value, StochasticScalar))
        values = x.values if isinstance(x, StochasticScalar) else x
        if all(np.ndim(parameter) == 0 for parameter in (p, scipy_shape, scipy_scale, loc)):
            standardized = (np.asarray(values, dtype=float) - loc) / scipy_scale
            logcdf, _ = _gig_log_probabilities(standardized, float(p), float(scipy_shape))
            result = np.exp(logcdf)
        else:
            # With stochastic parameters each scenario can have a different
            # density, so the interval integrals cannot generally be reused.
            result = geninvgauss.cdf(values, p, scipy_shape, loc=loc, scale=scipy_scale)
        return self._wrap_result(result, x)

    @t.overload
    def invcdf(self, u: DistributionParameter) -> ReturnType: ...

    @t.overload
    def invcdf(self, u: np.ndarray) -> np.ndarray | StochasticScalar: ...

    @override
    def invcdf(self, u: DistributionParameter | np.ndarray) -> ReturnType | np.ndarray:
        """Compute inverse cumulative probabilities.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        p, scipy_shape, scipy_scale, loc = self._scipy_params()
        validate_stochastic_axes(value for value in (u, *self._params.values()) if isinstance(value, StochasticScalar))
        values = u.values if isinstance(u, StochasticScalar) else u
        result = geninvgauss.ppf(values, p, scipy_shape, loc=loc, scale=scipy_scale)
        return self._wrap_result(result, u)

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate random samples using SciPy's GIG sampler.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        p, scipy_shape, scipy_scale, loc = self._scipy_params()
        return StochasticScalar(_sample_generalized_inverse_gaussian(rng, n_sims, p, scipy_shape, scipy_scale, loc))


class Exponential(DistributionBase):
    r"""Exponential Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = 1 - \exp\left(-\frac{x-\mu}{\sigma}\right), \quad x > \mu

    where :math:`\sigma > 0` is the scale parameter (mean) and :math:`\mu` is the
    location parameter.

    The exponential distribution is memoryless and commonly used to model
    waiting times.

    Parameters:
        scale: Scale parameter :math:`\sigma`.
        loc: Location parameter :math:`\mu` (default 0).
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Exponential]:
        """Fit the distribution using right-censored, left-truncated observations.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Compute the mean residual loss above the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(self, scale: DistributionParameter, loc: DistributionParameter = 0.0) -> None:
        """Initialize exponential distribution.

        Args:
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(scale=scale, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Evaluate the cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        scale, loc = self._params.values()
        y = (x - loc) / scale
        return -np.expm1(-y)  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        scale, loc = self._params.values()
        return loc + scale * (-np.log(1 - u))  # type: ignore[return-value]


class Uniform(DistributionBase):
    r"""Uniform distribution on a numeric interval or between two dates.

    For date bounds, every calendar date in the inclusive interval has equal
    probability. Datetime bounds give a continuous uniform distribution, with
    timestamps represented to microsecond precision.

    Parameters:
        a: Lower bound.
        b: Upper bound, of the same kind as `a`.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[t.Any] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Uniform]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed values used to estimate the distribution parameters.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
        """
        return fit_remaining(cls, observations, weights=weights, uncertainty_method=uncertainty_method)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(
        self,
        a: float | dt.date | np.datetime64,
        b: float | dt.date | np.datetime64,
    ) -> None:
        """Initialize a numeric, calendar-date or datetime uniform distribution.

        Args:
            a: Lower endpoint of the uniform support.
            b: Upper endpoint of the uniform support.
        """
        super().__init__(a=t.cast(t.Any, a), b=t.cast(t.Any, b))
        is_date_a = isinstance(a, (dt.date, np.datetime64))
        is_date_b = isinstance(b, (dt.date, np.datetime64))
        if is_date_a != is_date_b:
            raise TypeError("Uniform bounds must both be numbers or both be dates")
        self._date_unit: str | None = None
        if is_date_a:

            def has_time(value: dt.date | np.datetime64) -> bool:
                """Determine whether the date value contains a time component.

                Args:
                    value: Date or timestamp to inspect for non-midnight time information.
                """
                if isinstance(value, dt.datetime):
                    return True
                if isinstance(value, np.datetime64):
                    return np.datetime_data(value.dtype)[0] not in ("Y", "M", "W", "D")
                return False

            unit: t.Literal["D", "us"] = "us" if has_time(t.cast(t.Any, a)) or has_time(t.cast(t.Any, b)) else "D"
            self._date_unit = unit
            self._date_start = np.datetime64(t.cast(dt.date | np.datetime64, a), unit)
            end = np.datetime64(t.cast(dt.date | np.datetime64, b), unit)
            if np.isnat(self._date_start) or np.isnat(end):
                raise ValueError("Uniform date bounds cannot be NaT")
            self._date_span = int((end - self._date_start) / np.timedelta64(1, unit))
            if self._date_span < 0:
                raise ValueError("Uniform upper date bound must not precede lower bound")

    @override
    def cdf(self, x: t.Any) -> ReturnType:
        """Compute the cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        a, b = self._params.values()
        if self._date_unit is None:
            return (x - a) / (b - a)
        source = x.values if isinstance(x, StochasticScalar) else x
        ticks = (
            np.asarray(asnumpy(source), dtype=f"datetime64[{self._date_unit}]") - self._date_start
        ) / np.timedelta64(1, t.cast(t.Literal["D", "us"], self._date_unit))
        if self._date_unit == "D":
            result = np.clip((ticks + 1) / (self._date_span + 1), 0.0, 1.0)
        elif self._date_span == 0:
            result = np.where(ticks >= 0, 1.0, 0.0)
        else:
            result = np.clip(ticks / self._date_span, 0.0, 1.0)
        if isinstance(x, StochasticScalar):
            wrapped = StochasticScalar(np.atleast_1d(result))
            couple_stochastic_results((wrapped,), (x,))
            return wrapped
        return t.cast(ReturnType, result.item() if np.ndim(result) == 0 else result)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute a uniform quantile, returning dates for date bounds.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        a, b = self._params.values()
        if self._date_unit is None:
            return a + (b - a) * u
        source = u.values if isinstance(u, StochasticScalar) else u
        probability = np.asarray(asnumpy(source), dtype=float)
        if np.any(~np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
            raise ValueError("Quantile probabilities must lie between 0 and 1")
        if self._date_unit == "D":
            offsets = np.floor(probability * (self._date_span + 1))
        else:
            offsets = np.floor(probability * self._date_span)
        offsets = np.minimum(offsets, self._date_span).astype("int64")
        result = self._date_start + offsets.astype(f"timedelta64[{self._date_unit}]")
        if isinstance(u, StochasticScalar):
            wrapped = StochasticScalar(np.atleast_1d(result))
            couple_stochastic_results((wrapped,), (u,))
            return wrapped
        return t.cast(ReturnType, result.item() if np.ndim(result) == 0 else result)


class Categorical(DistributionBase):
    """Distribution over an ordered collection of string or date labels.

    The supplied order defines the cumulative probabilities used by `cdf`
    and `invcdf`.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[t.Any] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        values: t.Sequence[t.Any] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Categorical]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed values used to estimate the distribution parameters.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            values: Values of the categories in their specified order.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
        """
        return fit_remaining(cls, observations, weights=weights, values=values, uncertainty_method=uncertainty_method)

    def __init__(
        self,
        values: t.Sequence[str | dt.date | np.datetime64],
        probabilities: t.Sequence[float] | None = None,
    ) -> None:
        """Initialize a distribution of category labels and their probabilities.

        Args:
            probabilities: Probability mass assigned to each category, in category order.
            values: Values of the categories in their specified order.
        """
        super().__init__()
        if len(values) == 0:
            raise ValueError("At least one category is required")
        self._values = stochastic_array(values)
        if self._values.dtype.kind not in "USM":
            raise TypeError("Categories must be strings or dates")
        if self._values.dtype.kind == "M" and np.isnat(self._values).any():
            raise ValueError("Category dates cannot contain NaT")
        if len(set(self._values.tolist())) != len(self._values):
            raise ValueError("Category labels must be unique")
        self._lookup = {label: i for i, label in enumerate(self._values.tolist())}
        weights = (
            np.full(len(values), 1.0 / len(values)) if probabilities is None else np.asarray(probabilities, dtype=float)
        )
        if weights.shape != (len(values),) or np.any(~np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Category probabilities must be finite, nonnegative and match the labels")
        if not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-10):
            raise ValueError("Category probabilities must sum to one")
        weights = weights / weights.sum()
        self._last_positive = int(np.flatnonzero(weights > 0)[-1])
        self._cumulative = np.cumsum(weights)
        self._cumulative[self._last_positive :] = 1.0

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Return the category corresponding to each cumulative probability.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        source = u.values if isinstance(u, StochasticScalar) else u
        p = np.asarray(asnumpy(source), dtype=float)
        if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
            raise ValueError("Quantile probabilities must lie between 0 and 1")
        index = np.minimum(np.searchsorted(self._cumulative, p, side="right"), self._last_positive)
        result = self._values[index]
        if isinstance(u, StochasticScalar):
            wrapped = StochasticScalar(np.atleast_1d(result))
            couple_stochastic_results((wrapped,), (u,))
            return wrapped
        return t.cast(ReturnType, result)

    @override
    def cdf(self, x: t.Any) -> ReturnType:
        """Return cumulative probability at the category's position.

        Args:
            x: Category label at which to evaluate the cumulative probability.
        """
        source = x.values if isinstance(x, StochasticScalar) else x
        labels = np.asarray(asnumpy(source))
        if self._values.dtype.kind == "M":
            # Normalize Python dates to the stored datetime unit.
            labels = stochastic_array(np.atleast_1d(labels)).astype(self._values.dtype).reshape(labels.shape)
        positions = np.fromiter(
            (self._lookup.get(label, -1) for label in labels.ravel().tolist()),
            dtype=np.intp,
            count=labels.size,
        ).reshape(labels.shape)
        if np.any(positions < 0):
            raise ValueError("Unknown category")
        result = self._cumulative[positions]
        if isinstance(x, StochasticScalar):
            wrapped = StochasticScalar(np.atleast_1d(result))
            couple_stochastic_results((wrapped,), (x,))
            return wrapped
        return t.cast(ReturnType, result)


class InverseExponential(DistributionBase):
    r"""Inverse Exponential Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \exp\left(-\frac{\sigma}{x-\mu}\right), \quad x > \mu

    where :math:`\sigma > 0` is the scale parameter and :math:`\mu` is the
    location parameter.

    Parameters:
        scale (float): Scale parameter.
        loc (float): Location parameter (default 0).
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseExponential]:
        """Fit the distribution using right-censored, left-truncated observations.

        Args:
            censored: Indicators of right-censoring at the recorded observation values.
            observations: Observed values used to estimate the distribution parameters.
            optimizer: Numerical optimisation method; analytical estimators do not require an optimiser.
            optimizer_options: Additional options passed to the selected optimiser.
            threshold: Left-truncation threshold for the conditional likelihood.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.
            initial_parameters: Optional starting values in natural distribution parameters.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Compute the mean residual loss above the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.
        """
        return mean_excess(self, threshold)

    def __init__(self, scale: float, loc: float = 0) -> None:
        """Initialize inverse exponential distribution.

        Args:
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(scale=scale, loc=loc)

    def _probability_terms(self, x: t.Any, index: int, *, logarithmic: bool) -> t.Any:
        """Evaluate the selected probability kernel while preserving stochastic coupling.

        Args:
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.
            x: Value at which to evaluate the probability or density.
        """

        def evaluate(x, scale, loc):
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                loc: Location shift applied to the distribution.
                scale: Positive scale parameter of the distribution.
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
            """
            result = _inverse_weibull_terms(x, 1.0, scale, loc, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.
        """
        scale, loc = self._params.values()
        return loc - scale / np.log(u)  # type: ignore[return-value]


# --- Distribution Generator Classes ---

AVAILABLE_DISCRETE_DISTRIBUTIONS: dict[str, t.Any] = {
    "bernoulli": Bernoulli,
    "poisson": Poisson,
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
    "gev": GEV,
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

    def lev(self, limit: float | np.ndarray) -> float | np.ndarray:
        """Delegate limited expected value to the wrapped distribution.

        Args:
            limit: Policy limit or array of limits in the same units as the loss.
        """
        return self.this_distribution.lev(limit)

    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Delegate to wrapped distribution.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        return self.this_distribution.cdf(x)

    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Delegate to wrapped distribution.

        Args:
            u: Cumulative probability in the interval from zero to one.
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
        """
        return self.this_distribution.generate(n_sims, rng)


class DiscreteDistributionGenerator(DistributionGeneratorBase):
    """Discrete distribution generator instantiated by name."""

    def __init__(self, distribution_name: str, parameters: list[DistributionParameter]) -> None:
        """Initialize discrete distribution by name.

        Args:
            distribution_name: Name of the discrete distribution.
            parameters: Distribution parameters.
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
        """
        distribution_name = distribution_name.lower()
        if distribution_name not in AVAILABLE_CONTINUOUS_DISTRIBUTIONS:
            raise ValueError(
                f"Distribution {distribution_name} must be one of {list(AVAILABLE_CONTINUOUS_DISTRIBUTIONS.keys())}"
            )
        distribution_cls = AVAILABLE_CONTINUOUS_DISTRIBUTIONS[distribution_name]
        super().__init__(distribution_cls(*parameters))


# Keep weighted model averaging separate from the individual distribution families.
from .model_averaging import ModelAveragingResult as ModelAveragingResult  # noqa: E402
from .model_averaging import WeightedDistribution as WeightedDistribution  # noqa: E402
