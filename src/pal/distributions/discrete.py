"""Discrete and categorical distributions."""

from __future__ import annotations

import datetime as dt
import typing as t

import numpy as np
import scipy.stats as scipy_stats

from .._compat import override
from .._maths import asnumpy, scalar_or_array, special, xp
from .._value_arrays import stochastic_array
from ..couplings import couple_stochastic_results, validate_stochastic_axes
from ..fitting import OptimizerMethod, UncertaintyMethod
from ..fitting_remaining import fit_remaining, mean_excess_remaining
from ..qmc import (
    _sample_rng,
    _scipy_on_backend,
)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator

if t.TYPE_CHECKING:
    from ..fitting import FitResult, FitResultWithUncertainty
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
from ..qmc import RandomizedQMCGenerator  # noqa: F401  (forward reference in RandomGenerator)
from ._common import ReturnType, _special_call
from ._fit_base import _DiscreteFit
from .base import DiscreteDistributionBase, DistributionBase


def _poisson_cdf(x: t.Any, mean: t.Any) -> t.Any:
    """Evaluate count probabilities including points below the Poisson support.

    Args:
        x: Evaluation points on the active backend.
        mean: Nonnegative finite means.

    Returns:
        Cumulative probabilities, preserving NaN inputs and invalid parameters.
    """
    x, mean = xp.asarray(x), xp.asarray(mean)
    result = special.pdtr(xp.maximum(x, 0), mean)
    result = xp.where(x < 0, 0.0, result)
    return xp.where(xp.isfinite(mean) & (mean >= 0) & ~xp.isnan(x), result, xp.nan)


def _binomial_cdf(x: t.Any, n: t.Any, p: t.Any) -> t.Any:
    """Evaluate binomial probabilities across and outside the finite support.

    Args:
        x: Evaluation points on the active backend.
        n: Trial counts.
        p: Success probabilities.

    Returns:
        Cumulative probabilities, preserving NaN inputs and invalid parameters.
    """
    x, n, p = xp.asarray(x), xp.asarray(n), xp.asarray(p)
    # Do not pass infinities or huge out-of-support counts to bdtr's integer
    # conversion. Only interior counts need the special-function evaluation.
    count = xp.where((x >= 0) & (x < n), x, 0.0)
    result = special.bdtr(count, n, p)
    result = xp.where(x >= n, 1.0, xp.where(x < 0, 0.0, result))
    valid = xp.isfinite(n) & (n >= 0) & (p >= 0) & (p <= 1) & ~xp.isnan(x)
    return xp.where(valid, result, xp.nan)


def _negative_binomial_cdf(x: t.Any, n: t.Any, p: t.Any) -> t.Any:
    """Evaluate the negative binomial CDF for real, not only integer, sizes.

    SciPy's nbdtr truncates n to an integer, but fitted and parameter-uncertain
    sizes are real. P(X <= k) = I_p(n, floor(k) + 1) for k >= 0, where I is the
    regularised incomplete beta function.

    Args:
        x: Evaluation points on the active backend.
        n: Positive size parameter.
        p: Success probability.

    Returns:
        Negative binomial cumulative probabilities at the integer parts of x.
    """
    x, n, p = xp.asarray(x), xp.asarray(n), xp.asarray(p)
    count = xp.floor(xp.where(xp.isfinite(x) & (x >= 0), x, 0.0))
    result = special.betainc(n, count + 1, p)
    result = xp.where(x == xp.inf, 1.0, xp.where(x < 0, 0.0, result))
    valid = xp.isfinite(n) & (n > 0) & (p > 0) & (p <= 1) & ~xp.isnan(x)
    return xp.where(valid, result, xp.nan)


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
        u: Cumulative probability in the interval from zero to one.
        *params: Distribution parameters supplied in the order required by the probability function.

    Returns:
        Nonnegative count quantiles, coupled to stochastic inputs when applicable.

    Raises:
        ValueError: If the result has an incompatible simulation count.
    """
    arguments = (u, *params)
    stochastic_args = [arg for arg in arguments if isinstance(arg, StochasticScalar)]
    target_n_sims = validate_stochastic_axes(stochastic_args)
    values = (arg.values if isinstance(arg, StochasticScalar) else arg for arg in arguments)
    result = _scipy_on_backend(function, *values)
    if isinstance(u, StochasticScalar):
        result = xp.where(u.values == 0, 0, result)
    elif u == 0:
        result = xp.zeros_like(result)
    if stochastic_args:
        if getattr(result, "ndim", None) != 1 or len(result) != target_n_sims:
            raise ValueError("Discrete quantile result has incompatible n_sims")
        wrapped = StochasticScalar(result)
        couple_stochastic_results((wrapped,), stochastic_args)
        return wrapped
    return t.cast(ReturnType, scalar_or_array(result))


def _geometric_cdf(x: t.Any, p: t.Any) -> t.Any:
    """Evaluate the zero-based geometric CDF on the active backend.

    Args:
        x: Evaluation points.
        p: Success probabilities.

    Returns:
        Cumulative probabilities at the integer parts of x.
    """
    # CuPy where requires array conditions even for scalar parameters.
    x, p = xp.asarray(x, dtype=float), xp.asarray(p, dtype=float)
    valid_p = (p > 0) & (p <= 1)
    log_q = xp.log1p(-xp.where(valid_p & (p < 1), p, 0.5))
    count = xp.maximum(xp.floor(x), 0)
    result = xp.where(x < 0, 0.0, -xp.expm1((count + 1) * log_q))
    result = xp.where((p == 1) & (x >= 0), 1.0, result)
    return xp.where(valid_p, result, xp.nan)


def _geometric_ppf(u: t.Any, p: t.Any) -> t.Any:
    """Invert the zero-based geometric CDF on the active backend.

    Args:
        u: Cumulative probabilities.
        p: Success probabilities.

    Returns:
        Nonnegative count quantiles, with infinity at one for nondegenerate laws.
    """
    u, p = xp.asarray(u, dtype=float), xp.asarray(p, dtype=float)
    valid_p = (p > 0) & (p <= 1)
    valid_u = (u >= 0) & (u <= 1)
    safe_p = xp.where(valid_p & (p < 1), p, 0.5)
    safe_u = xp.where((u > 0) & (u < 1), u, 0.5)
    log_q = xp.log1p(-safe_p)
    k = xp.maximum(xp.ceil(xp.log1p(-safe_u) / log_q) - 1, 0)
    # Correct rounding at jumps using the same CDF arithmetic.
    lower = -xp.expm1(k * log_q)
    upper = -xp.expm1((k + 1) * log_q)
    k = xp.where((k > 0) & (lower >= safe_u), k - 1, xp.where(upper < safe_u, k + 1, k))
    k = xp.where(u == 1, xp.inf, k)
    k = xp.where((u == 0) | (p == 1), 0.0, k)
    return xp.where(valid_p & valid_u, k, xp.nan)


class Geometric(_DiscreteFit):
    r"""Geometric distribution counting failures before the first success.

    The probability mass function is

    .. math::

        P(X=k)=p(1-p)^k,\quad k=0,1,2,\ldots

    for 0 < p <= 1. This is the negative binomial distribution with
    size one; unlike the trials-until-success convention, its support starts
    at zero. Sampling uses the inherited inverse-transform implementation
    with a closed-form quantile on the active CPU or GPU backend.
    """

    def __init__(self, p: DistributionParameter) -> None:
        """Initialize the geometric distribution.

        Args:
            p: Probability of success on each trial, strictly positive and at most one.
        """
        super().__init__(p=p)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative distribution function.

        Args:
            x: Evaluation point or coupled stochastic evaluation points.

        Returns:
            Geometric cumulative probabilities at x.
        """
        (p,) = self._params.values()
        return _special_call(_geometric_cdf, x, p)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Return the smallest nonnegative count whose CDF reaches u.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Geometric count quantiles at u.
        """
        (p,) = self._params.values()
        return _special_call(_geometric_ppf, u, p)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the conditional expected excess above an attachment.

        Args:
            threshold: Attachment or array of attachments.

        Returns:
            Conditional mean excess at each threshold.
        """
        return mean_excess_remaining(self, threshold)


class Poisson(_DiscreteFit):
    r"""Poisson Distribution.

    The probability mass function (PMF) is:

    .. math::

        P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}, \quad k = 0, 1, 2, \ldots

    where :math:`\lambda > 0` is the mean (and variance) of the distribution.

    The cumulative distribution function is:

    .. math::

        F(k) = e^{-\lambda} \sum_{i=0}^{\lfloor k \rfloor} \frac{\lambda^i}{i!}
    """

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Poisson conditional mean excess at each threshold.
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

        Returns:
            Poisson cumulative probabilities at x.
        """
        # scipy.special functions support array inputs despite restrictive type stubs
        (mean,) = self._params.values()
        return _special_call(_poisson_cdf, x, mean)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Return the smallest nonnegative count whose cumulative probability reaches u.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Poisson count quantiles at u.
        """
        (mean,) = self._params.values()
        return _discrete_count_ppf(scipy_stats.poisson.ppf, u, mean)

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Stochastic scalar containing Poisson draws.
        """
        (mean,) = self._param_values
        return StochasticScalar(_sample_rng(rng, "poisson", n_sims, mean))


class NegBinomial(_DiscreteFit):
    r"""Negative Binomial Distribution.

    The probability mass function (PMF) is:

    .. math::

        P(X = k) = \binom{k + r - 1}{k} p^r (1-p)^k, \quad k = 0, 1, 2, \ldots

    where :math:`r > 0` is the number of failures until stop and :math:`0 < p < 1`
    is the probability of success.

    Often used to model overdispersed count data.
    """

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Negative binomial conditional mean excess at each threshold.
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

        Returns:
            Negative binomial cumulative probabilities at x.
        """
        n, p = self._params.values()
        return _special_call(_negative_binomial_cdf, x, n, p)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Return the smallest count whose cumulative probability reaches u.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Negative binomial count quantiles at u.
        """
        n, p = self._params.values()
        return _discrete_count_ppf(scipy_stats.nbinom.ppf, u, n, p)

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Stochastic scalar containing negative binomial draws.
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
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
        n: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResultWithUncertainty[Binomial]: ...

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        n: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Binomial]: ...

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        n: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Binomial]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed nonnegative integer counts; zero counts are allowed.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            n: Required known positive integer number of trials per observed count.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_remaining(cls, observations, weights=weights, n=n, uncertainty_method=uncertainty_method)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Binomial conditional mean excess at each threshold.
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

        Returns:
            Binomial cumulative probabilities at x.
        """
        n, p = self._params.values()
        return _special_call(_binomial_cdf, x, n, p)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Return the smallest count whose cumulative probability reaches u.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Binomial count quantiles at u.
        """
        n, p = self._params.values()
        return _discrete_count_ppf(scipy_stats.binom.ppf, u, n, p)

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Stochastic scalar containing binomial draws.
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
    """

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
        population_size: int | None = None,
        n_draws: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResultWithUncertainty[HyperGeometric]: ...

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        population_size: int | None = None,
        n_draws: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[HyperGeometric]: ...

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        population_size: int | None = None,
        n_draws: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[HyperGeometric]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed nonnegative integer counts; zero counts are allowed.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            population_size: Required known positive integer population size.
            n_draws: Required known positive integer number of draws per observation, no larger than
                population_size.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            Hypergeometric conditional mean excess at each threshold.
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

        Returns:
            Hypergeometric cumulative probabilities at x.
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

        Returns:
            Hypergeometric count quantiles at u.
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

        Returns:
            Stochastic scalar containing hypergeometric draws.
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
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        n: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResultWithUncertainty[Bernoulli]: ...

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        n: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Bernoulli]: ...

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        n: int | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Bernoulli]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed nonnegative integer counts; zero counts are allowed.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Accepted for API compatibility; ignored by the analytical estimator.
            optimizer_options: Accepted for API compatibility; ignored by the analytical estimator.
            n: Optional trial count; if supplied, must equal one.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.

        Raises:
            ValueError: If n differs from one.
        """
        if n not in (None, 1):
            raise ValueError("Bernoulli has exactly one trial")
        return fit_remaining(cls, observations, weights=weights, uncertainty_method=uncertainty_method)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Bernoulli conditional mean excess at each threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(self, p: DistributionParameter) -> None:
        """Initialize Bernoulli distribution.

        Args:
            p: Probability of success.
        """
        super().__init__(n=1, p=p)


class Categorical(DistributionBase):
    """Distribution over an ordered collection of string or date labels.

    The supplied order defines the cumulative probabilities used by `cdf`
    and `invcdf`.
    """

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[t.Any] | np.ndarray,
        *,
        uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
        values: t.Sequence[t.Any] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResultWithUncertainty[Categorical]: ...

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[t.Any] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        values: t.Sequence[t.Any] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Categorical]: ...

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[t.Any] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        values: t.Sequence[t.Any] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Categorical]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed category labels used to estimate category probabilities.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            values: Optional ordered category labels; None infers labels from the observed sample.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_remaining(cls, observations, weights=weights, values=values, uncertainty_method=uncertainty_method)

    def __init__(
        self,
        values: t.Sequence[str | dt.date | np.datetime64],
        probabilities: t.Sequence[float] | None = None,
    ) -> None:
        """Initialize a distribution of category labels and their probabilities.

        Args:
            values: Values of the categories in their specified order.
            probabilities: Probability mass assigned to each category, in category order.

        Raises:
            TypeError: If category labels are not strings or dates.
            ValueError: If categories are empty, duplicated or contain NaT, or
                probabilities are invalid.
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

        Returns:
            Category labels at the supplied probabilities, preserving stochastic coupling.

        Raises:
            ValueError: If probabilities lie outside the unit interval.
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

        Returns:
            Cumulative probabilities in the specified category order.

        Raises:
            ValueError: If an input label is not a known category.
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
