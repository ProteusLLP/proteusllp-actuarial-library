"""Burr family severity distributions and the generalised beta prime."""

from __future__ import annotations

import typing as t

import numpy as np

from .._compat import override
from .._maths import scalar_or_array, special, xp
from .._severity_probability import _burr_terms
from ..fitting import OptimizerMethod, UncertaintyMethod, fit_distribution, mean_excess
from ..qmc import (
    _sample_generalized_beta_prime,
)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator

if t.TYPE_CHECKING:
    from ..fitting import FitResult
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
from .base import DistributionBase


class Burr(DistributionBase):
    r"""Burr Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = 1 - \left[1 + \left(\frac{x-\mu}{\sigma}\right)^c\right]^{-k}, \quad x > \mu

    where :math:`c` is the power parameter, :math:`k` is the shape parameter,
    :math:`\sigma` is the scale parameter, and :math:`\mu` is the location parameter.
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
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            Burr conditional mean excess at each threshold.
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
            x: Value at which to evaluate the probability or density.
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.

        Returns:
            Selected probability or density, in ordinary or logarithmic form, preserving
            stochastic coupling.
        """

        def evaluate(x: t.Any, power: t.Any, shape: t.Any, scale: t.Any, loc: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
                power: Positive exponent of the scaled loss.
                shape: Shape parameter of the distribution.
                scale: Positive scale parameter of the distribution.
                loc: Location shift applied to the distribution.

            Returns:
                Selected probability kernel on the active array backend.
            """
            result = _burr_terms(x, power, shape, scale, loc, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Burr cumulative probabilities at x.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Burr survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Burr log survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Burr probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Burr log probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Burr quantiles at u.
        """

        def evaluate(u: t.Any, power: t.Any, shape: t.Any, scale: t.Any, loc: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                u: Resolved cumulative probability or array of probabilities.
                power: Positive exponent of the scaled loss.
                shape: Shape parameter of the distribution.
                scale: Positive scale parameter of the distribution.
                loc: Location shift applied to the distribution.

            Returns:
                Burr quantiles on the active array backend.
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
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            Generalized beta prime conditional mean excess at each attachment.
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

        Raises:
            ValueError: If a, b, p or q contains a nonpositive or nonfinite value.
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

        Returns:
            Generalized beta prime cumulative probabilities at x.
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

        Returns:
            Generalized beta prime severity quantiles at u.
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

        Returns:
            Stochastic scalar of generalized beta prime draws.
        """
        a, b, p, q = self._param_values
        return StochasticScalar(_sample_generalized_beta_prime(rng, n_sims, a, b, p, q))


class LogLogistic(DistributionBase):
    r"""Log-Logistic Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \frac{y}{1 + y}, \quad \text{where } y = \left(\frac{x-\mu}{\sigma}\right)^\alpha, \quad x > \mu

    where :math:`\alpha` is the shape parameter, :math:`\sigma` is the scale parameter,
    and :math:`\mu` is the location parameter.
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
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            Log-logistic conditional mean excess at each threshold.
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
            x: Value at which to evaluate the probability or density.
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.

        Returns:
            Selected probability or density, in ordinary or logarithmic form, preserving
            stochastic coupling.
        """

        def evaluate(x: t.Any, shape: t.Any, scale: t.Any, loc: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
                shape: Shape parameter of the distribution.
                scale: Positive scale parameter of the distribution.
                loc: Location shift applied to the distribution.

            Returns:
                Selected probability kernel on the active array backend.
            """
            result = _burr_terms(x, shape, 1.0, scale, loc, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Log-logistic cumulative probabilities at x.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Log-logistic survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Log-logistic log survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Log-logistic probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Log-logistic log probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Log-logistic quantiles at u.
        """
        shape, scale, loc = self._params.values()
        result = scale * ((u / (1 - u)) ** (1 / shape)) + loc
        return result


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
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Accepted for API compatibility; ignored by the analytical estimator.
            optimizer_options: Accepted for API compatibility; ignored by the analytical estimator.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            Pareto conditional mean excess at each attachment.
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

        Returns:
            Pareto cumulative probabilities at x.
        """
        shape, scale = self._params.values()
        return 1 - (x / scale) ** (-shape)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Pareto quantiles at u.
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
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            Paralogistic conditional mean excess at each threshold.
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
            x: Value at which to evaluate the probability or density.
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.

        Returns:
            Selected probability or density, in ordinary or logarithmic form, preserving
            stochastic coupling.
        """

        def evaluate(x: t.Any, shape: t.Any, scale: t.Any, loc: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
                shape: Shape parameter of the distribution.
                scale: Positive scale parameter of the distribution.
                loc: Location shift applied to the distribution.

            Returns:
                Selected probability kernel on the active array backend.
            """
            result = _burr_terms(x, shape, shape, scale, loc, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Paralogistic cumulative probabilities at x.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Paralogistic survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Paralogistic log survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Paralogistic probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Paralogistic log probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Paralogistic quantiles at u.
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
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            Inverse Burr conditional mean excess at each threshold.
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
            x: Value at which to evaluate the probability or density.
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.

        Returns:
            Selected probability or density, in ordinary or logarithmic form, preserving
            stochastic coupling.
        """

        def evaluate(x: t.Any, power: t.Any, shape: t.Any, scale: t.Any, loc: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
                power: Positive exponent of the scaled loss.
                shape: Shape parameter of the distribution.
                scale: Positive scale parameter of the distribution.
                loc: Location shift applied to the distribution.

            Returns:
                Selected probability kernel on the active array backend.
            """
            result = _burr_terms(x, power, shape, scale, loc, inverse=True, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse Burr cumulative probabilities at x.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse Burr survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse Burr log survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse Burr probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse Burr log probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Inverse Burr quantiles at u.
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
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            Inverse paralogistic conditional mean excess at each threshold.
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
            x: Value at which to evaluate the probability or density.
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.

        Returns:
            Selected probability or density, in ordinary or logarithmic form, preserving
            stochastic coupling.
        """

        def evaluate(x: t.Any, shape: t.Any, scale: t.Any, loc: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
                shape: Shape parameter of the distribution.
                scale: Positive scale parameter of the distribution.
                loc: Location shift applied to the distribution.

            Returns:
                Selected probability kernel on the active array backend.
            """
            result = _burr_terms(x, shape, shape, scale, loc, inverse=True, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse paralogistic cumulative probabilities at x.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse paralogistic survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse paralogistic log survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse paralogistic probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse paralogistic log probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Inverse paralogistic quantiles at u.
        """
        params = tuple(self._params.values())
        shape_val = params[0]
        scale_val = params[1]
        loc_val = params[2]
        y = u ** (1 / shape_val)
        return loc_val + scale_val * (y / (1 - y)) ** (1 / shape_val)
