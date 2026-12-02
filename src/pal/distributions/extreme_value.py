"""Extreme-value distributions: GPD, GEV and Weibull types."""

from __future__ import annotations

import typing as t

import numpy as np

from .._compat import override
from .._maths import xp
from .._severity_probability import _inverse_weibull_terms
from ..fitting import OptimizerMethod, UncertaintyMethod, fit_distribution, mean_excess
from ..types import DistributionParameter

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
from ..stochastic_scalar import StochasticScalar  # noqa: F401  (forward reference in DistributionParameter)
from ._common import ReturnType, _special_call
from .base import DistributionBase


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


# The Fréchet and inverse Weibull parameterisations are identical.
Frechet = InverseWeibull


class Gumbel(DistributionBase):
    """Maximum-type Gumbel distribution (GEV with shape fixed at zero)."""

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
    ) -> FitResult[Gumbel]:
        """Fit scale and location by maximum likelihood with shape fixed at zero.

        Args:
            observations: Observed values used to estimate the distribution parameters.
            uncertainty_method: Optional method for estimating joint parameter uncertainty.
            optimizer: Numerical optimisation method for scale and location.
            optimizer_options: Additional options passed to the selected optimiser.
            initial_parameters: Optional starting values in natural distribution parameters.
            threshold: Left-truncation threshold for the conditional likelihood.
            censored: Indicators of right-censoring at the recorded observation values.
            weights: Nonnegative observation weights; omitted weights give equal weight to each observation.

        Returns:
            FitResult containing the fitted scale and location, conditional likelihood
            diagnostics and any requested joint parameter uncertainty.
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

    def __init__(self, scale: DistributionParameter, loc: DistributionParameter = 0.0) -> None:
        """Initialize the Gumbel distribution.

        Args:
            scale: Positive scale parameter.
            loc: Location parameter.
        """
        super().__init__(scale=scale, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Evaluate the cumulative distribution function.

        Args:
            x: Evaluation point or coupled stochastic evaluation points.

        Returns:
            Cumulative probabilities at x, retaining stochastic input alignment.
        """
        return GEV(0.0, self._params["scale"], self._params["loc"]).cdf(x)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability between zero and one.

        Returns:
            Quantiles corresponding to u, retaining stochastic input alignment.
        """
        return GEV(0.0, self._params["scale"], self._params["loc"]).invcdf(u)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Calculate the theoretical mean residual loss above an attachment.

        Args:
            threshold: Attachment or array of attachments.

        Returns:
            Expected loss above each attachment conditional on exceeding it,
            with the threshold shape preserved.
        """
        return mean_excess(self, threshold)
