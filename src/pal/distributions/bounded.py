"""Distributions with bounded support: Beta, MBBEFD and Uniform."""

from __future__ import annotations

import datetime as dt
import typing as t

import numpy as np

from .._compat import override
from .._maths import asnumpy, scalar_or_array, special, xp
from .._quantile_kernels import betaincinv
from ..couplings import couple_stochastic_results
from ..fitting import OptimizerMethod, UncertaintyMethod
from ..fitting_remaining import fit_remaining, mean_excess_remaining
from ..qmc import (
    _sample_scaled_beta,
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
from ._common import TOLERANCE, ReturnType, _special_call
from .base import DistributionBase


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
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> FitResultWithUncertainty[Beta]: ...

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
        loc: float = 0.0,
        scale: float = 1.0,
    ) -> FitResult[Beta]: ...

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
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
            observations: Recorded observations or censoring limits within the specified Beta support.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            threshold: Optional left-truncation level; None (default) means no truncation.
            loc: Known lower support endpoint, fixed during fitting (default 0.0).
            scale: Known positive support width, fixed during fitting (default 1.0).

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            Beta mean excess at each attachment.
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

        Returns:
            Beta cumulative probabilities at x.
        """
        alpha, beta, scale, loc = self._params.values()
        return _special_call(special.betainc, alpha, beta, (x - loc) / scale)  # type: ignore[return-type]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Beta quantiles at u, scaled and shifted to the support.
        """
        alpha, beta, scale, loc = self._params.values()
        return _special_call(betaincinv, alpha, beta, u) * scale + loc  # type: ignore[return-type]

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Stochastic scalar of scaled and shifted beta draws.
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

    References:
        Bernegger, S. (1997). The Swiss Re Exposure Curves and the MBBEFD
        Distribution Class. ASTIN Bulletin 27(1), 99--111.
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
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResultWithUncertainty[MBBEFD]: ...

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[MBBEFD]: ...

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[MBBEFD]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Observed loss fractions in (0, 1], including interior losses and total losses
                at 1.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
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

        Returns:
            MBBEFD mean excess at each attachment, accounting for the total-loss atom.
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
        """Return parameters after checking the admissible region.

        Returns:
            Validated g and b parameter values.

        Raises:
            ValueError: If g is nonfinite or below one, or b is nonfinite or negative.
        """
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
            result: Calculated probability or quantile, before wrapping with stochastic metadata.
            argument: Probability-function input used to preserve simulation coupling.

        Returns:
            Scalar or array result, or a stochastic scalar coupled to the input and
            distribution parameters.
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

        Returns:
            Cumulative probabilities at x, including the jump at one.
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

        Returns:
            Damage-ratio quantiles at u, including the total-loss atom.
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

        Returns:
            Expected damage ratio for fixed or stochastic parameters.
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


class Uniform(DistributionBase):
    r"""Uniform distribution on a numeric interval or between two dates.

    For date bounds, every calendar date in the inclusive interval has equal
    probability. Datetime bounds give a continuous uniform distribution, with
    timestamps represented to microsecond precision.
    """

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[t.Any] | np.ndarray,
        *,
        uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResultWithUncertainty[Uniform]: ...

    @classmethod
    @t.overload
    def fit(
        cls,
        observations: t.Sequence[t.Any] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Uniform]: ...

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[t.Any] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Uniform]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Numeric or calendar/date observations used to estimate support endpoints.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_remaining(cls, observations, weights=weights, uncertainty_method=uncertainty_method)

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Numeric uniform mean excess at each attachment.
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

        Raises:
            TypeError: If bounds mix numeric and date types.
            ValueError: If date bounds contain NaT or the upper date bound precedes the lower
                bound.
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

                Returns:
                    True for a datetime or a NumPy timestamp with sub-day precision.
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

        Returns:
            Cumulative probabilities, with zero below the support and one above it.
        """
        a, b = self._params.values()
        if self._date_unit is None:
            self._validate_probability_inputs(x)
            return t.cast(ReturnType, np.clip((x - a) / (b - a), 0.0, 1.0))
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

        Returns:
            Numeric or date-valued quantiles, with coupling preserved for stochastic inputs.

        Raises:
            ValueError: If date quantile probabilities lie outside the unit interval.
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
