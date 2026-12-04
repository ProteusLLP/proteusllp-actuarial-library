"""Fit options and the result container returned by distribution fitting."""

from __future__ import annotations

import typing as t
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

if t.TYPE_CHECKING:
    from ..distributions import DistributionBase
    from ..fitting_uncertainty import AsymptoticParameterUncertainty


_T = t.TypeVar("_T", bound="DistributionBase", covariant=True)


class UncertaintyMethod(str, Enum):
    """Optional frequentist parameter uncertainty attached to a fit result.

    Attributes:
        NONE: Retain fitted point estimates only.
        ASYMPTOTIC: Estimate joint parameter covariance using the fitted likelihood.
    """

    NONE = "none"
    ASYMPTOTIC = "asymptotic"


class OptimizerMethod(str, Enum):
    """Numerical optimizer for severity maximum-likelihood estimation.

    Attributes:
        NELDER_MEAD: Derivative-free simplex optimisation.
        L_BFGS_B: Limited-memory quasi-Newton optimisation with bound support.
    """

    NELDER_MEAD = "Nelder-Mead"
    L_BFGS_B = "L-BFGS-B"


class _FitMethod(str, Enum):
    """Stable estimator labels; FitResult exposes their string values.

    Attributes:
        MLE: Numerical maximum likelihood.
        ANALYTIC: Closed-form maximum likelihood.
        PROFILE: Profile maximum likelihood over a reduced parameter space.
        INTEGER: Maximum likelihood over discrete parameter candidates.
        ENDPOINT: Maximum likelihood from sample support endpoints.
        MULTINOMIAL: Maximum likelihood from observed category frequencies.
    """

    MLE = "mle"
    ANALYTIC = "analytic_mle"
    PROFILE = "profile_mle"
    INTEGER = "integer_mle"
    ENDPOINT = "endpoint_mle"
    MULTINOMIAL = "multinomial_mle"


@dataclass(frozen=True)
class FitResult(t.Generic[_T]):
    """Parameter estimates and likelihood diagnostics for a fitted distribution.

    The likelihood is conditional on exceeding `threshold`. A censored
    observation contributes its conditional survival probability. AICc uses
    the total frequency weight when weights are non-negative integers;
    otherwise it is NaN because a frequency-sample interpretation is absent.

    Attributes:
        distribution: Distribution instantiated at the fitted parameters.
        parameters: Estimated natural parameters, including any fixed support values.
        log_likelihood: Maximised weighted conditional log-likelihood.
        aic: Akaike information criterion.
        aicc: Small-sample corrected AIC, or NaN when unavailable.
        converged: Whether the selected estimator reported convergence.
        n_observations: Number of positive-weight observation rows used.
        n_censored: Number of right-censored observation rows used.
        threshold: Left-truncation threshold used in the likelihood.
        method: Identifier for the estimation method.
        uncertainty: Optional joint asymptotic parameter uncertainty.
        n_parameters: Number of independently estimated parameters.
        warnings: Diagnostics for potentially limiting or extreme estimates.
        optimizer: Numerical optimiser that produced the result, if applicable.
        optimizer_fallback: Whether L-BFGS-B required a simplex fallback.
        threshold_specified: Whether truncation was used; severity fitting treats only positive
            thresholds as truncation, while other continuous families distinguish None from zero.
    """

    distribution: _T
    parameters: dict[str, t.Any]
    log_likelihood: float
    aic: float
    aicc: float
    converged: bool
    n_observations: int
    n_censored: int
    threshold: float
    method: str = _FitMethod.MLE.value
    uncertainty: AsymptoticParameterUncertainty[_T] | None = field(default=None, repr=False, compare=False)
    n_parameters: int = field(default=-1, kw_only=True)
    warnings: tuple[str, ...] = field(default=(), kw_only=True)
    optimizer: str | None = field(default=None, kw_only=True)
    optimizer_fallback: bool = field(default=False, kw_only=True)
    threshold_specified: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        """Preserve compatibility with callers constructing older FitResult objects."""
        if self.n_parameters == -1:
            object.__setattr__(self, "n_parameters", round((self.aic + 2 * self.log_likelihood) / 2))

    @property
    def at_boundary(self) -> bool:
        """Whether numerical diagnostics indicate a possible limiting fit."""
        return bool(self.warnings)

    def asymptotic_uncertainty(
        self,
        observations: t.Sequence[float] | np.ndarray,
        *,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> AsymptoticParameterUncertainty[_T]:
        """Estimate joint parameter covariance from the fitted likelihood.

        Supply the same observations, censoring and frequency weights used
        for fitting. The default point-estimate distribution is unchanged.
        The resulting object can create a PAL distribution whose parameters
        vary together by simulation path.

        Args:
            observations: Recorded observations used in the fitting calculation.
            censored: Indicators that observations are right-censored at their recorded values.
            weights: Original nonnegative integer frequency weights used for fitting;
                zero-weight observations are excluded.

        Returns:
            Joint observed-information uncertainty estimate, with covariance, marginal intervals
            and methods for drawing coupled parameters and distributions.
        """
        from ..fitting_uncertainty import asymptotic_parameter_uncertainty

        return asymptotic_parameter_uncertainty(self, observations, censored=censored, weights=weights)


@dataclass(frozen=True)
class FitResultWithUncertainty(FitResult[_T]):
    """A successful fit with joint parameter uncertainty.

    Attributes:
        uncertainty: Joint asymptotic parameter uncertainty, always available.
    """

    uncertainty: AsymptoticParameterUncertainty[_T] = field(kw_only=True, repr=False, compare=False)
