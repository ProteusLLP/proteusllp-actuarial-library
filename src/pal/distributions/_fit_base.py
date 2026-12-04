"""Shared fitting interfaces for distribution families with identical fit signatures."""

from __future__ import annotations

import typing as t

import numpy as np

from ..fitting import FitResult, FitResultWithUncertainty, OptimizerMethod, UncertaintyMethod, fit_distribution
from ..fitting_remaining import fit_remaining
from .base import DiscreteDistributionBase, DistributionBase

_D = t.TypeVar("_D", bound=DistributionBase)


class _SeverityFit(DistributionBase):
    """Fitting interface for a severity distribution by maximum likelihood."""

    @classmethod
    @t.overload
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResultWithUncertainty[_D]: ...

    @classmethod
    @t.overload
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[_D]: ...

    @classmethod
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[_D]:
        """Fit a severity distribution by maximum likelihood.

        Args:
            observations: Recorded losses; censored observations contain their censoring limits.
            uncertainty_method: Parameter uncertainty method; asymptotic estimates joint parameter covariance.
            optimizer: Numerical optimiser; defaults to L-BFGS-B.
            optimizer_options: Options passed to the numerical optimiser.
            initial_parameters: Optional starting estimates; omitted parameters use automatic estimates.
            threshold: Nonnegative left-truncation threshold; zero means no truncation.
            censored: Indicators that observations are right-censored at the recorded values.
            weights: Nonnegative observation weights; None gives equal weights.

        Returns:
            Fitted distribution, likelihood diagnostics and requested parameter uncertainty.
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


class _AnalyticalSeverityFit(DistributionBase):
    """Fitting interface for a severity distribution with a closed-form maximum-likelihood estimator."""

    @classmethod
    @t.overload
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResultWithUncertainty[_D]: ...

    @classmethod
    @t.overload
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[_D]: ...

    @classmethod
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[_D]:
        """Fit a severity distribution with a closed-form maximum-likelihood estimator.

        Args:
            observations: Recorded losses; censored observations contain their censoring limits.
            uncertainty_method: Parameter uncertainty method; asymptotic estimates joint parameter covariance.
            optimizer: Accepted for API compatibility; ignored by the analytical estimator.
            optimizer_options: Accepted for API compatibility; ignored by the analytical estimator.
            threshold: Nonnegative left-truncation threshold; zero means no truncation.
            censored: Indicators that observations are right-censored at the recorded values.
            weights: Nonnegative observation weights; None gives equal weights.

        Returns:
            Fitted distribution, likelihood diagnostics and requested parameter uncertainty.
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


class _ContinuousFit(DistributionBase):
    """Fitting interface for a continuous distribution by maximum likelihood."""

    @classmethod
    @t.overload
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
    ) -> FitResultWithUncertainty[_D]: ...

    @classmethod
    @t.overload
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
    ) -> FitResult[_D]: ...

    @classmethod
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
    ) -> FitResult[_D]:
        """Fit a continuous distribution by maximum likelihood.

        Args:
            observations: Recorded continuous observations; censored observations contain their censoring limits.
            uncertainty_method: Parameter uncertainty method; asymptotic estimates joint parameter covariance.
            optimizer: Numerical optimiser; defaults to L-BFGS-B.
            optimizer_options: Options passed to the numerical optimiser.
            initial_parameters: Optional starting estimates; omitted parameters use automatic estimates.
            weights: Nonnegative observation weights; None gives equal weights.
            censored: Indicators that observations are right-censored at the recorded values.
            threshold: Optional left-truncation level; None means no truncation.

        Returns:
            Fitted distribution, likelihood diagnostics and requested parameter uncertainty.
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


class _DiscreteFit(DiscreteDistributionBase):
    """Fitting interface for a count distribution by maximum likelihood."""

    @classmethod
    @t.overload
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResultWithUncertainty[_D]: ...

    @classmethod
    @t.overload
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[_D]: ...

    @classmethod
    def fit(
        cls: type[_D],
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[_D]:
        """Fit a count distribution by maximum likelihood.

        Args:
            observations: Observed nonnegative integer counts.
            uncertainty_method: Parameter uncertainty method; asymptotic estimates joint parameter covariance.
            weights: Nonnegative observation weights; None gives equal weights.

        Returns:
            Fitted distribution, likelihood diagnostics and requested parameter uncertainty.
        """
        return fit_remaining(cls, observations, weights=weights, uncertainty_method=uncertainty_method)
