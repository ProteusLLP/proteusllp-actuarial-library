"""Fitting entry point for the remaining distribution families."""

from __future__ import annotations

import typing as t
from dataclasses import replace

import numpy as np

from ..fitting import UncertaintyMethod
from ..fitting.optimization import _with_uncertainty

if t.TYPE_CHECKING:
    from ..fitting import FitResult, FitResultWithUncertainty
from ._common import _T, _continuous_families, _discrete_families
from .estimators import _fit_categorical, _fit_continuous, _fit_discrete, _fit_mbbefd, _fit_uniform


@t.overload
def fit_remaining(
    distribution: type[_T],
    observations: t.Sequence[t.Any] | np.ndarray,
    *,
    weights: t.Sequence[float] | np.ndarray | None = None,
    censored: t.Sequence[bool] | np.ndarray | None = None,
    threshold: float | None = None,
    uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
    **options: t.Any,
) -> FitResultWithUncertainty[_T]: ...


@t.overload
def fit_remaining(
    distribution: type[_T],
    observations: t.Sequence[t.Any] | np.ndarray,
    *,
    weights: t.Sequence[float] | np.ndarray | None = None,
    censored: t.Sequence[bool] | np.ndarray | None = None,
    threshold: float | None = None,
    uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
    **options: t.Any,
) -> FitResult[_T]: ...


def fit_remaining(
    distribution: type[_T],
    observations: t.Sequence[t.Any] | np.ndarray,
    *,
    weights: t.Sequence[float] | np.ndarray | None = None,
    censored: t.Sequence[bool] | np.ndarray | None = None,
    threshold: float | None = None,
    uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
    **options: t.Any,
) -> FitResult[_T]:
    """Fit a PAL distribution not represented by the severity fitting engine.

    Normal, logistic, Student's t, beta and noncentral chi-squared permit
    right censoring and left truncation. Other families use complete samples.
    Binomial and hypergeometric require known experiment sizes.

    Args:
        distribution: PAL distribution class to fit, from the supported non-severity families.
        observations: Recorded observations used in the fitting calculation.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        censored: Indicators that observations are right-censored at their recorded values.
        threshold: Optional left-truncation level; None (default) means no truncation.
            Only supported for the continuous families listed above.
        uncertainty_method: Parameter uncertainty method. NONE (default) retains point
            estimates; ASYMPTOTIC estimates joint covariance where supported.
        **options: Family-specific options: optimizer, optimizer_options and initial_parameters
            for numerical continuous or MBBEFD fits; loc and scale for Beta; n for Binomial;
            population_size and n_draws for HyperGeometric; values for Categorical.

    Returns:
        FitResult containing the fitted distribution, parameters and likelihood diagnostics.

    Raises:
        ValueError: If the distribution family is unsupported, or censoring or truncation is
            supplied for a family that does not support it.
    """
    if UncertaintyMethod(uncertainty_method) is not UncertaintyMethod.NONE:
        fitted = fit_remaining(
            distribution,
            observations,
            weights=weights,
            censored=censored,
            threshold=threshold,
            **options,
        )
        return _with_uncertainty(
            fitted,
            observations,
            uncertainty_method=uncertainty_method,
            censored=censored,
            weights=weights,
            threshold_specified=threshold is not None,
        )

    from .. import distributions as _distributions

    family = distribution
    if family in _continuous_families():
        return replace(
            _fit_continuous(distribution, observations, weights, censored, threshold, options),
            threshold_specified=threshold is not None,
        )
    if censored is not None or threshold is not None:
        raise ValueError(f"{family.__name__} fitting does not support truncation or censoring")
    if family in _discrete_families():
        return _fit_discrete(distribution, observations, weights, options)
    if family is _distributions.MBBEFD:
        return _fit_mbbefd(distribution, observations, weights, options)
    if family is _distributions.Uniform:
        return _fit_uniform(distribution, observations, weights, options)
    if family is _distributions.Categorical:
        return _fit_categorical(distribution, observations, weights, options)
    raise ValueError(f"Unsupported PAL fitting family: {family.__name__}")
