"""Family resolution and input handling shared by the estimators."""

from __future__ import annotations

import typing as t

import numpy as np

from ..fitting.results import _FitMethod

if t.TYPE_CHECKING:
    from ..distributions import DistributionBase
    from ..fitting import FitResult


_T = t.TypeVar("_T", bound="DistributionBase")


def _continuous_families() -> frozenset[type[DistributionBase]]:
    """Resolve PAL distribution classes when fitting is first invoked.

    Returns:
        Continuous distribution classes handled by the remaining-family likelihood fitter.
    """
    from .. import distributions as _distributions

    return frozenset(
        {
            _distributions.Beta,
            _distributions.Normal,
            _distributions.Logistic,
            _distributions.NonCentralChiSquared,
            _distributions.StudentsT,
        }
    )


def _discrete_families() -> frozenset[type[DistributionBase]]:
    """Resolve PAL distribution classes when fitting is first invoked.

    Returns:
        Counting distribution classes handled by the discrete estimators.
    """
    from .. import distributions as _distributions

    return frozenset(
        {
            _distributions.Poisson,
            _distributions.Geometric,
            _distributions.NegBinomial,
            _distributions.Binomial,
            _distributions.HyperGeometric,
            _distributions.Bernoulli,
        }
    )


def _input(
    observations: t.Sequence[t.Any] | np.ndarray,
    weights: t.Sequence[float] | np.ndarray | None,
    *,
    dtype: t.Any = float,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned one-dimensional samples and non-negative weights.

    Args:
        observations: Recorded observations used in the fitting calculation.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        dtype: Data type used when converting the observations.

    Returns:
        Observations converted to the requested dtype and aligned weights, retaining only
        rows with positive weight.

    Raises:
        ValueError: If the sample is empty or not one-dimensional, weights are nonfinite,
            negative or misaligned, or no observation has positive weight.
    """
    values = np.asarray(observations, dtype=dtype)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("observations must be a nonempty one-dimensional sequence")
    w = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != values.shape or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("weights must be finite, non-negative and match observations")
    active = w > 0
    if not np.any(active):
        raise ValueError("at least one positive observation weight is required")
    return values[active], w[active]


def _result(
    distribution: _T,
    params: dict[str, t.Any],
    ll: float,
    w: np.ndarray,
    *,
    k: int,
    n_censored: int = 0,
    threshold: float = 0.0,
    method: str = _FitMethod.MLE.value,
    converged: bool = True,
    optimizer: str | None = None,
    optimizer_fallback: bool = False,
) -> FitResult[_T]:
    """Construct consistent log-likelihood and information criterion diagnostics.

    Args:
        distribution: Fitted PAL distribution instance.
        params: Distribution parameter values in the family's natural coordinates.
        ll: Maximised weighted log-likelihood.
        w: Observation weights aligned with the observations.
        k: Number of independently estimated parameters.
        n_censored: Number of right-censored observations.
        threshold: Left-truncation threshold used for likelihood diagnostics.
        method: Label identifying the estimator.
        converged: Whether numerical optimisation reported convergence.
        optimizer: Actual optimiser used; None for an analytical estimator.
        optimizer_fallback: Whether the gradient-based optimiser required a fallback.

    Returns:
        FitResult containing the fitted distribution, supplied likelihood and estimator
        diagnostics, with AIC and frequency-weight AICc calculated from k.
    """
    from ..fitting import FitResult

    aic = 2.0 * k - 2.0 * ll
    n = float(np.sum(w))
    if np.all(np.floor(w) == w) and n > k + 1:
        aicc = aic + 2.0 * k * (k + 1) / (n - k - 1)
    else:
        aicc = np.nan
    return FitResult(
        n_parameters=k,
        optimizer=optimizer,
        optimizer_fallback=optimizer_fallback,
        distribution=distribution,
        parameters=params,
        log_likelihood=float(ll),
        aic=float(aic),
        aicc=float(aicc),
        converged=converged,
        n_observations=len(w),
        n_censored=n_censored,
        threshold=threshold,
        method=method,
    )


def _counts(
    observations: t.Sequence[t.Any] | np.ndarray,
    weights: t.Sequence[float] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Require nonnegative integer observations including possible zero counts.

    Args:
        observations: Recorded observations used in the fitting calculation.
        weights: Nonnegative observation weights; zero-weight observations are excluded.

    Returns:
        Retained counts as an int64 array and their aligned positive weights.

    Raises:
        ValueError: If any retained count is nonfinite, negative or not an integer.
    """
    x, w = _input(observations, weights)
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(x != np.floor(x)):
        raise ValueError("count observations must be nonnegative integers")
    return x.astype(np.int64), w
