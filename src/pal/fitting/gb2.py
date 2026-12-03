"""Generalised beta of the second kind likelihood and estimator."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import special

from .._fitting_initial import (
    _initial_coordinates,
    _log_location_scale,
    _override_initial,
)
from .optimization import _boundary_warnings, _minimize
from .results import _T, FitResult, OptimizerMethod


def _gb2_log_regularized_beta(alpha: float, beta: float, log_z: np.ndarray) -> np.ndarray:
    """Stable log I_z(alpha, beta), including probabilities below float underflow.

    Args:
        alpha: First shape parameter of the regularised incomplete beta function.
        beta: Second shape parameter of the regularised incomplete beta function.
        log_z: Natural logarithm of the beta function argument z.

    Returns:
        Log regularised incomplete-beta probabilities with the same shape as log_z.

    Raises:
        ArithmeticError: If the small-argument hypergeometric correction is nonfinite or nonpositive.
    """
    log_z = np.asarray(log_z, dtype=float)
    z = np.exp(log_z)
    with np.errstate(divide="ignore", under="ignore", invalid="ignore"):
        result = np.log(special.betainc(alpha, beta, z))
    # Large beta shape parameters can underflow even when z exceeds 1e-8.
    small = (log_z < np.log(1e-8)) | (np.isneginf(result) & np.isfinite(log_z))
    if np.any(small):
        # B_z(alpha,beta) = z**alpha / alpha *
        # 2F1(alpha, 1-beta; alpha+1; z). Evaluate the correction only
        # where z is small, avoiding unnecessary special-function calls.
        correction = special.hyp2f1(alpha, 1.0 - beta, alpha + 1.0, z[small])
        if np.any(~np.isfinite(correction)) or np.any(correction <= 0.0):
            raise ArithmeticError("Incomplete-beta tail correction did not converge")
        result = np.asarray(result).copy()
        result[small] = alpha * log_z[small] - np.log(alpha) - special.betaln(alpha, beta) + np.log(correction)
    return result


def _gb2_logpdf(log_x: np.ndarray, pars: dict[str, float]) -> np.ndarray:
    """Evaluate the GB2 log density without calculating survival.

    Args:
        log_x: Natural logarithms of positive losses.
        pars: Natural GB2 parameters a, b, p and q.

    Returns:
        Log densities in the original loss units.
    """
    a, b, p, q = (pars[name] for name in ("a", "b", "p", "q"))
    log_ratio = log_x - np.log(b)
    log_power = a * log_ratio
    log_pdf = np.log(a) - np.log(b) - special.betaln(p, q) + (a * p - 1) * log_ratio
    return log_pdf - (p + q) * np.logaddexp(0.0, log_power)


def _gb2_logsf(log_x: np.ndarray, pars: dict[str, float]) -> np.ndarray:
    """Evaluate the GB2 log survival without calculating density.

    Args:
        log_x: Natural logarithms of positive losses.
        pars: Natural GB2 parameters a, b, p and q.

    Returns:
        Log survival probabilities, including representable logs of underflowed probabilities.
    """
    a, b, p, q = (pars[name] for name in ("a", "b", "p", "q"))
    log_survival_argument = -np.logaddexp(0.0, a * (log_x - np.log(b)))
    return _gb2_log_regularized_beta(q, p, log_survival_argument)


def _gb2_terms(x: np.ndarray, pars: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Log-density and log-survival for the generalised beta prime family.

    Args:
        x: Positive losses in original loss units.
        pars: Natural GB2 parameters a, b, p and q.

    Returns:
        Pair of log-density and log-survival arrays, each matching the shape of x.
    """
    log_x = np.log(x)
    return _gb2_logpdf(log_x, pars), _gb2_logsf(log_x, pars)


def _fit_gb2(
    distribution: type[_T],
    x: np.ndarray,
    censored: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    optimizer: OptimizerMethod | str,
    optimizer_options: t.Mapping[str, t.Any] | None,
    initial_parameters: t.Mapping[str, float] | None,
) -> FitResult[_T]:
    """Fit the four-parameter GB2 distribution in log-parameter coordinates.

    Args:
        distribution: PAL distribution class to fit.
        x: Recorded observations, including censoring limits, after input validation.
        censored: Indicators that observations are right-censored at their recorded values.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        threshold: Left-truncation threshold used in the conditional likelihood.
        optimizer: Numerical optimiser used for non-analytical fitting.
        optimizer_options: Options passed to the selected SciPy optimiser.
        initial_parameters: Optional natural starting estimates.

    Returns:
        FitResult with the fitted four-parameter distribution, conditional likelihood,
        information criteria and optimisation diagnostics.

    Raises:
        RuntimeError: If numerical optimisation cannot obtain a finite GB2 likelihood.
    """
    center, iqr = _log_location_scale(x, censored, weights)
    shape = float(np.clip(2 * np.log(3) / iqr, 0.05, 100.0))
    initial = np.array([np.log(shape), center, 0.0, 0.0])
    alternative = np.array([0.0, np.log(float(np.median(x))), 0.0, np.log(2.0)])

    def transform(params: np.ndarray) -> dict[str, float]:
        """Convert trial optimisation coordinates to distribution parameters.

        Args:
            params: Trial GB2 parameter vector in log coordinates.

        Returns:
            Positive natural GB2 parameters a, b, p and q obtained by exponentiating the trial coordinates.
        """
        return dict(zip(("a", "b", "p", "q"), (float(np.exp(v)) for v in params), strict=False))

    log_x = np.log(x)
    log_observed = log_x[~censored]
    observed_weights = weights[~censored]
    # Policy-limit censoring usually repeats the same loss value. Compress
    # those terms once before optimisation, retaining their total weights.
    log_capped, inverse = np.unique(log_x[censored], return_inverse=True)
    capped_weights = np.bincount(inverse, weights=weights[censored], minlength=log_capped.size)
    log_threshold = np.array([np.log(threshold)]) if threshold > 0 else np.empty(0)
    survival_points = np.concatenate((log_threshold, log_capped))

    def likelihood(params: dict[str, float]) -> float:
        """Evaluate the likelihood at the supplied natural parameters.

        Args:
            params: Distribution parameter values in the family's natural coordinates.

        Returns:
            Weighted log-likelihood conditional on the truncation threshold, including the
            compressed censoring contributions, or negative infinity if it is nonfinite.
        """
        density = _gb2_logpdf(log_observed, params)
        survival = _gb2_logsf(survival_points, params) if survival_points.size else np.empty(0)
        truncation = float(survival[0]) if log_threshold.size else 0.0
        ll = float(np.dot(observed_weights, density - truncation))
        ll += float(np.dot(capped_weights, survival[log_threshold.size :] - truncation))
        return ll if np.isfinite(ll) else -np.inf

    def objective(v: np.ndarray) -> float:
        """Evaluate the negative log-likelihood in trial coordinates.

        Args:
            v: Trial parameter vector in unconstrained optimisation coordinates.

        Returns:
            Negative log-likelihood, or a penalty of 1e100 for a nonfinite trial likelihood.
        """
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            ll = likelihood(transform(v))
        return -ll if np.isfinite(ll) else 1e100

    names = ("a", "b", "p", "q")
    start, alternative = _override_initial(
        initial, alternative, initial_parameters, transform, lambda p: _initial_coordinates(p, names), names, objective
    )
    best = _minimize(objective, start, optimizer, optimizer_options, 6000, alternative=alternative)
    if not np.isfinite(best.fun) or best.fun >= 1e100:
        raise RuntimeError("No finite generalised beta prime fit")
    pars = transform(best.x)
    ll = likelihood(pars)
    total_weight = float(np.sum(weights))
    aic = 8 - 2 * ll
    frequency = bool(np.all(weights == np.floor(weights)))
    aicc = aic + 40 / (total_weight - 5) if frequency and total_weight > 5 else np.nan
    return FitResult(
        n_parameters=4,
        optimizer=str(best.optimizer_used),
        optimizer_fallback=bool(best.optimizer_fallback),
        warnings=_boundary_warnings(pars, x, threshold),
        distribution=distribution(**pars),
        parameters=pars,
        log_likelihood=ll,
        aic=aic,
        aicc=aicc,
        converged=bool(best.success),
        n_observations=len(x),
        n_censored=int(np.sum(censored)),
        threshold=threshold,
        threshold_specified=threshold > 0,
    )
