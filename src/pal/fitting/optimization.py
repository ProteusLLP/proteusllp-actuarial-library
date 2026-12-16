"""Numerical optimisation helpers shared by the fitting routines."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import optimize

from .._fitting_initial import (
    _MINIMUM_EXTREME_VALUE_SHAPE,
)
from .results import _T, FitResult, FitResultWithUncertainty, OptimizerMethod, UncertaintyMethod


def _minimize(
    objective: t.Callable[[np.ndarray], float],
    initial: np.ndarray,
    optimizer: OptimizerMethod | str,
    options: t.Mapping[str, t.Any] | None,
    maxiter: int,
    *,
    alternative: np.ndarray | None = None,
) -> optimize.OptimizeResult:
    """Optimise once from a statistical estimate, with failure-driven recovery.

    Args:
        objective: Function returning the negative log-likelihood.
        initial: Initial parameter vector in unconstrained coordinates.
        optimizer: Numerical optimiser for the primary fit.
        options: Options passed to the primary optimiser.
        maxiter: Default iteration budget for each attempt.
        alternative: Optional recovery start, used only when the primary fit fails.

    Returns:
        Best finite optimisation result and diagnostics describing any recovery.
    """
    method = OptimizerMethod(optimizer)
    simplex_options = {"maxiter": maxiter, "xatol": 1e-7, "fatol": 1e-7}
    defaults: dict[str, t.Any] = (
        simplex_options
        if method is OptimizerMethod.NELDER_MEAD
        else {"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-6, "maxls": 50}
    )
    settings = {**defaults, **(options or {})}

    def safe_objective(raw: np.ndarray) -> float:
        """Return a finite penalty for invalid parameter proposals.

        Args:
            raw: Trial vector in unconstrained coordinates.

        Returns:
            The finite objective value, or a penalty of 1e100 if evaluation is nonfinite
            or raises ArithmeticError or ValueError.
        """
        try:
            value = objective(raw)
        except (ArithmeticError, ValueError):
            return 1e100
        return float(value) if np.isfinite(value) else 1e100

    def run(start: np.ndarray, selected: OptimizerMethod) -> optimize.OptimizeResult:
        """Execute one numerical optimisation.

        Args:
            start: Feasible starting parameter vector.
            selected: Method to execute.

        Returns:
            SciPy optimisation result for the selected method and starting point.
        """
        chosen_options = settings if selected is method else simplex_options
        return optimize.minimize(
            safe_objective,
            start,
            method=selected.value,
            jac="3-point" if selected is OptimizerMethod.L_BFGS_B else None,
            options=t.cast(t.Any, chosen_options),
        )

    def acceptable(result: optimize.OptimizeResult, selected: OptimizerMethod) -> bool:
        """Check objective validity, convergence and gradient stationarity.

        Args:
            result: Result of one numerical optimisation.
            selected: Method that produced the result.

        Returns:
            Whether the result converged with a finite, unpenalised objective and, for
            L-BFGS-B, a finite gradient satisfying the stationarity tolerance.
        """
        if not result.success or not np.isfinite(result.fun) or result.fun >= 1e100:
            return False
        if selected is OptimizerMethod.NELDER_MEAD:
            return True
        gradient = np.asarray(result.jac)
        return bool(np.all(np.isfinite(gradient)) and np.max(np.abs(gradient)) <= max(1e-4, 1e-7 * abs(result.fun)))

    fallback = False
    if safe_objective(initial) >= 1e100 and alternative is not None:
        initial, alternative = alternative, None
        fallback = True
    best = run(initial, method)
    used = method
    if not acceptable(best, used):
        fallback = True
        if method is OptimizerMethod.L_BFGS_B and best.fun < 1e100:
            polished = run(best.x, OptimizerMethod.NELDER_MEAD)
            if polished.fun <= best.fun:
                best, used = polished, OptimizerMethod.NELDER_MEAD
        if not acceptable(best, used) and alternative is not None and safe_objective(alternative) < 1e100:
            retry = run(alternative, method)
            if retry.fun <= best.fun:
                best, used = retry, method
            if method is OptimizerMethod.L_BFGS_B and not acceptable(best, used) and best.fun < 1e100:
                polished = run(best.x, OptimizerMethod.NELDER_MEAD)
                if polished.fun <= best.fun:
                    best, used = polished, OptimizerMethod.NELDER_MEAD
    # OptimizeResult is a dict at runtime, but its stubs omit custom entries.
    diagnostics = t.cast(dict[str, t.Any], best)
    diagnostics["optimizer_used"] = used.value
    diagnostics["optimizer_fallback"] = fallback
    return best


def _boundary_warnings(parameters: dict[str, float], observations: np.ndarray, threshold: float) -> tuple[str, ...]:
    """Flag extreme transformed estimates relative to the observed loss scale.

    These are diagnostics, not proof that a finite maximum fails to exist.
    An optimizer can report convergence even on a nearly flat limiting ridge.

    Args:
        parameters: Distribution parameters in their natural coordinates.
        observations: Recorded observations used in the fitting calculation.
        threshold: Left-truncation threshold used in the conditional likelihood.

    Returns:
        Diagnostic messages for nonfinite estimates, limiting shapes or extreme parameter
        scales; an empty tuple when none of these conditions is detected.
    """
    scale = max(float(np.median(np.abs(observations))), abs(threshold), np.finfo(float).tiny)
    messages = []
    positive_shapes = {"alpha", "beta", "shape", "power", "p", "q", "a", "nu", "sigma", "tau"}
    scales = {"scale", "theta", "b", "lambda_"}
    for name, value in parameters.items():
        if not np.isfinite(value):
            messages.append(f"Non-finite parameter: {name}")
        elif name == "shape" and value <= _MINIMUM_EXTREME_VALUE_SHAPE + 1e-9:
            messages.append(
                "shape is at its lower limit of -1, below which the likelihood is unbounded; the data may be "
                "capped at a limit without being flagged as censored"
            )
        elif name in scales and value > 0 and abs(np.log(value) - np.log(scale)) > 30:
            messages.append(f"{name} is extreme relative to the observation scale; likelihood may be on a ridge")
        elif name in positive_shapes and value > 0 and abs(np.log(value)) > 30:
            messages.append(f"{name} is extreme; likelihood may be on a limiting boundary")
    return tuple(messages)


def _with_uncertainty(
    fitted: FitResult[_T],
    observations: t.Sequence[t.Any] | np.ndarray,
    *,
    uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"],
    censored: t.Sequence[bool] | np.ndarray | None = None,
    weights: t.Sequence[float] | np.ndarray | None = None,
    threshold_specified: bool = False,
) -> FitResult[_T]:
    """Attach optional uncertainty without changing the MLE fitting result.

    Args:
        fitted: Previously fitted distribution and its likelihood diagnostics.
        observations: Recorded observations used in the fitting calculation.
        uncertainty_method: Method for estimating joint parameter uncertainty; none retains point estimates.
        censored: Indicators that observations are right-censored at their recorded values.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        threshold_specified: Whether a reporting threshold was supplied to the fit.

    Returns:
        The original fit when uncertainty is disabled, or a copy with joint observed-information
        uncertainty attached and the point estimates and fitting diagnostics retained.
    """
    method = UncertaintyMethod(uncertainty_method)
    if method is UncertaintyMethod.NONE:
        return fitted
    from ..fitting_uncertainty import asymptotic_parameter_uncertainty

    result = asymptotic_parameter_uncertainty(
        fitted,
        observations,
        censored=censored,
        weights=weights,
        threshold_specified=threshold_specified,
    )
    return FitResultWithUncertainty(
        distribution=fitted.distribution,
        parameters=fitted.parameters,
        log_likelihood=fitted.log_likelihood,
        aic=fitted.aic,
        aicc=fitted.aicc,
        converged=fitted.converged,
        n_observations=fitted.n_observations,
        n_censored=fitted.n_censored,
        threshold=fitted.threshold,
        method=fitted.method,
        uncertainty=result,
        n_parameters=fitted.n_parameters,
        warnings=fitted.warnings,
        optimizer=fitted.optimizer,
        optimizer_fallback=fitted.optimizer_fallback,
        threshold_specified=fitted.threshold_specified,
    )
