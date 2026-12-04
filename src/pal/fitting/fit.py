"""Maximum-likelihood fitting of severity distributions."""

from __future__ import annotations

import typing as t

import numpy as np

from .._fitting_initial import (
    _gpd_initial,
    _gpd_shape_coordinate,
    _initial_coordinates,
    _override_initial,
    _shape_coordinate,
    _support_shape,
)
from .estimators import _fit_exponential, _fit_gpd_free_location, _fit_other
from .families import _other_families, _supported_families
from .gb2 import _fit_gb2
from .likelihood import _log_likelihood, _prepare
from .optimization import _boundary_warnings, _minimize, _with_uncertainty
from .results import _T, FitResult, FitResultWithUncertainty, OptimizerMethod, UncertaintyMethod, _FitMethod


@t.overload
def fit_distribution(
    distribution: type[_T],
    observations: t.Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.0,
    censored: t.Sequence[bool] | np.ndarray | None = None,
    weights: t.Sequence[float] | np.ndarray | None = None,
    free_location: bool = False,
    optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
    optimizer_options: t.Mapping[str, t.Any] | None = None,
    initial_parameters: t.Mapping[str, float] | None = None,
    uncertainty_method: t.Literal[UncertaintyMethod.ASYMPTOTIC, "asymptotic"],
) -> FitResultWithUncertainty[_T]: ...


@t.overload
def fit_distribution(
    distribution: type[_T],
    observations: t.Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.0,
    censored: t.Sequence[bool] | np.ndarray | None = None,
    weights: t.Sequence[float] | np.ndarray | None = None,
    free_location: bool = False,
    optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
    optimizer_options: t.Mapping[str, t.Any] | None = None,
    initial_parameters: t.Mapping[str, float] | None = None,
    uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
) -> FitResult[_T]: ...


def fit_distribution(
    distribution: type[_T],
    observations: t.Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.0,
    censored: t.Sequence[bool] | np.ndarray | None = None,
    weights: t.Sequence[float] | np.ndarray | None = None,
    free_location: bool = False,
    optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
    optimizer_options: t.Mapping[str, t.Any] | None = None,
    initial_parameters: t.Mapping[str, float] | None = None,
    uncertainty_method: UncertaintyMethod | t.Literal["none", "asymptotic"] = UncertaintyMethod.NONE,
) -> FitResult[_T]:
    """Fit a supported PAL distribution by maximum likelihood.

    Args:
        distribution: Supported PAL severity distribution class, including GPD, GEV, Pareto,
            Gamma, LogNormal, GB2 and other supported severity families.
        observations: Positive observations, or finite signed observations for GEV.
            Right-censored values are censoring levels, not imputed ultimate values.
        threshold: Nonnegative reporting threshold; zero (default) means no truncation.
            For GPD this also fixes the location unless free_location is True.
        censored: Indicators for right-censored observations.
        weights: Non-negative observation weights. Integer weights represent
            repeated observations for information criteria. The log-likelihood
            scales with the weights but the parameter penalty does not, so AIC
            is meaningful, and AICc is defined, only for integer frequency weights.
        free_location: Fit the three-parameter GPD when True. Defaults to False;
            supported only for GPD when threshold is zero.
        optimizer: Numerical method for non-analytical fits; defaults to L-BFGS-B.
            Ignored for Pareto and Exponential.
        optimizer_options: Options passed to the selected SciPy optimizer.
        initial_parameters: Optional natural starting estimates for numerical fits.
            Omitted parameters use automatic estimates; fixed parameters cannot be changed.
            Not supported for Pareto or Exponential.
        uncertainty_method: Parameter uncertainty method. NONE (default) retains point
            estimates; ASYMPTOTIC estimates joint covariance where supported.

    Returns:
        Fitted distribution with maximum-likelihood diagnostics.

    Raises:
        ValueError: For invalid input, an unsupported family or an
            unidentifiable sample.
        RuntimeError: If numerical optimisation cannot find a finite fit.

    Notes:
        Fitting uses SciPy on the CPU; it does not draw simulations or modify
        PAL's random-number state. Pareto and Exponential have closed-form censored MLEs.
        Other families use deterministic numerical optimisation.
    """
    if UncertaintyMethod(uncertainty_method) is not UncertaintyMethod.NONE:
        fitted = fit_distribution(
            distribution,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            free_location=free_location,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )
        return _with_uncertainty(
            fitted,
            observations,
            uncertainty_method=uncertainty_method,
            censored=censored,
            weights=weights,
            threshold_specified=bool(threshold > 0),
        )

    from .. import distributions as _distributions

    family = distribution
    supported = (*_supported_families(), *_other_families())
    if family not in supported:
        expected = tuple(cls.__name__ for cls in supported)
        raise ValueError(f"Unsupported fitting family {family.__name__!r}; expected one of {expected}")
    threshold = float(threshold)
    if free_location and family is not _distributions.GPD:
        raise ValueError("free_location is supported only for GPD")
    if free_location and threshold > 0:
        raise ValueError("The GPD location is not identifiable from a left-truncated sample")
    x, c, w = _prepare(
        observations, threshold, censored, weights, allow_any_real=family in (_distributions.GEV, _distributions.Gumbel)
    )
    if initial_parameters is not None and family in (_distributions.Pareto, _distributions.Exponential):
        raise ValueError(f"{family.__name__} uses an analytical fit and does not require initial_parameters")
    if family is not _distributions.Exponential and np.ptp(x) == 0:
        raise ValueError(f"All observations are equal, so the {family.__name__} parameters are not identifiable")
    if free_location:
        return _fit_gpd_free_location(
            distribution, x, c, w, threshold, optimizer, optimizer_options, initial_parameters
        )
    if family is _distributions.Exponential:
        return _fit_exponential(distribution, x, c, w, threshold)
    if family is _distributions.GeneralizedBetaPrime:
        return _fit_gb2(distribution, x, c, w, threshold, optimizer, optimizer_options, initial_parameters)
    if family in _other_families():
        return _fit_other(distribution, x, c, w, threshold, optimizer, optimizer_options, initial_parameters)
    total = float(np.sum(w))
    mean = float(np.average(x, weights=w))
    variance = float(np.average((x - mean) ** 2, weights=w))
    optimizer_used: str | None = None
    optimizer_fallback = False
    if family is _distributions.Pareto:
        # The likelihood increases with the scale up to the smallest observation
        # that is not censored: censoring levels below the scale have survival
        # probability one and do not constrain it.
        scale = threshold if threshold > 0 else float(x[~c].min())
        denominator = float(np.sum(w * np.log(np.maximum(x, scale) / scale)))
        if denominator <= 0 or not np.isfinite(denominator):
            raise ValueError("Pareto shape is not identifiable for these observations")
        parameters = {"shape": float(np.sum(w[~c])) / denominator, "scale": scale}
        converged = True
    else:
        largest = float(np.max(x)) - threshold
        if family is _distributions.LogNormal:
            logs = np.log(x)
            mu0 = float(np.average(logs, weights=w))
            sigma0 = float(np.sqrt(np.average((logs - mu0) ** 2, weights=w)))
            initial = [mu0, np.log(max(sigma0, 0.01))]
            alternative = None

            def transform(p: np.ndarray) -> dict[str, float]:
                """Convert trial optimisation coordinates to distribution parameters.

                Args:
                    p: Trial parameter vector in the optimiser's transformed coordinates.

                Returns:
                    Natural LogNormal parameters mu and positive sigma.
                """
                return {"mu": float(p[0]), "sigma": float(np.exp(p[1]))}
        elif family is _distributions.Gamma:
            alpha0 = max(min(mean * mean / max(variance, np.finfo(float).tiny), 1e4), 0.05)
            initial = [np.log(alpha0), np.log(mean / alpha0)]
            alternative = np.array([0.0, np.log(mean)])

            def transform(p: np.ndarray) -> dict[str, float]:
                """Convert trial optimisation coordinates to distribution parameters.

                Args:
                    p: Trial parameter vector in the optimiser's transformed coordinates.

                Returns:
                    Positive Gamma parameters alpha and theta.
                """
                return {"alpha": float(np.exp(p[0])), "theta": float(np.exp(p[1]))}
        else:
            exceedances = x - threshold
            xi0, sigma0 = _gpd_initial(exceedances, c, w)
            initial = [_gpd_shape_coordinate(xi0, sigma0, largest), np.log(sigma0)]
            alternative = np.array([0.0, np.log(float(np.dot(w, exceedances)) / np.sum(w[~c]))])

            def transform(p: np.ndarray) -> dict[str, float]:
                """Convert trial optimisation coordinates to distribution parameters.

                Args:
                    p: Trial parameter vector in the optimiser's transformed coordinates.

                Returns:
                    GPD shape and positive scale with location fixed at the threshold and shape
                    constrained to retain the observed support.
                """
                scale = float(np.exp(p[1]))
                shape = _support_shape(float(p[0]), scale, 0.0, largest) if scale > 0 else np.nan
                return {"shape": shape, "scale": scale, "loc": threshold}

        def objective(p: np.ndarray) -> float:
            """Evaluate the negative log-likelihood in trial coordinates.

            Args:
                p: Trial parameter vector in the optimiser's transformed coordinates.

            Returns:
                Negative conditional log-likelihood, or a penalty of 1e100 for a nonfinite trial likelihood.
            """
            with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                ll = _log_likelihood(family, transform(p), x, c, w, threshold)
            return -ll if np.isfinite(ll) else 1e100

        if family is _distributions.GPD:
            free_names = ("shape", "scale")

            def encode(params: dict[str, float]) -> np.ndarray:
                """Encode natural GPD estimates.

                Args:
                    params: Natural GPD parameters.

                Returns:
                    Support-safe shape and log-scale coordinates for the supplied natural GPD parameters.
                """
                shape = _shape_coordinate(params["shape"], params["scale"], 0.0, largest)
                return np.array([shape, np.log(params["scale"])])

        else:
            free_names = ("mu", "sigma") if family is _distributions.LogNormal else ("alpha", "theta")

            def encode(params: dict[str, float]) -> np.ndarray:
                """Encode ordinary severity estimates.

                Args:
                    params: Natural severity parameters.

                Returns:
                    Optimisation coordinates in the family's parameter order, retaining a linear
                    LogNormal mu coordinate and taking logarithms of positive parameters.
                """
                return _initial_coordinates(params, free_names, linear=("mu",))

        start, alternative = _override_initial(
            np.asarray(initial), alternative, initial_parameters, transform, encode, free_names, objective
        )
        best = _minimize(objective, start, optimizer, optimizer_options, 5000, alternative=alternative)
        if not np.isfinite(best.fun) or best.fun >= 1e100:
            raise RuntimeError(f"Unable to obtain a finite {family.__name__} fit")
        parameters = transform(best.x)
        converged = bool(best.success)
        optimizer_used = str(best.optimizer_used)
        optimizer_fallback = bool(best.optimizer_fallback)
    ll = _log_likelihood(family, parameters, x, c, w, threshold)
    if not np.isfinite(ll):
        raise RuntimeError(f"Fitted {family.__name__} has an invalid log-likelihood")
    model = distribution(**parameters)
    if family is _distributions.Pareto:
        k = 1 if threshold > 0 else 2
    else:
        k = len(parameters) - int(family is _distributions.GPD)
    aic = 2.0 * k - 2.0 * ll
    # AICc is defined for integer frequency weights, including repeated rows.
    is_frequency_weight = bool(np.all(w == np.floor(w)))
    aicc = aic + 2.0 * k * (k + 1) / (total - k - 1) if is_frequency_weight and total > k + 1 else np.nan
    return FitResult(
        n_parameters=k,
        optimizer=optimizer_used,
        optimizer_fallback=optimizer_fallback,
        warnings=() if family is _distributions.Pareto else _boundary_warnings(parameters, x, threshold),
        distribution=model,
        parameters=parameters,
        log_likelihood=ll,
        aic=aic,
        aicc=aicc,
        converged=converged,
        n_observations=len(x),
        n_censored=int(np.sum(c)),
        threshold=threshold,
        threshold_specified=threshold > 0,
        method=_FitMethod.ANALYTIC.value if family is _distributions.Pareto else _FitMethod.MLE.value,
    )
