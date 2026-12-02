"""Maximum-likelihood estimators for individual distribution families."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import special, stats

from .._fitting_initial import (
    _gpd_initial,
    _gpd_shape_coordinate,
    _initial_coordinates,
    _log_location_scale,
    _override_initial,
    _shape_coordinate,
    _support_shape,
)
from .._gig import _gig_log_probabilities
from .families import _frozen_distribution
from .likelihood import _gamma_logsf, _log_likelihood, _transformed_gamma_loglik
from .optimization import _boundary_warnings, _minimize
from .results import _T, FitResult, OptimizerMethod, _FitMethod


def _fit_other(
    distribution: type[_T],
    x: np.ndarray,
    censored: np.ndarray,
    weights: np.ndarray,
    threshold: float,
    optimizer: OptimizerMethod | str,
    optimizer_options: t.Mapping[str, t.Any] | None,
    initial_parameters: t.Mapping[str, float] | None,
) -> FitResult[_T]:
    """Fit additional two- and three-parameter severity distributions.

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
        FitResult with the selected severity family, fitted natural parameters, conditional
        likelihood, information criteria and optimisation diagnostics.

    Raises:
        ValueError: If LogGamma observations fall below its lower support endpoint of one.
        RuntimeError: If numerical optimisation cannot obtain a finite likelihood.
    """
    from .. import distributions as _distributions

    family = distribution
    mean = float(np.average(x, weights=weights))
    median = float(np.median(x))
    variance = float(np.average((x - mean) ** 2, weights=weights))
    scale = max(median, np.finfo(float).tiny)
    if family is _distributions.GeneralizedInverseGaussian:
        names = ("p", "chi", "psi")
    elif family is _distributions.GEV:
        names = ("shape", "scale", "loc")
    elif family in (_distributions.Exponential, _distributions.InverseExponential):
        names = ("scale",)
    elif family in (_distributions.TransformedGamma, _distributions.InverseTransformedGamma):
        names = ("alpha", "theta", "tau")
    elif family is _distributions.LogGamma:
        names = ("alpha", "beta")
    elif family is _distributions.Weibull:
        names = ("shape", "scale")
    elif family is _distributions.Burr:
        names = ("power", "shape", "scale")
    elif family is _distributions.LogLogistic:
        names = ("shape", "scale")
    elif family is _distributions.InverseGaussian:
        names = ("mu", "lambda_")
    elif family is _distributions.Paralogistic:
        names = ("shape", "scale")
    elif family is _distributions.InverseBurr:
        names = ("power", "shape", "scale")
    elif family is _distributions.InverseGamma:
        names = ("alpha", "theta")
    else:
        names = ("shape", "scale")

    alternative: np.ndarray | None = None
    # Standardise the GEV location coordinate to the scale of the data.
    spread = max(float(np.sqrt(variance)), np.finfo(float).eps * max(abs(median), 1.0))
    smallest, largest = float(np.min(x)), float(np.max(x))
    if family is _distributions.GeneralizedInverseGaussian:
        lam = max(mean**3 / max(variance, np.finfo(float).tiny), np.finfo(float).tiny)
        initial = [-0.5, np.log(lam), np.log(lam) - 2 * np.log(mean)]
        alternative = np.array([0.5, np.log(scale), -np.log(scale)])
    elif family is _distributions.GEV:
        gumbel_scale = spread * np.sqrt(6) / np.pi
        gumbel_loc = mean - np.euler_gamma * gumbel_scale
        initial = [0.0, np.log(gumbel_scale), (gumbel_loc - median) / spread]
        alternative = np.array([0.0, np.log(spread), 0.0])
    elif family in (_distributions.Exponential, _distributions.InverseExponential):
        initial = [np.log(max(mean, 1e-10))]
    elif family is _distributions.InverseTransformedGamma:
        # Fit the Gamma subfamily to reciprocal losses in dimensionless units.
        reciprocals = scale / x
        reciprocal_mean = float(np.average(reciprocals, weights=weights))
        reciprocal_var = float(np.average((reciprocals - reciprocal_mean) ** 2, weights=weights))
        alpha = float(np.clip(reciprocal_mean**2 / max(reciprocal_var, np.finfo(float).tiny), 0.05, 1e4))
        initial = [np.log(alpha), np.log(scale) + np.log(alpha) - np.log(reciprocal_mean), 0.0]
    elif family is _distributions.TransformedGamma:
        # Start from the Gamma subfamily using moment estimates.
        alpha = float(np.clip(mean**2 / max(variance, np.finfo(float).tiny), 0.05, 1e4))
        initial = [np.log(alpha), np.log(mean / alpha), 0.0]
    elif family is _distributions.LogGamma:
        if np.any(x < 1.0):
            raise ValueError("log-gamma observations must be at least one")
        logs = np.log(x)
        log_mean = float(np.average(logs, weights=weights))
        log_var = float(np.average((logs - log_mean) ** 2, weights=weights))
        alpha = max(log_mean**2 / max(log_var, np.finfo(float).tiny), 0.1)
        beta = max(log_var / max(log_mean, np.finfo(float).tiny), 0.01)
        initial = [np.log(alpha), np.log(beta)]
        alternative = np.zeros(2)
    elif family is _distributions.InverseGaussian:
        lam = max(mean**3 / max(variance, np.finfo(float).tiny), np.finfo(float).tiny)
        initial = [np.log(mean), np.log(lam)]
        alternative = np.array([np.log(mean), np.log(mean)])
    elif family is _distributions.InverseGamma:
        alpha = max(mean * mean / max(variance, np.finfo(float).tiny) + 2.0, 1.5)
        initial = [np.log(alpha), np.log(max(mean * (alpha - 1.0), 1e-12))]
        alternative = np.array([0.0, np.log(scale)])
    else:
        center, iqr = _log_location_scale(x, censored, weights)
        logistic_shape = float(np.clip(2 * np.log(3) / iqr, 0.05, 100.0))
        if family in (_distributions.Burr, _distributions.InverseBurr):
            initial = [np.log(logistic_shape), 0.0, center]
            alternative = np.array([np.log(1.5), np.log(1.5), np.log(scale)])
        elif family in (_distributions.Weibull, _distributions.InverseWeibull):
            logs = np.log(x)
            log_mean = float(np.average(logs, weights=weights))
            log_std = float(np.sqrt(np.average((logs - log_mean) ** 2, weights=weights)))
            shape = float(np.clip(np.pi / (np.sqrt(6) * max(log_std, 1e-4)), 0.05, 100.0))
            sign = 1 if family is _distributions.Weibull else -1
            initial = [np.log(shape), log_mean + sign * np.euler_gamma / shape]
            alternative = np.array([0.0, np.log(scale)])
        else:
            initial = [np.log(logistic_shape), center]
            alternative = np.array([0.0, np.log(scale)])

    def make_params(raw: np.ndarray) -> dict[str, float]:
        """Convert trial optimisation coordinates to distribution parameters.

        Args:
            raw: Trial parameters in unconstrained optimisation coordinates.

        Returns:
            Natural parameters for the selected family, including fixed zero locations where
            applicable and support-constrained shape and location for GEV.
        """
        if family is _distributions.GeneralizedInverseGaussian:
            return {"p": float(raw[0]), "chi": float(np.exp(raw[1])), "psi": float(np.exp(raw[2])), "loc": 0.0}
        if family is _distributions.GEV:
            gev_scale = float(np.exp(raw[1]))
            loc = float(median + spread * raw[2])
            shape = _support_shape(float(raw[0]), gev_scale, loc - smallest, largest - loc) if gev_scale > 0 else np.nan
            return {"shape": shape, "scale": gev_scale, "loc": loc}
        pars: dict[str, float] = dict(zip(names, (float(np.exp(value)) for value in raw), strict=False))
        if family not in (_distributions.InverseGaussian, _distributions.LogGamma):
            pars["loc"] = 0.0
        return pars

    def loglik(pars: dict[str, float]) -> float:
        """Evaluate the weighted conditional log-likelihood.

        Args:
            pars: Distribution parameter values in the family's natural coordinates.

        Returns:
            Weighted log-likelihood conditional on the reporting threshold, including censoring,
            or negative infinity if the truncation probability or likelihood is nonfinite.
        """
        if family in (_distributions.TransformedGamma, _distributions.InverseTransformedGamma):
            return _transformed_gamma_loglik(
                pars, x, censored, weights, threshold, inverse=family is _distributions.InverseTransformedGamma
            )
        if family is _distributions.LogGamma:
            log_x = np.log(x)
            alpha, beta = pars["alpha"], pars["beta"]
            base = float(_gamma_logsf(alpha, np.log(threshold) / beta)) if threshold > 1.0 else 0.0
            terms = (
                np.where(
                    censored,
                    _gamma_logsf(alpha, log_x / beta),
                    stats.gamma.logpdf(log_x, a=alpha, scale=beta) - log_x,
                )
                - base
            )
        elif family is _distributions.GeneralizedInverseGaussian:
            frozen = _frozen_distribution(family, pars)
            terms = np.empty_like(x)
            terms[~censored] = frozen.logpdf(x[~censored])
            # Evaluate the reporting threshold and distinct censoring limits
            # together. SciPy's generic survival integrates each point anew.
            points = np.concatenate((np.array([threshold]), x[censored]))
            root_chi, root_psi = np.sqrt(pars["chi"]), np.sqrt(pars["psi"])
            _, survival = _gig_log_probabilities(points / (root_chi / root_psi), pars["p"], root_chi * root_psi)
            base = float(survival[0])
            terms[censored] = survival[1:]
            terms -= base
        else:
            frozen = _frozen_distribution(family, pars)
            base = float(frozen.logsf(threshold)) if threshold > 0 else 0.0
            terms = np.empty_like(x)
            if np.any(~censored):
                terms[~censored] = frozen.logpdf(x[~censored])
            if np.any(censored):
                terms[censored] = frozen.logsf(x[censored])
            terms -= base
        if not np.isfinite(base):
            return -np.inf
        value = float(np.dot(weights, terms))
        return value if np.isfinite(value) else -np.inf

    def objective(raw: np.ndarray) -> float:
        """Evaluate the negative log-likelihood in trial coordinates.

        Args:
            raw: Trial parameters in unconstrained optimisation coordinates.

        Returns:
            Negative conditional log-likelihood, or a penalty of 1e100 for a nonfinite trial likelihood.
        """
        with np.errstate(all="ignore"):
            val = loglik(make_params(raw))
        return -val if np.isfinite(val) else 1e100

    def encode(params: dict[str, float]) -> np.ndarray:
        """Encode natural estimates, including support-safe GEV coordinates.

        Args:
            params: Natural distribution parameters.

        Returns:
            Optimisation vector in the selected family's parameter order, using log-positive
            coordinates, a linear GIG p coordinate, and support-safe scaled coordinates for GEV.
        """
        if family is _distributions.GEV:
            loc, scale = params["loc"], params["scale"]
            shape = _shape_coordinate(params["shape"], scale, loc - smallest, largest - loc)
            return np.array([shape, np.log(scale), (loc - median) / spread])
        linear = ("p",) if family is _distributions.GeneralizedInverseGaussian else ()
        return _initial_coordinates(params, names, linear=linear)

    start, alternative = _override_initial(
        np.asarray(initial), alternative, initial_parameters, make_params, encode, names, objective
    )
    best = _minimize(objective, start, optimizer, optimizer_options, 5000, alternative=alternative)
    if best.fun >= 1e100 or not np.isfinite(best.fun):
        raise RuntimeError(f"Unable to obtain finite {family.__name__} likelihood")
    pars = make_params(best.x)
    ll = loglik(pars)
    model = distribution(**pars)
    n_params = len(names)
    total_weight = float(np.sum(weights))
    aic = 2 * n_params - 2 * ll
    is_frequency = bool(np.all(weights == np.floor(weights)))
    aicc = (
        aic + 2 * n_params * (n_params + 1) / (total_weight - n_params - 1)
        if is_frequency and total_weight > n_params + 1
        else np.nan
    )
    return FitResult(
        n_parameters=n_params,
        optimizer=str(best.optimizer_used),
        optimizer_fallback=bool(best.optimizer_fallback),
        warnings=_boundary_warnings(pars, x, threshold),
        distribution=model,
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


def _fit_gpd_free_location(
    distribution: type[_T],
    x: np.ndarray,
    c: np.ndarray,
    w: np.ndarray,
    threshold: float,
    optimizer: OptimizerMethod | str,
    optimizer_options: t.Mapping[str, t.Any] | None,
    initial_parameters: t.Mapping[str, float] | None,
) -> FitResult[_T]:
    """Estimate GPD shape, scale and location subject to support constraints.

    Args:
        distribution: PAL distribution class to fit.
        x: Recorded observations, including censoring limits, after input validation.
        c: Right-censoring indicators aligned with the observations.
        w: Observation weights aligned with the observations.
        threshold: Left-truncation threshold used in the conditional likelihood.
        optimizer: Numerical optimiser used for non-analytical fitting.
        optimizer_options: Options passed to the selected SciPy optimiser.
        initial_parameters: Optional natural starting estimates.

    Returns:
        FitResult with the estimated GPD shape, scale and location, conditional likelihood,
        information criteria and optimisation diagnostics.

    Raises:
        RuntimeError: If the optimisation attempts cannot obtain a finite three-parameter GPD likelihood.
    """
    smallest = float(np.min(x))
    delta = max(smallest * 1e-8, 1e-9)
    max_loc = smallest - delta
    average_excess = float(np.average(x - threshold, weights=w))
    start_scale = max(average_excess, delta)
    base_loc = min(threshold, max_loc - delta)

    def transform(raw: np.ndarray) -> dict[str, float]:
        """Convert trial optimisation coordinates to distribution parameters.

        Args:
            raw: Trial parameters in unconstrained optimisation coordinates.

        Returns:
            GPD shape, positive scale and a location below the smallest observation,
            with the shape constrained to retain the observed support.
        """
        # Keeping the location below the smallest observation avoids invalid
        # density evaluations.
        scale = float(np.exp(raw[1]))
        loc = float(max_loc - np.exp(raw[2]))
        shape = _support_shape(float(raw[0]), scale, 0.0, float(np.max(x)) - loc) if scale > 0 else np.nan
        return {"shape": shape, "scale": scale, "loc": loc}

    def objective(raw: np.ndarray) -> float:
        """Evaluate the negative log-likelihood in trial coordinates.

        Args:
            raw: Trial parameters in unconstrained optimisation coordinates.

        Returns:
            Negative conditional GPD log-likelihood, or a penalty of 1e100 for a nonfinite trial likelihood.
        """
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            ll = _log_likelihood(distribution, transform(raw), x, c, w, threshold)
        return -ll if np.isfinite(ll) else 1e100

    def location_start(loc0: float) -> np.ndarray:
        """Encode a starting point with shape and scale estimated above a trial location.

        Args:
            loc0: Trial location below the smallest observation.

        Returns:
            Initial support-safe shape, log-scale and log-distance coordinates for the trial location.
        """
        xi0, sigma0 = _gpd_initial(x - loc0, c, w)
        largest = float(np.max(x)) - loc0
        return np.array(
            [_gpd_shape_coordinate(xi0, sigma0, largest), np.log(sigma0), np.log(max(max_loc - loc0, delta))]
        )

    initial = location_start(base_loc)
    alternative = np.array([0.0, np.log(start_scale), np.log(max(max_loc - base_loc, delta))])
    # The likelihood is often multimodal in the location, and a start at zero
    # can be far from a location near the smallest loss. Also start just below
    # the smallest observation, at distances relative to the spread of the data.
    spread = max(float(np.median(x)) - smallest, delta)
    extra_starts = [location_start(smallest - fraction * spread) for fraction in (0.01, 0.1, 1.0)]

    def encode(params: dict[str, float]) -> np.ndarray:
        """Encode free-location GPD estimates.

        Args:
            params: Natural GPD shape, scale and location.

        Returns:
            Support-safe shape, log-scale and log-distance coordinates for the supplied natural parameters.

        Raises:
            ValueError: If the initial location is too close to or above the smallest observation.
        """
        loc, scale = params["loc"], params["scale"]
        if loc >= max_loc:
            raise ValueError("initial GPD location must be below the smallest observation")
        shape = _shape_coordinate(params["shape"], scale, 0.0, float(np.max(x)) - loc)
        return np.array([shape, np.log(scale), np.log(max_loc - loc)])

    start, alternative = _override_initial(
        initial, alternative, initial_parameters, transform, encode, ("shape", "scale", "loc"), objective
    )
    best = _minimize(objective, start, optimizer, optimizer_options, 5000, alternative=alternative)
    if initial_parameters is None:
        for extra in extra_starts:
            candidate = _minimize(objective, extra, optimizer, optimizer_options, 5000)
            if candidate.fun < best.fun:
                best = candidate
    if best.fun >= 1e100 or not np.isfinite(best.fun):
        raise RuntimeError("Unable to obtain a finite three-parameter GPD fit")
    params = transform(best.x)
    ll = _log_likelihood(distribution, params, x, c, w, threshold)
    n = float(np.sum(w))
    aic = 6.0 - 2.0 * ll
    aicc = aic + 24.0 / (n - 4) if np.all(w == np.floor(w)) and n > 4 else np.nan
    return FitResult(
        n_parameters=3,
        optimizer=str(best.optimizer_used),
        optimizer_fallback=bool(best.optimizer_fallback),
        distribution=distribution(**params),
        parameters=params,
        log_likelihood=ll,
        aic=aic,
        aicc=aicc,
        converged=bool(best.success),
        n_observations=len(x),
        n_censored=int(np.sum(c)),
        threshold=threshold,
        threshold_specified=threshold > 0,
        warnings=_boundary_warnings(params, x, threshold),
    )


def _fit_exponential(
    distribution: type[_T],
    x: np.ndarray,
    censored: np.ndarray,
    weights: np.ndarray,
    threshold: float,
) -> FitResult[_T]:
    """Use the exact censored MLE for an exponential above the threshold.

    Args:
        distribution: PAL distribution class to fit.
        x: Recorded observations, including censoring limits, after input validation.
        censored: Indicators that observations are right-censored at their recorded values.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        threshold: Left-truncation threshold used in the conditional likelihood.

    Returns:
        FitResult with the analytical censored exponential scale estimate, fixed zero
        location, conditional log-likelihood and information criteria.

    Raises:
        ValueError: If the weighted uncensored count is nonpositive or nonfinite,
            the total excess is nonpositive so the scale is not identifiable,
            or the fitted scale or log-likelihood is not finite and representable.
    """
    with np.errstate(over="ignore"):
        events = float(np.sum(weights[~censored]))
    if not np.isfinite(events) or events <= 0:
        raise ValueError("Exponential uncensored weight must be positive and finite")
    excess = x if threshold == 0 else x - threshold
    with np.errstate(over="ignore", under="ignore"):
        total = float(np.sum(weights * excess))
        scale = total / events
    tiny = np.finfo(float).tiny
    if np.isfinite(total) and total >= tiny * x.size and np.isfinite(scale) and scale >= tiny:
        # At the analytical optimum, total exposure / scale equals the event
        # weight. This also avoids overflowing the individual likelihood terms.
        with np.errstate(over="ignore", invalid="ignore"):
            ll = float(events * (-np.log(scale) - 1.0))
    else:
        # Use log sums when exposure accumulation is nonfinite or close enough
        # to underflow that rounding individual products could affect the sum.
        with np.errstate(divide="ignore"):
            log_exposure = float(special.logsumexp(np.log(weights) + np.log(excess)))
        if not np.isfinite(log_exposure):
            raise ValueError("Exponential scale is not identifiable")
        log_optimum = log_exposure - np.log(events)
        with np.errstate(over="ignore", under="ignore"):
            scale = float(np.exp(log_optimum))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Exponential scale must be positive and finite")
        # Evaluate exposure / scale in event-weight units, accounting for the
        # rounded scale without rebuilding the unrepresentable exposure sum.
        log_scale = np.log(scale)
        with np.errstate(over="ignore", invalid="ignore"):
            ll = float(events * (-log_scale - np.exp(log_optimum - log_scale)))
    if not np.isfinite(ll):
        raise ValueError("Exponential log-likelihood is not finite at the fitted scale")
    params = {"scale": scale, "loc": 0.0}
    aic = 2 - 2 * ll
    with np.errstate(over="ignore"):
        sample_size = float(np.sum(weights))
    freq = bool(np.all(weights == np.floor(weights)))
    aicc = np.nan
    if freq and sample_size > 2:
        if np.isfinite(sample_size):
            correction = 4 / (sample_size - 2)
        else:
            with np.errstate(under="ignore"):
                inverse_sample_size = float(np.exp(-special.logsumexp(np.log(weights))))
            correction = 4 * inverse_sample_size / (1 - 2 * inverse_sample_size)
        aicc = aic + correction
    return FitResult(
        n_parameters=1,
        distribution=distribution(**params),
        parameters=params,
        log_likelihood=ll,
        aic=aic,
        aicc=aicc,
        converged=True,
        n_observations=len(x),
        n_censored=int(np.sum(censored)),
        threshold=threshold,
        threshold_specified=threshold > 0,
        method=_FitMethod.ANALYTIC.value,
    )
