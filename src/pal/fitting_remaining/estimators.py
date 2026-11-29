"""Maximum-likelihood estimators for the remaining distribution families."""

from __future__ import annotations

import datetime as dt
import typing as t

import numpy as np
from scipy import optimize, stats

from .._fitting_initial import _conditional_quantiles, _initial_coordinates, _override_initial
from ..fitting import OptimizerMethod
from ..fitting.optimization import _minimize
from ..fitting.results import _FitMethod

if t.TYPE_CHECKING:
    from ..fitting import FitResult
from ._common import _T, _counts, _input, _result


def _fit_continuous(
    cls: type[_T],
    observations: t.Sequence[t.Any] | np.ndarray,
    weights: t.Sequence[float] | np.ndarray | None,
    censored: t.Sequence[bool] | np.ndarray | None,
    threshold: float | None,
    options: dict[str, t.Any],
) -> FitResult[_T]:
    """Estimate a continuous family's parameters with a full likelihood.

    Args:
        cls: PAL distribution class to instantiate at the estimated parameters.
        observations: Observed values used in the likelihood or empirical estimate.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        censored: Indicators that observations are right-censored at their recorded values.
        threshold: Reporting threshold for fitting, or attachment for mean excess.
        options: Method-specific fitting or optimiser options.
    """
    from .. import distributions as _distributions

    family = cls
    x, w = _input(observations, weights)
    if not np.all(np.isfinite(x)):
        raise ValueError("continuous observations must be finite")
    c = np.zeros(len(x), dtype=bool) if censored is None else np.asarray(censored, dtype=bool)
    if censored is not None:
        # Remove zero-weighted rows from censoring indicators as well.
        raw_weights = np.ones(len(observations)) if weights is None else np.asarray(weights, dtype=float)
        if c.shape != raw_weights.shape:
            raise ValueError("censored indicators must match observations")
        c = c[raw_weights > 0]
    if np.all(c):
        raise ValueError("at least one uncensored observation is needed")
    if threshold is not None:
        if not np.isfinite(threshold) or np.any(x < threshold) or np.any((x == threshold) & ~c):
            raise ValueError("observations must exceed the truncation threshold")

    loc = float(options.pop("loc", 0.0)) if family is _distributions.Beta else 0.0
    scale = float(options.pop("scale", 1.0)) if family is _distributions.Beta else 1.0
    optimizer = options.pop("optimizer", OptimizerMethod.L_BFGS_B)
    optimizer_options = options.pop("optimizer_options", None)
    initial_parameters = options.pop("initial_parameters", None)
    if options:
        raise TypeError(f"Unsupported fitting options for {family.__name__}: {sorted(options)}")
    if family is _distributions.Beta:
        if not np.isfinite(loc) or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Beta support requires finite loc and positive scale")
        y = (x - loc) / scale
        if np.any(y[~c] <= 0) or np.any(y[~c] >= 1):
            raise ValueError("uncensored Beta observations must lie within its open support")
        if np.any(y[c] < 0) or np.any(y[c] >= 1):
            raise ValueError("Beta censoring points must lie below the upper support")
    if family is _distributions.NonCentralChiSquared and np.any(x < 0):
        raise ValueError("noncentral chi-squared observations must be nonnegative")

    total = float(np.sum(w))
    mu = float(np.sum(w * x) / total)
    variance = float(np.sum(w * (x - mu) ** 2) / total)
    std = max(np.sqrt(variance), 1e-6)
    if variance <= 0:
        raise ValueError(f"{family.__name__} parameters cannot be fitted to a constant sample")

    if family is _distributions.Normal and not np.any(c) and threshold is None:
        if initial_parameters is not None:
            raise ValueError("An uncensored, untruncated Normal uses an analytical fit")
        estimates = {"mu": mu, "sigma": std}
        ll = float(np.sum(w * stats.norm.logpdf(x, loc=mu, scale=std)))
        return _result(cls(**estimates), estimates, ll, w, k=2, method=_FitMethod.ANALYTIC.value)

    if family is _distributions.Beta:
        y = (x - loc) / scale
        center = float(np.average(y, weights=w))
        v = float(np.average((y - center) ** 2, weights=w))
        common = max(center * (1.0 - center) / max(v, 1e-6) - 1.0, 0.25)
        initial = [np.log(max(center * common, 0.2)), np.log(max((1 - center) * common, 0.2))]
        alternative = np.zeros(2)
        k = 2
        names = ("alpha", "beta")

        def params(raw: np.ndarray) -> dict[str, float]:
            """Convert optimisation coordinates to natural distribution parameters.

            Args:
                raw: Trial parameters in unconstrained optimisation coordinates.
            """
            return {"alpha": float(np.exp(raw[0])), "beta": float(np.exp(raw[1])), "scale": scale, "loc": loc}

        def frozen(p: dict[str, float]) -> t.Any:
            """Construct the reference distribution from natural parameters.

            Args:
                p: Distribution parameter values in their natural coordinates.
            """
            return stats.beta(a=p["alpha"], b=p["beta"], loc=loc, scale=scale)

    elif family in (_distributions.Normal, _distributions.Logistic):
        factor = np.sqrt(3) / np.pi if family is _distributions.Logistic else 1.0
        initial = [mu, np.log(std * factor)]
        alternative = np.array([float(np.median(x)), np.log(std)])
        k = 2
        names = ("mu", "sigma")

        def params(raw: np.ndarray) -> dict[str, float]:
            """Convert optimisation coordinates to natural distribution parameters.

            Args:
                raw: Trial parameters in unconstrained optimisation coordinates.
            """
            return {"mu": float(raw[0]), "sigma": float(np.exp(raw[1]))}

        def frozen(p: dict[str, float]) -> t.Any:
            """Construct the reference distribution from natural parameters.

            Args:
                p: Distribution parameter values in their natural coordinates.
            """
            rv = stats.norm if family is _distributions.Normal else stats.logistic
            return rv(loc=p["mu"], scale=p["sigma"])

    elif family is _distributions.StudentsT:
        lo, med, hi = _conditional_quantiles(x, c, w, np.array([0.25, 0.5, 0.75]))
        center = float(med) if np.isfinite(med) else mu
        scale0 = float((hi - lo) / (2 * stats.t.ppf(0.75, 5))) if np.isfinite(hi - lo) and hi > lo else std
        initial = [np.log(5.0), center, np.log(scale0)]
        alternative = np.array([np.log(12.0), mu, np.log(std)])
        k = 3
        names = ("nu", "mu", "sigma")

        def params(raw: np.ndarray) -> dict[str, float]:
            """Convert optimisation coordinates to natural distribution parameters.

            Args:
                raw: Trial parameters in unconstrained optimisation coordinates.
            """
            return {"nu": float(np.exp(raw[0])), "mu": float(raw[1]), "sigma": float(np.exp(raw[2]))}

        def frozen(p: dict[str, float]) -> t.Any:
            """Construct the reference distribution from natural parameters.

            Args:
                p: Distribution parameter values in their natural coordinates.
            """
            return stats.t(df=p["nu"], loc=p["mu"], scale=p["sigma"])

    else:
        if family is not _distributions.NonCentralChiSquared:
            raise ValueError(f"Unsupported continuous fitting family: {family.__name__}")
        nonc = float(np.clip(variance / 2 - mu, 0.01, max(mu - 0.01, 0.01)))
        initial = [np.log(max(mu - nonc, 0.01)), np.sqrt(nonc)]
        alternative = np.array([np.log(max(mu, 0.5)), 0.0])
        k = 2
        names = ("df", "nonc")

        def params(raw: np.ndarray) -> dict[str, float]:
            """Convert optimisation coordinates to natural distribution parameters.

            Args:
                raw: Trial parameters in unconstrained optimisation coordinates.
            """
            return {"df": float(np.exp(raw[0])), "nonc": float(raw[1] ** 2)}

        def frozen(p: dict[str, float]) -> t.Any:
            """Construct the reference distribution from natural parameters.

            Args:
                p: Distribution parameter values in their natural coordinates.
            """
            return stats.ncx2(df=p["df"], nc=p["nonc"])

    def log_likelihood(p: dict[str, float]) -> float:
        """Evaluate the weighted log-likelihood at natural parameters.

        Args:
            p: Distribution parameter values in their natural coordinates.
        """
        rv = frozen(p)
        value = np.zeros(len(x), dtype=float)
        if np.any(~c):
            value[~c] = rv.logpdf(x[~c])
        if np.any(c):
            value[c] = rv.logsf(x[c])
        if threshold is not None:
            value -= float(rv.logsf(threshold))
        ll = float(np.dot(w, value))
        return ll if np.isfinite(ll) else -np.inf

    def objective(raw: np.ndarray) -> float:
        """Evaluate the negative log-likelihood in trial coordinates.

        Args:
            raw: Trial parameters in unconstrained optimisation coordinates.
        """
        with np.errstate(all="ignore"):
            ll = log_likelihood(params(raw))
        return -ll if np.isfinite(ll) else 1e100

    start, alternative = _override_initial(
        np.asarray(initial),
        alternative,
        initial_parameters,
        params,
        lambda p: _initial_coordinates(p, names, linear=("mu",), square_root=("nonc",)),
        names,
        objective,
    )
    best = _minimize(objective, start, optimizer, optimizer_options, 4000, alternative=alternative)
    if best.fun >= 1e100:
        raise RuntimeError(f"No finite {family.__name__} likelihood could be obtained")
    estimated = params(best.x)
    return _result(
        cls(**estimated),
        estimated,
        log_likelihood(estimated),
        w,
        k=k,
        n_censored=int(np.count_nonzero(c)),
        threshold=0.0 if threshold is None else threshold,
        converged=bool(best.success),
        optimizer=str(best.optimizer_used),
        optimizer_fallback=bool(best.optimizer_fallback),
    )


def _fit_discrete(
    cls: type[_T],
    observations: t.Sequence[t.Any] | np.ndarray,
    weights: t.Sequence[float] | np.ndarray | None,
    options: dict[str, t.Any],
) -> FitResult[_T]:
    """Fit counting distributions with required fixed experiment parameters.

    Args:
        cls: PAL distribution class to instantiate at the estimated parameters.
        observations: Observed values used in the likelihood or empirical estimate.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        options: Method-specific fitting or optimiser options.
    """
    from .. import distributions as _distributions

    family = cls
    x, w = _counts(observations, weights)
    mu = float(np.average(x, weights=w))
    if family is _distributions.Poisson:
        pars: dict[str, t.Any] = {"mean": mu}
        rv = stats.poisson(mu)
        k = 1
        method = _FitMethod.ANALYTIC.value
    elif family in (_distributions.Binomial, _distributions.Bernoulli):
        n = 1 if family is _distributions.Bernoulli else options.pop("n", None)
        if n is None or int(n) != n or n < 1:
            raise ValueError("Binomial fitting requires a positive integer trial count n")
        if np.any(x > n):
            raise ValueError("observed counts exceed the binomial trial count")
        p = mu / n
        pars = {"p": p} if family is _distributions.Bernoulli else {"n": int(n), "p": p}
        rv = stats.binom(n, p)
        k = 1
        method = _FitMethod.ANALYTIC.value
    elif family is _distributions.NegBinomial:
        if mu == 0:
            raise ValueError("negative binomial shape is unidentified for all-zero counts")
        variance = float(np.average((x - mu) ** 2, weights=w))
        if variance <= mu:
            raise ValueError("negative binomial finite-size MLE requires overdispersed counts")

        def profile(log_n: float) -> float:
            """Evaluate the negative binomial profile likelihood.

            Args:
                log_n: Logarithm of the candidate negative binomial size.
            """
            n_value = float(np.exp(log_n))
            p_value = n_value / (n_value + mu)
            return -float(np.dot(w, stats.nbinom.logpmf(x, n_value, p_value)))

        result = optimize.minimize_scalar(profile, bounds=(-12.0, 20.0), method="bounded")
        if not result.success:
            raise RuntimeError("negative binomial size optimisation failed")
        n_value = float(np.exp(result.x))
        pars = {"n": n_value, "p": n_value / (n_value + mu)}
        rv = stats.nbinom(pars["n"], pars["p"])
        k = 2
        method = _FitMethod.PROFILE.value
    else:
        population = options.pop("population_size", None)
        draws = options.pop("n_draws", None)
        if (
            population is None
            or draws is None
            or int(population) != population
            or int(draws) != draws
            or population < 1
            or draws < 1
            or draws > population
        ):
            raise ValueError("HyperGeometric.fit requires integer population_size and n_draws")
        population, draws = int(population), int(draws)
        if np.any(x > draws):
            raise ValueError("observed counts exceed n_draws")
        low = int(np.max(x))
        high = int(population - draws + np.min(x))
        if low > high:
            raise ValueError("No feasible population success count for observations")

        def negll(successes: int) -> float:
            """Evaluate the negative likelihood for the candidate population count.

            Args:
                successes: Candidate number of successful items in the population.
            """
            return -float(np.dot(w, stats.hypergeom.logpmf(x, population, successes, draws)))

        # For fixed population and sample size the log-likelihood is
        # concave in the integer number of good items: it is a sum of
        # log binomial coefficients. Search its discrete forward difference
        # for the exact global MLE in O(log(population_size)) evaluations.
        left, right = low, high
        while left < right:
            mid = (left + right) // 2
            if negll(mid + 1) < negll(mid):
                left = mid + 1
            else:
                right = mid
        good = left
        pars = {"ngood": good, "nbad": population - good, "n_draws": draws}
        rv = stats.hypergeom(population, good, draws)
        k = 1
        method = _FitMethod.INTEGER.value

    if options:
        raise TypeError(f"Unsupported {family.__name__} fitting options: {sorted(options)}")
    ll = float(np.dot(w, rv.logpmf(x)))
    return _result(cls(**pars), pars, ll, w, k=k, method=method)


def _fit_mbbefd(
    cls: type[_T],
    observations: t.Sequence[t.Any] | np.ndarray,
    weights: t.Sequence[float] | np.ndarray | None,
    options: dict[str, t.Any],
) -> FitResult[_T]:
    """Fit MBBEFD including the point mass at the policy limit.

    Args:
        cls: PAL distribution class to instantiate at the estimated parameters.
        observations: Observed values used in the likelihood or empirical estimate.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        options: Method-specific fitting or optimiser options.
    """
    optimizer = options.pop("optimizer", OptimizerMethod.L_BFGS_B)
    optimizer_options = options.pop("optimizer_options", None)
    initial_parameters = options.pop("initial_parameters", None)
    if options:
        raise TypeError(f"Unexpected MBBEFD fit options: {sorted(options)}")
    x, w = _input(observations, weights)
    if not np.all(np.isfinite(x)) or np.any(x <= 0) or np.any(x > 1):
        raise ValueError("MBBEFD observations must be in (0, 1]")
    atom = x == 1.0
    if not np.any(atom) or not np.any(~atom):
        raise ValueError("MBBEFD requires interior and total-loss observations for two-parameter fitting")
    interior = x[~atom]
    w_inner, w_atom = w[~atom], float(np.sum(w[atom]))

    def params(raw: np.ndarray) -> tuple[float, float]:
        """Convert optimisation coordinates to natural distribution parameters.

        Args:
            raw: Trial parameters in unconstrained optimisation coordinates.
        """
        return 1.0 + float(np.exp(raw[0])), float(np.exp(raw[1]))

    def likelihood(g: float, b: float) -> float:
        """Evaluate the likelihood at the supplied natural parameters.

        Args:
            g: MBBEFD inverse probability of a total loss.
            b: Scale or second transformed coordinate, according to the kernel.
        """
        logb = float(np.log(b))
        if abs(logb) < 1e-7:
            density = (g - 1) / (1 + (g - 1) * interior) ** 2
        elif abs(g * b - 1) < 1e-7:
            density = -logb * np.exp(logb * interior)
        else:
            bx = np.exp(logb * interior)
            denominator = (g - 1) * b + (1 - g * b) * bx
            density = -(1 - b) * (g - 1) * logb * b * bx / (denominator**2)
        if np.any(density <= 0) or not np.all(np.isfinite(density)):
            return -np.inf
        return float(np.dot(w_inner, np.log(density)) - w_atom * np.log(g))

    def objective(raw: np.ndarray) -> float:
        """Evaluate the negative log-likelihood in trial coordinates.

        Args:
            raw: Trial parameters in unconstrained optimisation coordinates.
        """
        with np.errstate(all="ignore"):
            value = likelihood(*params(raw))
        return -value if np.isfinite(value) else 1e100

    atom_share = float(np.sum(w[atom]) / np.sum(w))
    initial_g = max(1.0 / atom_share, 1.01)
    # g is identified by the observed total-loss atom. Select the better
    # of two inexpensive density evaluations on either side of b=1.
    left = np.array([np.log(initial_g - 1), -0.3])
    right = np.array([np.log(initial_g - 1), 0.3])
    initial, alternative = (left, right) if objective(left) <= objective(right) else (right, left)

    def decode(raw: np.ndarray) -> dict[str, float]:
        """Decode MBBEFD optimiser coordinates.

        Args:
            raw: Trial optimiser coordinates.
        """
        g, b = params(raw)
        return {"g": g, "b": b}

    def encode(natural: dict[str, float]) -> np.ndarray:
        """Encode natural MBBEFD estimates.

        Args:
            natural: MBBEFD g and b parameters.
        """
        return _initial_coordinates({"g": natural["g"] - 1, "b": natural["b"]}, ("g", "b"))

    start, alternative = _override_initial(
        initial, alternative, initial_parameters, decode, encode, ("g", "b"), objective
    )
    best = _minimize(objective, start, optimizer, optimizer_options, 4000, alternative=alternative)
    if best.fun >= 1e100:
        raise RuntimeError("No finite MBBEFD likelihood found")
    g, b = params(best.x)
    pars = {"g": g, "b": b}
    return _result(
        cls(**pars),
        pars,
        likelihood(g, b),
        w,
        k=2,
        converged=bool(best.success),
        optimizer=str(best.optimizer_used),
        optimizer_fallback=bool(best.optimizer_fallback),
    )


def _fit_uniform(
    cls: type[_T],
    observations: t.Sequence[t.Any] | np.ndarray,
    weights: t.Sequence[float] | np.ndarray | None,
    options: dict[str, t.Any],
) -> FitResult[_T]:
    """Fit unknown endpoints for numeric or calendar/date uniform samples.

    Args:
        cls: PAL distribution class to instantiate at the estimated parameters.
        observations: Observed values used in the likelihood or empirical estimate.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        options: Method-specific fitting or optimiser options.
    """
    if options:
        raise TypeError(f"Unexpected Uniform fit options: {sorted(options)}")
    raw = np.asarray(observations)
    is_dates = raw.dtype.kind == "M" or (
        raw.dtype.kind == "O" and all(isinstance(v, (dt.date, np.datetime64)) for v in raw)
    )
    if is_dates:
        date_only = all(
            isinstance(v, dt.date)
            and not isinstance(v, dt.datetime)
            or isinstance(v, np.datetime64)
            and np.datetime_data(v.dtype)[0] in ("Y", "M", "W", "D")
            for v in raw
        )
        unit = "D" if date_only else "us"
        values, w = _input(observations, weights, dtype=f"datetime64[{unit}]")
        if np.any(np.isnat(values)):
            raise ValueError("date observations cannot contain NaT")
        a, b = np.min(values), np.max(values)
        days = int((b - a) / np.timedelta64(1, unit)) + (1 if unit == "D" else 0)
        if days <= 0:
            raise ValueError("datetime observations must span a positive interval")
        ll = -float(np.sum(w)) * np.log(days) if unit == "D" else -float(np.sum(w)) * np.log(days)
        pars: dict[str, t.Any] = {"a": a, "b": b}
    else:
        values, w = _input(observations, weights)
        if not np.all(np.isfinite(values)):
            raise ValueError("uniform observations must be finite")
        a, b = float(np.min(values)), float(np.max(values))
        if not a < b:
            raise ValueError("two distinct observations are required to estimate numeric Uniform endpoints")
        ll = -float(np.sum(w)) * np.log(b - a)
        pars = {"a": a, "b": b}
    return _result(cls(**pars), pars, ll, w, k=2, method=_FitMethod.ENDPOINT.value)


def _fit_categorical(
    cls: type[_T],
    observations: t.Sequence[t.Any] | np.ndarray,
    weights: t.Sequence[float] | np.ndarray | None,
    options: dict[str, t.Any],
) -> FitResult[_T]:
    """Estimate multinomial category probabilities and preserve label order.

    Args:
        cls: PAL distribution class to instantiate at the estimated parameters.
        observations: Observed values used in the likelihood or empirical estimate.
        weights: Nonnegative observation weights; zero-weight observations are excluded.
        options: Method-specific fitting or optimiser options.
    """
    observed, w = _input(observations, weights, dtype=object)
    given = options.pop("values", None)
    if options:
        raise TypeError(f"Unexpected Categorical fit options: {sorted(options)}")
    observed_labels = observed.tolist()
    labels = list(dict.fromkeys(observed_labels)) if given is None else list(given)
    if len(labels) == 0 or len(set(labels)) != len(labels):
        raise ValueError("category labels must be nonempty and unique")
    positions = {label: i for i, label in enumerate(labels)}
    if any(label not in positions for label in observed_labels):
        raise ValueError("observed category is not among the supplied labels")
    counts = np.zeros(len(labels), dtype=float)
    for label, weight in zip(observed_labels, w, strict=False):
        counts[positions[label]] += weight
    probabilities = counts / counts.sum()
    ll = float(np.dot(counts[counts > 0], np.log(probabilities[counts > 0])))
    params: dict[str, t.Any] = {
        "values": labels,
        "probabilities": probabilities.tolist(),
    }
    return _result(
        t.cast(_T, t.cast(t.Any, cls)(values=labels, probabilities=probabilities)),
        params,
        ll,
        w,
        k=len(labels) - 1,
        method=_FitMethod.MULTINOMIAL.value,
    )
