"""Population moments for numeric univariate distributions."""

from __future__ import annotations

import math
import typing as t

import numpy as np
from scipy import integrate, special, stats

from .._maths import asnumpy, xp
from ..couplings import couple_stochastic_results, validate_stochastic_axes
from ..stochastic_scalar import StochasticScalar
from ._common import ReturnType

if t.TYPE_CHECKING:
    from .base import DistributionBase


def _host(value: t.Any) -> t.Any:
    """Extract numeric values on the host.

    Args:
        value: Parameter or moment result.

    Returns:
        Host NumPy array of numeric values.
    """
    return asnumpy(value.values if isinstance(value, StochasticScalar) else value, dtype=float)


def _wrap(value: t.Any, sources: list[StochasticScalar], n_sims: int | None) -> ReturnType:
    """Restore the active backend and simulation coupling.

    Args:
        value: Numeric moment result.
        sources: Stochastic parameter sources.
        n_sims: Number of aligned simulations, if applicable.

    Returns:
        A scalar for fixed parameters or a stochastic scalar coupled to the sources.
    """
    if n_sims is None:
        return float(value)
    result = StochasticScalar(xp.asarray(np.broadcast_to(value, (n_sims,)).copy()))
    couple_stochastic_results((result,), sources, n_sims=n_sims)
    return result


def _positive_moment(
    log_moment: t.Callable[[int], t.Any],
    kind: str,
    scale: t.Any = 1.0,
    loc: t.Any = 0.0,
    tail: t.Any = np.inf,
) -> t.Any:
    """Evaluate moments from log raw moments of a positive standardized variable.

    Args:
        log_moment: Function returning the log of the standardized raw moment.
        kind: Mean, variance, skewness or Pearson kurtosis code.
        scale: Multiplicative scale of the original variable.
        loc: Additive location of the original variable.
        tail: Strict upper bound on the orders of finite raw moments.

    Returns:
        Selected moment, accounting for scale, location and existence conditions.
    """
    first = log_moment(1)
    if kind == "m":
        return np.where(tail > 1, loc + scale * np.exp(first), np.inf)
    # Normalize by the first raw moment before forming central moments.
    relative_var = np.expm1(log_moment(2) - 2 * first)
    if kind == "v":
        finite = (scale * np.exp(first)) ** 2 * np.maximum(relative_var, 0)
        return np.where(tail <= 1, np.nan, np.where(tail <= 2, np.inf, finite))
    third = np.expm1(log_moment(3) - 3 * first)
    if kind == "s":
        result = (third - 3 * relative_var) / relative_var**1.5
        return np.where((tail > 3) & (relative_var > 0), result, np.nan)
    fourth = np.expm1(log_moment(4) - 4 * first)
    result = (fourth - 4 * third + 6 * relative_var) / relative_var**2
    return np.where((tail > 4) & (relative_var > 0), result, np.nan)


def _series_moment(coefficients: t.Iterable[t.Any], kind: str, scale: t.Any = 1.0, loc: t.Any = 0.0) -> t.Any:
    """Form central moments from a convergent log raw-moment power series.

    Args:
        coefficients: Coefficients of r**n, starting at n=1, in log E[X**r].
        kind: Requested moment code.
        scale: Multiplicative scale.
        loc: Additive location.

    Returns:
        Mean, variance, skewness or Pearson kurtosis from the log-moment series.

    Notes:
        Accumulate forward differences analytically, before rounding the log
        moments. Polynomial identities in expm1 retain the terms of orders
        three and four when the relative variance is very small.
        Callers use 24 terms with scaled moment order at most 0.125, so the
        convergent-series truncation is smaller than floating-point error.
    """
    first = a = b = c = 0.0
    for n, coefficient in enumerate(coefficients, start=1):
        first = first + coefficient
        if n >= 2:
            a = a + coefficient * (2**n - 2)
        if n >= 3:
            b = b + coefficient * (3**n - 3 * 2**n + 3)
        if n >= 4:
            c = c + coefficient * (4**n - 4 * 3**n + 6 * 2**n - 4)
    if kind == "m":
        return loc + scale * np.exp(first)
    variance = np.expm1(a)
    if kind == "v":
        return (scale * np.exp(first)) ** 2 * variance
    eb = np.expm1(b)
    if kind == "s":
        third = np.exp(3 * a) * eb + variance**2 * (np.exp(a) + 2)
        return third / variance**1.5
    fourth = (
        np.exp(6 * a) * (np.exp(4 * b) * np.expm1(c) + eb**2 * (6 + 4 * eb + eb**2))
        + 4 * eb * np.exp(3 * a) * np.expm1(3 * a)
        + variance**2 * (3 + 16 * variance + 15 * variance**2 + 6 * variance**3 + variance**4)
    )
    return fourth / variance**2


def _beta_prime_moment(
    power: t.Any, lower: t.Any, upper: t.Any, kind: str, scale: t.Any = 1.0, loc: t.Any = 0.0
) -> t.Any:
    """Evaluate a power-transformed beta-prime law, including narrow limits.

    Args:
        power: Positive power relating the loss to a beta-prime variable.
        lower: First beta-prime shape.
        upper: Second beta-prime shape, determining moment existence.
        kind: Requested moment code.
        scale: Multiplicative scale.
        loc: Additive location.

    Returns:
        Selected population moment of the power-transformed beta-prime law.
    """
    value = _positive_moment(
        lambda r: special.betaln(lower + r / power, upper - r / power) - special.betaln(lower, upper),
        kind,
        scale,
        loc,
        tail=power * upper,
    )
    narrow = (np.minimum(lower, upper) >= 1e-4) & (power * np.minimum(lower, upper) >= 32)
    if np.any(narrow):
        aa, pp, qq = [np.where(narrow, parameter, 100.0) for parameter in (power, lower, upper)]
        coefficients = (
            (special.polygamma(n - 1, pp) + (-1) ** n * special.polygamma(n - 1, qq))
            * (1 / aa) ** n
            / float(math.factorial(n))
            for n in range(1, 25)
        )
        value = np.where(narrow, _series_moment(coefficients, kind, scale, loc), value)
    return value


def _scipy_moment(
    law: t.Any,
    kind: str,
    *,
    tail: t.Any = np.inf,
    symmetric: bool = False,
    constant: t.Any = False,
    constant_mean: t.Any = 0.0,
) -> t.Any:
    """Evaluate an analytical SciPy statistic with consistent boundary semantics.

    Args:
        law: Frozen SciPy distribution.
        kind: Requested moment code.
        tail: Strict upper bound on finite moment orders.
        symmetric: Whether divergent first moments are two-sided.
        constant: Mask of valid degenerate distributions.
        constant_mean: Value of a degenerate distribution.

    Returns:
        Selected population statistic with degenerate and divergent cases handled.
    """
    order = {"m": 1, "v": 2, "s": 3, "k": 4}[kind]
    value = law.stats(moments=kind)
    if kind == "m":
        value = np.where(tail <= 1, np.nan if symmetric else np.inf, value)
        return np.where(constant, constant_mean, value)
    if kind == "v":
        value = np.where(tail <= 1, np.nan, np.where(tail <= 2, np.inf, value))
        return np.where(constant, 0.0, value)
    value = value + 3 if kind == "k" else value
    return np.where((tail > order) & ~np.asarray(constant, dtype=bool), value, np.nan)


def _mbbefd_scalar_moment(gi: float, bi: float, mu: float, kind: str) -> float:
    """Calculate a higher MBBEFD moment for one parameter set.

    Args:
        gi: Reciprocal total-loss probability.
        bi: Shape parameter.
        mu: Analytical population mean.
        kind: Requested moment code.

    Returns:
        Variance, skewness or Pearson kurtosis for the specified MBBEFD parameters.
    """
    if gi == 1 or bi == 0:
        return 0.0 if kind == "v" else np.nan
    mass = (gi - 1) / gi

    def centered_power(u: float, order: int) -> float:
        """Evaluate a centered power on the continuous quantile.

        Args:
            u: Probability below the atom.
            order: Central moment order.

        Returns:
            Centered quantile raised to the requested order.
        """
        if np.isclose(bi, 1, rtol=1e-10, atol=1e-10):
            x = u / ((1 - u) * (gi - 1))
        elif np.isclose(gi * bi, 1, rtol=1e-10, atol=1e-10):
            x = np.log1p(-u) / np.log(bi)
        elif bi < 1:
            log_ratio = np.log1p(-bi) + np.log(u) - np.log(bi) - np.log1p(-u) - np.log(gi - 1)
            x = -np.logaddexp(0, log_ratio) / np.log(bi)
        else:
            ratio = (1 / bi - 1) * u / ((1 - u) * (gi - 1))
            x = -np.log1p(ratio) / np.log(bi)
        return float((np.clip(x, 0, 1) - mu) ** order)

    def central(order: int) -> float:
        """Integrate a central moment of the mixed distribution.

        Args:
            order: Central moment order.

        Returns:
            Central moment including the atom at total loss.
        """
        continuous = integrate.quad(centered_power, 0.0, mass, args=(order,), epsabs=1e-13)[0]
        return float(continuous + (1 - mu) ** order / gi)

    variance = central(2)
    if kind == "v":
        return variance
    if variance <= 0:
        return np.nan
    order = 3 if kind == "s" else 4
    return central(order) / variance ** (order / 2)


def _mbbefd_moment(distribution: DistributionBase, kind: str) -> t.Any:
    """Integrate centered powers over the continuous quantile and total-loss atom.

    Args:
        distribution: MBBEFD distribution.
        kind: Requested moment code.

    Returns:
        Selected MBBEFD moment across the supplied parameter sets.
    """
    g, b, mean = np.broadcast_arrays(
        _host(distribution._params["g"]), _host(distribution._params["b"]), _host(distribution.mean())
    )
    if kind == "m":
        return mean
    result = np.empty(g.shape)
    for index in np.ndindex(g.shape):
        gi, bi, mu = float(g[index]), float(b[index]), float(mean[index])
        result[index] = _mbbefd_scalar_moment(gi, bi, mu, kind)
    return result


def _mixture_moment(distribution: t.Any, kind: str) -> t.Any:
    """Calculate conditional or unconditional-over-family mixture moments.

    Args:
        distribution: Weighted distribution with effective component parameters.
        kind: Requested moment code.

    Returns:
        Selected mixture moment, including between-family variation.
    """
    components = distribution._components()
    method = {"m": "mean", "v": "variance", "s": "skewness", "k": "kurtosis"}[kind]
    if distribution.model_indices is not None:
        selected = _host(distribution.model_indices)
        result = np.full(selected.shape, np.nan)
        for i, component in enumerate(components):
            if np.any(selected == i):
                result = np.where(selected == i, _host(getattr(component, method)()), result)
        return result

    active = [(w, d) for w, d in zip(distribution.weights, components, strict=True) if w > 0]
    if len(active) == 1:
        return _host(getattr(active[0][1], method)())
    means = [_host(d.mean()) for _, d in active]
    mean = sum(w * m for (w, _), m in zip(active, means, strict=True))
    if kind == "m":
        return mean
    variances = [_host(d.variance()) for _, d in active]
    offsets = [m - mean for m in means]
    variance = sum(w * (v + delta**2) for (w, _), v, delta in zip(active, variances, offsets, strict=True))
    if kind == "v":
        return np.where(np.isfinite(mean), variance, np.nan)
    third = [np.where(v == 0, 0.0, _host(d.skewness()) * v**1.5) for (_, d), v in zip(active, variances, strict=True)]
    if kind == "s":
        central = sum(
            w * (m3 + 3 * delta * v + delta**3)
            for (w, _), m3, delta, v in zip(active, third, offsets, variances, strict=True)
        )
        return np.where(np.isfinite(variance) & (variance > 0), central / variance**1.5, np.nan)
    fourth = [np.where(v == 0, 0.0, _host(d.kurtosis()) * v**2) for (_, d), v in zip(active, variances, strict=True)]
    central = sum(
        w * (m4 + 4 * delta * m3 + 6 * delta**2 * v + delta**4)
        for (w, _), m4, m3, delta, v in zip(active, fourth, third, offsets, variances, strict=True)
    )
    return np.where(np.isfinite(variance) & (variance > 0), central / variance**2, np.nan)


def _hypergeometric_moment(p: dict[str, t.Any], kind: str) -> t.Any:
    """Evaluate hypergeometric moments, including small populations.

    Args:
        p: PAL distribution parameters.
        kind: Requested moment code.

    Returns:
        Selected hypergeometric moment with degenerate cases handled.
    """
    good, bad, draws = int(p["ngood"]), int(p["nbad"]), int(p["n"])
    population = good + bad
    if min(good, bad, draws) < 0 or population <= 0 or draws > population:
        return np.nan
    if min(good, bad, draws, population - draws) == 0:
        return draws * good / population if kind == "m" else (0.0 if kind == "v" else np.nan)
    if population <= 3:
        support = np.arange(max(0, draws - bad), min(draws, good) + 1)
        weights = stats.hypergeom.pmf(support, population, good, draws)
        mean = np.sum(support * weights)
        if kind == "m":
            return mean
        variance = np.sum(weights * (support - mean) ** 2)
        if kind == "v":
            return variance
        if variance <= 0:
            return np.nan
        order = 3 if kind == "s" else 4
        return np.sum(weights * (support - mean) ** order) / variance ** (order / 2)
    return _scipy_moment(stats.hypergeom(population, good, draws), kind)


def _numeric_moment(distribution: DistributionBase, kind: str) -> t.Any:
    """Dispatch to analytical formulas for the effective distribution parameters.

    Args:
        distribution: Numeric univariate distribution.
        kind: Requested moment code.

    Returns:
        The requested population moment for the effective distribution parameters.

    Raises:
        TypeError: If the distribution is not numeric.
        NotImplementedError: If the distribution family has no moment implementation.
    """
    from ..model_averaging import WeightedDistribution
    from .bounded import MBBEFD, Beta, Uniform
    from .burr_family import (
        Burr,
        GeneralizedBetaPrime,
        InverseBurr,
        InverseParalogistic,
        LogLogistic,
        Paralogistic,
        Pareto,
    )
    from .discrete import Binomial, Categorical, Geometric, HyperGeometric, NegBinomial, Poisson
    from .extreme_value import GEV, GPD, Gumbel, InverseWeibull, Weibull
    from .gamma_family import (
        Exponential,
        Gamma,
        GeneralizedInverseGaussian,
        InverseExponential,
        InverseGamma,
        InverseGaussian,
        InverseTransformedGamma,
        LogGamma,
        NonCentralChiSquared,
        TransformedGamma,
    )
    from .location_scale import Logistic, LogNormal, Normal, StudentsT

    if isinstance(distribution, WeightedDistribution):
        return _mixture_moment(distribution, kind)
    if isinstance(distribution, Categorical) or (
        isinstance(distribution, Uniform) and distribution._date_unit is not None
    ):
        raise TypeError("Numeric population moments require a numeric distribution")
    if isinstance(distribution, MBBEFD):
        return _mbbefd_moment(distribution, kind)

    p = {name: _host(value) for name, value in distribution._params.items()}
    if isinstance(distribution, HyperGeometric):
        return _hypergeometric_moment(p, kind)
    if isinstance(distribution, Uniform):
        a, b = p["a"], p["b"]
        value = {"m": a + (b - a) / 2, "v": (b - a) ** 2 / 12, "s": 0.0, "k": 1.8}[kind]
        return np.where(b < a, np.nan, np.where((b == a) & (kind in "sk"), np.nan, value))
    if isinstance(distribution, (Burr, InverseBurr, Paralogistic, InverseParalogistic, LogLogistic)):
        shape = p.get("shape", 1.0)
        power = p.get("power", shape)
        if isinstance(distribution, LogLogistic):
            shape = 1.0
        inverse = isinstance(distribution, (InverseBurr, InverseParalogistic))
        lower, upper = (shape, 1.0) if inverse else (1.0, shape)
        value = _beta_prime_moment(power, lower, upper, kind, p["scale"], p["loc"])
        return np.where((power > 0) & (shape > 0) & (p["scale"] > 0), value, np.nan)
    if isinstance(distribution, GeneralizedBetaPrime):
        a, b, lower, upper = (p[key] for key in ("a", "b", "p", "q"))
        return _beta_prime_moment(a, lower, upper, kind, b)
    if isinstance(distribution, LogGamma):
        alpha, beta = p["alpha"], p["beta"]
        value = _positive_moment(lambda r: -alpha * np.log1p(-r * beta), kind, tail=1 / beta)
        narrow = (beta > 0) & (beta <= 0.01)
        if np.any(narrow):
            small_beta = np.where(narrow, beta, 0.01)
            value = np.where(
                narrow,
                _series_moment((alpha * small_beta**n / n for n in range(1, 25)), kind),
                value,
            )
        return np.where((alpha > 0) & (beta > 0), value, np.nan)
    if isinstance(distribution, (Weibull, InverseWeibull, InverseExponential)):
        inverse = not isinstance(distribution, Weibull)
        shape = p.get("shape", 1.0)
        value = _positive_moment(
            lambda r: special.gammaln(1 + (-r if inverse else r) / shape),
            kind,
            p["scale"],
            p["loc"],
            shape if inverse else np.inf,
        )
        narrow = shape >= 100
        if np.any(narrow):
            z = (-1 if inverse else 1) / np.where(narrow, shape, 100)
            coefficients = (
                -np.euler_gamma * z if n == 1 else (-1) ** n * special.zeta(n, 1) * z**n / n for n in range(1, 25)
            )
            value = np.where(narrow, _series_moment(coefficients, kind, p["scale"], p["loc"]), value)
        return value
    if isinstance(distribution, GeneralizedInverseGaussian):
        index, chi, psi = p["p"], p["chi"], p["psi"]
        b = np.sqrt(chi) * np.sqrt(psi)
        scale = np.sqrt(chi) / np.sqrt(psi)
        return _positive_moment(
            lambda r: np.log(special.kve(index + r, b)) - np.log(special.kve(index, b)),
            kind,
            scale,
            p["loc"],
        )

    if isinstance(distribution, Normal):
        sigma = p["sigma"]
        return _scipy_moment(stats.norm(p["mu"], sigma), kind, constant=sigma == 0, constant_mean=p["mu"])
    if isinstance(distribution, Logistic):
        sigma = p["sigma"]
        return _scipy_moment(stats.logistic(p["mu"], sigma), kind, constant=sigma == 0, constant_mean=p["mu"])
    if isinstance(distribution, LogNormal):
        sigma = p["sigma"]
        scale = np.exp(p["mu"])
        return _scipy_moment(stats.lognorm(sigma, scale=scale), kind, constant=sigma == 0, constant_mean=scale)
    if isinstance(distribution, StudentsT):
        return _scipy_moment(
            stats.t(p["nu"], loc=p["mu"], scale=p["sigma"]),
            kind,
            tail=p["nu"],
            symmetric=True,
        )
    if isinstance(distribution, (TransformedGamma, InverseTransformedGamma)):
        alpha, theta, tau = p["alpha"], p["theta"], p["tau"]
        inverse = isinstance(distribution, InverseTransformedGamma)
        sign = -1 if inverse else 1
        value = _positive_moment(
            lambda r: special.gammaln(alpha + sign * r / tau) - special.gammaln(alpha),
            kind,
            theta,
            p["loc"],
            tail=alpha * tau if inverse else np.inf,
        )
        narrow = (alpha >= 1e-4) & (alpha * tau >= 100)
        if np.any(narrow):
            aa, tt = [np.where(narrow, parameter, 100.0) for parameter in (alpha, tau)]
            coefficients = (
                special.polygamma(n - 1, aa) * (sign / tt) ** n / float(math.factorial(n)) for n in range(1, 25)
            )
            value = np.where(narrow, _series_moment(coefficients, kind, theta, p["loc"]), value)
        return value
    if isinstance(distribution, Gamma):
        return _scipy_moment(stats.gamma(p["alpha"], loc=p["loc"], scale=p["theta"]), kind)
    if isinstance(distribution, InverseGamma):
        return _scipy_moment(
            stats.invgamma(p["alpha"], loc=p["loc"], scale=p["theta"]),
            kind,
            tail=p["alpha"],
        )
    if isinstance(distribution, Exponential):
        return _scipy_moment(stats.expon(loc=p["loc"], scale=p["scale"]), kind)
    if isinstance(distribution, InverseGaussian):
        return _scipy_moment(stats.invgauss(p["mu"] / p["lambda_"], scale=p["lambda_"]), kind)
    if isinstance(distribution, NonCentralChiSquared):
        return _scipy_moment(stats.ncx2(p["df"], p["nonc"]), kind)
    if isinstance(distribution, Beta):
        return _scipy_moment(stats.beta(p["alpha"], p["beta"], loc=p["loc"], scale=p["scale"]), kind)
    if isinstance(distribution, Pareto):
        return _scipy_moment(stats.pareto(p["shape"], scale=p["scale"]), kind, tail=p["shape"])
    if isinstance(distribution, Gumbel):
        return _scipy_moment(stats.gumbel_r(loc=p["loc"], scale=p["scale"]), kind)
    if isinstance(distribution, (GPD, GEV)):
        shape = p["shape"]
        tail = np.where(shape > 0, 1 / shape, np.inf)
        law = (
            stats.genpareto(shape, loc=p["loc"], scale=p["scale"])
            if isinstance(distribution, GPD)
            else (stats.genextreme(-shape, loc=p["loc"], scale=p["scale"]))
        )
        return _scipy_moment(law, kind, tail=tail)
    if isinstance(distribution, Geometric):
        prob = p["p"]
        return _scipy_moment(stats.geom(prob, loc=-1), kind, constant=prob == 1)
    if isinstance(distribution, Poisson):
        mean = p["mean"]
        return _scipy_moment(stats.poisson(mean), kind, constant=mean == 0)
    if isinstance(distribution, Binomial):
        n, prob = p["n"], p["p"]
        constant = (n >= 0) & ((n == 0) | (prob == 0) | (prob == 1))
        return _scipy_moment(stats.binom(n, prob), kind, constant=constant, constant_mean=n * prob)
    if isinstance(distribution, NegBinomial):
        return _scipy_moment(stats.nbinom(p["n"], p["p"]), kind, constant=p["p"] == 1)
    raise NotImplementedError(f"Population moments are not implemented for {type(distribution).__name__}")


def distribution_moment(distribution: DistributionBase, kind: str) -> ReturnType:
    """Return a deterministic population moment, preserving parameter coupling.

    Args:
        distribution: Distribution whose numeric moment is requested.
        kind: Mean, variance, skewness or Pearson kurtosis code.

    Returns:
        Population moment as a scalar or a coupled stochastic scalar.
    """
    sources = [p for p in distribution._params.values() if isinstance(p, StochasticScalar)]
    n_sims = validate_stochastic_axes(sources)
    with np.errstate(all="ignore"):
        result = _numeric_moment(distribution, kind)
    return _wrap(result, sources, n_sims)
