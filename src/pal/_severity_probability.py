"""Stable severity probability kernels shared by fitting and simulation APIs."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy import special


def _log_softplus(x: t.Any, module: t.Any) -> t.Any:
    """Return the log of softplus without losing its exponentially small tail.

    Args:
        x: Loss values at which to evaluate the calculation.
        module: NumPy or CuPy namespace used to evaluate the array operations.

    Returns:
        Logarithm of softplus evaluated elementwise on the supplied backend.
    """
    return module.where(x < -36, x, module.log(module.logaddexp(0.0, x)))


def _log_survival_from_log_hazard(log_hazard: t.Any, module: t.Any) -> t.Any:
    """Evaluate log survival given the logarithm of minus log CDF.

    Args:
        log_hazard: Logarithm of the negative log probability.
        module: NumPy or CuPy namespace used to evaluate the array operations.

    Returns:
        Log survival probabilities evaluated from log hazards on the supplied backend.
    """
    return module.where(
        log_hazard < -36,
        log_hazard,
        module.log(-module.expm1(-module.exp(log_hazard))),
    )


def _burr_terms(
    x: t.Any,
    power: t.Any,
    shape: t.Any,
    scale: t.Any,
    loc: t.Any,
    *,
    inverse: bool = False,
    module: t.Any = np,
) -> tuple[t.Any, t.Any, t.Any]:
    """Return log density, log survival and log CDF for Burr XII or III.

    Args:
        x: Loss values at which to evaluate the calculation.
        power: Power parameter controlling the distribution's loss transformation.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.
        inverse: Whether to evaluate Burr III instead of Burr XII.
        module: NumPy or CuPy namespace used to evaluate the array operations.

    Returns:
        A tuple of log density, log survival and log CDF arrays, in that order.
    """
    x, power, shape, scale, loc = (module.asarray(v, dtype=float) for v in (x, power, shape, scale, loc))
    y = x - loc
    with np.errstate(all="ignore"):
        log_y = module.log(y)
        log_ratio = log_y - module.log(scale)
        z = power * log_ratio
        if inverse:
            log_hazard = module.log(shape) + _log_softplus(-z, module)
            log_cdf = -module.exp(log_hazard)
            log_sf = _log_survival_from_log_hazard(log_hazard, module)
            log_pdf = module.log(power) + module.log(shape) - log_y + log_cdf - module.logaddexp(0, z)
        else:
            log_hazard = module.log(shape) + _log_softplus(z, module)
            log_sf = -module.exp(log_hazard)
            log_cdf = _log_survival_from_log_hazard(log_hazard, module)
            log_pdf = module.log(power) + module.log(shape) - log_y + log_sf - module.logaddexp(0, -z)
        # The right-hand density limit at the lower support endpoint.
        exponent = power * shape if inverse else power
        endpoint = module.where(
            exponent < 1,
            module.inf,
            module.where(exponent == 1, module.log(power) + module.log(shape) - module.log(scale), -module.inf),
        )
        log_pdf = module.where(y == 0, endpoint, module.where(y < 0, -module.inf, log_pdf))
        log_pdf = module.where(module.isposinf(y), -module.inf, log_pdf)
        log_sf = module.where(y <= 0, 0.0, log_sf)
        log_cdf = module.where(y <= 0, -module.inf, log_cdf)
        valid = (power > 0) & (shape > 0) & (scale > 0)
        return (
            module.where(valid, log_pdf, module.nan),
            module.where(valid, log_sf, module.nan),
            module.where(valid, log_cdf, module.nan),
        )


def _inverse_weibull_terms(
    x: t.Any,
    shape: t.Any,
    scale: t.Any,
    loc: t.Any,
    *,
    module: t.Any = np,
) -> tuple[t.Any, t.Any, t.Any]:
    """Return log density, log survival and log CDF for inverse Weibull.

    Args:
        x: Loss values at which to evaluate the calculation.
        shape: Shape parameter of the distribution, under PAL's parameterisation.
        scale: Positive distribution scale, in loss units.
        loc: Location shift applied to the unshifted distribution.
        module: NumPy or CuPy namespace used to evaluate the array operations.

    Returns:
        A tuple of log density, log survival and log CDF arrays, in that order.
    """
    x, shape, scale, loc = (module.asarray(v, dtype=float) for v in (x, shape, scale, loc))
    y = x - loc
    with np.errstate(all="ignore"):
        log_y = module.log(y)
        log_hazard = shape * (module.log(scale) - log_y)
        log_cdf = -module.exp(log_hazard)
        log_sf = _log_survival_from_log_hazard(log_hazard, module)
        log_pdf = module.log(shape) - log_y + log_hazard + log_cdf
        log_pdf = module.where((y <= 0) | module.isposinf(y) | module.isneginf(log_cdf), -module.inf, log_pdf)
        log_sf = module.where(y <= 0, 0.0, log_sf)
        log_cdf = module.where(y <= 0, -module.inf, log_cdf)
        valid = (shape > 0) & (scale > 0)
        return (
            module.where(valid, log_pdf, module.nan),
            module.where(valid, log_sf, module.nan),
            module.where(valid, log_cdf, module.nan),
        )


class _StableSeverityReference:
    """Delegate non-probability operations to SciPy, not its unstable tails."""

    def __init__(self, frozen: t.Any, terms: t.Callable[[t.Any], tuple[t.Any, t.Any, t.Any]]) -> None:
        """Initialize the numerical evaluator.

        Args:
            frozen: Frozen reference distribution supplying probability or density evaluations.
            terms: Callable returning log density, log survival and log CDF.
        """
        self._frozen = frozen
        self._terms = terms

    def __getattr__(self, name: str) -> t.Any:
        """Delegate non-probability attributes to the wrapped reference.

        Args:
            name: Attribute name to retrieve.

        Returns:
            The named attribute of the wrapped frozen reference distribution.
        """
        return getattr(self._frozen, name)

    def logpdf(self, x: t.Any) -> t.Any:
        """Return the stable log density.

        Args:
            x: Loss values at which to evaluate the calculation.

        Returns:
            Log probability densities at x.
        """
        return self._terms(x)[0]

    def logsf(self, x: t.Any) -> t.Any:
        """Return the stable log survival.

        Args:
            x: Loss values at which to evaluate the calculation.

        Returns:
            Log survival probabilities at x.
        """
        return self._terms(x)[1]

    def logcdf(self, x: t.Any) -> t.Any:
        """Return the stable log CDF.

        Args:
            x: Loss values at which to evaluate the calculation.

        Returns:
            Log cumulative probabilities at x.
        """
        return self._terms(x)[2]

    def pdf(self, x: t.Any) -> t.Any:
        """Return the density.

        Args:
            x: Loss values at which to evaluate the calculation.

        Returns:
            Probability densities at x.
        """
        return np.exp(self.logpdf(x))

    def sf(self, x: t.Any) -> t.Any:
        """Return the survival probability.

        Args:
            x: Loss values at which to evaluate the calculation.

        Returns:
            Survival probabilities at x.
        """
        return np.exp(self.logsf(x))

    def cdf(self, x: t.Any) -> t.Any:
        """Return the cumulative probability.

        Args:
            x: Loss values at which to evaluate the calculation.

        Returns:
            Cumulative probabilities at x.
        """
        return np.exp(self.logcdf(x))


def _log_beta_probability(alpha: float, beta: float, log_x: np.ndarray, log_complement: np.ndarray) -> np.ndarray:
    """Evaluate a lower beta probability from both endpoint coordinates.

    The complementary coordinate is essential when the direct argument rounds
    to one. Small probabilities below float underflow retain their logarithms.

    Args:
        alpha: First beta shape parameter.
        beta: Second beta shape parameter.
        log_x: Logarithm of the beta integration coordinate.
        log_complement: Logarithm of one minus the beta integration coordinate.

    Returns:
        Log regularised lower incomplete beta probabilities.
    """
    if beta == 1:
        log_hazard = np.log(alpha) + np.where(log_complement < -36, log_complement, np.log(-log_x))
        return -np.exp(log_hazard)
    if alpha == 1:
        log_hazard = np.log(beta) + np.where(log_x < -36, log_x, np.log(-log_complement))
        return np.asarray(_log_survival_from_log_hazard(log_hazard, np))
    x, complement = np.exp(log_x), np.exp(log_complement)
    left = log_x < -np.log(2)
    probability = np.empty_like(log_x)
    probability[left] = special.betainc(alpha, beta, x[left])
    probability[~left] = special.betaincc(beta, alpha, complement[~left])
    result = np.asarray(np.log(probability))
    missing = (probability <= 0) & np.isfinite(log_x)
    if np.any(missing):
        z = x[missing]
        correction = special.hyp2f1(alpha, 1 - beta, alpha + 1, z)
        result[missing] = alpha * log_x[missing] - np.log(alpha) - special.betaln(alpha, beta) + np.log(correction)
    return result


def _inverse_gaussian_log_tails(x: np.ndarray, mu: float, lam: float) -> tuple[np.ndarray, ...]:
    """Normal log probabilities shared by the inverse-Gaussian moment formulas.

    Args:
        x: Positive losses.
        mu: Inverse-Gaussian mean.
        lam: Inverse-Gaussian shape.

    Returns:
        The two normal coordinates, their scaling root, and the two log tail probabilities.
    """
    root = np.sqrt(lam) / np.sqrt(x)
    scaled = np.sqrt(lam) * np.sqrt(x) / mu
    a, b = scaled - root, scaled + root
    # Near the mean, form the difference from the original loss instead.
    near = (x >= 0.5 * mu) & (x <= 2 * mu)
    a[near] = root[near] * ((x[near] - mu) / mu)
    log_a = special.log_ndtr(-a)
    log_b = np.log(0.5 * special.erfcx(b / np.sqrt(2))) - 0.5 * a**2
    return a, b, root, log_a, log_b


def _log_gamma1p(a: float) -> float:
    """Resolve the normalizing constant even for shapes below machine epsilon.

    Args:
        a: Gamma shape increment above one.

    Returns:
        The value of log Gamma(1 + a).
    """
    if a < 1e-5:
        return float(a * (-np.euler_gamma + a * (np.pi**2 / 12 - a * special.zeta(3) / 3)))
    return float(special.gammaln(1 + a))


def _log_gamma_lower_probability(a: float, log_z: np.ndarray) -> np.ndarray:
    """Log regularized lower incomplete gamma from an unrounded log argument.

    Args:
        a: Gamma shape parameter.
        log_z: Logarithm of the unit-scale gamma evaluation point.

    Returns:
        Log regularised lower incomplete Gamma probabilities, bounded above by zero.
    """
    z = np.exp(log_z)
    out = np.asarray(np.log(special.gammainc(a, z)))
    small = log_z < -36
    out[small] = a * log_z[small] - _log_gamma1p(a)
    missing = np.isneginf(out) & np.isfinite(log_z) & ~small
    if np.any(missing):
        out[missing] = a * log_z[missing] - _log_gamma1p(a) + np.log(special.hyp1f1(a, a + 1, -z[missing]))
    return np.minimum(out, 0.0)
