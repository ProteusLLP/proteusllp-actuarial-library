"""Numerical helpers shared by the copula implementations."""

from __future__ import annotations

import functools
import math
import typing as t

import numpy
import numpy.typing as npt
from numpy import errstate

from .._beta import betainc
from .._maths import special
from .._maths import xp as np

_FloatArray = t.TypeVar("_FloatArray", bound=npt.NDArray[np.floating])


def _student_t_tail(values: t.Any, dof: float) -> t.Any:
    """Evaluate the smaller Student's t tail probability, min(F(x), 1 - F(x)).

    Args:
        values: Points at which to evaluate the tail probability.
        dof: Degrees of freedom of the Student's t distribution.

    Returns:
        The smaller Student's t tail probability at each supplied value.
    """
    if np.__name__ == "numpy":
        return special.stdtr(dof, -np.abs(values))
    return _student_t_tail_from_beta(values, dof)


def _student_t_tail_from_beta(values: t.Any, dof: float) -> t.Any:
    """Evaluate the smaller Student's t tail probability from the incomplete beta function.

    This is the formulation used on backends without a Student's t CDF.

    Args:
        values: Points at which to evaluate the tail probability.
        dof: Degrees of freedom of the Student's t distribution.

    Returns:
        The smaller Student's t tail probability computed via the incomplete beta.
    """
    # The tail beyond |x| is I_z(dof/2, 1/2)/2 with z = dof/(dof + x^2), but z
    # rounds towards one near the centre. There the complementary form
    # 1/2 - I_{1-z}(1/2, dof/2)/2 retains full precision, and the tail is at
    # least 0.15, so the subtraction is harmless.
    squared = values * values
    central = squared < 1
    beta = betainc(
        np.where(central, 0.5, dof / 2),
        np.where(central, dof / 2, 0.5),
        np.where(central, squared, dof) / (dof + squared),
    )
    return np.where(central, 0.5 - beta / 2, beta / 2)


def _student_t_cdf(values: t.Any, dof: float) -> t.Any:
    """Evaluate Student's t CDF without moving backend arrays to the host.

    Args:
        values: Values aligned with the simulations or component axis.
        dof: Degrees of freedom of the Student's t distribution.

    Returns:
        Student's t cumulative probabilities on the active backend.
    """
    if np.__name__ == "numpy":
        return special.stdtr(dof, values)

    tail_probability = _student_t_tail(values, dof)
    return np.where(values >= 0, 1 - tail_probability, tail_probability)


def _student_t_pdf(values: t.Any, dof: float) -> t.Any:
    """Evaluate Student's t density on the active array backend.

    Args:
        values: Points at which to evaluate the density.
        dof: Degrees of freedom of the Student's t distribution.

    Returns:
        Student's t probability densities on the active backend.
    """
    log_normaliser = math.lgamma((dof + 1) / 2) - math.lgamma(dof / 2) - 0.5 * math.log(dof * math.pi)
    return np.exp(log_normaliser - (dof + 1) / 2 * np.log1p(values**2 / dof))


_VineArray = npt.NDArray[np.float64]

# Points are processed in blocks so that the (points, nodes) integrand array
# stays small however many points are requested.
_BIVARIATE_BLOCK = 1 << 15
_BIVARIATE_ORDER = 96
# Joint lower tail points with x + y below minus this are integrated from perfect
# negative dependence.
_FAR_LOWER_TAIL = 3.0


@functools.cache
def _gauss_legendre(order: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return host Gauss-Legendre nodes and weights on [-1, 1].

    Args:
        order: Number of nodes.

    Returns:
        Host arrays of Gauss-Legendre nodes and weights.
    """
    nodes, weights = numpy.polynomial.legendre.leggauss(order)
    return nodes, weights


def _correlation_integral(
    x: t.Any,
    y: t.Any,
    lower: float,
    upper: float,
    kernel: t.Callable[[t.Any], t.Any],
) -> t.Any:
    """Integrate the bivariate density over the angle s with correlation sin(s).

    Substituting r = sin(s) removes the singularity of the density at r = +-1,
    leaving an integrand of the form kernel(q) / (2 pi) with
    q = (x^2 - 2 x y sin s + y^2) / cos(s)^2. For some arguments it is steep
    at the ends of the interval, so the quadrature nodes are clustered there
    by s = lower + (upper - lower) h(w) with the smoothstep h(w) = w^2 (3 - 2w).

    Args:
        x: First coordinates, a flat array.
        y: Second coordinates, a flat array of the same length.
        lower: Lower limit of the angle.
        upper: Upper limit of the angle.
        kernel: The derivative of the CDF with respect to the correlation as a
            function of q, without its 1 / (2 pi) factor.

    Returns:
        Integrated bivariate density contribution for each pair of coordinates.
    """
    nodes, weights = _gauss_legendre(_BIVARIATE_ORDER)
    w = np.asarray(0.5 * (nodes + 1))
    span = upper - lower
    angle = lower + span * w * w * (3 - 2 * w)
    node_weights = np.asarray(0.5 * weights) * 6 * w * (1 - w) * (span / (2 * math.pi))
    sin_angle, inverse_cos_squared = np.sin(angle), 1 / np.cos(angle) ** 2
    integral = np.empty_like(x)
    with errstate(over="ignore", under="ignore", invalid="ignore"):
        for start in range(0, x.size, _BIVARIATE_BLOCK):
            block = slice(start, start + _BIVARIATE_BLOCK)
            xb, yb = x[block, None], y[block, None]
            # x^2 - 2 x y sin(s) + y^2 = (x - y sin s)^2 + y^2 cos(s)^2, which has no
            # cancellation as s approaches +-pi/2.
            q = (xb - yb * sin_angle) ** 2 * inverse_cos_squared + yb * yb
            integral[block] = (kernel(q) * node_weights).sum(axis=1)
    return integral


def _bivariate_elliptical_cdf(
    x: t.Any,
    y: t.Any,
    rho: float,
    marginal_cdf: t.Callable[[t.Any], t.Any],
    kernel: t.Callable[[t.Any], t.Any],
    *,
    independent_at_zero: bool,
) -> t.Any:
    """Evaluate a bivariate normal or Student's t CDF by integrating over the correlation.

    The derivative of the bivariate normal CDF with respect to the correlation
    is the bivariate normal density (Plackett, 1954). A Student's t variable
    is a normal variable scaled by an independent chi-square mixing variable,
    so its CDF is the mixture of normal CDFs and its derivative is the mixture
    of normal densities.

    The integral starts from a correlation at which the CDF is known. For the
    normal distribution that is independence, except for negative correlation
    far in the joint lower tail. There the CDF is much smaller than the
    product of the margins, so it is integrated instead from perfect negative
    dependence, where the CDF is the Frechet lower bound, to keep every term
    positive and the relative accuracy of a small probability. Student's t
    margins are dependent at zero correlation, so the t integral always
    starts from perfect negative dependence.

    Args:
        x: First coordinate.
        y: Second coordinate, broadcast against the first.
        rho: Correlation, in [-1, 1].
        marginal_cdf: Univariate CDF of the distribution.
        kernel: The derivative with respect to the correlation as a function
            of q, without its 1 / (2 pi) factor.
        independent_at_zero: Whether the margins are independent at zero correlation.

    Returns:
        Joint cumulative probabilities in the broadcast input shape.
    """
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    shape = x.shape
    x, y = x.ravel(), y.ravel()
    cdf_x, cdf_y = marginal_cdf(x), marginal_cdf(y)
    frechet_lower = np.maximum(cdf_x + cdf_y - 1, 0)
    if rho >= 1:
        return np.minimum(cdf_x, cdf_y).reshape(shape)
    if rho <= -1:
        return frechet_lower.reshape(shape)
    upper = math.asin(rho)
    if independent_at_zero:
        result = cdf_x * cdf_y + _correlation_integral(x, y, 0.0, upper, kernel)
        if rho < 0:
            far_tail = (x < 0) & (y < 0) & (x + y < -_FAR_LOWER_TAIL)
            if bool(np.any(far_tail)):
                integral = _correlation_integral(x[far_tail], y[far_tail], -math.pi / 2, upper, kernel)
                result[far_tail] = frechet_lower[far_tail] + integral
    else:
        result = frechet_lower + _correlation_integral(x, y, -math.pi / 2, upper, kernel)
    return np.clip(result, 0.0, 1.0).reshape(shape)


def _bivariate_normal_cdf(x: t.Any, y: t.Any, rho: float) -> t.Any:
    """Evaluate the standard bivariate normal CDF.

    Args:
        x: First coordinate.
        y: Second coordinate.
        rho: Correlation, in [-1, 1].

    Returns:
        Standard bivariate normal joint cumulative probabilities.
    """
    return _bivariate_elliptical_cdf(x, y, rho, special.ndtr, lambda q: np.exp(-q / 2), independent_at_zero=True)


def _bivariate_t_cdf(x: t.Any, y: t.Any, rho: float, dof: float) -> t.Any:
    """Evaluate the standard bivariate Student's t CDF.

    Args:
        x: First coordinate.
        y: Second coordinate.
        rho: Correlation, in [-1, 1].
        dof: Degrees of freedom.

    Returns:
        Standard bivariate Student's t joint cumulative probabilities.
    """
    return _bivariate_elliptical_cdf(
        x,
        y,
        rho,
        lambda value: _student_t_cdf(value, dof),
        lambda q: np.exp(-dof / 2 * np.log1p(q / dof)),
        independent_at_zero=False,
    )


def _log1mexp(value: t.Any) -> t.Any:
    """Evaluate log(1 - exp(x)) for negative x on the active backend.

    Args:
        value: Negative arguments.

    Returns:
        Elementwise log of one minus exp(value).
    """
    # expm1 is accurate for x near zero and log1p for very negative x.
    with errstate(divide="ignore", invalid="ignore"):
        return np.where(value > -math.log(2), np.log(-np.expm1(value)), np.log1p(-np.exp(value)))


def _logsumexp(values: t.Any, axis: int) -> t.Any:
    """Evaluate log(sum(exp(values))) along an axis on the active backend.

    Args:
        values: Array of logarithms, at least one entry of which is finite.
        axis: Axis to reduce.

    Returns:
        Logarithm of the sum of exponentials with the specified axis removed.
    """
    peak = np.max(values, axis=axis, keepdims=True)
    with errstate(invalid="ignore"):
        total = np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True)) + peak
    return np.squeeze(total, axis=axis)


def _open_unit(value: _FloatArray) -> _FloatArray:
    """Keep probabilities inside the unit interval for conditional transforms.

    Args:
        value: Uniform probabilities.

    Returns:
        Probabilities clipped away from both endpoints.
    """
    return t.cast(_FloatArray, np.clip(value, np.finfo(float).tiny, 1.0 - np.finfo(float).eps / 2))


def _log_expm1(value: _VineArray) -> _VineArray:
    """Evaluate log(expm1(x)) for non-negative x without overflow.

    Args:
        value: Non-negative arguments.

    Returns:
        Elementwise log of exp(value) minus one.
    """
    return value + np.log(-np.expm1(-value))


def _student_t_ppf_from_beta(probability: _VineArray, dof: float) -> _VineArray:
    """Evaluate Student's t quantiles from the inverse incomplete beta function.

    This is the formulation used on backends without a Student's t quantile
    function. In the tails, P(|T| > x) = I_z(dof/2, 1/2) with z = dof / (dof +
    x^2), which is accurate for tiny probabilities. Near the median z rounds
    to one and 1 - z cancels, so there P(|T| < x) = I_w(1/2, dof/2) with w = x^2 /
    (dof + x^2) is used instead, which retains full precision down to a
    probability of 1/2.

    Args:
        probability: Probabilities in the open unit interval.
        dof: Positive degrees of freedom.

    Returns:
        Student's t quantiles corresponding to the input probabilities.
    """
    tail = 2 * np.minimum(probability, 1 - probability)
    central = tail > 0.5
    a = np.where(central, 0.5, dof / 2)
    b = np.where(central, dof / 2, 0.5)
    target = np.where(central, np.abs(2 * probability - 1), tail)
    root = special.betaincinv(a, b, target)
    if np.__name__ != "numpy":
        # CuPy's inverse beta can return a finite but inaccurate root in the
        # tails at large degrees of freedom. Check the probability residual
        # and repair only those entries, keeping all arrays on the device.
        residual = np.abs(special.betainc(a, b, root) - target)
        repair = (target > 0) & (~np.isfinite(residual) | (residual > 1e-10 * target))
        if np.any(repair):
            active_a, active_b, active_target = a[repair], b[repair], target[repair]
            lower = np.full_like(active_target, math.log(np.finfo(float).tiny))
            upper = np.full_like(lower, -math.log(np.finfo(float).eps / 2))
            # Logit coordinates resolve tiny roots as well as roots near one.
            # 56 halvings reach double precision across this finite interval.
            for _ in range(56):
                midpoint = (lower + upper) / 2
                below = special.betainc(active_a, active_b, special.expit(midpoint)) < active_target
                lower = np.where(below, midpoint, lower)
                upper = np.where(below, upper, midpoint)
            root[repair] = special.expit((lower + upper) / 2)
    with errstate(divide="ignore", invalid="ignore"):
        squared_over_dof = np.where(central, root / (1 - root), (1 - root) / root)
    return np.sign(probability - 0.5) * np.sqrt(dof * squared_over_dof)


# SciPy's stdtrit is accurate except in the far tails: it saturates at 1e100 and
# is wrong by large factors for probabilities below about 1e-155.
_STUDENT_T_PPF_FAR_TAIL = 1e-150


def _student_t_ppf(probability: _VineArray, dof: float) -> _VineArray:
    """Evaluate Student's t quantiles on the active array backend.

    Args:
        probability: Probabilities in the open unit interval.
        dof: Positive degrees of freedom.

    Returns:
        Student's t quantiles on the active backend.
    """
    if np.__name__ != "numpy":
        return _student_t_ppf_from_beta(probability, dof)
    quantile = np.asarray(special.stdtrit(dof, probability))
    far_tail = np.minimum(probability, 1 - probability) < _STUDENT_T_PPF_FAR_TAIL
    if np.any(far_tail):
        # For dof of about one or less the quantile itself can exceed the range
        # of a double, which the beta formulation then reports as infinite.
        from_beta = _student_t_ppf_from_beta(probability, dof)
        quantile = np.where(far_tail & np.isfinite(from_beta), from_beta, quantile)
    return t.cast(_VineArray, quantile)
