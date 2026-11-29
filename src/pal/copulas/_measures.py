"""Dependence measures of bivariate copula families, and their inverses.

Every function here works on scalar parameters on the host. Closed forms are
used where the literature has them. The remaining values are one-dimensional
integrals of the Pickands dependence function (extreme-value families) or
numerical integrals of the copula, and parameters without a closed-form
inverse are found by root finding on the corresponding measure.

References:
    Nelsen, R. B. (2006). An Introduction to Copulas, 2nd ed. Springer.
    Joe, H. (2015). Dependence Modeling with Copulas. Chapman and Hall.
    Genest, C., & MacKay, J. (1986). The joy of copulas: bivariate distributions
    with uniform marginals. The American Statistician, 40(4), 280-283.
    Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
    International Statistical Review, 73(1), 111-129.
"""

from __future__ import annotations

import functools
import math
import typing as t

import numpy
import scipy.integrate
import scipy.optimize
import scipy.special

from .._maths import asnumpy
from ._numerics import _bivariate_t_cdf

Measure = t.Literal[
    "kendall_tau",
    "spearman_rho",
    "blomqvist_beta",
    "lower_tail_dependence",
    "upper_tail_dependence",
]

_ELLIPTICAL = ("gaussian", "students_t")
_EXTREME_VALUE = ("galambos", "husler_reiss", "extremal_t", "mm1")

# Intervals searched for a parameter with a given dependence measure. Frank's
# upper end is the largest parameter the copula accepts. For the others, the
# integrals defining the measures develop features too sharp to evaluate
# reliably beyond the upper end, at rank correlations above about 0.99.
_FRANK_BRACKET = (1e-8, 700.0)
_JOE_BRACKET = (1.0, 1e5)
_GALAMBOS_BRACKET = (1e-6, 1e2)
_PLACKETT_BRACKET = (1.0, 1e5)
_HUSLER_REISS_BRACKET = (1e-3, 100.0)
_CORRELATION_BRACKET = (-1 + 1e-12, 1 - 1e-12)

_GRID_ORDER = 200

# The parameter at which each family reduces to independence, where it does.
# Galambos, Hüsler-Reiss and extremal-t only approach independence in a limit,
# and use the end of their search interval.
_INDEPENDENCE = {
    "clayton": 0.0,
    "gumbel": 1.0,
    "frank": 0.0,
    "joe": 1.0,
    "plackett": 1.0,
    "gaussian": 0.0,
    "students_t": 0.0,
    "galambos": _GALAMBOS_BRACKET[0],
    "husler_reiss": _HUSLER_REISS_BRACKET[1],
    "extremal_t": _CORRELATION_BRACKET[0],
}


class PairSpec(t.NamedTuple):
    """The family and parameters of one bivariate margin of a copula.

    Attributes:
        family: Name of the bivariate family, as for PairCopula.
        parameter: Primary parameter in the family's parameterisation.
        parameter2: Degrees of freedom or MM1 delta, where the family has one.
        dimension: Dimension of the copula this margin belongs to. Only the MM1
            family depends on it.
    """

    family: str
    parameter: float
    parameter2: float | None = None
    dimension: int = 2


def _require_second(parameter2: float | None, family: str) -> float:
    """Return the second parameter of a family that needs one.

    Args:
        parameter2: The second parameter, or None if it was not given.
        family: Name of the bivariate family, for the error message.

    Raises:
        ValueError: If the second parameter is missing.
    """
    if parameter2 is None:
        raise ValueError(f"The {family} family requires its second parameter (degrees of freedom or delta)")
    return parameter2


def _log_cosh(x: float) -> float:
    """Evaluate log(cosh(x)) without overflow.

    Args:
        x: Argument.
    """
    x = abs(x)
    return x + math.log1p(math.exp(-2 * x)) - math.log(2)


def _integrate(
    function: t.Callable[..., float], lower: float, upper: float, *points: float, args: tuple[t.Any, ...] = ()
) -> float:
    """Integrate a smooth scalar function adaptively to near double precision.

    Args:
        function: Integrand, called with the integration variable followed by args.
        lower: Lower limit.
        upper: Upper limit.
        *points: Interior points at which the integrand is not smooth.
        args: Further arguments of the integrand.
    """
    result = scipy.integrate.quad(
        function,
        lower,
        upper,
        args=args,
        points=list(points) or None,
        epsabs=1e-14,
        epsrel=1e-13,
        limit=400,
    )
    return float(result[0])


# ---------------------------------------------------------------------------
# Frank
# ---------------------------------------------------------------------------

_FRANK_SERIES_LIMIT = 1e-2


def _frank_tau(theta: float) -> float:
    """Kendall's tau of the Frank copula, an odd function of theta.

    Args:
        theta: Frank parameter.
    """
    if theta < 0:
        return -_frank_tau(-theta)
    if theta < _FRANK_SERIES_LIMIT:
        return theta / 9 - theta**3 / 900 + theta**5 / 52920
    # 1 - 4/theta (1 - D1(theta)) with the first Debye function D1.
    integral = _integrate(lambda x: x / math.expm1(x), 0.0, theta)
    return 1 - 4 / theta + 4 * integral / theta**2


def _frank_rho(theta: float) -> float:
    """Spearman's rho of the Frank copula, an odd function of theta.

    Args:
        theta: Frank parameter.
    """
    if theta < 0:
        return -_frank_rho(-theta)
    if theta < _FRANK_SERIES_LIMIT:
        return theta / 6 - theta**3 / 450 + theta**5 / 23520
    # 1 - 12/theta (D1(theta) - D2(theta)) with Debye functions D1 and D2.
    first = _integrate(lambda x: x / math.expm1(x), 0.0, theta)
    second = _integrate(lambda x: x * x / math.expm1(x), 0.0, theta)
    return 1 - 12 / theta * (first / theta - 2 * second / theta**2)


def _frank_beta(theta: float) -> float:
    """Blomqvist's beta of the Frank copula, an odd function of theta.

    Args:
        theta: Frank parameter.
    """
    if theta == 0:
        return 0.0
    return 4 * _log_cosh(theta / 4) / theta


# ---------------------------------------------------------------------------
# Joe and Plackett
# ---------------------------------------------------------------------------


def _joe_tau_integrand(s: float, theta: float) -> float:
    """Evaluate phi / phi' for the Joe generator at 1 - s.

    With phi(t) = -log(1 - (1 - t)^theta) and p = s^theta this is
    s (1 - p) log(1 - p) / (theta p). The ratio log(1 - p) / p tends to -1 as p
    underflows.

    Args:
        s: One minus the argument of the generator.
        theta: Joe parameter.
    """
    log_p = theta * math.log(s)
    p = math.exp(log_p)
    ratio = -1.0 if p < 1e-300 else math.log1p(-p) / p
    return s * -math.expm1(log_p) * ratio / theta


def _joe_tau(theta: float) -> float:
    """Kendall's tau of the Joe copula from the Genest-MacKay integral.

    Args:
        theta: Joe parameter, at least one.
    """
    if theta == 1:
        return 0.0
    return 1 + 4 * _integrate(_joe_tau_integrand, 0.0, 1.0, args=(theta,))


def _joe_cdf_grid(theta: float, u: numpy.ndarray[t.Any, t.Any], v: numpy.ndarray[t.Any, t.Any]) -> t.Any:
    """Evaluate the Joe copula on host arrays.

    Args:
        theta: Joe parameter.
        u: First margin.
        v: Second margin.
    """
    log_a = theta * numpy.log1p(-u)
    log_b = theta * numpy.log1p(-v)
    # 1 - (1 - a)(1 - b) = a + b - ab, evaluated without cancellation.
    log_sum = numpy.logaddexp(log_a, log_b + numpy.log(-numpy.expm1(log_a)))
    return -numpy.expm1(log_sum / theta)


def _joe_beta(theta: float) -> float:
    """Blomqvist's beta of the Joe copula.

    Args:
        theta: Joe parameter.
    """
    return 3 - 2 * math.exp(math.log(2 - 2.0 ** (-theta)) / theta)


def _clayton_cdf_grid(theta: float, u: numpy.ndarray[t.Any, t.Any], v: numpy.ndarray[t.Any, t.Any]) -> t.Any:
    """Evaluate the Clayton copula on host arrays.

    Args:
        theta: Clayton parameter, positive.
        u: First margin.
        v: Second margin.
    """
    # C = (1 + (u^-theta - 1) + (v^-theta - 1))^(-1/theta), in logarithms.
    first, second = -theta * numpy.log(u), -theta * numpy.log(v)
    log_terms = numpy.logaddexp(
        0.0,
        numpy.logaddexp(first + numpy.log(-numpy.expm1(-first)), second + numpy.log(-numpy.expm1(-second))),
    )
    return numpy.exp(-log_terms / theta)


def _clayton_beta(theta: float) -> float:
    """Blomqvist's beta of the Clayton copula.

    Args:
        theta: Clayton parameter.
    """
    if theta == 0:
        return 0.0
    x = (theta + 1) * math.log(2)
    log_expm1 = x + math.log(-math.expm1(-x))
    return 4 * math.exp(-log_expm1 / theta) - 1


def _plackett_rho(delta: float) -> float:
    """Spearman's rho of the Plackett copula.

    Args:
        delta: Plackett odds ratio.
    """
    excess = delta - 1
    if abs(excess) < 1e-2:
        return excess / 3 - excess**2 / 6 + excess**3 / 10 - excess**4 / 15 + excess**5 / 21
    return (delta + 1) / excess - 2 * delta * math.log(delta) / excess**2


def _plackett_tau_integrand(v: float, u: float, delta: float) -> float:
    """Evaluate the product of the partial derivatives of the Plackett copula.

    Args:
        v: Second margin.
        u: First margin.
        delta: Plackett odds ratio.
    """
    s = 1 + (delta - 1) * (u + v)
    # S^2 - 4 delta (delta - 1) u v rewritten as a sum of non-negative terms.
    root = math.sqrt(1 + 2 * (delta - 1) * (u * (1 - v) + v * (1 - u)) + (delta - 1) ** 2 * (u - v) ** 2)
    c_u = 0.5 * (1 - (s - 2 * delta * v) / root)
    c_v = 0.5 * (1 - (s - 2 * delta * u) / root)
    return c_u * c_v


def _plackett_tau(delta: float) -> float:
    """Kendall's tau of the Plackett copula, 1 - 4 E[C_u C_v] over the unit square.

    Args:
        delta: Plackett odds ratio.
    """
    if delta == 1:
        return 0.0
    if delta < 1:
        return -_plackett_tau(1 / delta)
    result = scipy.integrate.dblquad(
        _plackett_tau_integrand, 0.0, 1.0, 0.0, 1.0, args=(delta,), epsabs=1e-13, epsrel=1e-12
    )
    return 1 - 4 * float(result[0])


# ---------------------------------------------------------------------------
# Elliptical
# ---------------------------------------------------------------------------


def _student_t_tail_dependence(rho: float, dof: float) -> float:
    """Tail dependence coefficient of the Student's t and extremal-t copulas.

    Args:
        rho: Correlation parameter.
        dof: Degrees of freedom of the copula.
    """
    if rho >= 1:
        return 1.0
    if rho <= -1:
        return 0.0
    argument = -math.sqrt((dof + 1) * (1 - rho) / (1 + rho))
    return 2 * float(scipy.special.stdtr(dof + 1, argument))


def _grid_nodes() -> tuple[numpy.ndarray[t.Any, t.Any], numpy.ndarray[t.Any, t.Any]]:
    """Return Gauss-Legendre nodes and weights for u = x^2 (3 - 2x) on [0, 1].

    The substitution flattens the integrand at the ends of the unit interval,
    where a copula's derivatives can be singular, and so restores the rapid
    convergence of Gauss-Legendre quadrature.
    """
    x, w = numpy.polynomial.legendre.leggauss(_GRID_ORDER)
    x = 0.5 * (x + 1)
    w = 0.5 * w
    return x * x * (3 - 2 * x), w * 6 * x * (1 - x)


def _spearman_from_grid(cdf: t.Callable[[t.Any, t.Any], t.Any]) -> float:
    """Evaluate 12 * integral(C) - 3 over the unit square by quadrature.

    Args:
        cdf: Vectorised copula CDF on host arrays.
    """
    nodes, weights = _grid_nodes()
    u, v = numpy.meshgrid(nodes, nodes, indexing="ij")
    return float(12 * numpy.einsum("i,j,ij->", weights, weights, numpy.asarray(cdf(u, v))) - 3)


def _student_t_rho(rho: float, dof: float) -> float:
    """Spearman's rho of the bivariate Student's t copula by quadrature.

    Args:
        rho: Correlation parameter.
        dof: Degrees of freedom.
    """
    return _spearman_from_grid(lambda u, v: asnumpy(_bivariate_t_cdf_from_uniform(u, v, rho, dof)))


def _bivariate_t_cdf_from_uniform(u: t.Any, v: t.Any, rho: float, dof: float) -> t.Any:
    """Evaluate the bivariate Student's t copula at uniform arguments.

    Args:
        u: First margin.
        v: Second margin.
        rho: Correlation parameter.
        dof: Degrees of freedom.
    """
    # Quadrature nodes next to one round to exactly one, where the quantile is infinite.
    upper = 1 - numpy.finfo(float).eps / 2
    x = scipy.special.stdtrit(dof, numpy.minimum(u, upper))
    y = scipy.special.stdtrit(dof, numpy.minimum(v, upper))
    return _bivariate_t_cdf(x, y, rho, dof)


# ---------------------------------------------------------------------------
# Extreme-value families, through the Pickands dependence function
# ---------------------------------------------------------------------------


def _pickands(spec: PairSpec, w: float) -> tuple[float, float]:
    """Evaluate the Pickands dependence function A and its derivative.

    Writing C(u, v) = exp(-V(a, b)) with a = -log(u) and b = -log(v), A(w) =
    V(1 - w, w). Its derivative is V_b - V_a evaluated at the same point.

    Args:
        spec: The extreme-value family and its parameters.
        w: Point in the open unit interval.

    Returns:
        The function and its derivative at w.
    """
    family, theta, second, dimension = spec
    log_w, log_v = math.log(w), math.log1p(-w)
    if family == "gumbel":
        log_a = float(numpy.logaddexp(theta * log_w, theta * log_v)) / theta
        derivative = math.exp((theta - 1) * (log_w - log_a)) - math.exp((theta - 1) * (log_v - log_a))
        return math.exp(log_a), derivative
    if family == "galambos":
        log_m = -float(numpy.logaddexp(-theta * log_w, -theta * log_v)) / theta
        derivative = math.exp((theta + 1) * (log_m - log_v)) - math.exp((theta + 1) * (log_m - log_w))
        return 1 - math.exp(log_m), derivative
    if family == "husler_reiss":
        z = (log_v - log_w) / (2 * theta)
        first, second_cdf = float(scipy.special.ndtr(theta + z)), float(scipy.special.ndtr(theta - z))
        return (1 - w) * first + w * second_cdf, second_cdf - first
    if family == "extremal_t":
        nu = _require_second(second, family)
        scale = math.sqrt((nu + 1) / ((1 - theta) * (1 + theta)))
        log_ratio = log_v - log_w
        first = float(scipy.special.stdtr(nu + 1, scale * (math.exp(min(log_ratio / nu, 700.0)) - theta)))
        second_cdf = float(scipy.special.stdtr(nu + 1, scale * (math.exp(min(-log_ratio / nu, 700.0)) - theta)))
        return (1 - w) * first + w * second_cdf, second_cdf - first
    if family == "mm1":
        delta = _require_second(second, family)
        # A = G^(1/theta) with G = (d-2)/(d-1) ((1-w)^theta + w^theta) + S^(1/delta)/(d-1)
        # and S = (1-w)^(theta delta) + w^(theta delta).
        weight, pair_weight = (dimension - 2) / (dimension - 1), 1 / (dimension - 1)
        log_s = float(numpy.logaddexp(theta * delta * log_w, theta * delta * log_v))
        inside = weight * (math.exp(theta * log_w) + math.exp(theta * log_v)) + pair_weight * math.exp(log_s / delta)
        d_inside = weight * theta * (math.exp((theta - 1) * log_w) - math.exp((theta - 1) * log_v)) + (
            pair_weight
            * theta
            * math.exp((1 / delta - 1) * log_s)
            * (math.exp((theta * delta - 1) * log_w) - math.exp((theta * delta - 1) * log_v))
        )
        return math.exp(math.log(inside) / theta), math.exp((1 / theta - 1) * math.log(inside)) * d_inside / theta
    raise ValueError(f"{family} is not an extreme-value family")


def _extreme_value_kendall_integrand(w: float, spec: PairSpec) -> float:
    """Evaluate the integrand of Kendall's tau in terms of A and its first derivative.

    Kendall's tau is the integral of t (1 - t) A''(t) / A(t), integrated by
    parts so that only A and its first derivative are needed.

    Args:
        w: Point in the open unit interval.
        spec: The extreme-value family and its parameters.
    """
    value, slope = _pickands(spec, w)
    return -slope * ((1 - 2 * w) * value - w * (1 - w) * slope) / (value * value)


def _extreme_value_rho_integrand(w: float, spec: PairSpec) -> float:
    """Evaluate the integrand of Spearman's rho in terms of A.

    Args:
        w: Point in the open unit interval.
        spec: The extreme-value family and its parameters.
    """
    return 1 / (1 + _pickands(spec, w)[0]) ** 2


def _extreme_value_kendall(spec: PairSpec) -> float:
    """Kendall's tau of an extreme-value copula from its Pickands function.

    Args:
        spec: The extreme-value family and its parameters.
    """
    return _integrate(_extreme_value_kendall_integrand, 0.0, 1.0, 0.5, args=(spec,))


def _extreme_value_rho(spec: PairSpec) -> float:
    """Spearman's rho of an extreme-value copula from its Pickands function.

    Args:
        spec: The extreme-value family and its parameters.
    """
    return 12 * _integrate(_extreme_value_rho_integrand, 0.0, 1.0, 0.5, args=(spec,)) - 3


def _extreme_value_upper_tail(spec: PairSpec) -> float:
    """Upper tail dependence coefficient 2 - 2 A(1/2) of an extreme-value copula.

    Args:
        spec: The extreme-value family and its parameters.
    """
    return 2 - 2 * _pickands(spec, 0.5)[0]


# ---------------------------------------------------------------------------
# Public evaluation
# ---------------------------------------------------------------------------


def _tail_dependence(spec: PairSpec, *, upper: bool) -> float:
    """Evaluate a tail dependence coefficient of the unrotated family.

    Args:
        spec: The family and its parameters.
        upper: Whether to evaluate the upper (otherwise lower) coefficient.
    """
    family, theta, second, _ = spec
    if family == "gaussian":
        return 1.0 if theta >= 1 else 0.0
    if family in ("students_t", "extremal_t") and (upper or family == "students_t"):
        return _student_t_tail_dependence(theta, _require_second(second, family))
    if family == "clayton":
        return 0.0 if upper or theta == 0 else 2.0 ** (-1 / theta)
    if not upper:
        return 0.0
    if family in ("gumbel", "joe"):
        return 2 - 2.0 ** (1 / theta)
    if family == "galambos":
        return 2.0 ** (-1 / theta)
    if family == "husler_reiss":
        return float(scipy.special.erfc(theta / math.sqrt(2)))
    if family == "mm1":
        return _extreme_value_upper_tail(spec)
    return 0.0


def pair_measure(measure: Measure, spec: PairSpec) -> float:
    """Evaluate a dependence measure of an unrotated bivariate copula.

    Args:
        measure: The measure to evaluate.
        spec: The family and its parameters.

    Returns:
        The value of the measure.
    """
    family, theta, second, _ = spec
    if measure == "lower_tail_dependence":
        return _tail_dependence(spec, upper=False)
    if measure == "upper_tail_dependence":
        return _tail_dependence(spec, upper=True)
    if family == "independence":
        return 0.0
    if family == "extremal_t" and abs(theta) >= 1:
        # The limits of the correlation: comonotonicity and independence.
        return 1.0 if theta > 0 else 0.0
    if family == "husler_reiss" and theta <= 0:
        return 1.0  # lambda = 0 is comonotonicity
    if family in _ELLIPTICAL:
        if measure == "spearman_rho":
            if family == "gaussian":
                return 6 / math.pi * math.asin(theta / 2)
            return _student_t_rho(theta, _require_second(second, family))
        return 2 / math.pi * math.asin(theta)  # Kendall's tau and Blomqvist's beta
    if family in _EXTREME_VALUE or family == "gumbel":
        if measure == "kendall_tau":
            return 1 - 1 / theta if family == "gumbel" else _extreme_value_kendall(spec)
        if measure == "blomqvist_beta":
            # C(1/2, 1/2) = 2^(-2 A(1/2)), so beta = 2^(2 - 2 A(1/2)) - 1.
            return 2.0 ** _extreme_value_upper_tail(spec) - 1
        return _extreme_value_rho(spec)
    if family == "clayton":
        if measure == "kendall_tau":
            return theta / (theta + 2)
        if measure == "blomqvist_beta":
            return _clayton_beta(theta)
        if theta == 0:
            return 0.0
        return _spearman_from_grid(lambda u, v: _clayton_cdf_grid(theta, u, v))
    if family == "frank":
        return {"kendall_tau": _frank_tau, "spearman_rho": _frank_rho, "blomqvist_beta": _frank_beta}[measure](theta)
    if family == "joe":
        if measure == "kendall_tau":
            return _joe_tau(theta)
        if measure == "blomqvist_beta":
            return _joe_beta(theta)
        if theta == 1:
            return 0.0
        return _spearman_from_grid(lambda u, v: _joe_cdf_grid(theta, u, v))
    if family == "plackett":
        if measure == "kendall_tau":
            return _plackett_tau(theta)
        if measure == "blomqvist_beta":
            return (math.sqrt(theta) - 1) / (math.sqrt(theta) + 1)
        return _plackett_rho(theta)
    raise ValueError(f"Unknown pair copula family: {family}")


# ---------------------------------------------------------------------------
# Inverses
# ---------------------------------------------------------------------------


def _measure_at(measure: Measure, family: str, parameter2: float | None, parameter: float) -> float:
    """Evaluate a measure as a function of the primary parameter alone.

    Args:
        measure: The measure to evaluate.
        family: Name of the bivariate family.
        parameter2: The second parameter of the family, if it has one.
        parameter: The primary parameter.
    """
    return pair_measure(measure, PairSpec(family, parameter, parameter2))


def _solve(
    function: t.Callable[[float], float],
    target: float,
    bracket: tuple[float, float],
    name: str,
    *,
    decreasing: bool = False,
) -> float:
    """Find the parameter at which a monotone measure takes the target value.

    Args:
        function: The measure as a function of the parameter.
        target: Required value of the measure.
        bracket: Interval of admissible parameters to search.
        name: Description of the measure, for the error message.
        decreasing: Whether the measure decreases as the parameter increases.

    Raises:
        ValueError: If the target is outside the range the family can attain.
    """
    lower, upper = bracket
    sign = -1.0 if decreasing else 1.0
    f_lower = sign * (function(lower) - target)
    f_upper = sign * (function(upper) - target)
    if f_lower > 0 or f_upper < 0:
        if f_lower == 0:
            return lower
        raise ValueError(f"{name} of {target:g} cannot be attained by this family within its supported parameter range")
    if f_lower == 0:
        return lower
    root = scipy.optimize.brentq(
        lambda x: sign * (function(x) - target),
        lower,
        upper,
        xtol=1e-14,
        rtol=4 * numpy.finfo(float).eps,
        maxiter=500,
    )
    return float(t.cast(float, root))


def _symmetric(
    function: t.Callable[[float], float],
    value: float,
    bracket: tuple[float, float],
    name: str,
    *,
    reciprocal: bool = False,
) -> float:
    """Invert a measure that is odd under a reflection of the parameter.

    Frank's measures are odd in theta, and Plackett's measures are odd under
    delta to 1/delta. Both families contain negative dependence.

    Args:
        function: The measure on the positive-dependence side.
        value: Required value of the measure; its sign selects the side.
        bracket: Interval of the parameter for positive dependence.
        name: Description of the measure, for the error message.
        reciprocal: Whether the reflection is the reciprocal rather than the negation.
    """
    if value == 0:
        return 1.0 if reciprocal else 0.0
    parameter = _solve(function, abs(value), bracket, name)
    if value > 0:
        return parameter
    return 1 / parameter if reciprocal else -parameter


def _check_range(value: float, measure: Measure) -> None:
    """Reject values outside the range of the measure.

    Args:
        value: Value of the measure.
        measure: The measure.
    """
    tail = measure in ("lower_tail_dependence", "upper_tail_dependence")
    if not math.isfinite(value) or not (0.0 <= value <= 1.0 if tail else -1.0 <= value <= 1.0):
        raise ValueError(f"{measure.replace('_', ' ')} must lie in {'[0, 1]' if tail else '[-1, 1]'}, got {value}")


def pair_parameter(
    measure: Measure,
    value: float,
    family: str,
    parameter2: float | None = None,
) -> float:
    """Find the parameter of an unrotated bivariate family with a given dependence measure.

    Args:
        measure: The dependence measure that is specified.
        value: Required value of the measure.
        family: Name of the bivariate family.
        parameter2: Degrees of freedom, for the Student's t and extremal-t families.

    Returns:
        The primary parameter of the family.

    Raises:
        ValueError: If the measure has no valid value for the family, or the
            requested value cannot be attained.
        NotImplementedError: If the family cannot be parameterised by this measure.
    """
    _check_range(value, measure)
    name = measure.replace("_", " ")
    if value == 0 and measure in ("kendall_tau", "spearman_rho", "blomqvist_beta") and family in _INDEPENDENCE:
        return _INDEPENDENCE[family]

    measure_of = functools.partial(_measure_at, measure, family, parameter2)

    if family in _ELLIPTICAL:
        if measure in ("kendall_tau", "blomqvist_beta"):
            return math.sin(math.pi * value / 2)
        if measure == "spearman_rho" and family == "gaussian":
            return 2 * math.sin(math.pi * value / 6)
    if measure in ("lower_tail_dependence", "upper_tail_dependence"):
        if family == "students_t" or (family == "extremal_t" and measure == "upper_tail_dependence"):
            return _correlation_from_tail_dependence(value, _require_second(parameter2, family))
        return _parameter_from_tail_dependence(measure, value, family)

    if family == "clayton":
        if value < 0:
            raise ValueError(f"The Clayton copula cannot have negative {name}")
        if measure == "kendall_tau":
            return 2 * value / (1 - value) if value < 1 else _unattainable(name, value)
        return _solve(measure_of, value, (1e-8, 1e4), name)
    if family == "gumbel":
        if value < 0:
            raise ValueError(f"The Gumbel copula cannot have negative {name}")
        if measure == "kendall_tau":
            return 1 / (1 - value) if value < 1 else _unattainable(name, value)
        if measure == "blomqvist_beta":
            return math.log(2) / math.log(2 - math.log2(1 + value)) if value < 1 else _unattainable(name, value)
        return _solve(measure_of, value, (1.0, 1e3), name)
    if family == "frank":
        return _symmetric(measure_of, value, _FRANK_BRACKET, name)
    if family == "joe":
        if value < 0:
            raise ValueError(f"The Joe copula cannot have negative {name}")
        return _solve(measure_of, value, _JOE_BRACKET, name)
    if family == "plackett":
        if measure == "blomqvist_beta":
            return ((1 + value) / (1 - value)) ** 2 if value < 1 else _unattainable(name, value)
        return _symmetric(measure_of, value, _PLACKETT_BRACKET, name, reciprocal=True)
    if family == "galambos":
        if value < 0:
            raise ValueError(f"The Galambos copula cannot have negative {name}")
        if measure == "blomqvist_beta":
            return _parameter_from_tail_dependence("upper_tail_dependence", math.log2(1 + value), family)
        return _solve(measure_of, value, _GALAMBOS_BRACKET, name)
    if family == "husler_reiss":
        if value < 0:
            raise ValueError(f"The Hüsler-Reiss copula cannot have negative {name}")
        if measure == "blomqvist_beta":
            return _parameter_from_tail_dependence("upper_tail_dependence", math.log2(1 + value), family)
        return _solve(measure_of, value, _HUSLER_REISS_BRACKET, name, decreasing=True)
    if family == "extremal_t":
        if value < 0:
            raise ValueError(f"The extremal-t copula cannot have negative {name}")
        if measure == "blomqvist_beta":
            return _correlation_from_tail_dependence(math.log2(1 + value), _require_second(parameter2, family))
        return _solve(measure_of, value, _CORRELATION_BRACKET, name)
    if family == "students_t":
        return _solve(measure_of, value, _CORRELATION_BRACKET, name)
    raise NotImplementedError(f"The {family} family cannot be parameterised by {name}")


def _unattainable(name: str, value: float) -> t.NoReturn:
    """Raise the error for a measure value that no finite parameter attains.

    Args:
        name: Description of the measure.
        value: The requested value.
    """
    raise ValueError(f"{name} of {value:g} cannot be attained by this family")


def _correlation_from_tail_dependence(coefficient: float, dof: float) -> float:
    """Invert the tail dependence coefficient of the t and extremal-t copulas.

    Args:
        coefficient: Tail dependence coefficient in [0, 1].
        dof: Degrees of freedom of the copula.
    """
    if coefficient >= 1:
        return 1.0
    if coefficient <= 0:
        return -1.0
    quantile = float(scipy.special.stdtrit(dof + 1, coefficient / 2))
    squared = quantile * quantile / (dof + 1)
    return (1 - squared) / (1 + squared)


def _parameter_from_tail_dependence(measure: Measure, value: float, family: str) -> float:
    """Invert the closed-form tail dependence coefficients of one-parameter families.

    Args:
        measure: Which tail dependence coefficient is specified.
        value: Required coefficient.
        family: Name of the bivariate family.
    """
    upper = measure == "upper_tail_dependence"
    name = measure.replace("_", " ")
    if family == "clayton" and not upper:
        if value == 1:
            return _unattainable(name, value)
        return 0.0 if value == 0 else -math.log(2) / math.log(value)
    if family in ("gumbel", "joe") and upper:
        return math.log(2) / math.log(2 - value) if value < 1 else _unattainable(name, value)
    if family == "galambos" and upper:
        return -math.log(2) / math.log(value) if 0 < value < 1 else _unattainable(name, value)
    if family == "husler_reiss" and upper:
        return float(scipy.special.ndtri(1 - value / 2)) if value > 0 else _HUSLER_REISS_BRACKET[1]
    if value == 0 and family in ("gaussian", "frank", "plackett"):
        raise NotImplementedError(f"The {family} family has no tail dependence to specify")
    raise NotImplementedError(f"The {family} family has no {name} to specify")


def pair_parameter_matrix(
    measure: Measure,
    matrix: t.Any,
    family: str,
    parameter2: float | None = None,
    *,
    diagonal: float,
) -> numpy.ndarray[t.Any, t.Any]:
    """Find the parameter of every pair from a symmetric matrix of dependence measures.

    Args:
        measure: The dependence measure that is specified.
        matrix: Symmetric square matrix of values of the measure. Its diagonal is ignored.
        family: Name of the bivariate family.
        parameter2: Degrees of freedom, for the Student's t and extremal-t families.
        diagonal: Value placed on the diagonal of the result.

    Returns:
        Matrix of parameters.

    Raises:
        ValueError: If the matrix is not square and symmetric, or a value
            cannot be attained.
    """
    values = asnumpy(matrix, float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be square")
    if not numpy.allclose(values, values.T):
        raise ValueError("matrix must be symmetric")
    size = values.shape[0]
    result = numpy.full((size, size), diagonal)
    for i in range(size):
        for j in range(i):
            result[i, j] = result[j, i] = pair_parameter(measure, float(values[i, j]), family, parameter2)
    return result
