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
from collections import OrderedDict
from dataclasses import dataclass

import numpy
import scipy.fft
import scipy.integrate
import scipy.optimize
import scipy.special

from .._maths import asnumpy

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

    Returns:
        The supplied second dependence parameter.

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

    Returns:
        Logarithm of the hyperbolic cosine of x.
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

    Returns:
        Numerical integral over the specified interval.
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

    Returns:
        Frank Kendall's tau, including its sign.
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

    Returns:
        Frank Spearman's rho, including its sign.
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

    Returns:
        Frank Blomqvist's beta, including its sign.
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

    Returns:
        Ratio of the Joe generator to its derivative at 1 - s.
    """
    log_p = theta * math.log(s)
    p = math.exp(log_p)
    ratio = -1.0 if p < 1e-300 else math.log1p(-p) / p
    return s * -math.expm1(log_p) * ratio / theta


def _joe_tau(theta: float) -> float:
    """Kendall's tau of the Joe copula from the Genest-MacKay integral.

    Args:
        theta: Joe parameter, at least one.

    Returns:
        Joe Kendall's tau.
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

    Returns:
        Joe joint cumulative probabilities on the host grid.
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

    Returns:
        Joe Blomqvist's beta.
    """
    return 3 - 2 * math.exp(math.log(2 - 2.0 ** (-theta)) / theta)


def _clayton_cdf_grid(theta: float, u: numpy.ndarray[t.Any, t.Any], v: numpy.ndarray[t.Any, t.Any]) -> t.Any:
    """Evaluate the Clayton copula on host arrays.

    Args:
        theta: Clayton parameter, positive.
        u: First margin.
        v: Second margin.

    Returns:
        Clayton joint cumulative probabilities on the host grid.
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

    Returns:
        Clayton Blomqvist's beta.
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

    Returns:
        Plackett Spearman's rho.
    """
    excess = delta - 1
    if abs(excess) < 1e-2:
        return excess / 3 - excess**2 / 6 + excess**3 / 10 - excess**4 / 15 + excess**5 / 21
    return (delta + 1) / excess - 2 * delta * math.log(delta) / excess**2


def _plackett_tau_integrand(x: float, inverse: float, excess: float) -> float:
    """Integrate the Plackett Kendall's tau integrand along one diagonal coordinate.

    Args:
        x: Absolute value of u + v - 1, between zero and one.
        inverse: Reciprocal of the odds ratio after reflection to positive dependence.
        excess: One minus inverse, evaluated without cancellation near independence.

    Returns:
        Inner integral of tau (near independence), or its complement (strong dependence).
    """
    length = 1 - x
    x2 = x * x
    # In diagonal coordinates y = |u - v|, the squared CDF discriminant,
    # divided by delta**2, is a + excess*y**2. The domain is 0 <= y <= 1-x.
    a = inverse * (length * (1 + x) + inverse * x2)
    z2 = excess * length**2 / a
    # j_k = integral_0^1 t**k / (1 + z2*t**2) dt. The recurrence
    # from atan(sqrt(z2)) loses precision when z2 is small.
    if z2 < 0.1:
        j0 = j2 = j4 = 0.0
        term = 1.0
        for k in range(18):
            j0 += term / (2 * k + 1)
            j2 += term / (2 * k + 3)
            j4 += term / (2 * k + 5)
            term *= -z2
    else:
        z = math.sqrt(z2)
        j0 = math.atan(z) / z
        j2 = (1 - j0) / z2
        j4 = (1 / 3 - j2) / z2
    if inverse > 0.5:
        # Subtract the independence integrand (whose integral is zero)
        # before integration, rather than subtracting two nearly equal integrals.
        return (
            excess
            * length
            / a
            * (inverse * x2 * length * (1 + x) * j0 + (1 + (1 + inverse) * x2) * length**2 * j2 - length**4 * j4)
        )
    # Integrate the complement for strong dependence. This has no narrow
    # peak in the outer variable and avoids cancellation near perfect dependence.
    return inverse * length / a * ((length * (1 + x) + 2 * inverse * x2) * j0 - length**2 * j2)


def _plackett_tau(delta: float) -> float:
    """Kendall's tau of the Plackett copula using one-dimensional quadrature.

    In the coordinates x = u + v - 1, y = u - v, the odd terms in
    1 - 4 C_u C_v integrate to zero. By reflection symmetry, tau is twice
    the integral over 0 <= x <= 1, 0 <= y <= 1-x of
    (y**2 - x**2/delta**2) divided by the scaled squared CDF discriminant.
    The inner integral is elementary, leaving a single adaptive quadrature.

    Args:
        delta: Plackett odds ratio.

    Returns:
        Plackett Kendall's tau.
    """
    if delta == 1:
        return 0.0
    inverse = delta if delta < 1 else 1 / delta
    # The complement is bounded by pi**2/2 * sqrt(inverse) *
    # (1 + inverse) / sqrt(1 - inverse), below half an ulp here.
    if inverse < 1e-34:
        return -1.0 if delta < 1 else 1.0
    excess = 1 - delta if delta < 1 else (delta - 1) / delta
    integral = 2 * float(
        scipy.integrate.quad(
            _plackett_tau_integrand, 0.0, 1.0, args=(inverse, excess), epsabs=1e-14, epsrel=1e-12, limit=200
        )[0]
    )
    value = integral if inverse > 0.5 else 1 - integral
    return -value if delta < 1 else value


# ---------------------------------------------------------------------------
# Elliptical
# ---------------------------------------------------------------------------


def _student_t_tail_dependence(rho: float, dof: float) -> float:
    """Tail dependence coefficient of the Student's t and extremal-t copulas.

    Args:
        rho: Correlation parameter.
        dof: Degrees of freedom of the copula.

    Returns:
        Tail dependence coefficient at the given correlation and degrees of freedom.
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

    Returns:
        Transformed quadrature nodes and Jacobian-adjusted weights.
    """
    x, w = numpy.polynomial.legendre.leggauss(_GRID_ORDER)
    x = 0.5 * (x + 1)
    w = 0.5 * w
    return x * x * (3 - 2 * x), w * 6 * x * (1 - x)


def _spearman_from_grid(cdf: t.Callable[[t.Any, t.Any], t.Any]) -> float:
    """Evaluate 12 * integral(C) - 3 over the unit square by quadrature.

    Args:
        cdf: Vectorised copula CDF on host arrays.

    Returns:
        Spearman's rho estimated by deterministic quadrature.
    """
    nodes, weights = _grid_nodes()
    u, v = numpy.meshgrid(nodes, nodes, indexing="ij")
    return float(12 * numpy.einsum("i,j,ij->", weights, weights, numpy.asarray(cdf(u, v))) - 3)


# Student's t Spearman's rho. Two exact expansions cover the correlations:
#   * a power series in the correlation, whose coefficients are moments computed by the FFT,
#     is used for |rho| up to _T_EXPANSION_START and for many degrees of freedom;
#   * an expansion in w = 1 - rho^2, whose coefficients are closed-form Gamma-function
#     ratios, is used for larger correlations when the degrees of freedom are not too large.
# The series is cut where the bound on its remaining terms reaches the tolerance.
_T_SERIES_TOLERANCE = 1e-15
_T_SERIES_MAX_TERMS = 32768
_T_SERIES_MIN_TERMS = 64
# The expansion in w converges geometrically, in powers of w <= 1 - _T_EXPANSION_START^2.
_T_EXPANSION_START = 0.8
# Its Gamma-function ratios lose precision as the degrees of freedom grow, and the series
# needs few terms there, so beyond this many degrees of freedom only the series is used.
_T_EXPANSION_MAX_DOF = 100.0
_T_EXPANSION_MIN_TERMS = 60
_T_EXPANSION_TERMS_PER_SHAPE = 2.5
# Near an odd number of degrees of freedom the expansion's two parts cancel, leaving a
# logarithm, and lose precision as 1 / distance^2. Within this distance of an odd integer
# the value is interpolated from evaluations at multiples of the step away from it.
_T_ODD_REGION = 0.02
_T_ODD_STEP = 0.01
_T_ODD_NODES = (-4, -3, -2, -1, 1, 2, 3, 4)
# A rank correlation this close to one is perfect dependence for all practical purposes,
# and is converted to correlation one, which is also the limit of the correlation.
_T_PERFECT_RANK_GAP = 1e-11
# A batch of moments is computed together, in arrays of at most this many elements.
_T_BATCH_ELEMENTS = 4_000_000
# At most this many degrees of freedom keep their moment tables.
_T_TABLES_KEPT = 16
# The moment grid is cut where the Gamma weight has fallen to exp(-_T_GRID_CUT) of its peak.
_T_GRID_CUT = 50.0
# Below this many degrees of freedom the moments come from their Mellin-Barnes integral, since the
# grid grows like 1 / dof, to millions of points, while the integral stays cheap and exact.
_T_SMALL_DOF = 0.2
# The zero-degree forward error is at most (12 * Catalan / pi) * dof < 3.5 * dof.
# For interior double-precision correlations the slope's relative error is < 60 * dof.
_T_ZERO_DOF_LIMIT = 1e-15
# The integral runs along the line Re s = -offset, with this step and as far as the cut.
_T_MELLIN_OFFSET = 0.3
_T_MELLIN_STEP = 0.03
_T_MELLIN_CUT = 12.0
# Beyond this many degrees of freedom the copula is Gaussian to within 1e-11 in Spearman's rho.
_T_GAUSSIAN_LIMIT = 1e12


def _check_degrees_of_freedom(dof: float) -> None:
    """Reject degrees of freedom for which the Student's t copula does not exist.

    Args:
        dof: Degrees of freedom.

    Raises:
        ValueError: If the degrees of freedom are not positive, or are NaN. Infinity is
            allowed and is the Gaussian copula.
    """
    if not dof > 0:
        raise ValueError(f"degrees of freedom must be positive, got {dof}")


def _expm1_minus_argument(delta: numpy.ndarray[t.Any, t.Any]) -> numpy.ndarray[t.Any, t.Any]:
    """Evaluate exp(d) - 1 - d without cancellation for small d.

    Args:
        delta: Arguments.

    Returns:
        Elementwise exp(delta) - 1 - delta.
    """
    small = numpy.abs(delta) < 0.25
    near = numpy.asarray(numpy.where(small, delta, 0.0), dtype=float)
    series = numpy.zeros_like(near)
    term = near.copy()
    for order in range(2, 24):
        term = term * near / order
        series = series + term
    with numpy.errstate(over="ignore"):
        return numpy.asarray(numpy.where(small, series, numpy.expm1(delta) - delta), dtype=float)


def _gamma_log_peak(shape: float) -> float:
    """Return log of the peak density of the log of a Gamma(shape) variable, shape ln(shape) - shape - lnGamma(shape).

    For large shapes the difference of two numbers of order shape * ln(shape) is
    evaluated from the Stirling series, which has no cancellation.

    Args:
        shape: Gamma shape parameter.

    Returns:
        Logarithm of the maximum density of the log-Gamma variable.
    """
    if shape < 10:
        return shape * math.log(shape) - shape - float(scipy.special.gammaln(shape))
    binet = 1 / (12 * shape) - 1 / (360 * shape**3) + 1 / (1260 * shape**5) - 1 / (1680 * shape**7)
    return 0.5 * math.log(shape / (2 * math.pi)) - binet


def _gamma_log_density(delta: float, shape: float) -> float:
    """Return the log density, relative to its peak, of the log of a Gamma(shape) variable at an offset from the peak.

    Args:
        delta: Offset from the peak.
        shape: Gamma shape parameter.

    Returns:
        Log density relative to the peak at the supplied offset.
    """
    # This is the scalar hot path in the root finder for grid endpoints.
    # Avoid allocating NumPy arrays for each scalar evaluation.
    if abs(delta) >= 0.25:
        # expm1 overflows only for a positive offset far beyond the density cut.
        return -math.inf if delta > 709 else -shape * (math.expm1(delta) - delta)
    term = delta
    total = 0.0
    for order in range(2, 24):
        term *= delta / order
        total += term
    return -shape * total


def _gamma_edge_gap(reach: float, direction: float, shape: float) -> float:
    """Return how far the relative log density at a distance from the peak is above the grid cut.

    Args:
        reach: Distance from the peak.
        direction: -1 for the lower side of the peak and 1 for the upper.
        shape: Gamma shape parameter.

    Returns:
        Relative log density minus the grid cutoff.
    """
    return _gamma_log_density(direction * reach, shape) + _T_GRID_CUT


def _student_t_grid(dof: float) -> tuple[numpy.ndarray[t.Any, t.Any], float]:
    """Return offsets from the peak of a uniform log-scale grid, and the spacing, for Gamma(dof/2) integrals.

    The grid covers the range on which the density of the logarithm of a
    Gamma(dof/2) variable exceeds exp(-50) of its maximum. The spacing keeps the
    trapezoid rule, which converges geometrically for these analytic integrands,
    far below double precision. Offsets from the peak are returned, since the
    density relative to its peak is -shape * (exp(d) - 1 - d) for offset d.

    Args:
        dof: Degrees of freedom.

    Returns:
        Uniform log-grid offsets and their spacing.
    """
    shape = dof / 2
    edges = []
    for direction in (-1.0, 1.0):
        reach = 1 / math.sqrt(shape)
        while _gamma_edge_gap(reach, direction, shape) > 0:
            reach *= 2
        root = t.cast(float, scipy.optimize.brentq(_gamma_edge_gap, 0.0, reach, args=(direction, shape), xtol=1e-14))
        edges.append(direction * root)
    step = min(0.12, 0.35 / math.sqrt(shape))
    return edges[0] + step * numpy.arange(int(math.ceil((edges[1] - edges[0]) / step)) + 1), step


@dataclass
class _MomentTable:
    """The grid, weights and moments computed so far for one degrees of freedom.

    Attributes:
        size: Number of points in the logarithmic grid.
        length: Length of the FFTs, large enough for a full convolution.
        lags: Softplus of the signed grid offsets, which is minus the logarithm of the kernel at order one.
        weights: Trapezoid weights of the Gamma density on the grid.
        weights_spectrum: FFT of the weights, padded to ``length``.
        moments: The moments computed so far, which grows as more are needed.
    """

    size: int
    length: int
    lags: numpy.ndarray[t.Any, t.Any]
    weights: numpy.ndarray[t.Any, t.Any]
    weights_spectrum: numpy.ndarray[t.Any, t.Any]
    moments: numpy.ndarray[t.Any, t.Any]


_MOMENT_TABLES: OrderedDict[float, _MomentTable] = OrderedDict()


def _clear_student_t_moments() -> None:
    """Forget every moment table that has been computed."""
    _MOMENT_TABLES.clear()


def _new_moment_table(dof: float) -> _MomentTable:
    """Set up the grid and weights for the moments of one degrees of freedom, with no moments yet.

    Args:
        dof: Degrees of freedom.

    Returns:
        Moment table containing quadrature and convolution data with an empty moment
        array.
    """
    deltas, step = _student_t_grid(dof)
    size = deltas.shape[0]
    shape = dof / 2
    weights = step * numpy.exp(_gamma_log_peak(shape) - shape * _expm1_minus_argument(deltas))
    lags = numpy.logaddexp(0.0, (numpy.arange(2 * size - 1) - (size - 1)) * step)
    length = t.cast(int, scipy.fft.next_fast_len(3 * size - 2))
    spectrum = t.cast(numpy.ndarray[t.Any, t.Any], scipy.fft.rfft(weights, length))
    return _MomentTable(size, length, lags, weights, spectrum, numpy.empty(0))


def _extend_moment_table(table: _MomentTable, count: int) -> None:
    """Compute moments of the table up to the requested number, in batches.

    Args:
        table: The table to extend.
        count: Number of moments the table must hold.
    """
    start = table.moments.shape[0]
    if count <= start:
        return
    moments = numpy.empty(count)
    moments[:start] = table.moments
    batch = max(1, _T_BATCH_ELEMENTS // table.length)
    for first in range(start, count, batch):
        orders = numpy.arange(first, min(first + batch, count)) + 0.5
        kernels = numpy.exp(-orders[:, None] * table.lags[None, :])
        spectra = t.cast(numpy.ndarray[t.Any, t.Any], scipy.fft.rfft(kernels, table.length, axis=1))
        psi = t.cast(
            numpy.ndarray[t.Any, t.Any],
            scipy.fft.irfft(spectra * table.weights_spectrum[None, :], table.length, axis=1),
        )[:, table.size - 1 : 2 * table.size - 1]
        moments[first : first + orders.shape[0]] = (psi * psi) @ table.weights
    table.moments = moments


def _student_t_moments(dof: float, count: int) -> numpy.ndarray[t.Any, t.Any]:
    r"""Return the moments :math:`E[T^{2n+1}]` for :math:`n < \text{count}`, which define the series.

    With :math:`G_0, G_1, G_2` independent Gamma(:math:`\nu/2`) variables,
    :math:`A_i = G_i / (G_i + G_0)` and :math:`T = \sqrt{A_1 A_2}`, the moments
    are :math:`E[(A_1 A_2)^p] = E[\psi_p(G_0)^2]` with
    :math:`\psi_p(g) = E[(G/(G + g))^p]`. Both integrals are computed on one
    uniform grid in the logarithm. Because :math:`\psi_p(e^s)` is a sum over
    :math:`x_i` of a function of :math:`s - x_i`, it is a convolution, evaluated
    by the FFT, so each moment costs :math:`O(N \log N)` for a grid of :math:`N` points.
    The moments are kept for each degrees of freedom and extended when more are
    needed, so a larger count costs only the moments not yet computed.

    For fewer than 0.2 degrees of freedom the grid would need millions of points, so
    the moments are instead evaluated from their exact Mellin-Barnes integral, see
    :func:`_small_dof_moments`.

    Args:
        dof: Degrees of freedom.
        count: Number of moments, for n = 0, ..., count - 1.

    Returns:
        Array of odd moments of T, in ascending order.
    """
    _check_degrees_of_freedom(dof)
    if dof < _T_SMALL_DOF:
        return _small_dof_moments(dof, count)
    if dof in _MOMENT_TABLES:
        _MOMENT_TABLES.move_to_end(dof)
    else:
        _MOMENT_TABLES[dof] = _new_moment_table(dof)
        while len(_MOMENT_TABLES) > _T_TABLES_KEPT:
            _MOMENT_TABLES.popitem(last=False)
    table = _MOMENT_TABLES[dof]
    _extend_moment_table(table, count)
    return table.moments[:count]


@functools.lru_cache(maxsize=_T_TABLES_KEPT)
def _small_dof_moments(dof: float, count: int) -> numpy.ndarray[t.Any, t.Any]:
    r"""Return the moments :math:`E[T^{2n+1}]` for few degrees of freedom, from a Mellin-Barnes integral.

    With :math:`a = \nu/2`, :math:`T^{-2} = 1 + Q` where :math:`Q = V / C` for independent
    :math:`V \sim \text{BetaPrime}(a, a)` and :math:`C \sim \text{Beta}(a, 2a)`, so that

    .. math::

        E[Q^s] = \frac{\Gamma(a + s)\,\Gamma(a - s)^2\,\Gamma(3a)}{\Gamma(a)^3\,\Gamma(3a - s)}, \quad |s| < a.

    Writing :math:`(1 + Q)^{-q}` as a Mellin-Barnes integral with
    :math:`q = n + 1/2` gives :math:`E[T^{2n+1}]` as an integral along a vertical line
    between :math:`-a` and 0. Moving the line to :math:`\text{Re}\, s = -c`, to the left of the pole
    at :math:`s = -a`, adds that pole's residue, which is in closed form:

    .. math::

        E[T^{2n+1}] = \frac{\Gamma(q - a)}{\Gamma(q)}
            \frac{\Gamma(2a)^2\,\Gamma(3a)}{\Gamma(a)^2\,\Gamma(4a)}
            + \frac{1}{2\pi} \int_{-\infty}^{\infty}
            \frac{\Gamma(c - it)\,\Gamma(q - c + it)}{\Gamma(q)}\, E[Q^{-c + it}]\, dt.

    The residue tends to 1/3 as the degrees of freedom tend to zero, the probability
    that :math:`T` is one, and the remaining integral is of order :math:`a^2`. Its integrand
    is analytic and decays like :math:`e^{-2\pi |t|}`, so the trapezoid rule converges
    geometrically. The integral is evaluated for all the moments together.

    Args:
        dof: Degrees of freedom, below the small-dof limit.
        count: Number of moments, for n = 0, ..., count - 1.

    Returns:
        Array of odd moments of T from the small-degrees-of-freedom integral.
    """
    shape = dof / 2
    if dof <= _T_ZERO_DOF_LIMIT:
        # T tends to an indicator with probability 1/3. The finite-dof
        # moment correction is O(dof * (1 + log(count))) for positive orders.
        moments = numpy.full(count, 1 / 3)
        moments.setflags(write=False)
        return moments
    gammaln = scipy.special.gammaln
    loggamma = scipy.special.loggamma
    offset = _T_MELLIN_OFFSET
    nodes = numpy.arange(int(_T_MELLIN_CUT / _T_MELLIN_STEP) + 1) * _T_MELLIN_STEP
    weights = numpy.full(nodes.shape, 2.0)
    weights[0] = 1.0
    s = -offset + 1j * nodes[:, None]
    # E[Q^s] without its factor that depends on n, as a logarithm.
    log_kernel = (
        loggamma(-s)
        + loggamma(shape + s)
        + 2 * loggamma(shape - s)
        - loggamma(3 * shape - s)
        + loggamma(3 * shape)
        - 3 * loggamma(shape)
    )
    moments = numpy.empty(count)
    batch = max(1, _T_BATCH_ELEMENTS // nodes.shape[0])
    # Advance the Gamma ratios by Gamma(z+1) = z Gamma(z), starting
    # at q=1/2. This avoids a complex log-Gamma call for every node and
    # order, and avoids subtracting large, nearly equal log-Gammas.
    integrand_seed = numpy.exp(log_kernel + loggamma(0.5 + s) - gammaln(0.5))
    residue_seed = math.exp(
        float(
            gammaln(0.5 - shape)
            - gammaln(0.5)
            + 2 * gammaln(2 * shape)
            + gammaln(3 * shape)
            - 2 * gammaln(shape)
            - gammaln(4 * shape)
        )
    )
    for start in range(0, count, batch):
        stop = min(count, start + batch)
        q = numpy.arange(start, stop) + 0.5
        ratios = 1 + s / q[:-1]
        numpy.cumprod(ratios, axis=1, out=ratios)
        ratios *= integrand_seed
        integrands = numpy.concatenate((integrand_seed, ratios), axis=1)
        integral = _T_MELLIN_STEP / (2 * math.pi) * (weights[:, None] * integrands.real).sum(axis=0)
        residue = residue_seed * numpy.concatenate((numpy.ones(1), numpy.cumprod(1 - shape / q[:-1])))
        moments[start:stop] = residue + integral
        integrand_seed = integrands[:, -1:] * (1 + s / q[-1])
        residue_seed = float(residue[-1] * (1 - shape / q[-1]))
    moments.setflags(write=False)
    return moments


@functools.lru_cache(maxsize=16)
def _arcsin_coefficients(count: int) -> numpy.ndarray[t.Any, t.Any]:
    r"""Return the Maclaurin coefficients :math:`\binom{2n}{n} / (4^n (2n+1))` of the arcsine.

    Args:
        count: Number of coefficients.

    Returns:
        Array of the requested arcsine series coefficients.
    """
    n = numpy.arange(count)
    log_coefficient = (
        scipy.special.gammaln(2 * n + 1) - n * math.log(4) - 2 * scipy.special.gammaln(n + 1) - numpy.log(2 * n + 1)
    )
    return numpy.exp(log_coefficient)


def _log_gamma_and_sign(x: float) -> tuple[float, float]:
    """Return log|Gamma(x)| and the sign of Gamma(x).

    Args:
        x: Argument, not a non-positive integer.

    Returns:
        Log absolute Gamma value and its sign, respectively.
    """
    return float(scipy.special.gammaln(x)), float(scipy.special.gammasgn(x))


@dataclass(frozen=True)
class _ExpansionTable:
    """Coefficients of the expansion of Spearman's rho of the t copula in w = 1 - rho^2.

    The value is 1 - rho_S = w * sum(regular[n] w^n) + w^(exponent + 1) * sum(singular[n] w^n), and
    the derivative of rho_S with respect to rho is sum(regular_slope[n] w^n) + w^exponent *
    sum(singular_slope[n] w^n).

    Attributes:
        exponent: The exponent shape - 1/2 of the non-integer power of w.
        regular: Coefficients of the integer powers of w in 1 - rho_S, starting at w.
        singular: Coefficients of the powers of w in 1 - rho_S that start at w^(exponent + 1).
        regular_slope: Coefficients of the integer powers of w in the derivative.
        singular_slope: Coefficients of the powers of w in the derivative that start at w^exponent.
    """

    exponent: float
    regular: numpy.ndarray[t.Any, t.Any]
    singular: numpy.ndarray[t.Any, t.Any]
    regular_slope: numpy.ndarray[t.Any, t.Any]
    singular_slope: numpy.ndarray[t.Any, t.Any]


@functools.lru_cache(maxsize=64)
def _expansion_table(shape: float) -> _ExpansionTable:
    r"""Return the coefficients of the large-correlation expansion for Gamma shape ``shape`` = dof / 2.

    Two independent Beta variables, :math:`B \sim \text{Beta}(a, a)` and
    :math:`S \sim \text{Beta}(2a, a)`, give :math:`T^2 = B(1 - S) / (1 - SB)`, so that
    :math:`Q = 1/T^2 - 1 = V / C` with :math:`V = (1 - B)/B` and :math:`C = 1 - S` independent. Since
    :math:`d\rho_S/d\rho = (6/\pi) E[(Q + w)^{-1/2}]` with :math:`w = 1 - \rho^2`,
    averaging :math:`E_V[(V + x)^{-1/2}]`, a Gauss hypergeometric function of
    :math:`1 - x`, over :math:`x = wC` with the connection formula at :math:`x = 0` gives

    .. math::

        \frac{d\rho_S}{d\rho} = \frac{6}{\pi}\Big[ A \sum_k a_k \mu_k w^k
            + B\, w^{a - 1/2} \sum_k b_k \nu_k w^k \Big]

    with Gamma-function ratios for :math:`A, B`, Pochhammer ratios for :math:`a_k, b_k`, and Beta
    moments :math:`\mu_k = E[C^{k + 1/2}]` and :math:`\nu_k = E[C^{k + a}]` of :math:`C \sim
    \text{Beta}(a, 2a)`. Integrating in :math:`\rho` from :math:`\rho` to 1, where
    :math:`\rho_S = 1`, and expanding :math:`\int_\rho^1 (1 - s^2)^p ds` in :math:`w`
    gives the series for :math:`1 - \rho_S`.

    The series individually diverge as the shape approaches a half-integer, where
    they combine into a logarithm. See :func:`_student_t_expansion`.

    Args:
        shape: Gamma shape parameter, degrees of freedom over two.

    Returns:
        Expansion table containing the regular and singular coefficients and their
        slopes.
    """
    count = max(_T_EXPANSION_MIN_TERMS, int(_T_EXPANSION_TERMS_PER_SHAPE * shape) + _T_EXPANSION_MIN_TERMS)
    exponent = shape - 0.5
    log_a, sign_a = _log_gamma_and_sign(shape - 0.5)
    log_a += float(scipy.special.gammaln(shape + 0.5)) - 2 * float(scipy.special.gammaln(shape))
    cosine = math.cos(math.pi * shape)
    # Gamma(1/2 - a) = pi / (cos(pi a) Gamma(a + 1/2)).
    log_b = (
        float(scipy.special.gammaln(2 * shape))
        + math.log(math.pi / abs(cosine))
        - float(scipy.special.gammaln(shape + 0.5))
        - float(scipy.special.gammaln(shape))
        - 0.5 * math.log(math.pi)
    )
    sign_b = math.copysign(1.0, cosine) * float(scipy.special.gammasgn(shape + 0.5))
    log_mu = (
        float(scipy.special.gammaln(shape + 0.5))
        + float(scipy.special.gammaln(3 * shape))
        - float(scipy.special.gammaln(shape))
        - float(scipy.special.gammaln(3 * shape + 0.5))
    )
    log_nu = (
        float(scipy.special.gammaln(2 * shape))
        + float(scipy.special.gammaln(3 * shape))
        - float(scipy.special.gammaln(shape))
        - float(scipy.special.gammaln(4 * shape))
    )
    regular_ratio, singular_ratio = numpy.ones(count), numpy.ones(count)
    a_k = mu_k = b_k = nu_k = 1.0
    for k in range(count - 1):
        a_k *= (0.5 + k) * (shape + 0.5 + k) / ((1.5 - shape + k) * (k + 1))
        mu_k *= (shape + k + 0.5) / (3 * shape + k + 0.5)
        b_k *= (2 * shape + k) * (shape + k) / ((shape + 0.5 + k) * (k + 1))
        nu_k *= (2 * shape + k) / (4 * shape + k)
        regular_ratio[k + 1], singular_ratio[k + 1] = a_k * mu_k, b_k * nu_k
    scale = 6 / math.pi
    regular_slope = scale * sign_a * math.exp(log_a + log_mu) * regular_ratio
    singular_slope = scale * sign_b * math.exp(log_b + log_nu) * singular_ratio
    # Integrating (1 - s^2)^p from rho to 1 gives (1/2) sum_j (1/2)_j / j! w^(p + 1 + j) / (p + 1 + j).
    half_binomial = numpy.ones(count)
    for j in range(count - 1):
        half_binomial[j + 1] = half_binomial[j] * (0.5 + j) / (j + 1)
    orders = numpy.arange(1, count + 1)
    regular = 0.5 * numpy.convolve(regular_slope, half_binomial)[:count] / orders
    singular = 0.5 * numpy.convolve(singular_slope, half_binomial)[:count] / (exponent + orders)
    return _ExpansionTable(exponent, regular, singular, regular_slope, singular_slope)


def _horner(coefficients: numpy.ndarray[t.Any, t.Any], x: numpy.ndarray[t.Any, t.Any]) -> numpy.ndarray[t.Any, t.Any]:
    """Evaluate a polynomial in x with the lowest-order coefficient first, by Horner's rule.

    Args:
        coefficients: Polynomial coefficients.
        x: Points at which to evaluate it.

    Returns:
        Polynomial values at x.
    """
    result = numpy.zeros_like(x)
    for coefficient in coefficients[::-1]:
        result = result * x + coefficient
    return result


def _expansion_values(
    shape: float, w: numpy.ndarray[t.Any, t.Any]
) -> tuple[numpy.ndarray[t.Any, t.Any], numpy.ndarray[t.Any, t.Any]]:
    """Evaluate 1 - rho_S and its derivative in rho from the expansion in w, away from odd degrees of freedom.

    Args:
        shape: Gamma shape parameter, degrees of freedom over two.
        w: Values of 1 - rho^2.

    Returns:
        One minus Spearman's rho and its derivative with respect to linear correlation
        (the derivative of rho_S), respectively.
    """
    table = _expansion_table(shape)
    one_minus = w * _horner(table.regular, w) + w ** (table.exponent + 1) * _horner(table.singular, w)
    slope = _horner(table.regular_slope, w) + w**table.exponent * _horner(table.singular_slope, w)
    return one_minus, slope


def _lagrange_weights(x: float, nodes: t.Sequence[float]) -> numpy.ndarray[t.Any, t.Any]:
    """Return the weights that interpolate a function from its values at the nodes to the point x.

    Args:
        x: Point to interpolate to.
        nodes: Distinct interpolation nodes.

    Returns:
        Interpolation weights in node order.
    """
    weights = numpy.ones(len(nodes))
    for i, node in enumerate(nodes):
        for j, other in enumerate(nodes):
            if i != j:
                weights[i] *= (x - other) / (node - other)
    return weights


def _student_t_expansion(
    dof: float, w: numpy.ndarray[t.Any, t.Any]
) -> tuple[numpy.ndarray[t.Any, t.Any], numpy.ndarray[t.Any, t.Any]]:
    """Evaluate 1 - rho_S and the derivative of rho_S for the t copula from the expansion in w = 1 - rho^2.

    At and near an odd number of degrees of freedom the expansion's regular and singular parts
    each have a pole that cancels between them, which loses precision as the square of the
    reciprocal of the distance and is a logarithm exactly at the odd integer. Within a small
    distance the result is interpolated in the degrees of freedom, which it is smooth in,
    from the accurate values at eight nearby points.

    Args:
        dof: Degrees of freedom, at most the expansion's limit.
        w: Values of 1 - rho^2.

    Returns:
        One minus Spearman's rho and the derivative of Spearman's rho with respect to
        linear correlation.
    """
    odd = max(1.0, 2 * round((dof - 1) / 2) + 1)
    if abs(dof - odd) >= _T_ODD_REGION:
        return _expansion_values(dof / 2, w)
    nodes = [odd + _T_ODD_STEP * j for j in _T_ODD_NODES if odd + _T_ODD_STEP * j > 0]
    weights = _lagrange_weights(dof, nodes)
    one_minus, slope = numpy.zeros_like(w), numpy.zeros_like(w)
    for weight, node in zip(weights, nodes, strict=True):
        node_one_minus, node_slope = _expansion_values(node / 2, w)
        one_minus += weight * node_one_minus
        slope += weight * node_slope
    return one_minus, slope


def _student_t_series_terms(magnitude: numpy.ndarray[t.Any, t.Any], dof: float) -> numpy.ndarray[t.Any, t.Any]:
    """Return how many series terms each correlation needs, as a power of two.

    The coefficients of the series decrease, so the terms after the n-th are below
    c_n rho^(2n+1) / (1 - rho^2). Each correlation gets the smallest number of
    terms for which this bound is below the tolerance. Slowly decaying
    coefficients, which occur for few degrees of freedom, therefore need many terms
    at large correlations, and fast decaying ones need few.

    Args:
        magnitude: Absolute correlations.
        dof: Degrees of freedom.

    Returns:
        Number of series terms required for each absolute correlation.
    """
    squared = magnitude * magnitude
    tiers = numpy.zeros(magnitude.shape, dtype=int)
    pending = numpy.ones(magnitude.shape, dtype=bool)
    tier = _T_SERIES_MIN_TERMS
    while pending.any():
        moments = _student_t_moments(dof, tier)
        last = 6 / math.pi * _arcsin_coefficients(tier)[-1] * moments[-1]
        with numpy.errstate(over="ignore", invalid="ignore"):
            bound = last * magnitude * squared**tier / (1 - squared)
        done = pending & ((bound <= _T_SERIES_TOLERANCE) | (tier >= _T_SERIES_MAX_TERMS))
        tiers[done] = tier
        pending &= ~done
        tier *= 2
    return tiers


def _student_t_series_arrays(
    magnitude: numpy.ndarray[t.Any, t.Any], dof: float, *, slope: bool
) -> tuple[numpy.ndarray[t.Any, t.Any], numpy.ndarray[t.Any, t.Any]]:
    """Evaluate Spearman's rho of the t copula and optionally its slope from the power series.

    The correlations are grouped by the number of series terms they need, so
    that a few large correlations do not make every other one use thousands
    of terms, and each group is summed by Horner's rule.

    Args:
        magnitude: Absolute correlations, below one.
        dof: Degrees of freedom.
        slope: Whether to also compute the derivative with respect to the correlation.

    Returns:
        The values and slopes (zeros if not asked for).
    """
    tiers = _student_t_series_terms(magnitude, dof)
    squared = magnitude * magnitude
    value = numpy.zeros_like(magnitude)
    derivative = numpy.zeros_like(magnitude)
    for tier in numpy.unique(tiers):
        members = tiers == tier
        moments = _student_t_moments(dof, int(tier))
        coefficients = 6 / math.pi * _arcsin_coefficients(int(tier)) * moments
        x = squared[members]
        value[members] = magnitude[members] * _horner(coefficients, x)
        if slope:
            derivative[members] = _horner(coefficients * (2 * numpy.arange(int(tier)) + 1), x)
    return value, derivative


def _student_t_values(
    magnitude: numpy.ndarray[t.Any, t.Any], dof: float, *, slope: bool
) -> tuple[numpy.ndarray[t.Any, t.Any], numpy.ndarray[t.Any, t.Any]]:
    """Evaluate Spearman's rho of the t copula and optionally its slope at absolute correlations below one.

    Correlations above the expansion's start use the expansion in 1 - rho^2 when the degrees
    of freedom are not too large. Everything else uses the power series.

    Args:
        magnitude: Absolute correlations in [0, 1).
        dof: Degrees of freedom, finite and at most the Gaussian limit.
        slope: Whether to also compute the derivative with respect to the correlation.

    Returns:
        The values and slopes, which are zeros if not asked for.
    """
    if dof <= _T_ZERO_DOF_LIMIT:
        # The uniform forward error is < 3.5 * dof. Avoid cancellation in
        # log-Gamma ratios when the analytical limit is already this accurate.
        value = 2 / math.pi * numpy.arcsin(magnitude)
        derivative = 2 / math.pi / numpy.sqrt((1 - magnitude) * (1 + magnitude)) if slope else numpy.zeros_like(value)
        return value, derivative
    value = numpy.zeros_like(magnitude)
    derivative = numpy.zeros_like(magnitude)
    expand = (magnitude > _T_EXPANSION_START) & (dof <= _T_EXPANSION_MAX_DOF)
    if expand.any():
        w = (1 - magnitude[expand]) * (1 + magnitude[expand])
        one_minus, expanded_slope = _student_t_expansion(dof, w)
        value[expand] = 1 - one_minus
        derivative[expand] = expanded_slope
    rest = ~expand
    if rest.any():
        value[rest], derivative[rest] = _student_t_series_arrays(magnitude[rest], dof, slope=slope)
    return value, derivative


def _student_t_rho_array(rho: numpy.ndarray[t.Any, t.Any], dof: float) -> numpy.ndarray[t.Any, t.Any]:
    r"""Spearman's rho of the bivariate Student's t copula for an array of correlations.

    Write the copula's uniform margins as :math:`F_\nu(X)` for a Student's t
    vector :math:`(X, Y)`, which is a Gaussian vector :math:`(Z_1, Z_2)` of
    correlation :math:`\rho` divided by the square root of a shared Gamma
    variable :math:`W`. Writing each :math:`F_\nu` as the probability that an
    independent t variable is smaller makes :math:`E[F_\nu(X) F_\nu(Y)]` the
    probability that two Gaussian linear combinations are both negative, which
    is :math:`1/4 + \arcsin(r) / (2\pi)` given the Gamma variables, with
    :math:`r = \rho T`. Therefore

    .. math::

        \rho_S = \frac{6}{\pi} E[\arcsin(\rho T)]
                = \frac{6}{\pi} \sum_{n=0}^\infty
                  \frac{\binom{2n}{n}}{4^n (2n+1)} E[T^{2n+1}] \rho^{2n+1},

    where :math:`T^2 = A_1 A_2` and :math:`A_i = G_i / (G_i + G_0)` for
    independent Gamma(:math:`\nu/2`) variables. As :math:`\nu \to \infty`,
    :math:`T \to 1/2` and this is the Gaussian :math:`(6/\pi)\arcsin(\rho/2)`.
    The moments depend only on :math:`\nu`; see :func:`_student_t_moments`.
    The series converges like :math:`\rho^{2n}`, so for correlations near one, where
    it would need many thousands of terms, the exact expansion in :math:`1 - \rho^2`
    of :func:`_expansion_table` is used instead, which needs a few dozen.

    Args:
        rho: Correlations in [-1, 1].
        dof: Degrees of freedom.

    Returns:
        Array of Spearman's rho values, with the input shape.
    """
    _check_degrees_of_freedom(dof)
    rho = numpy.asarray(rho, dtype=float)
    flat = numpy.abs(rho.ravel())
    result = numpy.empty_like(flat)
    exact = flat >= 1
    result[exact] = 1.0
    if dof > _T_GAUSSIAN_LIMIT:
        result[~exact] = 6 / math.pi * numpy.arcsin(flat[~exact] / 2)
    else:
        interior = ~exact
        if interior.any():
            result[interior] = _student_t_values(flat[interior], dof, slope=False)[0]
    return (numpy.where(rho.ravel() < 0, -1.0, 1.0) * result).reshape(rho.shape)


def _student_t_rho(rho: float, dof: float) -> float:
    """Spearman's rho of the bivariate Student's t copula for one correlation.

    Args:
        rho: Correlation parameter in [-1, 1].
        dof: Degrees of freedom.

    Returns:
        Spearman's rho for the specified linear correlation and degrees of freedom.
    """
    return float(_student_t_rho_array(numpy.array([rho]), dof)[0])


def _student_t_correlation_array(magnitude: numpy.ndarray[t.Any, t.Any], dof: float) -> numpy.ndarray[t.Any, t.Any]:
    """Invert Spearman's rho of the t copula for an array of values, by safeguarded Newton iteration.

    Spearman's rho is increasing in the correlation, so each entry keeps a
    bracket that its root lies in. A Newton step that leaves the bracket is
    replaced by bisection. The Gaussian inverse is the starting point, which
    is close for large degrees of freedom and a lower bound in general.

    Args:
        magnitude: Required Spearman's rho, in [0, 1).
        dof: Degrees of freedom.

    Returns:
        The correlations.

    Raises:
        ValueError: If a value is above that of the largest correlation supported.
    """
    upper_limit = _CORRELATION_BRACKET[1]
    top = _student_t_values(numpy.array([upper_limit]), dof, slope=False)
    if magnitude.size and magnitude.max() > top[0][0]:
        raise ValueError(
            f"spearman rho of {magnitude.max():g} cannot be attained by this family "
            "within its supported parameter range"
        )
    if dof <= _T_ZERO_DOF_LIMIT:
        return numpy.minimum(numpy.sin(math.pi * magnitude / 2), upper_limit)
    rho = numpy.minimum(2 * numpy.sin(math.pi * magnitude / 6), upper_limit)
    lower = numpy.zeros_like(magnitude)
    upper = numpy.full_like(magnitude, upper_limit)
    active = magnitude > 0
    rho[~active] = 0.0
    for _ in range(100):
        indices = numpy.flatnonzero(active)
        if indices.size == 0:
            break
        value, slope = _student_t_values(rho[indices], dof, slope=True)
        error = value - magnitude[indices]
        current = rho[indices]
        below = error < 0
        lower_now = numpy.where(below, current, lower[indices])
        upper_now = numpy.where(below, upper[indices], current)
        proposal = current - error / slope
        outside = ~numpy.isfinite(proposal) | (proposal <= lower_now) | (proposal >= upper_now)
        proposal = numpy.where(outside, 0.5 * (lower_now + upper_now), proposal)
        converged = numpy.abs(proposal - current) <= 1e-15 * numpy.maximum(1.0, proposal)
        lower[indices], upper[indices], rho[indices] = lower_now, upper_now, proposal
        active[indices[converged]] = False
    return rho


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

    Raises:
        ValueError: If the specified family is not an extreme-value family.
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

    Returns:
        Integrand for Kendall's tau after integration by parts.
    """
    value, slope = _pickands(spec, w)
    return -slope * ((1 - 2 * w) * value - w * (1 - w) * slope) / (value * value)


def _extreme_value_rho_integrand(w: float, spec: PairSpec) -> float:
    """Evaluate the integrand of Spearman's rho in terms of A.

    Args:
        w: Point in the open unit interval.
        spec: The extreme-value family and its parameters.

    Returns:
        Reciprocal of the squared sum of one and the Pickands function.
    """
    return 1 / (1 + _pickands(spec, w)[0]) ** 2


def _extreme_value_kendall(spec: PairSpec) -> float:
    """Kendall's tau of an extreme-value copula from its Pickands function.

    Args:
        spec: The extreme-value family and its parameters.

    Returns:
        Kendall's tau of the specified extreme-value copula.
    """
    return _integrate(_extreme_value_kendall_integrand, 0.0, 1.0, 0.5, args=(spec,))


def _extreme_value_rho(spec: PairSpec) -> float:
    """Spearman's rho of an extreme-value copula from its Pickands function.

    Args:
        spec: The extreme-value family and its parameters.

    Returns:
        Spearman's rho of the specified extreme-value copula.
    """
    return 12 * _integrate(_extreme_value_rho_integrand, 0.0, 1.0, 0.5, args=(spec,)) - 3


def _extreme_value_upper_tail(spec: PairSpec) -> float:
    """Upper tail dependence coefficient 2 - 2 A(1/2) of an extreme-value copula.

    Args:
        spec: The extreme-value family and its parameters.

    Returns:
        Upper tail dependence coefficient of the specified extreme-value copula.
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

    Returns:
        Requested upper or lower tail dependence coefficient.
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

    Raises:
        ValueError: If the pair copula family is unknown.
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

    Returns:
        Value of the requested measure at the given primary parameter.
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

    Returns:
        Parameter attaining the target measure within the supported bracket.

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

    Returns:
        Parameter attaining the signed measure, reflected if necessary.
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

    Raises:
        ValueError: If the measure value is nonfinite or outside its admissible interval.
    """
    tail = measure in ("lower_tail_dependence", "upper_tail_dependence")
    if not math.isfinite(value) or not (0.0 <= value <= 1.0 if tail else -1.0 <= value <= 1.0):
        raise ValueError(f"{measure.replace('_', ' ')} must lie in {'[0, 1]' if tail else '[-1, 1]'}, got {value}")


def student_t_spearman_rho_matrix(correlation_matrix: t.Any, dof: float) -> numpy.ndarray[t.Any, t.Any]:
    """Spearman's rho of every pair of a Student's t copula with a given correlation matrix.

    Args:
        correlation_matrix: Square correlation matrix.
        dof: Degrees of freedom.

    Returns:
        Symmetric matrix of Spearman's rho values with ones on the diagonal.

    Raises:
        ValueError: If the matrix is not square, or the degrees of freedom are not positive.
    """
    correlations = asnumpy(correlation_matrix, float)
    if correlations.ndim != 2 or correlations.shape[0] != correlations.shape[1]:
        raise ValueError("correlation matrix must be square")
    size = correlations.shape[0]
    result = numpy.eye(size)
    rows, columns = numpy.tril_indices(size, -1)
    result[rows, columns] = result[columns, rows] = _student_t_rho_array(correlations[rows, columns], dof)
    return result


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
    if family == "students_t" and measure == "spearman_rho":
        return _student_t_correlation_from_rho(value, _require_second(parameter2, family))
    if family == "students_t":
        return _solve(measure_of, value, _CORRELATION_BRACKET, name)
    raise NotImplementedError(f"The {family} family cannot be parameterised by {name}")


def _student_t_correlations_from_rho(values: numpy.ndarray[t.Any, t.Any], dof: float) -> numpy.ndarray[t.Any, t.Any]:
    """Invert Spearman's rho of the Student's t copula for the correlation parameter of many pairs.

    Spearman's rho is odd and increasing in the correlation. All the values are
    solved together by safeguarded Newton iteration.

    Args:
        values: Required Spearman's rho values, in [-1, 1].
        dof: Degrees of freedom.

    Values within 1e-11 of plus or minus one give correlation plus or minus one.

    Returns:
        Linear correlations corresponding to the requested rank correlations, with the
        input shape.

    Notes:
        The underlying inversion raises ValueError if a value is closer to one
        than any supported correlation reaches, yet not within 1e-11 of it.
        This occurs only for degrees of freedom below about one.
    """
    _check_degrees_of_freedom(dof)
    values = numpy.asarray(values, dtype=float)
    flat = values.ravel()
    magnitude = numpy.abs(flat)
    sign = numpy.where(flat < 0, -1.0, 1.0)
    # Perfect rank correlation is the limit of correlation one, as for Kendall's tau. Values
    # within double precision of it cannot be told apart from it, so they are treated alike.
    result = sign.copy()
    unsolved = magnitude < 1 - _T_PERFECT_RANK_GAP
    if dof > _T_GAUSSIAN_LIMIT:
        result[unsolved] = sign[unsolved] * 2 * numpy.sin(math.pi * magnitude[unsolved] / 6)
        return result.reshape(values.shape)
    result[unsolved] = sign[unsolved] * _student_t_correlation_array(magnitude[unsolved], dof)
    return result.reshape(values.shape)


def _student_t_correlation_from_rho(value: float, dof: float) -> float:
    """Invert Spearman's rho of the Student's t copula for its correlation parameter.

    Args:
        value: Required Spearman's rho, in [-1, 1].
        dof: Degrees of freedom.

    Returns:
        Linear correlation attaining the requested Spearman's rho.
    """
    return float(_student_t_correlations_from_rho(numpy.array([value]), dof)[0])


def _unattainable(name: str, value: float) -> t.NoReturn:
    """Raise the error for a measure value that no finite parameter attains.

    Args:
        name: Description of the measure.
        value: The requested value.

    Returns:
        Never returns.

    Raises:
        ValueError: Always, because the requested measure is unattainable.
    """
    raise ValueError(f"{name} of {value:g} cannot be attained by this family")


def _correlation_from_tail_dependence(coefficient: float, dof: float) -> float:
    """Invert the tail dependence coefficient of the t and extremal-t copulas.

    Args:
        coefficient: Tail dependence coefficient in [0, 1].
        dof: Degrees of freedom of the copula.

    Returns:
        Linear correlation corresponding to the supplied tail dependence.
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

    Returns:
        Primary dependence parameter attaining the specified tail coefficient.

    Raises:
        NotImplementedError: If the family has no applicable tail dependence coefficient.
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
    rows, columns = numpy.tril_indices(size, -1)
    if family == "students_t" and measure == "spearman_rho":
        # Every pair has the same degrees of freedom, so all the pairs are solved together.
        below = values[rows, columns]
        for value in below[~((below >= -1) & (below <= 1))]:
            _check_range(float(value), measure)
        result[rows, columns] = result[columns, rows] = _student_t_correlations_from_rho(
            below, _require_second(parameter2, family)
        )
        return result
    for i, j in zip(rows, columns, strict=True):
        result[i, j] = result[j, i] = pair_parameter(measure, float(values[i, j]), family, parameter2)
    return result
