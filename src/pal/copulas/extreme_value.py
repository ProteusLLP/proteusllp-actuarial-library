"""Extreme-value copulas: Galambos, Husler-Reiss and extremal t."""

from __future__ import annotations

import functools
import math
import typing as t

import numpy
import numpy.typing as npt
import scipy.special
import scipy.stats

from .. import ProteusVariable, StochasticScalar
from .._maths import asnumpy
from .._maths import xp as np
from ..qmc import (
    RandomizedQMCGenerator,  # noqa: F401  (forward reference in RandomGenerator)
    _draw_active_scenarios,
    _draw_scenarios,
)
from ..types import RandomGenerator
from ._measures import PairSpec, pair_parameter_matrix
from .base import Copula, _SingleParameterCopula
from .pair import PairCopula

# SciPy's distribution stubs have incomplete signatures for their CDF options.
_multivariate_normal: t.Any = scipy.stats.multivariate_normal
_multivariate_t: t.Any = scipy.stats.multivariate_t
_GALAMBOS_BATCH_ELEMENTS = 1_000_000
_GALAMBOS_EXTREMAL_FUNCTION_THETA = 0.25


@functools.lru_cache(maxsize=32)
def _galambos_quadrature(power: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return deterministic tanh-sinh quadrature for a Gamma(power + 1, 1) expectation.

    Args:
        power: Reciprocal of the Galambos parameter.

    Returns:
        Host quadrature nodes and corresponding weights for the Gamma expectation.
    """
    step = 0.025
    grid = numpy.arange(-160, 161) * step
    logit = math.pi * numpy.sinh(grid)
    probability = scipy.special.expit(-numpy.abs(logit))
    weights = step * math.pi * numpy.cosh(grid) * probability * (1 - probability)
    nodes = numpy.where(
        grid < 0,
        scipy.special.gammaincinv(power + 1, probability),
        scipy.special.gammainccinv(power + 1, probability),
    )
    return nodes, weights * (-numpy.expm1(-nodes) / nodes)


def _galambos_exponent(x: npt.NDArray[np.floating], theta: float) -> npt.NDArray[np.floating]:
    r"""Evaluate E[max_i(x_i W_i)] with independent unit-mean Weibull W_i.

    Set p = 1/theta, m = max(x_i), and remove one maximizing index from
    the union probability. After substituting t = m s^p in the survival
    integral and absorbing s into the Gamma density, the result is

    .. math::

        \ell(x)=m\{1+p E[(1-e^{-S}) H(S)/S]\},\quad
        H(s)=e^s[1-\prod_{j\ne i}(1-e^{-s(m/x_j)^\theta})],

    where S is Gamma(p+1, 1). The scaled union H is evaluated by a sum of
    nonnegative disjoint events, avoiding cancellation and underflow.
    Quadrature is linear in dimension at a fixed number of nodes.

    Args:
        x: Negative log margins, one row per point.
        theta: Positive Galambos parameter.

    Returns:
        Stable tail dependence function evaluated at each row of x.
    """
    maximum = np.max(x, axis=1)
    total = np.sum(x, axis=1)
    dimension = x.shape[1]
    if dimension == 1 or math.isinf(theta):
        return maximum
    power = 1 / theta
    # Bonferroni: sum(x)-ell <= (d-1) 2^(-p) sum(x)/2.
    if power >= math.log2(max(1, dimension - 1)) + 49:
        return total
    if dimension == 2:
        minimum = np.min(x, axis=1)
        with numpy.errstate(over="ignore"):
            log_ratio = np.log1p((maximum - minimum) / minimum)
            overlap = minimum * np.exp(-np.log1p(np.exp(-theta * log_ratio)) / theta)
        return total - overlap
    host_nodes, host_weights = _galambos_quadrature(power)
    nodes = np.asarray(host_nodes)[None, :, None]
    weights = np.asarray(host_weights)
    survival = np.exp(-nodes)
    result = np.empty_like(maximum)
    batch = max(1, _GALAMBOS_BATCH_ELEMENTS // (dimension * host_nodes.size))
    for start in range(0, x.shape[0], batch):
        stop = min(start + batch, x.shape[0])
        values = x[start:stop]
        m = maximum[start:stop, None]
        anchor = np.argmax(values, axis=1)
        with numpy.errstate(over="ignore"):
            delta = np.minimum(theta * np.log1p((m - values) / values), 700)
            rates = np.exp(-nodes * np.expm1(delta[:, None, :]))
        rates[np.arange(stop - start), :, anchor] = 0
        prefix = np.cumprod(1 - survival * rates, axis=2)
        union = rates[:, :, 0] + np.sum(rates[:, :, 1:] * prefix[:, :, :-1], axis=2)
        result[start:stop] = m[:, 0] * (1 + power * np.sum(union * weights, axis=1))
    return np.clip(result, maximum, total)


def _conditional_probability(thresholds: numpy.ndarray, correlation: numpy.ndarray, dof: float | None) -> numpy.ndarray:
    """Evaluate a conditional Gaussian or Student's t probability on the CPU.

    Args:
        thresholds: Standardized upper bounds, one row per point.
        correlation: Conditional correlation matrix.
        dof: Student's t degrees of freedom, or None for Gaussian.

    Returns:
        Conditional joint probabilities for the supplied upper bounds.
    """
    dimension = correlation.shape[0]
    if dimension == 0:
        return numpy.ones(thresholds.shape[0])
    if dimension == 1:
        result = scipy.special.ndtr(thresholds[:, 0]) if dof is None else scipy.special.stdtr(dof, thresholds[:, 0])
        return numpy.asarray(result, dtype=float).reshape(-1)
    # Infinite upper bounds impose no constraint. Some SciPy versions do
    # not reliably integrate multivariate t probabilities at infinite bounds.
    if not numpy.all(numpy.isfinite(thresholds)):
        result = numpy.zeros(thresholds.shape[0])
        valid = ~numpy.any(numpy.isneginf(thresholds), axis=1)
        masks = numpy.isfinite(thresholds)
        for mask in numpy.unique(masks[valid], axis=0):
            rows = numpy.flatnonzero(valid & numpy.all(masks == mask, axis=1))
            indices = numpy.flatnonzero(mask)
            result[rows] = _conditional_probability(
                thresholds[numpy.ix_(rows, indices)], correlation[numpy.ix_(indices, indices)], dof
            )
        return result
    correlation = (correlation + correlation.T) / 2
    numpy.fill_diagonal(correlation, 1)
    # Exact signed copies of one variate define an interval, not a numerical
    # multivariate integration problem. In particular, SciPy's singular normal
    # integration can be slow and inaccurate for opposing copies in 3+ dimensions.
    signs = correlation[0]
    if dimension > 2 and numpy.all(numpy.abs(signs) == 1) and numpy.array_equal(correlation, numpy.outer(signs, signs)):
        upper = numpy.min(thresholds[:, signs > 0], axis=1)
        negative = signs < 0
        lower = (
            -numpy.min(thresholds[:, negative], axis=1) if numpy.any(negative) else numpy.full_like(upper, -numpy.inf)
        )
        # Reflect upper-tail intervals before subtraction to preserve small
        # positive probabilities when both direct CDFs would round to one.
        reflect = lower > 0
        lower, upper = numpy.where(reflect, -upper, lower), numpy.where(reflect, -lower, upper)
        if dof is None:
            return numpy.maximum(0, scipy.special.ndtr(upper) - scipy.special.ndtr(lower))
        return numpy.maximum(0, scipy.special.stdtr(dof, upper) - scipy.special.stdtr(dof, lower))
    # SciPy's multivariate-t CDF does not implement the correct degenerate
    # law for a singular shape. For residual rank deficiencies use the exact
    # normal scale-mixture representation instead of perturbing the matrix.
    if dof is not None and numpy.linalg.eigvalsh(correlation)[0] < 1e-9:
        if dimension == 2 and abs(correlation[0, 1]) >= 1 - 1e-14:
            first, second = thresholds.T
            if correlation[0, 1] > 0:
                return scipy.special.stdtr(dof, numpy.minimum(first, second))
            return numpy.maximum(0, scipy.special.stdtr(dof, first) - scipy.special.stdtr(dof, -second))
        grid = numpy.arange(-80, 81) * 0.05
        logit = math.pi * numpy.sinh(grid)
        probability = scipy.special.expit(-numpy.abs(logit))
        weights = 0.05 * math.pi * numpy.cosh(grid) * probability * (1 - probability)
        shape = dof / 2
        nodes = numpy.where(
            grid < 0,
            scipy.special.gammaincinv(shape, probability),
            scipy.special.gammainccinv(shape, probability),
        )
        result = numpy.zeros(thresholds.shape[0])
        for node, weight in zip(nodes, weights, strict=True):
            result += weight * _conditional_probability(thresholds * math.sqrt(node / shape), correlation, None)
        return result
    if dof is None:
        result = _multivariate_normal.cdf(thresholds, cov=correlation, allow_singular=True, abseps=1e-6, releps=1e-6)
    else:
        distribution = _multivariate_t(shape=correlation, df=dof, allow_singular=False, seed=0)
        result = distribution.cdf(thresholds, maxpts=10_000 * dimension)
    return numpy.asarray(result, dtype=float).reshape(-1)


def _husler_reiss_exponent(x: numpy.ndarray, matrix: numpy.ndarray) -> numpy.ndarray:
    """Compute the Hüsler-Reiss exponent using conditional normal probabilities.

    Args:
        x: Positive negative-log margins.
        matrix: Adjusted Hüsler-Reiss lambda matrix.

    Returns:
        Hüsler-Reiss stable tail dependence function at each row of x.
    """
    result = numpy.zeros(x.shape[0])
    log_x = numpy.log(x)
    for i in range(x.shape[1]):
        indices = numpy.flatnonzero(numpy.arange(x.shape[1]) != i)
        lam = matrix[i, indices]
        conditional = (lam[:, None] ** 2 + lam[None, :] ** 2 - matrix[numpy.ix_(indices, indices)] ** 2) / (
            2 * lam[:, None] * lam[None, :]
        )
        thresholds = lam + (log_x[:, i, None] - log_x[:, indices]) / (2 * lam)
        result += x[:, i] * _conditional_probability(thresholds, conditional, None)
    return result


def _extremal_t_exponent(x: numpy.ndarray, matrix: numpy.ndarray, nu: float) -> numpy.ndarray:
    """Compute the extremal-t exponent using conditional Student's t probabilities.

    Args:
        x: Positive negative-log margins.
        matrix: Correlation matrix of the extremal-t copula.
        nu: Degrees of freedom of the extremal-t copula.

    Returns:
        Extremal-t stable tail dependence function at each row of x.
    """
    # Identical Gaussian components have identical spectral weights. Keep
    # one component with the largest x from each perfectly correlated group.
    keep = []
    groups = []
    remaining = set(range(x.shape[1]))
    while remaining:
        i = min(remaining)
        group = [j for j in sorted(remaining) if j == i or matrix[i, j] == 1]
        keep.append(i)
        groups.append(group)
        remaining.difference_update(group)
    if len(keep) != x.shape[1]:
        x = numpy.column_stack([numpy.max(x[:, group], axis=1) for group in groups])
        matrix = matrix[numpy.ix_(keep, keep)]
    if math.isinf(nu):
        return numpy.sum(x, axis=1)
    result = numpy.zeros(x.shape[0])
    log_x = numpy.log(x)
    for i in range(x.shape[1]):
        # An exactly negatively correlated component is nonpositive whenever
        # the anchor is positive, so it imposes no constraint on that anchor.
        indices = numpy.flatnonzero((numpy.arange(x.shape[1]) != i) & (matrix[i] > -1))
        rho = matrix[i, indices]
        scale = numpy.sqrt((1 - rho) * (1 + rho))
        conditional = (matrix[numpy.ix_(indices, indices)] - rho[:, None] * rho[None, :]) / (
            scale[:, None] * scale[None, :]
        )
        with numpy.errstate(over="ignore"):
            ratio = numpy.exp((log_x[:, i, None] - log_x[:, indices]) / nu)
            thresholds = math.sqrt(nu + 1) * (ratio - rho) / scale
        result += x[:, i] * _conditional_probability(thresholds, conditional, nu + 1)
    return result


def _matrix_extreme_value_cdf(
    points: npt.NDArray[np.floating], matrix: npt.NDArray[np.floating], nu: float | None
) -> npt.NDArray[np.floating]:
    """Evaluate a matrix-parameterized extreme-value copula on the CPU.

    Args:
        points: Array with one row per point and one column per dimension.
        matrix: Lambda matrix (Hüsler-Reiss) or correlation matrix (extremal-t).
        nu: Degrees of freedom for extremal-t, or None for Hüsler-Reiss.

    Returns:
        Joint cumulative probabilities on PAL's active backend.
    """
    u = asnumpy(points)
    parameter = asnumpy(matrix)
    # The base CDF clips unit coordinates to the largest interior double.
    # Remove these negligible exponent contributions before integration.
    active = u < 1 - numpy.finfo(float).eps / 2
    result = numpy.ones(u.shape[0])
    for mask in numpy.unique(active, axis=0):
        rows = numpy.flatnonzero(numpy.all(active == mask, axis=1))
        indices = numpy.flatnonzero(mask)
        if not indices.size:
            continue
        x = -numpy.log(u[numpy.ix_(rows, indices)])
        submatrix = parameter[numpy.ix_(indices, indices)]
        if indices.size == 1:
            exponent = x[:, 0]
        elif nu is None:
            exponent = _husler_reiss_exponent(x, submatrix)
        else:
            exponent = _extremal_t_exponent(x, submatrix, nu)
        result[rows] = numpy.exp(-numpy.clip(exponent, numpy.max(x, axis=1), numpy.sum(x, axis=1)))
    return np.asarray(result)


def _galambos_extremal_functions(
    dimension: int, n_sims: int, theta: float, rng: RandomGenerator
) -> npt.NDArray[np.floating]:
    r"""Simulate the Galambos copula by successive extremal functions in log space.

    Write the unit-Frechet max-stable vector as the maximum of Poisson spectral
    functions with independent weights W_j = E_j**p / Gamma(1+p), where p=1/theta
    and E_j are standard exponentials. At site i the spectral distribution is
    biased by W_i, so E_i has a Gamma(1+p, 1) distribution instead. Relative
    to the value at i, the spectral function has log ratios
    p*(log(E_j) - log(E_i)), with zero at i.

    Visit the sites in order. Propose descending Poisson amplitudes 1/T at i,
    rejecting any function that would exceed the already determined maxima at
    earlier sites. Accept the first eligible proposal that exceeds the current
    maximum at i, or stop when the next amplitude is below that maximum.
    This is exact extremal-function simulation, without a truncation tolerance.
    Keeping the maxima and spectral ratios in logarithms avoids overflow
    and underflow when p is large.

    Args:
        dimension: Number of copula margins.
        n_sims: Number of independent simulation paths.
        theta: Positive Galambos parameter.
        rng: Backend-compatible Monte Carlo or RQMC random generator.

    Returns:
        Uniform samples with shape (dimension, n_sims).
    """
    power = 1 / theta
    log_maxima = np.full((dimension, n_sims), -math.inf)
    for i in range(dimension):
        times = _draw_scenarios(rng, "exponential", scale=1.0, size=n_sims, scenario_axis=0)
        active = np.flatnonzero(-np.log(times) > log_maxima[i])
        while active.size:
            count = int(active.size)
            log_amplitude = -np.log(times[active])
            anchor = _draw_active_scenarios(
                rng, "gamma", n_sims, active, shape=1 + power, scale=1.0, size=count
            )
            exponentials = _draw_active_scenarios(
                rng, "exponential", n_sims, active, scale=1.0, size=(dimension, count), scenario_axis=1
            )
            candidate = log_amplitude + power * (np.log(exponentials) - np.log(anchor))
            candidate[i] = log_amplitude

            accepted = np.all(candidate[:i] < log_maxima[:i, active], axis=0)
            accepted_paths = active[accepted]
            log_maxima[:, accepted_paths] = np.maximum(log_maxima[:, accepted_paths], candidate[:, accepted])

            # Once accepted at the current site, later proposals cannot exceed
            # its new maximum. Only rejected paths may need further proposals.
            active = active[~accepted]
            if active.size:
                times[active] += _draw_active_scenarios(
                    rng, "exponential", n_sims, active, scale=1.0, size=int(active.size)
                )
                active = active[-np.log(times[active]) > log_maxima[i, active]]
    return np.exp(-np.exp(-log_maxima))


class GalambosCopula(_SingleParameterCopula):
    r"""A class to represent a Galambos copula.

    The Galambos copula is an example of a multivariate extreme value copula,
    which is particularly suited for modeling upper tail dependence between
    random variables.

    The bivariate cumulative distribution function (CDF) of the Galambos copula is given by:

    .. math::

        \begin{aligned}
        C(u, v)
          &= uv\exp\!\left\{
              \left[(-\ln u)^{-\theta} + (-\ln v)^{-\theta}\right]^{-1/\theta}
            \right\}
        \end{aligned}

    Its dependence structure is characterized by a single parameter,
    :math:`\theta > 0`, which controls the strength of the upper tail dependence.

    The upper tail dependence coefficient between any pair of variables in the
    Galambos copula is given by:

    .. math::

        \lambda_U = 2^{-1/\theta}

    where :math:`\theta > 0` is the copula parameter. Use
    :meth:`from_tail_dependence` or :meth:`from_kendall_tau` to choose
    :math:`\theta` from a tail dependence coefficient or a rank correlation.

    The multivariate extension to :math:`d` dimensions is a complicated expression
    given in Joe (1997, Chapter 5), but it can be simulated using the max stable / reciprocal
    Archimedean representation detailed in Mai (2018).


    References:
        Galambos, János. The Asymptotic Theory of Extreme Order Statistics. New York:
        John Wiley & Sons, 1978.
        Joe, H. (1997). Multivariate Models and Dependence Concepts. Chapman and Hall.
        Mai, Jan-Frederik. "Exact Simulation of Reciprocal Archimedean Copulas."
        Statistical Probability Letters (2018). arXiv preprint arXiv:1802.09996

    Attributes:
        dimension: Number of uniform margins in the copula.
        theta: Dependence parameter of the copula.
    """

    _pair_family = "galambos"
    _tail = "upper"

    def __init__(self, theta: float, dimension: int | None = None) -> None:
        """Initialize a Galambos copula.

        Args:
            theta: Copula parameter (must be > 0).
            dimension: Number of variables.

        Raises:
            ValueError: If theta is not strictly positive.
        """
        if theta <= 0:
            raise ValueError("Theta must be in the range (0, inf)")
        self.theta = theta
        if dimension is not None:
            self.dimension = dimension

    @classmethod
    def _from_pair_parameter(cls, parameter: float, dimension: int | None) -> GalambosCopula:
        """Create the copula from its parameter.

        Args:
            parameter: Value of theta.
            dimension: Number of variables.

        Returns:
            Galambos copula with the specified parameter and dimension.
        """
        return cls(parameter, dimension)

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the common Galambos dependence parameter.
        """
        return PairSpec("galambos", float(self.theta))

    def _cdf(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Evaluate the copula using the one-dimensional spectral integral.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Galambos joint cumulative probabilities for the supplied points.
        """
        return np.exp(-_galambos_exponent(-np.log(points), self.theta))

    def _generate_unnormalised(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Vectorised simulation from the d-dimensional Galambos copula.

        Uses site-wise max-stable extremal functions for weak dependence and
        the reciprocal Archimedean representation in Mai (2018) otherwise.

        References:
            Mai, Jan-Frederik. "Exact Simulation of Reciprocal Archimedean Copulas."
            Statistical Probability Letters (2018). arXiv preprint arXiv:1802.09996

        Args:
            n_sims: Number of samples.
            rng: Random generator.

        Returns:
            Samples on (0, 1)^d from the Galambos copula, with one row per
            dimension and one column per simulation.
        """
        d = self.dimension
        # Retain the independence limit where dependence is below floating-point precision.
        if self.theta < 1e-4:
            return _draw_scenarios(rng, "uniform", 0, 1, size=(d, n_sims), scenario_axis=1)
        # The reciprocal-Archimedean series stops very slowly near independence.
        # Site-wise extremal functions are exact and usually accept one proposal per site here.
        if self.theta <= _GALAMBOS_EXTREMAL_FUNCTION_THETA:
            return _galambos_extremal_functions(d, n_sims, self.theta, rng)
        # Compute c_theta for the Galambos copula in dimension d,
        # S^{-1}(t) = c_theta * t^{-theta}, with c_theta = (num / den)^(-theta). The gamma
        # functions overflow for small theta, so work with logarithms.
        log_num_den = (
            math.lgamma(d) + math.lgamma(1.0 / self.theta) - math.lgamma(d + 1.0 / self.theta) - math.log(self.theta)
        )
        c_theta = math.exp(-self.theta * log_num_den)

        inv_theta = 1.0 / self.theta
        c_th = c_theta

        # Y holds the max stable representation for all samples
        y = np.zeros((d, n_sims))

        # Each row has its own Poisson process time T and radius R
        # First jump times T ~ Exp(1)
        t = rng.exponential(scale=1.0, size=n_sims)
        r = c_th * (t ** (-self.theta))

        # Loop over series terms, updating all active samples together
        while True:
            # For each sample, check whether the current radius still matters
            y_min = y.min(axis=0)
            active = r > y_min

            if not np.any(active):
                break  # all series truncated

            # ``size`` arguments require a host integer. Transfer only this
            # scalar count; all simulation arrays remain on the device.
            active_indices = np.flatnonzero(active)
            m = int(active_indices.size)

            # Every iteration consumes coordinates of the original n_sims
            # design, even when the number of active paths has decreased.
            e = _draw_active_scenarios(
                rng, "exponential", n_sims, active_indices, scale=1.0, size=(d, m), scenario_axis=1
            )
            e_sum = e.sum(axis=0, keepdims=True)

            # Candidate contribution for Y on active rows
            val = r[active] * e / e_sum

            # Update Y on active rows with elementwise max
            y_active = y[:, active]
            np.maximum(y_active, val, out=y_active)
            y[:, active] = y_active

            # Advance the Poisson times and radii for active rows only
            t[active] += _draw_active_scenarios(rng, "exponential", n_sims, active_indices, scale=1.0, size=m)
            r[active] = c_th * (t[active] ** (-self.theta))

        # Map max stable representation to uniforms:
        # U_i = exp( - Y_i^{-1/theta} )
        u = np.exp(-(y ** (-inv_theta)))
        return u

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from the Galambos copula.

        Uses site-wise max-stable extremal functions for weak dependence and
        the reciprocal Archimedean representation in Mai (2018) otherwise.

        Mai, Jan-Frederik. "Exact Simulation of Reciprocal Archimedean Copulas."
        Statistical Probability Letters (2018). arXiv preprint arXiv:1802.09996

        Args:
            n_sims: Number of simulations to generate. Uses config.n_sims if None.
            rng: Random number generator. Uses config.rng if None.

        Returns:
            ProteusVariable with StochasticScalar values representing samples from the
            Galambos copula.
        """
        return self._generate_base(n_sims, rng)


class HuslerReissCopula(Copula):
    r"""A class to represent a Hüsler-Reiss copula.

    The Hüsler-Reiss copula is an example of a multivariate extreme value copula,
    which is suited for modeling upper tail dependence between
    random variables and allows for a flexible specification of tail dependency
    for each bivariate pair of variables.

    The bivariate cumulative distribution function (CDF) of the Hüsler-Reiss
    copula is given by:

    .. math::

        \begin{aligned}
        C(u_i, u_j)
          &= \exp\Bigg\{
              \ln u_i \, \Phi\!\left(
                  \lambda_{ij}
                  + \frac{1}{2\lambda_{ij}}
                    \ln\!\left(\frac{-\ln u_i}{-\ln u_j}\right)
              \right) \\
          &\qquad\quad +
              \ln u_j \, \Phi\!\left(
                  \lambda_{ij}
                  + \frac{1}{2\lambda_{ij}}
                    \ln\!\left(\frac{-\ln u_j}{-\ln u_i}\right)
              \right)
            \Bigg\}
        \end{aligned}

    where :math:`\Phi` is the standard normal CDF and :math:`\lambda_{ij}` is the parameter
    controlling the dependence between the two variables.

    Its dependence structure is characterized by a matrix :math:`\lambda_{ij}`
    which controls the strength of the upper tail dependence between each pair
    of variables. Lower values in the matrix correspond to stronger dependence.
    Hüsler and Reiss (1989) parameterise the same family by the reciprocal of
    :math:`\lambda_{ij}`, so that larger values give stronger dependence there.

    The upper tail dependence coefficient between any pair of variables
    :math:`i` and :math:`j` in the Hüsler-Reiss copula is given by:

    .. math::

        \chi_{ij} = 2\left(1 - \Phi(\lambda_{ij})\right)

    where :math:`\Phi` is the standard normal CDF and :math:`\lambda_{ij}` are
    the elements of the lambda matrix.

    References:
        Hüsler, J., & Reiss, R. D. (1989). Maxima of normal random vectors: between
        independence and complete dependence. Statistics & Probability Letters,
        7(4), 283-286.

    Attributes:
        adjusted_lambda_matrix: Valid Hüsler-Reiss dependence matrix after any necessary adjustment.
        dimension: Number of uniform margins in the copula.
        is_adjusted: Whether the supplied Hüsler-Reiss matrix was adjusted.
    """

    is_adjusted: bool = False
    """Indicates whether the provided lambda matrix was adjusted to ensure validity."""
    dimension: int
    """The dimension of the copula."""
    adjusted_lambda_matrix: npt.NDArray[np.floating]
    """The adjusted lambda matrix after ensuring validity."""

    def __init__(
        self,
        lambda_matrix: npt.NDArray[np.floating] | list[list[float]],
    ) -> None:
        r"""Initialize a Hüsler-Reiss copula.

        Its dependence structure is characterized by a matrix :math:`\Lambda_{ij}`
        which controls the strength of the upper tail dependence between each pair
        of variables. Lower values in the matrix correspond to stronger dependence.

        The upper tail dependence coefficient between any pair of variables
        :math:`i` and :math:`j` in the Hüsler-Reiss copula is given by:

        .. math::

            \chi_{ij} = 2\left(1 - \Phi(\lambda_{ij})\right)

        where :math:`\Phi` is the standard normal CDF.

        The parameters :math:`\lambda_{ij}` must be non-negative, and the matrix
        must be symmetric. The diagonal elements :math:`\lambda_{ij}` must always
        be zero. Values of :math:`\lambda_{ij}` are capped at 100 to avoid
        numerical issues during simulation.

        The matrix :math:`\lambda_{ij}` must satisfy certain conditions to ensure
        it corresponds to a valid Hüsler-Reiss copula. In particular, the matrix
        must be conditionally negative definite. That is, its square must correspond
        to a valid variogram of a random field :math:`Z_j`:

        .. math::

            \lambda_{ij}^2 = \frac{1}{4}\left(
                \operatorname{Var}(Z_i) + \operatorname{Var}(Z_j)
                - 2\operatorname{Cov}(Z_i, Z_j)
            \right)

        This is checked during initialization by attempting to construct a valid
        covariance matrix for the random process :math:`Z_i` from the provided
        :math:`\lambda_{ij}` matrix.

        If the provided matrix does not satisfy these conditions, it is adjusted
        to the nearest valid matrix by modifying the eigenvalues of the corresponding
        covariance matrix. The `is_adjusted` attribute will be set to True in this
        case.

        References:
            Hüsler, J., & Reiss, R. D. (1989). Maxima of normal random vectors: between
            independence and complete dependence. Statistics & Probability Letters,
            7(4), 283-286.

        Args:
            lambda_matrix: Symmetric matrix :math:`\lambda_{ij}` determining the
                pairwise dependency between variables.

        Raises:
            ValueError: If lambda_matrix is not square, symmetric, nonnegative or zero on
                the diagonal, or a valid correlation matrix cannot be constructed.
        """
        # Copy, because the values are clipped in place below.
        lambda_matrix = t.cast(npt.NDArray[np.floating], np.array(lambda_matrix, dtype=float))
        if lambda_matrix.ndim != 2 or lambda_matrix.shape[0] != lambda_matrix.shape[1]:  # type: ignore[union-attr]
            raise ValueError("Parameter matrix must be square")
        if lambda_matrix.min() < 0.0:  # type: ignore[union-attr]
            raise ValueError("Matrix values must be non-negative")
        if not np.allclose(lambda_matrix, lambda_matrix.T):  # type: ignore[union-attr]
            raise ValueError("Matrix must be symmetric")
        if not np.allclose(np.diag(lambda_matrix), 0.0):  # type: ignore[union-attr]
            raise ValueError("Matrix diagonal must be zero")

        # calculate the covariance matrix from the lambda matrix
        d = lambda_matrix.shape[0]  # type: ignore[union-attr]
        np.clip(lambda_matrix, a_min=0, a_max=100, out=lambda_matrix)  # type: ignore[arg-type]
        # pivot on the first variable to construct a covariance matrix
        # consistent with the variogram defined by lambda_matrix squared
        covariance_matrix = 2 * (lambda_matrix[0] ** 2 + lambda_matrix[:, 0, None] ** 2 - lambda_matrix**2)  # type: ignore[index,operator]
        covariance_sub = covariance_matrix[1:, 1:]
        vals, vecs = np.linalg.eigh(covariance_sub)
        if vals.min() < 1e-6:
            covariance_sub = vecs @ np.diag(np.clip(vals, a_min=1e-6, a_max=None)) @ vecs.T
            self.is_adjusted = True
        try:
            chol_sub = np.linalg.cholesky(covariance_sub)
            self._chol = np.zeros((d, d))
            self._chol[1:, 1:] = chol_sub
        except np.linalg.LinAlgError as e:
            raise ValueError("Could not construct a valid correlation matrix") from e
        covariance_matrix = self._chol @ self._chol.T
        self.dimension = d
        self.adjusted_lambda_matrix = (
            np.sqrt(np.diag(covariance_matrix) + np.diag(covariance_matrix)[:, None] - 2 * covariance_matrix) / 2
        )

    def _generate_unnormalised(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Exact simulation from a d-dimensional Hüsler-Reiss copula.

        See Dombry-Engelke-Oesting (2016), Algorithm 2 (spectral measure on the
        L1-sphere; numbered Algorithm 1 in arXiv:1506.04430v1).

        References:
            Dombry, C., Engelke, S., & Oesting, M. (2016). Exact simulation of max-stable
            processes. Biometrika 103, no. 2 (2016): 303-17.

        Args:
            n_sims: Number of samples to generate.
            rng: Random generator.

        Returns:
            Samples from the Hüsler-Reiss copula, with one row per dimension and
            one column per simulation.
        """
        d = self.dimension

        # Cholesky for Gaussian simulation
        chol = self._chol
        # Precompute variogram appearing in Proposition 4 / Remark 2
        h = 2 * (self.adjusted_lambda_matrix**2)

        # Z will hold the unit Fréchet max-stable vector
        z = np.zeros((n_sims, d), dtype=float)

        # Poisson process in 1/zeta with rate = d (Alg. 2 in Biometrika: Exp(N))
        # So scale = 1 / rate = 1/d
        zeta_inv = rng.exponential(scale=1.0 / d, size=n_sims)
        zeta = 1.0 / zeta_inv

        # Track which simulations are still active (have not met stopping criterion)
        active = np.ones(n_sims, dtype=bool)

        while np.any(active):
            # Active indices
            idx = np.where(active)[0]

            # Stopping rule: while zeta > min_j Z_j for each simulation
            min_z = z[idx].min(axis=1)
            still_active = zeta[idx] > min_z

            if not np.any(still_active):
                break

            idx = idx[still_active]
            na = idx.size

            # 1. Sample anchor indices T ~ Uniform{0,...,d-1}
            t = _draw_active_scenarios(rng, "integers", n_sims, idx, low=0, high=d, size=na)

            # 2. Sample Gaussian W ~ N(0, sigma^2 * R) for active sims
            g = _draw_active_scenarios(rng, "standard_normal", n_sims, idx, size=(na, d), scenario_axis=0)
            w = g @ chol.T  # shape (na, d)

            # 3. Construct Y according to P_{x_T} (Proposition 4 / Remark 2):
            #  Y_j = exp( W_j - W_T - H_{j,T} ) with H_{j,T} = sigma^2 * (1 - R_{j,T}).
            w_anchor = w[np.arange(na), t]  # (na,)
            h_for_t = h[:, t].T  # (na, d), row r: H_{j, T_r}

            logy = w - w_anchor[:, None] - h_for_t
            y = np.exp(logy)  # shape (na, d)

            # 4. Normalize onto the L1-sphere
            y_sum = y.sum(axis=1, keepdims=True)
            y /= y_sum

            # 5. Update max-stable vector Z = max(Z, zeta * Y)
            contrib = zeta[idx][:, None] * y
            z[idx] = np.maximum(z[idx], contrib)

            # 6. Next Poisson point: zeta^{-1} += Exp(rate = d)
            e = _draw_active_scenarios(rng, "exponential", n_sims, idx, scale=1.0 / d, size=na)
            zeta_inv[idx] += e
            zeta[idx] = 1.0 / zeta_inv[idx]

            # Update active mask for next round
            min_z_new = z[idx].min(axis=1)
            active[idx] = zeta[idx] > min_z_new

        # Transform to unit uniform margins: U = exp(-1/Z)
        u = np.exp(-1.0 / z)
        return u.T

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the adjusted lambda for variables i and j.
        """
        return PairSpec("husler_reiss", float(self.adjusted_lambda_matrix[i, j]))

    def _cdf(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Evaluate the copula, using conditional normal CDFs in higher dimensions.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Hüsler-Reiss joint cumulative probabilities for the supplied points.
        """
        if points.shape[1] != 2:
            return _matrix_extreme_value_cdf(points, self.adjusted_lambda_matrix, None)
        # lambda = 0 is comonotonicity, approached by a very small value.
        pair = PairCopula("husler_reiss", max(float(self.adjusted_lambda_matrix[0, 1]), 1e-9))
        return pair._cdf_unrotated(points[:, 0], points[:, 1])

    @classmethod
    def from_kendall_tau_matrix(cls, tau_matrix: npt.ArrayLike) -> HuslerReissCopula:
        r"""Create a Hüsler-Reiss copula from a matrix of Kendall's :math:`\tau`.

        Each coefficient is inverted separately. The result is adjusted to a
        valid Hüsler-Reiss matrix if necessary; see ``is_adjusted``.

        Args:
            tau_matrix: Symmetric matrix of non-negative Kendall's tau values.
                Its diagonal is ignored.

        Returns:
            The copula whose pairs have those rank correlations.

        Notes:
            Parameter inversion raises ValueError for invalid matrices or
            unattainable coefficients.
        """
        return cls(pair_parameter_matrix("kendall_tau", tau_matrix, "husler_reiss", diagonal=0.0))

    @property
    def tail_dependence_matrix(self) -> npt.NDArray[np.floating]:
        r"""Calculate the upper tail dependence matrix for the Hüsler-Reiss copula.

        The upper tail dependence coefficient between any pair of variables
        :math:`i` and :math:`j` in the Hüsler-Reiss copula is given by:

        .. math::

            \chi_{ij} = 2\left(1 - \Phi(\lambda_{ij})\right)

        where :math:`\Phi` is the standard normal CDF.

        Returns:
            npt.NDArray[np.floating]: A 2D array representing the upper tail dependence
            coefficients between each pair of variables.
        """
        lambda_matrix = self.adjusted_lambda_matrix
        tail_dependence_matrix = np.asarray(2.0 * (1.0 - scipy.stats.norm.cdf(asnumpy(lambda_matrix))))

        return tail_dependence_matrix

    @staticmethod
    def calculate_lambda_from_tail_dependence(
        tail_dependence_matrix: npt.NDArray[np.floating],
    ) -> npt.NDArray[np.floating]:
        r"""Calculate the lambda matrix from a given upper tail dependence matrix.

        The upper tail dependence coefficient between any pair of variables
        :math:`i` and :math:`j` in the Hüsler-Reiss copula is given by:

        .. math::

            \chi_{ij} = 2\left(1 - \Phi(\lambda_{ij})\right)

        where :math:`\Phi` is the standard normal CDF.

        This method inverts the above relationship to compute the lambda matrix from
        the provided upper tail dependence coefficients.

        .. math::

            \lambda_{ij} = \Phi^{-1}\left(1 - \frac{\chi_{ij}}{2}\right)

        where :math:`\Phi^{-1}` is the inverse standard normal CDF.

        Args:
            tail_dependence_matrix: A 2D array
                representing the upper tail dependence coefficients between
                each pair of variables.

        Returns:
            npt.NDArray[np.floating]: A 2D array representing the lambda matrix
            corresponding to the given upper tail dependence coefficients.
        """
        chi_ij = tail_dependence_matrix
        lambda_matrix = np.asarray(scipy.stats.norm.ppf(1.0 - asnumpy(chi_ij) / 2.0))

        return lambda_matrix

    @classmethod
    def from_tail_dependence_matrix(cls, tail_dependence_matrix: npt.NDArray[np.floating]) -> HuslerReissCopula:
        r"""Create a Hüsler-Reiss copula from a given upper tail dependence matrix.

        The upper tail dependence coefficient between any pair of variables
        :math:`i` and :math:`j` in the Hüsler-Reiss copula is given by:

        .. math::

            \chi_{ij} = 2\left(1 - \Phi(\lambda_{ij})\right)

        where :math:`\Phi` is the standard normal CDF.

        Args:
            tail_dependence_matrix: A 2D array
                representing the upper tail dependence coefficients between
                each pair of variables.

        Returns:
            HuslerReissCopula: An instance of the Hüsler-Reiss copula initialized
            with the lambda matrix corresponding to the given upper tail
            dependence coefficients.
        """
        lambda_matrix = cls.calculate_lambda_from_tail_dependence(tail_dependence_matrix)
        return cls(lambda_matrix)

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from the Hüsler-Reiss copula.

        The simulation uses the exact algorithm from Dombry-Engelke-Oesting (2016)

        References:
            Dombry, C., Engelke, S., & Oesting, M. (2016). Exact simulation of max-stable
            processes. Biometrika 103, no. 2 (2016): 303-17.

        Args:
            n_sims: Number of simulations to generate. Uses config.n_sims if None.
            rng: Random number generator. Uses config.rng if None.

        Returns:
            ProteusVariable with StochasticScalar values representing samples from the
            Hüsler-Reiss copula.
        """
        return self._generate_base(n_sims, rng)


class ExtremalTCopula(Copula):
    r"""A class to represent an Extremal-t copula.

    The Extremal-t copula, also known as the t-EV copula, is an example of a
    multivariate extreme value copula, which is suited for modeling upper tail
    dependence between random variables.

    The bivariate cumulative distribution function (CDF) of the Extremal-t copula is
    given by:

    .. math::

        \begin{aligned}
        C(u_i, u_j)
          &= \exp\Bigg\{
              \ln u_i \, t_{\nu+1}\!\left(
                  \sqrt{\frac{\nu+1}{1-\rho_{ij}^2}}
                  \left[
                      \left(\frac{-\ln u_i}{-\ln u_j}\right)^{1/\nu}
                      - \rho_{ij}
                  \right]
              \right) \\
          &\qquad\quad +
              \ln u_j \, t_{\nu+1}\!\left(
                  \sqrt{\frac{\nu+1}{1-\rho_{ij}^2}}
                  \left[
                      \left(\frac{-\ln u_j}{-\ln u_i}\right)^{1/\nu}
                      - \rho_{ij}
                  \right]
              \right)
            \Bigg\}.
        \end{aligned}

    Its dependence structure is characterized by a correlation matrix and a degrees
    of freedom parameter :math:`\nu > 0`, which controls the strength of the
    upper tail dependence.

    The upper tail dependence coefficient between any pair of variables :math:`i`
    and :math:`j` in the Extremal-t copula is given by:

    .. math::

        \lambda_{ij} = 2\, t_{\nu+1}\left(-\sqrt{\frac{(\nu+1)(1-\rho_{ij})}{1+\rho_{ij}}}\right)

    where :math:`t_{\nu+1}` is the CDF of a univariate t-distribution with
    :math:`\nu+1` degrees of freedom and :math:`\rho_{ij}` is the correlation
    between variables :math:`i` and :math:`j`.

    The lower tail dependence coefficient is zero for all pairs of variables.

    References:
        Nikoloulopoulos, A. K., Joe, H., & Li, H. (2009). Extreme value properties of
        multivariate t copulas. Extremes, 12(2), 129-148.

    Attributes:
        correlation_matrix: Correlation matrix specifying the elliptical or extremal-t dependence.
        dimension: Number of uniform margins in the copula.
        nu: Degrees of freedom controlling extremal-t dependence.
    """

    def __init__(
        self,
        correlation_matrix: npt.NDArray[np.floating],
        nu: float,
    ) -> None:
        """Initialize an Extremal-t copula.

        Args:
            correlation_matrix: Correlation matrix determining the pairwise
                dependency between variables. Must be positive
                semi-definite. Only the diagonal and lower triangle are used;
                the upper triangle is ignored and replaced by their transpose.
            nu: Degrees of freedom parameter (must be > 0).

        Raises:
            ValueError: If nu is nonpositive, or correlation_matrix is not square, has
                values outside [-1, 1] or has a nonunit diagonal.
        """
        if nu <= 0:
            raise ValueError("Degrees of freedom nu must be in the range (0, inf)")
        matrix = np.array(correlation_matrix, dtype=float)
        # validate correlation matrix
        if matrix.ndim != 2 or (matrix.shape[0] != matrix.shape[1]):
            raise ValueError("Correlation matrix must be square")
        # The simulation reads whole columns, so an asymmetric matrix would
        # silently give non-uniform margins.
        self.correlation_matrix = np.tril(matrix) + np.tril(matrix, -1).T
        if self.correlation_matrix.min() < -1.0 or self.correlation_matrix.max() > 1.0:
            raise ValueError("Correlation matrix values must be in the range [-1, 1]")
        if not np.allclose(np.diag(self.correlation_matrix), 1.0):
            raise ValueError("Correlation matrix diagonal must be all ones")
        self.nu = nu
        self.dimension = self.correlation_matrix.shape[0]

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the correlation and degrees of freedom of the selected
            margin.
        """
        return PairSpec("extremal_t", float(self.correlation_matrix[i, j]), float(self.nu))

    def _cdf(self, points: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Evaluate the copula, using conditional t CDFs in higher dimensions.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Extremal-t joint cumulative probabilities for the supplied points.
        """
        if points.shape[1] != 2:
            return _matrix_extreme_value_cdf(points, self.correlation_matrix, self.nu)
        rho = float(self.correlation_matrix[0, 1])
        if rho == 1:
            return np.min(points, axis=1)
        if rho == -1 or math.isinf(self.nu):
            return np.prod(points, axis=1)
        return PairCopula("extremal_t", rho, parameter2=self.nu)._cdf_unrotated(points[:, 0], points[:, 1])

    @classmethod
    def from_kendall_tau_matrix(cls, tau_matrix: npt.ArrayLike, nu: float) -> ExtremalTCopula:
        r"""Create an Extremal-t copula from a matrix of Kendall's :math:`\tau`.

        Each coefficient is inverted separately. The degrees of freedom are not
        determined by the rank correlation and must be supplied.

        Args:
            tau_matrix: Symmetric matrix of non-negative Kendall's tau values.
                Its diagonal is ignored.
            nu: Degrees of freedom parameter (must be > 0).

        Returns:
            The copula whose pairs have those rank correlations.

        Notes:
            Parameter inversion raises ValueError for invalid matrices or
            unattainable coefficients.
        """
        return cls(pair_parameter_matrix("kendall_tau", tau_matrix, "extremal_t", nu, diagonal=1.0), nu)

    def _generate_unnormalised(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Exact simulation of the t-EV copula.

        See Dombry-Engle-Oesting (2016).

        References:
            Dombry, C., Engelke, S., & Oesting, M. (2016). Exact simulation of max-stable
            processes. Biometrika 103, no. 2 (2016): 303-17.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Uniform extremal-t draws with variables in rows and simulations in columns.

        Raises:
            ValueError: If a conditional covariance matrix cannot be Cholesky factorized.
        """
        d = self.correlation_matrix.shape[0]

        conditional_cholesky: list[npt.NDArray[np.floating]] = []
        conditional_mu: list[npt.NDArray[np.floating]] = []
        conditional_mask: list[npt.NDArray[np.bool_]] = []
        rho = self.correlation_matrix
        nu = self.nu

        for j in range(d):
            rho_j = rho[:, j]

            # Schur Complement: Sigma_cond = rho - rho_j * rho_j^T
            sigma_cond_full = rho - np.outer(rho_j, rho_j)

            # Drop j-th row/col to avoid singularity
            mask = np.ones(d, dtype=bool)
            mask[j] = False

            sigma_cond_sub = sigma_cond_full[mask][:, mask]

            # Scale by (nu + 1)
            covar_scaled = sigma_cond_sub / (nu + 1.0)

            try:
                l_sub = np.linalg.cholesky(covar_scaled)
            except np.linalg.LinAlgError as e:
                raise ValueError(
                    "Could not compute Cholesky decomposition of "
                    "conditional covariance matrix. "
                    "Check that the correlation matrix is valid."
                ) from e

            conditional_cholesky.append(l_sub)
            conditional_mu.append(rho_j)
            conditional_mask.append(mask)

        zeta = rng.exponential(1.0, size=n_sims)
        chi_sq = rng.chisquare(df=nu + 1.0, size=(1, n_sims))

        # Gaussian: Shape (d-1, n)
        z_sub = _draw_scenarios(rng, "normal", size=(d - 1, n_sims), scenario_axis=1)
        normal_dev_sub = conditional_cholesky[0] @ z_sub

        # Scale deviations
        scale_factor = np.sqrt((nu + 1.0) / chi_sq)
        x_sub = normal_dev_sub * scale_factor
        x = np.zeros((d, n_sims))
        x[0, :] = 1.0

        # Broadcasting mu (d-1, 1) against x_sub (d-1, n)
        mu_sub_0 = conditional_mu[0][conditional_mask[0]][:, np.newaxis]
        x[conditional_mask[0], :] = mu_sub_0 + x_sub

        y = np.maximum(0, x) ** nu
        samp = y / zeta
        for j in range(1, d):
            # Boolean mask for active samples
            active_mask = np.ones(n_sims, dtype=bool)
            current_zeta = rng.exponential(1.0, size=n_sims)

            # Unpack parameters for speed
            l_sub = conditional_cholesky[j]
            mask_j = conditional_mask[j]
            # Prepare mu as column vector (d-1, 1)
            mu_sub = conditional_mu[j][mask_j][:, np.newaxis]

            while True:  # 'active_mask' check is done inside via indices
                # Find running samples: (1/zeta > samp[j])
                # Subset active arrays
                # We work with indices to avoid copying the whole big mask
                active_idx = np.flatnonzero(active_mask)

                if active_idx.size == 0:
                    break

                # Check thresholds
                thresholds = samp[j, active_idx]
                intensities = 1.0 / current_zeta[active_idx]

                still_running_mask = intensities > thresholds

                # Identify samples to process in this batch
                process_idx = active_idx[still_running_mask]

                # Samples that stopped are removed from active_mask
                finished_idx = active_idx[~still_running_mask]
                active_mask[finished_idx] = False

                n_proc = process_idx.size
                if n_proc == 0:
                    break

                # --- Generate Y anchored at j ---

                # 1. Chi-Square & Normal
                chi_sq_j = _draw_active_scenarios(
                    rng, "chisquare", n_sims, process_idx, df=nu + 1.0, size=(1, n_proc), scenario_axis=1
                )
                z_sub_j = _draw_active_scenarios(
                    rng, "normal", n_sims, process_idx, size=(d - 1, n_proc), scenario_axis=1
                )

                # 2. Cholesky & Scale
                normal_dev = l_sub @ z_sub_j
                scale_j = np.sqrt((nu + 1.0) / chi_sq_j)
                x_sub_j = normal_dev * scale_j

                # 3. Construct X_j (d, n_proc)
                x_j = np.zeros((d, n_proc))
                x_j[j, :] = 1.0
                x_j[mask_j, :] = mu_sub + x_sub_j

                # 4. Spectral Function Y
                y_j = np.maximum(0, x_j) ** nu

                # --- Acceptance Check (0...j-1) ---

                # Candidates: Y_j / zeta
                zeta_proc = current_zeta[process_idx]
                candidates = y_j / zeta_proc

                # Current values for indices 0 to j-1
                currents = samp[0:j, process_idx]
                cand_check = candidates[0:j, :]

                # Violation: any(candidate > current) along dim 0
                violation = np.any(cand_check >= currents, axis=0)

                accepted_batch_mask = ~violation

                if np.any(accepted_batch_mask):
                    # Indices in the full array
                    final_acc_idx = process_idx[accepted_batch_mask]

                    # Accepted values
                    acc_cand = candidates[:, accepted_batch_mask]
                    acc_curr = samp[:, final_acc_idx]

                    # Update Maxima (all dimensions 0..d)
                    samp[:, final_acc_idx] = np.maximum(acc_curr, acc_cand)

                # Increment Poisson Process
                current_zeta[process_idx] += _draw_active_scenarios(
                    rng, "exponential", n_sims, process_idx, scale=1.0, size=n_proc
                )

        # --- 5. Final Transform ---
        # Transpose back to (n_samples, d) for standard format
        # exp(-1/z)
        return np.exp(-1.0 / samp)

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from the Extremal-t copula.

        The simulation uses the exact algorithm from Dombry et al. (2016).

        References:
            Nikoloulopoulos, A. K., Joe, H., & Li, H. (2009). Extreme value properties of
            multivariate t copulas. Extremes, 12(2), 129-148.
            Dombry, C., Engelke, S., & Oesting, M. (2016). Exact simulation of max-stable
            processes. Biometrika 103, no. 2 (2016): 303-17.


        Args:
            n_sims: Number of simulations to generate. Uses config.n_sims if None.
            rng: Random number generator. Uses config.rng if None.

        Returns:
            ProteusVariable with StochasticScalar values representing samples from the
            Extremal-t copula.
        """
        return self._generate_base(n_sims, rng)

    @classmethod
    def from_tail_dependence_matrix(
        cls,
        tail_dependence_matrix: npt.NDArray[np.floating],
        nu: float,
    ) -> ExtremalTCopula:
        r"""Create an Extremal-t copula from a given upper tail dependence matrix.

        The upper tail dependence coefficient between any pair of variables
        :math:`i` and :math:`j` in the Extremal-t copula is given by:

        .. math::

            \chi_{ij} = 2 \, t_{\nu+1}\left(-\sqrt{
            \frac{(\nu+1)(1-\rho_{ij})}{1+\rho_{ij}}}\right)

        where :math:`t_{\nu+1}` is the CDF of a univariate t-distribution with
        :math:`\nu+1` degrees of freedom and :math:`\rho_{ij}` is the correlation
        between variables :math:`i` and :math:`j`.

        This method inverts the above relationship to compute the correlation matrix
        from the provided upper tail dependence coefficients.

        Args:
            tail_dependence_matrix: A 2D array
                representing the upper tail dependence coefficients between
                each pair of variables.
            nu: Degrees of freedom parameter (must be > 0).

        Returns:
            ExtremalTCopula: An instance of the Extremal-t copula initialized
            with the correlation matrix corresponding to the given upper tail
            dependence coefficients.
        """
        chi_ij = tail_dependence_matrix
        inv_t = np.asarray(scipy.stats.t.ppf(1 - asnumpy(chi_ij) / 2.0, df=nu + 1.0))
        rho_matrix = -((inv_t**2) / (nu + 1.0) - 1) / ((inv_t**2) / (nu + 1.0) + 1)
        np.fill_diagonal(rho_matrix, 1.0)
        return cls(rho_matrix, nu)
