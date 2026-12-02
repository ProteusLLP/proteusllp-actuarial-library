"""Empirical measures of dependence between simulated variables.

Copulas describe dependence in the model; the functions here measure it in
simulated (or historical) data. They answer questions such as how often two
risks are extreme together, how much tail dependence a fitted model has
produced, or how a simulated dependence structure compares with the copula
that was intended.

Observations must be finite: NaN and infinite values raise ``ValueError``.
No observations are dropped, so the pairing of simulations is preserved.

Every function accepts a :class:`~pal.ProteusVariable` of stochastic scalars,
a list of :class:`~pal.StochasticScalar` objects or a two-dimensional array
with one row per variable. Matrix functions evaluate every pair of variables
together. Each pair is counted by one matrix product of indicator arrays, in
blocks of simulations, so large numbers of variables and simulations remain
practical and the work runs on the GPU when PAL is configured to use one.
"""

from __future__ import annotations

import typing as t

import numpy
import numpy.typing as npt

from . import ProteusVariable, StochasticScalar
from ._maths import asnumpy, scalar_or_array
from ._maths import xp as np

__all__ = [
    "blomqvist_beta",
    "blomqvist_beta_matrix",
    "empirical_copula",
    "jep",
    "jep_matrix",
    "tail_dependence",
    "tail_dependence_matrix",
]

Tail = t.Literal["upper", "lower"]
VariablesLike = ProteusVariable[StochasticScalar] | t.Sequence[t.Any] | npt.ArrayLike

# Simulations are processed in blocks. Counting joint indicators with a
# single-precision matrix product is exact while a block has fewer than 2**24
# simulations, and the block bounds the size of the temporary float array.
_BLOCK = 1 << 16


def _arrays(variables: VariablesLike, *, minimum: int) -> list[t.Any]:
    """Return the simulated values of each variable as one-dimensional arrays.

    Args:
        variables: A variable, list of variables or two-dimensional array with
            one row per variable. A one-dimensional array is a single variable.
        minimum: Smallest number of variables allowed.

    Raises:
        TypeError: If a variable is not one-dimensional.
        ValueError: If observations are not finite, there are too few variables, or they differ in length.

    Returns:
        List of validated one-dimensional arrays, one per variable.
    """
    single = isinstance(variables, StochasticScalar) or getattr(variables, "ndim", None) == 1
    items = [variables] if single else list(t.cast(t.Iterable[t.Any], variables))
    arrays = []
    for item in items:
        if isinstance(item, ProteusVariable):
            raise TypeError("Nested ProteusVariable values are not supported; pass the stochastic scalars directly")
        values = item.values if isinstance(item, StochasticScalar) else np.asarray(item, dtype=float)
        if values.ndim != 1:
            raise TypeError("Each variable must have one value per simulation")
        if not bool(np.all(np.isfinite(values))):
            raise ValueError("Observations must be finite; NaN and infinite values are not supported")
        arrays.append(values)
    if len(arrays) < minimum:
        raise ValueError(f"At least {minimum} variable{'s' if minimum > 1 else ''} required, got {len(arrays)}")
    if len({array.shape[0] for array in arrays}) > 1:
        raise ValueError("All variables must have the same number of simulations")
    if arrays[0].shape[0] == 0:
        raise ValueError("Variables must have at least one simulation")
    return arrays


def _pairwise_counts(indicators: t.Any) -> npt.NDArray[numpy.float64]:
    """Count, for every pair of rows, the simulations in which both indicators are set.

    Args:
        indicators: Array of shape (variables, simulations) of booleans or small integers.

    Returns:
        Host matrix whose entry (i, j) is the sum over simulations of the product of rows i and j.
    """
    counts = np.zeros((indicators.shape[0],) * 2)
    for start in range(0, indicators.shape[1], _BLOCK):
        block = indicators[:, start : start + _BLOCK].astype(np.float32)
        counts += block @ block.T
    return asnumpy(counts)


def _tail_indicator(values: t.Any, threshold: float, tail: Tail) -> t.Any:
    """Flag the simulations beyond a threshold.

    Args:
        values: Simulated values of one variable.
        threshold: The threshold.
        tail: Whether to flag values above the threshold or at or below it.

    Returns:
        Boolean array selecting observations in the requested tail.

    Raises:
        ValueError: If tail is neither upper nor lower.
    """
    if tail == "upper":
        return values > threshold
    if tail == "lower":
        return values <= threshold
    raise ValueError("tail must be 'upper' or 'lower'")


def _limits(
    arrays: list[t.Any],
    thresholds: npt.ArrayLike | None,
    tail_probability: npt.ArrayLike | None,
    tail: Tail,
) -> tuple[npt.NDArray[numpy.float64], bool]:
    """Resolve the thresholds of each variable at every level asked for.

    Args:
        arrays: Simulated values of each variable.
        thresholds: A threshold for every variable, one for all of them, or a
            two-dimensional array with a row of thresholds for each level.
        tail_probability: One probability beyond each variable's own threshold,
            or a sequence of such probabilities, one per level.
        tail: Which tail the probability refers to.

    Returns:
        Array of shape (levels, variables) and whether the caller supplied several
        levels, so the result needs a leading axis.

    Raises:
        ValueError: If thresholds and tail_probability are both supplied or both
            omitted, tail is invalid, or the supplied thresholds or probabilities
            have invalid shapes or values.
    """
    if (thresholds is None) == (tail_probability is None):
        raise ValueError("Specify exactly one of thresholds and tail_probability")
    if tail not in ("upper", "lower"):
        raise ValueError("tail must be 'upper' or 'lower'")
    if thresholds is not None:
        values = numpy.asarray(asnumpy(thresholds), dtype=float)
        if numpy.any(numpy.isnan(values)):
            raise ValueError("thresholds must not contain NaN")
        stacked = values.ndim == 2
        if values.ndim == 0:
            values = numpy.full(len(arrays), float(values))
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[-1] != len(arrays):
            raise ValueError(
                f"thresholds must be a scalar, have one entry per variable ({len(arrays)}), "
                "or have one row of such entries for each level"
            )
        return values, stacked
    probabilities = numpy.asarray(tail_probability, dtype=float)
    if probabilities.ndim > 1 or probabilities.size == 0:
        raise ValueError("tail_probability must be a probability or a one-dimensional sequence of them")
    if not numpy.all((probabilities > 0.0) & (probabilities < 1.0)):
        raise ValueError("tail_probability must lie strictly between 0 and 1")
    levels = probabilities.reshape(-1)
    limits = numpy.empty((levels.size, len(arrays)))
    for column, array in enumerate(arrays):
        limits[:, column] = _tail_thresholds(array, levels, tail)
    return limits, probabilities.ndim == 1


def _tail_thresholds(
    values: t.Any, probabilities: npt.NDArray[numpy.float64], tail: Tail
) -> npt.NDArray[numpy.float64]:
    """Return the thresholds that leave given fractions of the simulations in the tail.

    Each threshold is a simulated value, chosen so that the nearest whole
    number of simulations, at least one, lie strictly above it (upper tail) or
    at or below it (lower tail). Without ties the tail holds exactly that many.
    The values are partitioned once for all the probabilities, which costs far
    less than sorting them.

    Args:
        values: Simulated values of one variable.
        probabilities: Fractions of simulations in the tail.
        tail: Which tail.

    Returns:
        Array of empirical tail thresholds for the requested probabilities.
    """
    n = values.shape[0]
    counts = numpy.clip(numpy.floor(n * probabilities + 0.5).astype(int), 1, max(n - 1, 1))
    indices = n - counts - 1 if tail == "upper" else counts - 1
    valid = indices >= 0
    wanted = numpy.unique(indices[valid])
    result = numpy.full(probabilities.shape, -numpy.inf)
    if wanted.size:
        if isinstance(values, numpy.ndarray):
            ordered = numpy.partition(values, wanted)
        else:
            ordered = np.sort(values)
        result[valid] = asnumpy(ordered[np.asarray(indices[valid])])
    return result


def _loosest(limits: npt.NDArray[numpy.float64], tail: Tail) -> t.Any:
    """Return, for each variable, the threshold that every level's tail lies within.

    Args:
        limits: Thresholds of shape (levels, variables).
        tail: Which tail.

    Returns:
        Column of the least restrictive thresholds, one for each variable.
    """
    loosest = limits.min(axis=0) if tail == "upper" else limits.max(axis=0)
    return np.asarray(loosest)[:, None]


def _level_limits(limits: npt.NDArray[numpy.float64], level: int) -> t.Any:
    """Return the thresholds of one level as a column, ready to compare with a block of values.

    Args:
        limits: Thresholds of shape (levels, variables).
        level: Which level.

    Returns:
        Column of thresholds for the requested level.
    """
    return np.asarray(limits[level])[:, None]


def _level_order(limits: npt.NDArray[numpy.float64], tail: Tail) -> tuple[list[int], bool]:
    """Order the levels from the loosest to the strictest and say whether their tails are nested.

    When every variable's tail at one level lies within its tail at the previous
    level, the simulations that matter at a level are among those that mattered
    at the one before, so the work can be narrowed as the levels tighten.

    Args:
        limits: Thresholds of shape (levels, variables).
        tail: Which tail.

    Returns:
        Ordered level indices and a flag indicating whether their tails are nested.
    """
    sign = 1.0 if tail == "upper" else -1.0
    order = [int(level) for level in numpy.argsort(sign * limits.sum(axis=1), kind="stable")]
    ordered = sign * limits[order]
    nested = bool(numpy.all(ordered[1:] >= ordered[:-1]))
    return order, nested


def _block(arrays: list[t.Any], start: int) -> t.Any:
    """Stack a block of simulations of every variable into one array.

    Args:
        arrays: Simulated values of each variable.
        start: First simulation of the block.

    Returns:
        Array of observations with variables along rows and simulations along columns.
    """
    return np.stack([array[start : start + _BLOCK] for array in arrays])


def jep(
    variables: VariablesLike,
    thresholds: npt.ArrayLike | None = None,
    *,
    tail_probability: npt.ArrayLike | None = None,
    tail: Tail = "upper",
) -> float | npt.NDArray[numpy.float64]:
    r"""Joint exceedance probability of several variables.

    The joint exceedance probability (JEP) is the proportion of simulations in
    which every variable exceeds its own threshold,

    .. math::

        P(X_1 > t_1, \ldots, X_d > t_d).

    It is the quantity behind questions such as how often two lines of
    business both have a bad year, or how often three or more do. Give the thresholds directly, or give a
    tail probability and each variable's threshold is set at its own quantile.

    Several levels can be evaluated at once by giving a sequence of tail
    probabilities, or a two-dimensional array of thresholds with one row per
    level. The simulations are searched once for those in the tail at the
    loosest level, and only those are examined at each level, so a long
    sequence of small tail probabilities costs little more than one.

    Args:
        variables: The variables, at least two: a :class:`~pal.ProteusVariable` of stochastic
            scalars, a list of :class:`~pal.StochasticScalar` objects, or a two-dimensional
            array with one row per variable. The probability is that all of them are in the
            tail together, so any number of variables from two upwards can be given.
        thresholds: Threshold for each variable, or one threshold for all of them. A
            two-dimensional array gives a row of thresholds for each level.
        tail_probability: Instead of thresholds, the probability beyond each variable's
            own threshold. For example 0.01 uses each variable's 99th percentile
            for the upper tail. The result is then at most the tail probability.
            A sequence evaluates several levels.
        tail: ``"upper"`` for the probability of exceeding the thresholds, or ``"lower"``
            for the probability of being at or below them, the joint non-exceedance
            used to study the lower tail.

    Returns:
        The proportion of simulations in which all variables are in the tail, or an
        array with one such proportion per level when several levels are given.

    Notes:
        The underlying validation raises ValueError if observations are not finite, or if fewer than two variables are given, neither or both
            of ``thresholds`` and ``tail_probability`` are given, the thresholds or probabilities are invalid,
            or the variables differ in their number of simulations.
    """
    arrays = _arrays(variables, minimum=2)
    limits, stacked = _limits(arrays, thresholds, tail_probability, tail)
    loosest = _loosest(limits, tail)
    order, nested = _level_order(limits, tail)
    counts = numpy.zeros(limits.shape[0])
    for start in range(0, arrays[0].shape[0], _BLOCK):
        block = _block(arrays, start)
        candidates = block[:, _tail_indicator(block, loosest, tail).all(axis=0)]
        for level in order:
            if candidates.shape[1] == 0:
                break
            hit = _tail_indicator(candidates, _level_limits(limits, level), tail).all(axis=0)
            counts[level] += int(np.count_nonzero(hit))
            if nested:
                candidates = candidates[:, hit]
    result = counts / arrays[0].shape[0]
    return result if stacked else float(result[0])


def jep_matrix(
    variables: VariablesLike,
    thresholds: npt.ArrayLike | None = None,
    *,
    tail_probability: npt.ArrayLike | None = None,
    tail: Tail = "upper",
) -> npt.NDArray[numpy.float64]:
    r"""Joint exceedance probability of every pair of variables.

    Entry :math:`(i, j)` is :math:`P(X_i > t_i, X_j > t_j)`. The diagonal holds
    each variable's own exceedance probability. All pairs are counted at once
    from the exceedance indicators, in time proportional to the square of the
    number of variables rather than one pass through the data per pair.

    Several levels can be evaluated at once by giving a sequence of tail
    probabilities, or a two-dimensional array of thresholds with one row per
    level. Only the simulations in which at least two variables are in the tail
    at the loosest level can contribute to an off-diagonal entry, so they are
    gathered once and each level is counted from them. For small tail
    probabilities that is a small fraction of the simulations, and a long
    sequence of levels costs little more than one.

    Args:
        variables: The variables, at least two, in any of the forms accepted by :func:`jep`.
        thresholds: Threshold for each variable, or one threshold for all of them. A
            two-dimensional array gives a row of thresholds for each level.
        tail_probability: Instead of thresholds, the probability beyond each variable's
            own threshold. For example 0.01 uses each variable's 99th percentile
            for the upper tail. A sequence evaluates several levels.
        tail: ``"upper"`` for the probability of exceeding the thresholds, or ``"lower"``
            for the probability of being at or below them.

    Returns:
        Symmetric matrix of joint probabilities, or one such matrix for each level
        stacked along a leading axis when several levels are given.

    Notes:
        The underlying validation raises ValueError if observations are not finite, or if fewer than two variables are given, neither or both
            of ``thresholds`` and ``tail_probability`` are given, the thresholds or probabilities are invalid,
            or the variables differ in their number of simulations.
    """
    arrays = _arrays(variables, minimum=2)
    limits, stacked = _limits(arrays, thresholds, tail_probability, tail)
    levels, count = limits.shape
    loosest = _loosest(limits, tail)
    order, nested = _level_order(limits, tail)
    result = np.zeros((levels, count, count))
    for start in range(0, arrays[0].shape[0], _BLOCK):
        block = _block(arrays, start)
        candidates = block[:, _tail_indicator(block, loosest, tail).sum(axis=0) >= 2]
        for level in order:
            if candidates.shape[1] == 0:
                break
            indicators = _tail_indicator(candidates, _level_limits(limits, level), tail)
            several = indicators.sum(axis=0) >= 2
            pairs = indicators[:, several].astype(np.float32)
            result[level] += pairs @ pairs.T
            if nested:
                candidates = candidates[:, several]
    joint = asnumpy(result)
    # Single simulations in the tail do not join pairs, so count the diagonal on its own.
    for column, array in enumerate(arrays):
        exceeding = array[_tail_indicator(array, loosest[column], tail)]
        for level in range(levels):
            joint[level, column, column] = int(
                np.count_nonzero(_tail_indicator(exceeding, limits[level, column], tail))
            )
    joint /= arrays[0].shape[0]
    return joint if stacked else joint[0]


def tail_dependence_matrix(
    variables: VariablesLike,
    tail_probability: float | t.Sequence[float] = 0.01,
    *,
    tail: Tail = "upper",
    normalization: t.Literal["symmetric", "conditional"] = "symmetric",
) -> npt.NDArray[numpy.float64]:
    r"""Estimate the tail dependence coefficient of every pair of variables.

    The tail dependence coefficient is the limiting probability that one
    variable is extreme given that another is,

    .. math::

        \lambda_U = \lim_{q \to 0} P(X_j > F_j^{-1}(1 - q) \mid X_i > F_i^{-1}(1 - q)),

    with the analogous limit for the lower tail. At a finite tail probability
    :math:`q` the natural estimate is the proportion of the :math:`nq`
    simulations in which :math:`X_i` is extreme that are also extreme for
    :math:`X_j`. That is the joint exceedance probability divided by the
    marginal exceedance probability. This is the ``normalization="conditional"``
    estimate; the symmetric default averages the two directions geometrically.

    The estimate has a trade-off. A large :math:`q` gives a precise estimate of
    the dependence at that level, which can be well above the limit; a small
    :math:`q` approaches the limit but is based on few simulations. Copulas
    without tail dependence, such as the Gaussian, have estimates that decrease
    steadily as :math:`q` falls. Evaluating several probabilities, and looking
    for the level at which the estimate levels off, is better than relying on
    one.

    Ties in the data, such as the many zero losses of a frequency model, make the
    tail probability only approximate: all tied values are in or out of the
    tail together. The default symmetric estimate is p_ij/sqrt(p_i*p_j),
    the geometric mean of the two directional conditional probabilities.
    Use normalization="conditional" for entry (i,j) = P(j extreme | i extreme).
    These estimates agree when all marginal tail probabilities are equal.

    Args:
        variables: The variables, at least two.
        tail_probability: Fraction of simulations treated as the tail of each
            variable, for example 0.01 for the largest 1% (``tail="upper"``) or the
            smallest 1% (``tail="lower"``). A sequence evaluates several levels.
        tail: ``"upper"`` for upper tail dependence or ``"lower"`` for lower.
        normalization: ``"symmetric"`` for geometric-mean normalization or
            ``"conditional"`` to condition each row on its own tail event.

    Returns:
        Matrix with ones on the diagonal, symmetric by default, or one such matrix for
        each tail probability stacked along a leading axis when a sequence is
        given. An entry is NaN if no simulation lies in the tail of its variables.

    Raises:
        ValueError: If observations are not finite, or if a tail probability is not strictly between 0 and 1,
            or the variables differ in their number of simulations.
    """
    arrays = _arrays(variables, minimum=2)
    several = numpy.ndim(tail_probability) > 0
    joint = jep_matrix(arrays, tail_probability=tail_probability, tail=tail)
    if not several:
        joint = joint[None]
    marginal = numpy.diagonal(joint, axis1=-2, axis2=-1)
    if normalization not in ("symmetric", "conditional"):
        raise ValueError("normalization must be symmetric or conditional")
    denominator = (
        numpy.sqrt(marginal[..., :, None] * marginal[..., None, :])
        if normalization == "symmetric"
        else marginal[..., :, None]
    )
    with numpy.errstate(divide="ignore", invalid="ignore"):
        estimate = joint / denominator
    diagonal = numpy.arange(joint.shape[-1])
    estimate[..., diagonal, diagonal] = 1.0
    # A variable with nothing in its tail, such as a constant, has no estimate.
    estimate = numpy.where((marginal > 0)[..., :, None] & (marginal > 0)[..., None, :], estimate, numpy.nan)
    return estimate if several else estimate[0]


def tail_dependence(
    x: StochasticScalar | npt.ArrayLike,
    y: StochasticScalar | npt.ArrayLike,
    tail_probability: float | t.Sequence[float] = 0.01,
    *,
    tail: Tail = "upper",
    normalization: t.Literal["symmetric", "conditional"] = "symmetric",
) -> float | npt.NDArray[numpy.float64]:
    r"""Estimate the tail dependence coefficient between two variables.

    See :func:`tail_dependence_matrix` for the definition, the choice of tail
    probability and the treatment of ties.

    Args:
        x: First variable.
        y: Second variable.
        tail_probability: Fraction of simulations treated as the tail of each
            variable, for example 0.01 for the largest 1% (``tail="upper"``) or the
            smallest 1% (``tail="lower"``). A sequence evaluates several levels.
        tail: ``"upper"`` for upper tail dependence or ``"lower"`` for lower.
        normalization: ``"symmetric"`` for the geometric mean of the two
            directions, or ``"conditional"`` for P(y extreme | x extreme).

    Returns:
        The estimate, or an array with one estimate per tail probability.

    Notes:
        The underlying validation raises ValueError if observations are not finite, or if a tail probability is not strictly between 0 and 1,
            or the variables differ in their number of simulations.
    """
    result = tail_dependence_matrix([x, y], tail_probability, tail=tail, normalization=normalization)
    return scalar_or_array(result[..., 0, 1])


def blomqvist_beta_matrix(variables: VariablesLike) -> npt.NDArray[numpy.float64]:
    r"""Estimate Blomqvist's medial correlation of every pair of variables.

    Blomqvist's beta is the correlation of the indicators of being above the
    median. It is estimated by the average of
    :math:`\operatorname{sign}(X_i - m_i)\,\operatorname{sign}(X_j - m_j)`
    with :math:`m` the sample median, and equals :math:`4C(\tfrac12, \tfrac12) - 1`
    for the copula :math:`C`. It depends only on the sign of each simulation
    relative to the median, so it is robust to outliers and quick to compute,
    but it measures only the dependence around the centre of the distribution.

    A simulation equal to its variable's median counts as neither above nor
    below, so variables with a large probability mass at the median, such as
    the zero losses of a frequency model, give values closer to zero.

    Args:
        variables: The variables, at least two.

    Returns:
        Symmetric matrix with ones on the diagonal.

    Notes:
        The underlying validation raises ValueError if observations are not finite, or if there are fewer than two variables or they differ in
            their number of simulations.
    """
    arrays = _arrays(variables, minimum=2)
    n = arrays[0].shape[0]
    signs = np.empty((len(arrays), n), dtype=np.int8)
    for row, array in enumerate(arrays):
        signs[row] = np.sign(array - np.median(array)).astype(np.int8)
    result = _pairwise_counts(signs) / n
    numpy.fill_diagonal(result, 1.0)
    return result


def blomqvist_beta(x: StochasticScalar | npt.ArrayLike, y: StochasticScalar | npt.ArrayLike) -> float:
    """Estimate Blomqvist's medial correlation between two variables.

    See :func:`blomqvist_beta_matrix` for the definition.

    Args:
        x: First variable.
        y: Second variable.

    Returns:
        Blomqvist's beta, in the range -1 to 1.

    Notes:
        The underlying validation raises ValueError if observations are not finite, or if the variables differ in their number of simulations.
    """
    return float(blomqvist_beta_matrix([x, y])[0, 1])


def empirical_copula(variables: VariablesLike, points: npt.ArrayLike) -> t.Any:
    r"""Evaluate the empirical copula of simulated variables.

    The checkerboard empirical copula spreads each tied group uniformly over
    its marginal empirical probability interval. It evaluates

    .. math::

        C_n(u) = \frac{1}{n} \sum_{k=1}^n \prod_{i=1}^d
        \left[\frac{u_i-F_{ni}(x_{ki}-)}{F_{ni}(x_{ki})-F_{ni}(x_{ki}-)}\right]_0^1.

    Here the brackets clip to [0, 1]. This definition is invariant to a paired
    permutation of observations, including discrete or zero-inflated margins.
    A constant margin supplies no identified dependence information: two
    constant margins give the independent checkerboard extension u*v.

    Args:
        variables: The variables.
        points: Points in the unit hypercube. The last axis has one entry per
            variable and the leading axes index the points.

    Returns:
        The empirical copula at each point, with the shape of ``points``
        without its last axis.

    Raises:
        ValueError: If observations are not finite, or points are outside the unit hypercube or have the wrong
            number of coordinates.
    """
    arrays = _arrays(variables, minimum=1)
    n = arrays[0].shape[0]
    grid = numpy.asarray(asnumpy(points), dtype=float)
    if grid.ndim == 0 or grid.shape[-1] != len(arrays):
        raise ValueError(f"points must have {len(arrays)} coordinates, one per variable")
    flat = np.asarray(grid.reshape(-1, len(arrays)))
    if not numpy.all(numpy.isfinite(grid) & (grid >= 0) & (grid <= 1)):
        raise ValueError("points must lie in the unit hypercube")
    lower, width = [], []
    for array in arrays:
        ordered = np.sort(array)
        left = np.searchsorted(ordered, array, side="left")
        right = np.searchsorted(ordered, array, side="right")
        lower.append(left / n)
        width.append((right - left) / n)
    # Bound each floating-point (points, simulations) temporary to about 32 MiB.
    step = max(1, (1 << 22) // n)
    result = np.empty(flat.shape[0])
    for start in range(0, flat.shape[0], step):
        block = flat[start : start + step]
        inside = np.ones((block.shape[0], n))
        for row in range(len(arrays)):
            inside *= np.clip((block[:, row, None] - lower[row][None, :]) / width[row][None, :], 0, 1)
        result[start : start + step] = inside.mean(axis=1)
    return scalar_or_array(asnumpy(result).reshape(grid.shape[:-1]))
