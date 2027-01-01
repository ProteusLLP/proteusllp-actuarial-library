"""Classification of NumPy functions by how their results follow the simulations.

NumPy passes functions such as `np.clip` and `np.interp` to
`__array_function__` without saying which of them act on each simulation
separately. `StochasticScalar`, `FreqSevSims` and `ProteusVariable` share the
classification below so that a function keeps coupling on all of them.
"""

from __future__ import annotations

import typing as t

import numpy as np

from ._maths import xp
from ._value_arrays import host_values
from .couplings import ProteusStochasticVariable


def _functions(names: str) -> frozenset[t.Any]:
    """Look up NumPy functions, omitting those missing from the installed version.

    Args:
        names: Function names separated by whitespace.

    Returns:
        The available functions.
    """
    return frozenset(getattr(np, name) for name in names.split() if hasattr(np, name))


# These return the values of a one-dimensional operand, possibly without copying them.
_IDENTITIES = _functions("astype atleast_1d broadcast_to copy imag ravel real real_if_close reshape squeeze transpose")
# Every operand is matched with the result position by position.
_ELEMENTWISE = _IDENTITIES | _functions(
    "angle around clip fix i0 isclose iscomplex isneginf isposinf isreal nan_to_num round select sinc where"
)
# Only the operand with this name and position is matched with the result. The
# others are tables, whose entries are not simulations of the result.
_LOOKUPS: dict[t.Any, tuple[str, int]] = {
    np.digitize: ("x", 0),
    np.interp: ("x", 0),
    np.isin: ("element", 0),
    np.polyval: ("x", 1),
    np.searchsorted: ("v", 1),
}
# These are lookups only if the operand with this name and position is
# stochastic. They are otherwise statistics, or arrays of one constant.
_CONDITIONAL_LOOKUPS: dict[t.Any, tuple[str, int]] = {
    np.full_like: ("fill_value", 1),
    np.nanpercentile: ("q", 1),
    np.nanquantile: ("q", 1),
    np.percentile: ("q", 1),
    np.quantile: ("q", 1),
}
# These summarise, select from or depend on the order of the simulations, so
# their results are not coupled even if they have as many values.
_DETACHED = _functions(
    """
    append argpartition argsort bincount compress concatenate convolve correlate cumprod cumsum cumulative_prod
    cumulative_sum delete diff ediff1d empty_like extract flatnonzero flip flipud full_like gradient
    histogram_bin_edges hstack insert intersect1d lexsort nancumprod nancumsum nanpercentile nanquantile ones_like
    partition percentile quantile repeat resize roll setdiff1d setxor1d sort take take_along_axis tile trim_zeros
    union1d unique unique_values unwrap zeros_like
    """
)
# Functions which keep the shape of a table and act along one of its axes, with
# the position of the axis among the arguments and its default. Functions which
# take the axis by keyword only have no position.
_ALONG_AXIS: dict[t.Any, tuple[int | None, int | None]] = {
    **dict.fromkeys(_functions("argsort sort"), (1, -1)),
    **dict.fromkeys(_functions("argpartition partition unwrap"), (2, -1)),
    **dict.fromkeys(_functions("cumprod cumsum flip nancumprod nancumsum"), (1, None)),
    **dict.fromkeys(_functions("roll"), (2, None)),
    **dict.fromkeys(_functions("cumulative_prod cumulative_sum gradient"), (None, None)),
}
# Functions accepting out= as a positional argument.
_OUTPUT_POSITIONS: dict[t.Any, int] = {
    **dict.fromkeys(_functions("fix isneginf isposinf"), 1),
    **dict.fromkeys(_functions("around round concatenate stack"), 2),
    **dict.fromkeys(_functions("clip mean sum"), 3),
}


def is_lookup(func: t.Any, args: tuple[t.Any, ...], kwargs: dict[str, t.Any]) -> bool:
    """Whether a function looks up each value of one operand in a table.

    Args:
        func: NumPy function being dispatched.
        args: Positional arguments of the call.
        kwargs: Keyword arguments of the call.

    Returns:
        True if only one operand is matched with the result.
    """
    if func not in _CONDITIONAL_LOOKUPS:
        return func in _LOOKUPS
    operand = _operand(_CONDITIONAL_LOOKUPS[func], args, kwargs)
    return isinstance(operand, ProteusStochasticVariable) or is_container(operand)


def is_elementwise(func: t.Any, args: tuple[t.Any, ...], kwargs: dict[str, t.Any]) -> bool:
    """Whether a function acts on each simulation or event separately.

    Args:
        func: NumPy function being dispatched.
        args: Positional arguments of the call.
        kwargs: Keyword arguments of the call.

    Returns:
        True if results have the same order as the operands.
    """
    # The one-argument form of where returns positions, not simulated values.
    return is_lookup(func, args, kwargs) or (func in _ELEMENTWISE and (func is not np.where or len(args) == 3))


def acts_across_columns(func: t.Any, args: tuple[t.Any, ...], kwargs: dict[str, t.Any]) -> bool:
    """Whether a function of a table with a row per simulation acts on each row separately.

    Args:
        func: NumPy function being dispatched.
        args: Positional arguments of the call.
        kwargs: Keyword arguments of the call.

    Returns:
        True if each row of the result depends only on the same row of the table.
    """
    if func not in _ALONG_AXIS:
        return False
    position, default = _ALONG_AXIS[func]
    axis = kwargs.get("axis", default) if position is None or len(args) <= position else args[position]
    return all(item in (1, -1) for item in (axis if isinstance(axis, tuple) else (axis,)))


def _operand(parameter: tuple[str, int], args: tuple[t.Any, ...], kwargs: dict[str, t.Any]) -> t.Any:
    """Find the argument supplied for a parameter by position or by keyword.

    Args:
        parameter: Name and position of the parameter.
        args: Positional arguments of the call.
        kwargs: Keyword arguments of the call.

    Returns:
        The argument, or None if it was not supplied.
    """
    name, position = parameter
    return args[position] if len(args) > position else kwargs.get(name)


def is_container(operand: t.Any) -> bool:
    """Whether an operand is a ProteusVariable, without importing the class.

    Args:
        operand: Argument of a NumPy function.

    Returns:
        True for a ProteusVariable.
    """
    return type(operand).__name__ == "ProteusVariable"


def require_known_order(func: t.Any) -> None:
    """Reject a result with one value per simulation whose order is unknown.

    Args:
        func: NumPy function which returned the result.

    Raises:
        NotImplementedError: If PAL cannot tell whether the result follows the
            simulations of the operands.
    """
    if func not in _DETACHED and func not in _LOOKUPS:
        raise NotImplementedError(
            f"np.{func.__name__} is not supported here, because PAL cannot tell whether its result follows the "
            "simulations. Apply it to np.asarray(x) of each variable x for a result which is not coupled."
        )


def flatten(operands: t.Iterable[t.Any]) -> t.Iterator[t.Any]:
    """Iterate over operands, including those nested in lists and tuples.

    Args:
        operands: Arguments of a NumPy function.

    Yields:
        Operands which are not lists or tuples.
    """
    for operand in operands:
        if isinstance(operand, (list, tuple)):
            yield from flatten(t.cast(t.Iterable[t.Any], operand))
        else:
            yield operand


def require_operand(func: t.Any, variable: t.Any, operands: t.Iterable[t.Any]) -> None:
    """Reject a call which NumPy would dispatch to the same variable forever.

    NumPy also dispatches to variables it finds by iterating over an argument,
    such as the entries of a ProteusVariable. Only variables which are operands
    themselves, or in a list or tuple, are replaced by their arrays.

    Args:
        func: NumPy function being dispatched.
        variable: Variable to which NumPy dispatched the call.
        operands: Operands which are replaced by arrays if they are variables.

    Raises:
        TypeError: If the variable is not one of the operands.
    """
    if not any(operand is variable for operand in operands):
        raise TypeError(
            f"np.{func.__name__} does not support a {type(variable).__name__} in this position. "
            "Use list(variable) to supply the entries of a ProteusVariable as a sequence."
        )


def container_operand(func: t.Any, args: tuple[t.Any, ...], kwargs: dict[str, t.Any]) -> t.Any:
    """Find a ProteusVariable which applies an elementwise function to its entries.

    NumPy does not offer every argument for dispatch. The default of `np.select`
    is one it omits, so the operands themselves are inspected.

    Args:
        func: NumPy function being dispatched.
        args: Positional arguments of the call.
        kwargs: Keyword arguments of the call.

    Returns:
        The first such variable, or None if the function can be evaluated directly.
    """
    if not is_elementwise(func, args, kwargs):
        return None
    return next((operand for operand in flatten((*args, *kwargs.values())) if is_container(operand)), None)


def aligned_inputs(
    func: t.Any, args: tuple[t.Any, ...], kwargs: dict[str, t.Any]
) -> tuple[ProteusStochasticVariable, ...]:
    """Find the variables which determine the simulation order of a result.

    Args:
        func: NumPy function being dispatched.
        args: Positional arguments of the call, without an output destination.
        kwargs: Keyword arguments of the call, without an output destination.

    Returns:
        Variables to couple to the result. Empty if the result does not follow
        the simulations of any operand.
    """
    if not is_elementwise(func, args, kwargs):
        return ()
    operands: tuple[t.Any, ...] = (*args, *kwargs.values())
    if is_lookup(func, args, kwargs):
        operands = (_operand((_LOOKUPS | _CONDITIONAL_LOOKUPS)[func], args, kwargs),)
    return tuple(operand for operand in flatten(operands) if isinstance(operand, ProteusStochasticVariable))


def split_output(
    func: t.Any, args: tuple[t.Any, ...], kwargs: dict[str, t.Any]
) -> tuple[tuple[t.Any, ...], dict[str, t.Any], t.Any]:
    """Separate the output destination from the other arguments of a call.

    Args:
        func: NumPy function being dispatched.
        args: Positional arguments of the call.
        kwargs: Keyword arguments of the call.

    Returns:
        Positional arguments, keyword arguments and the destination, or None
        in place of the destination if there is none.

    Raises:
        TypeError: If a destination is supplied both by position and by keyword.
    """
    position = _OUTPUT_POSITIONS.get(func)
    if position is None or len(args) <= position:
        return args, {key: value for key, value in kwargs.items() if key != "out"}, kwargs.get("out")
    if "out" in kwargs:
        raise TypeError("out= was supplied both positionally and by keyword")
    return (*args[:position], None, *args[position + 1 :]), dict(kwargs), args[position]


def requires_host(operand: t.Any) -> bool:
    """Whether an operand holds dates or labels, which need NumPy arrays.

    Args:
        operand: Argument of a NumPy function.

    Returns:
        True if the function has to be evaluated by NumPy.
    """
    if isinstance(operand, ProteusStochasticVariable):
        return host_values(operand.values)
    if _holds_variables(operand):
        return any(requires_host(item) for item in operand)
    return host_values(operand)


def map_operand(function: t.Callable[[t.Any], t.Any], operand: t.Any) -> t.Any:
    """Convert an operand, or each entry of a sequence which holds variables.

    Args:
        function: Conversion of a single operand.
        operand: Argument of a NumPy function.

    Returns:
        The converted operand, or a list of converted operands.
    """
    if _holds_variables(operand):
        return [map_operand(function, item) for item in operand]
    return function(operand)


def _holds_variables(operand: t.Any) -> bool:
    """Whether an operand is a list or tuple containing stochastic variables.

    Args:
        operand: Argument of a NumPy function.

    Returns:
        True for a sequence which holds a variable at any depth.
    """
    return isinstance(operand, (list, tuple)) and any(
        isinstance(item, ProteusStochasticVariable) for item in flatten(t.cast(t.Iterable[t.Any], operand))
    )


def evaluate(func: t.Any, args: tuple[t.Any, ...], kwargs: dict[str, t.Any]) -> t.Any:
    """Call a NumPy function on arrays, returning values the caller may modify.

    Args:
        func: NumPy function being dispatched.
        args: Positional arguments with variables replaced by their arrays.
        kwargs: Keyword arguments with variables replaced by their arrays.

    Returns:
        Result of the function. A one-dimensional result of an elementwise
        function shares no memory with the operands.
    """
    if func is np.select and xp is not np:
        return _select(*args, **kwargs)
    result = func(*args, **kwargs)
    if func in _IDENTITIES and isinstance(result, (np.ndarray, xp.ndarray)) and result.ndim < 2:
        # A single simulation or event is still an array of values.
        return result.reshape(-1).copy()
    return result


def _select(condlist: t.Any, choicelist: t.Any, default: t.Any = 0) -> t.Any:
    """Evaluate np.select with scalar choices and array defaults, which CuPy rejects.

    Args:
        condlist: Boolean arrays.
        choicelist: Arrays or scalars chosen where the corresponding condition
            is the first to hold.
        default: Array or scalar used where no condition holds.

    Returns:
        Array of selected values.

    Raises:
        ValueError: If there are no conditions, or not one choice for each.
    """
    if len(condlist) != len(choicelist) or not len(condlist):
        raise ValueError("np.select requires one choice for each of at least one condition")
    result = default
    for index in reversed(range(len(condlist))):
        result = np.where(condlist[index], choicelist[index], result)
    return result
