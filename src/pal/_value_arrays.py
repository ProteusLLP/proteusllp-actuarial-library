"""Array handling for simulated values, including dates and category labels."""

from __future__ import annotations

import datetime as dt
import numbers
import typing as t

import numpy as np
import numpy.typing as npt

from ._maths import xp


def stochastic_array(values: t.Any) -> npt.NDArray[t.Any]:
    """Create a one-dimensional array without converting dates or labels to numbers.

    Args:
        values: Values to convert or process in their existing order.

    Returns:
        An array on the active backend for numerical values, or a host NumPy
        array for supported strings and dates.

    Raises:
        TypeError: If an object array has no consistent supported value type.
    """
    if isinstance(values, np.ndarray):
        candidate = values
    elif isinstance(values, (list, tuple)) and values and isinstance(values[0], (str, bytes, dt.date, np.datetime64)):
        candidate = np.asarray(values)
    else:
        candidate = values

    dtype = getattr(candidate, "dtype", None)
    if dtype is not None and dtype.kind == "O":
        items = np.asarray(candidate).ravel().tolist()
        if all(isinstance(item, str) for item in items):
            return np.asarray(candidate, dtype=str)
        if all(isinstance(item, (dt.date, np.datetime64)) for item in items):
            units = [
                item.dtype
                if isinstance(item, np.datetime64)
                else np.dtype("datetime64[us]" if isinstance(item, dt.datetime) else "datetime64[D]")
                for item in items
            ]
            dtype = np.result_type(*units) if units else np.dtype("datetime64[D]")
            return np.asarray(candidate, dtype=dtype)
        if all(isinstance(item, numbers.Number) for item in items):
            numeric = np.asarray(items).reshape(np.asarray(candidate).shape)
            if numeric.dtype.kind in "biufc":
                return t.cast(npt.NDArray[t.Any], xp.asarray(numeric))
        raise TypeError("Simulated values must have a consistent numeric, string or date type")

    if dtype is not None and dtype.kind in "USMm":
        return np.asarray(candidate)
    return t.cast(npt.NDArray[t.Any], xp.asarray(values))


def host_values(values: t.Any) -> bool:
    """Whether an array, scalar or sequence needs the NumPy host backend.

    Args:
        values: Values to convert or process in their existing order.

    Returns:
        True if the input requires host storage, otherwise False.
    """
    if isinstance(values, np.dtype):
        return values.kind in "USMmO"
    if isinstance(values, np.ndarray):
        return values.dtype.kind in "USMmO"
    if isinstance(values, (str, bytes, dt.date, np.datetime64, np.timedelta64)):
        return True
    if isinstance(values, (list, tuple)):
        if any(host_values(item) for item in values):
            return True
        try:
            return np.asarray(values).dtype.kind in "USMmO"
        except (TypeError, ValueError):
            return True
    return False


def average_over_ties(values: npt.NDArray[t.Any], by_rank: npt.NDArray[t.Any]) -> npt.NDArray[t.Any]:
    """Assign a quantity defined for each rank to values, averaging it over ties.

    Tied values have no order of their own. Without averaging, the quantity they
    receive would depend on the order in which the simulations are stored.

    Args:
        values: One-dimensional array of values to rank.
        by_rank: Quantity for each rank, starting with the smallest value.

    Returns:
        Quantity for each value, in the order of the values.
    """
    backend = t.cast(t.Any, np if isinstance(values, np.ndarray) else xp)
    order = backend.argsort(values)
    ordered = values[order]
    changes = ordered[1:] != ordered[:-1]
    quantities = backend.asarray(by_rank, dtype=float)
    if not bool(backend.all(changes)):
        group = backend.zeros(len(values), dtype=int)
        group[1:] = backend.cumsum(changes)
        quantities = (backend.bincount(group, weights=quantities) / backend.bincount(group))[group]
    result = backend.empty(len(values), dtype=float)
    result[order] = quantities
    return t.cast(npt.NDArray[t.Any], result)


def whole_positions(values: npt.NDArray[t.Any]) -> npt.NDArray[t.Any]:
    """Convert simulated positions to integers without rounding them.

    Args:
        values: Simulation positions, which may be stored as floating-point numbers.

    Returns:
        The positions as integers.

    Raises:
        IndexError: If a position is not a finite whole number.
    """
    kind = values.dtype.kind
    if kind not in "iuf" or (kind == "f" and not bool(xp.all(xp.isfinite(values) & (values == xp.floor(values))))):
        raise IndexError("Simulation positions must be whole numbers, unlike masks and the ranks of some tied values")
    return t.cast(npt.NDArray[t.Any], values.astype(int))
