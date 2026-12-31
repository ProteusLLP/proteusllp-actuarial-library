"""Hardware specific math functions for PAL."""

import logging
import os
import typing as t

import numpy as np
import numpy.typing as npt

_USE_GPU_ENV_VAR = "PAL_USE_GPU"
_USE_GPU = os.environ.get(_USE_GPU_ENV_VAR) == "1"
LOGGER = logging.getLogger(__file__)


if t.TYPE_CHECKING:
    # For type checking, we need to ensure that xp and special are defined
    # even if we don't use them at runtime.
    import numpy as xp
    import scipy.special as special
else:
    if _USE_GPU:
        LOGGER.info("Using GPU")
        import cupy as xp
        import cupyx.scipy.special as special
    else:
        LOGGER.info("No GPU hardware detected. Using CPU.")
        xp = np
        import scipy.special as special

        xp.seterr(divide="ignore")


def asnumpy(value: t.Any, dtype: t.Any = None) -> npt.NDArray[t.Any]:
    """Return a host NumPy array, copying from the GPU when required.

    This is the explicit device-to-host boundary used by ``__array__`` and by
    integrations which do not support CuPy arrays.

    Args:
        value: Input value to convert or inspect.
        dtype: Requested array data type.

    Returns:
        A NumPy array on the host, converted to dtype when supplied.
    """
    if _USE_GPU and isinstance(value, xp.ndarray):
        result = t.cast(t.Any, xp).asnumpy(value)
    else:
        result = np.asarray(value)
    return result if dtype is None else result.astype(dtype, copy=False)


def to_backend(value: t.Any) -> t.Any:
    """Move array-like operands to the active NumPy-compatible backend.

    NumPy dispatches PAL operations through ``__array_ufunc__`` and
    ``__array_function__``. Before calling the original NumPy operation, PAL
    uses this helper to ensure that mixed NumPy/CuPy operands all live on the
    same device.

    Args:
        value: Input value to convert or inspect.

    Returns:
        Backend arrays for array-like inputs, recursively converted containers
        for mixed inputs, or the original value for other inputs.
    """
    if isinstance(value, np.ndarray):
        return xp.asarray(value)
    if isinstance(value, list):
        if not value or all(np.isscalar(item) for item in value):
            return xp.asarray(value)
        return [to_backend(item) for item in value]
    if isinstance(value, tuple):
        if value and all(np.isscalar(item) for item in value):
            return xp.asarray(value)
        return tuple(to_backend(item) for item in value)
    return value


def scalar_or_array(value: t.Any) -> t.Any:
    """Convert zero-dimensional backend results to Python scalar values.

    Args:
        value: Input value to convert or inspect.

    Returns:
        A Python scalar for a zero-dimensional input; otherwise the original value.
    """
    if getattr(value, "ndim", None) == 0:
        return value.item()
    return value


def stable_argsort(values: t.Any) -> t.Any:
    """Return the permutation that sorts values, keeping ties in input order.

    NumPy can vectorise its default argsort but not its stable one. For mostly
    distinct values it is quicker to sort without the stability guarantee and
    then restore the input order within any ties. Heavily tied values, such as
    claim counts, use the stable sort directly: without vector instructions the
    default sort is slower for them.

    Args:
        values: One-dimensional array to sort, on the active backend.

    Returns:
        Positions that sort the values, identical to a stable argsort.
    """
    if xp is not np or values.dtype != np.float64 or values.size < 4096:
        return xp.argsort(values, kind="stable")
    probe = np.sort(values[:: values.size // 64])
    if np.count_nonzero(probe[1:] == probe[:-1]) > probe.size // 2:
        return np.argsort(values, kind="stable")

    order = np.argsort(values)
    ordered = values[order]
    # NaNs sort last and are tied with one another, although they compare unequal.
    is_new_value = (ordered[1:] != ordered[:-1]) & ~(np.isnan(ordered[1:]) & np.isnan(ordered[:-1]))
    if np.all(is_new_value):
        return order
    # Pack and sort only tied positions, rather than another full-size array.
    edges = np.flatnonzero(~is_new_value)
    positions = np.unique(np.concatenate((edges, edges + 1)))
    group_offsets = np.concatenate(([0], np.cumsum(is_new_value[positions[1:] - 1], dtype=np.int64)))
    group_offsets *= values.size
    order[positions] = np.sort(group_offsets + order[positions]) - group_offsets
    return order


def create_random_generator(seed: int) -> t.Any:
    """Create a seeded generator that produces arrays on the active backend.

    CuPy's newer ``Generator`` API does not yet expose every distribution used
    by PAL, whereas ``RandomState`` does. NumPy continues to use its modern
    ``Generator`` API on the CPU.

    Args:
        seed: Seed used to initialize reproducible random draws.

    Returns:
        A seeded NumPy Generator on CPU or CuPy RandomState on GPU.
    """
    if _USE_GPU:
        return xp.random.RandomState(seed)
    return np.random.default_rng(seed)


# export the numpy/cupy and scipy/cupyx special functions/modules for the current
# execution environment.
__all__ = [
    "asnumpy",
    "create_random_generator",
    "scalar_or_array",
    "stable_argsort",
    "to_backend",
    "xp",
    "special",
]
