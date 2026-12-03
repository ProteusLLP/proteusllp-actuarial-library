"""Store expensive independent CPU reference values for reuse on real GPU runners.

Ordinary local and CPU tests recompute references unless a cache path is set.
CI prepares a JSON file on the CPU on a cache miss; GPU tests read it strictly.
"""

import atexit
import functools
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import ParamSpec, TypeVar, cast

_P = ParamSpec("_P")
_T = TypeVar("_T")
_path_value = os.environ.get("PAL_REFERENCE_CACHE")
_PATH = Path(_path_value) if _path_value else None
_WRITE = os.environ.get("PAL_REFERENCE_CACHE_MODE") == "write"
_VALUES: dict[str, object] = {}

if _PATH is not None and _PATH.exists():
    _VALUES = json.loads(_PATH.read_text(encoding="utf-8"))


def _save() -> None:
    """Write CPU-generated reference values to the requested cache file."""
    if _PATH is not None and _WRITE:
        _PATH.parent.mkdir(parents=True, exist_ok=True)
        _PATH.write_text(json.dumps(_VALUES, sort_keys=True, allow_nan=False), encoding="utf-8")


if _WRITE:
    atexit.register(_save)


def reference_value(name: str, arguments: tuple[object, ...], calculate: Callable[[], _T]) -> _T:
    """Load a CPU reference, or calculate and record it in generation mode.

    Args:
        name: Stable identifier for the independent reference calculation.
        arguments: JSON-serialisable inputs, identifying the reference value.
        calculate: Callback returning a JSON-serialisable scalar or list.

    Returns:
        Independent reference value, with the type of the callback result.

    Raises:
        AssertionError: If a reference is missing in strict read mode.
    """
    if _PATH is None:
        return calculate()
    key = json.dumps((name, arguments), sort_keys=True, allow_nan=False)
    if key not in _VALUES:
        if not _WRITE:
            raise AssertionError(f"Missing CPU reference: {key}")
        _VALUES[key] = calculate()
    return cast(_T, _VALUES[key])


def stored_float_reference(function: Callable[_P, float]) -> Callable[_P, float]:
    """Wrap a deterministic scalar reference function with the optional CPU cache.

    Args:
        function: Independent scalar reference calculation with JSON-serialisable arguments.

    Returns:
        Wrapped function with the same signature.
    """

    @functools.wraps(function)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> float:
        return reference_value(
            f"{function.__module__}.{function.__name__}", (args, kwargs), lambda: float(function(*args, **kwargs))
        )

    return wrapped
