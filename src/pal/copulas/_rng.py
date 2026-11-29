"""Random-generator adapters shared by the copula implementations."""

from __future__ import annotations

import typing as t

from .._maths import asnumpy
from .._maths import xp as np
from ..qmc import RandomizedQMCGenerator
from ..types import RandomGenerator


def _host_rng_arg(value: t.Any) -> t.Any:
    """Copy backend array arguments to the host for NumPy random methods.

    Args:
        value: Value to convert, compare or assign.
    """
    if isinstance(value, np.ndarray):
        return asnumpy(value)
    if isinstance(value, tuple):
        return tuple(_host_rng_arg(item) for item in value)
    if isinstance(value, list):
        return [_host_rng_arg(item) for item in value]
    return value


class _BackendGenerator:
    """Adapt NumPy's seeded Generator so samples immediately move to the backend."""

    def __init__(self, generator: t.Any) -> None:
        """Initialize the backend-aware random generator wrapper.

        Args:
            generator: Random generator whose methods are wrapped for backend compatibility.
        """
        self._generator = generator

    def __getattr__(self, name: str) -> t.Any:
        """Delegate generator operations to the wrapped random generator.

        Args:
            name: Name of the delegated random-generator operation.
        """
        # CuPy's RandomState follows NumPy's legacy ``randint`` spelling.
        # Present the modern Generator spelling used by PAL's copula code.
        if name == "integers" and not hasattr(self._generator, name):
            attribute = self._generator.randint
        else:
            attribute = getattr(self._generator, name)
        if not callable(attribute):
            return attribute

        def sample(*args: t.Any, **kwargs: t.Any) -> t.Any:
            """Draw samples using the wrapped generator and return them on the active backend.

            Args:
                *args: Positional arguments supplied by the caller or NumPy dispatch.
                **kwargs: Keyword arguments supplied by the caller or NumPy dispatch.
            """
            if type(self._generator).__module__.startswith("numpy"):
                args = tuple(_host_rng_arg(arg) for arg in args)
                kwargs = {key: _host_rng_arg(value) for key, value in kwargs.items()}
            return np.asarray(attribute(*args, **kwargs))

        return sample


def _backend_rng(generator: RandomGenerator | _BackendGenerator) -> RandomGenerator | _BackendGenerator:
    """Return a backend-producing random generator adapter.

    Args:
        generator: Random generator whose methods are wrapped for backend compatibility.
    """
    if isinstance(generator, (_BackendGenerator, RandomizedQMCGenerator)):
        return generator
    if type(generator).__module__.startswith(np.__name__):
        return generator
    return _BackendGenerator(generator)
