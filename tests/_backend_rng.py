"""Replay PAL's active-backend random stream as host arrays for exact references."""

from __future__ import annotations

import functools
import typing as t

import numpy as np

from pal._maths import asnumpy, create_random_generator, to_backend


def _draw(method: t.Callable[..., t.Any], *args: t.Any, **kwargs: t.Any) -> np.ndarray:
    """Call a backend sampler with host parameters and copy its draws to the host."""
    args = tuple(to_backend(arg) if isinstance(arg, np.ndarray) else arg for arg in args)
    kwargs = {key: to_backend(value) if isinstance(value, np.ndarray) else value for key, value in kwargs.items()}
    return asnumpy(method(*args, **kwargs))


class HostReplay:
    """Seeded active-backend generator whose draws take and return host arrays.

    Seeding PAL with ``create_random_generator(seed)`` and replaying the same seed
    here reproduces PAL's draws exactly on NumPy and on CuPy, so stream-level
    reference checks also exercise GPU sampling.
    """

    def __init__(self, seed: int) -> None:
        """Create the backend generator to replay."""
        self._rng = create_random_generator(seed)

    def __getattr__(self, name: str) -> t.Callable[..., np.ndarray]:
        """Return the named sampler, converting parameters and draws."""
        return functools.partial(_draw, getattr(self._rng, name))
