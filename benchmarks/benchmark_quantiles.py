"""Time the inverse incomplete beta and gamma functions behind PAL's quantiles.

With PAL_USE_GPU=1, PAL's kernels are compared with the CuPy functions that they
replace. On a CPU only PAL's SciPy path is timed. Compilation is excluded, and
differences from SciPy are reported on a sample of the same inputs.
Use: PAL_USE_GPU=1 python -m benchmarks.benchmark_quantiles --size 1000000
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy.special as scipy_special

from pal import _quantile_kernels
from pal._maths import asnumpy, special, xp

FUNCTIONS = ("betaincinv", "gammaincinv", "gammainccinv")
ACCURACY_SAMPLE = 10_000


def parameter_cases(size: int, seed: int = 20270101) -> dict[str, tuple[Any, Any]]:
    """Return two shape parameters per case, fixed or varying between simulations."""
    rng = np.random.default_rng(seed)

    def lognormal(mean: float, cv: float) -> np.ndarray:
        sigma = np.sqrt(np.log1p(cv * cv))
        return mean * np.exp(sigma * rng.standard_normal(size) - sigma**2 / 2)

    def log_uniform(low: float, high: float) -> np.ndarray:
        return np.exp(rng.uniform(np.log(low), np.log(high), size))

    return {
        "fixed (2, 5)": (2.0, 5.0),
        "fixed (0.5, 0.5)": (0.5, 0.5),
        "fixed (200, 300)": (200.0, 300.0),
        "stochastic, mean (2, 5), cv 20%": (lognormal(2, 0.2), lognormal(5, 0.2)),
        "stochastic, 0.1 to 1,000": (log_uniform(0.1, 1e3), log_uniform(0.1, 1e3)),
        "stochastic, 0.001 to 10,000,000": (log_uniform(1e-3, 1e7), log_uniform(1e-3, 1e7)),
    }


def _synchronise() -> None:
    if xp is not np:
        xp.cuda.Device().synchronize()


def median_milliseconds(function: Callable[..., Any], args: tuple[Any, ...], repeat: int) -> float:
    """Return the median elapsed time of repeated calls, after one that compiles the kernel."""
    function(*args)
    elapsed = []
    for _ in range(repeat):
        _synchronise()
        start = time.perf_counter()
        function(*args)
        _synchronise()
        elapsed.append(1000 * (time.perf_counter() - start))
    return statistics.median(elapsed)


def largest_difference(function: Callable[..., Any], name: str, args: tuple[Any, ...]) -> float:
    """Return the largest relative difference from SciPy over the first simulations."""
    sample = tuple(arg if isinstance(arg, float) else arg[:ACCURACY_SAMPLE] for arg in args)
    actual = asnumpy(function(*sample))
    expected = getattr(scipy_special, name)(*(arg if isinstance(arg, float) else asnumpy(arg) for arg in sample))
    # Results that underflow carry no relative accuracy.
    normal = np.abs(expected) > 1e-290
    return float(np.max(np.abs(actual[normal] / expected[normal] - 1)))


def run(size: int, repeat: int) -> list[dict[str, Any]]:
    """Time every function for every parameter case on the active backend."""
    probability = xp.asarray(np.random.default_rng(1).random(size))
    rows = []
    for case, shapes in parameter_cases(size).items():
        first, second = (shape if isinstance(shape, float) else xp.asarray(shape) for shape in shapes)
        for name in FUNCTIONS:
            args = (first, second, probability) if name == "betaincinv" else (first, probability)
            pal_function = getattr(_quantile_kernels, name)
            row: dict[str, Any] = {
                "function": name,
                "case": case,
                "pal_ms": median_milliseconds(pal_function, args, repeat),
                "pal_difference_from_scipy": largest_difference(pal_function, name, args),
            }
            if xp is not np:
                cupy_function = getattr(special, name)
                row["cupy_ms"] = median_milliseconds(cupy_function, args, repeat)
                row["cupy_difference_from_scipy"] = largest_difference(cupy_function, name, args)
                row["speedup"] = row["cupy_ms"] / row["pal_ms"]
            rows.append(row)
            comparison = f", CuPy {row['cupy_ms']:.3f} ms, {row['speedup']:.1f}x faster" if xp is not np else ""
            print(f"{name:13s} {case:33s} PAL {row['pal_ms']:.3f} ms{comparison}")
    return rows


def main() -> None:
    """Run the benchmark and write its results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1_000_000)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("pal-quantiles.json"))
    args = parser.parse_args()
    report = {
        "schema_version": 1,
        "backend": "cpu" if xp is np else "gpu",
        "size": args.size,
        "results": run(args.size, args.repeat),
    }
    if xp is not np:
        report["device"] = xp.cuda.runtime.getDeviceProperties(0)["name"].decode()
        report["cupy"] = xp.__version__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
