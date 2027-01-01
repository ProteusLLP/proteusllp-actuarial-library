"""Compile CuPy elementwise kernels with the host C++ compiler, for tests without a GPU.

The kernel source runs unchanged. Only the CUDA keywords and the constants it
takes from CuPy are defined here, so the arithmetic is tested but not CUDA's
mathematical library or compiler.
"""

from __future__ import annotations

import ctypes
import functools
import os
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np
import numpy.typing as npt

_PRELUDE = """
#include <cmath>
#include <cupy/math_constants.h>
using std::exp; using std::expm1; using std::fabs; using std::fma; using std::fmax; using std::fmin;
using std::log; using std::log1p; using std::sqrt;
#define __device__
#define __constant__ static const
"""
_CONSTANTS = '#define CUDART_INF HUGE_VAL\n#define CUDART_NAN std::nan("")\n'


def find_compiler() -> str | None:
    """Return the path of a C++ compiler, or None when the machine has none."""
    candidates = (os.environ.get("CXX"), "c++", "g++", "clang++")
    return next((path for name in candidates if name and (path := shutil.which(name))), None)


@functools.cache
def _compile(source: str) -> ctypes.CDLL:
    """Build and load a shared library exporting the function kernel."""
    compiler = find_compiler()
    if compiler is None:
        raise RuntimeError("Running kernels without a GPU needs a C++ compiler; set CXX to its path")
    directory = pathlib.Path(tempfile.mkdtemp(prefix="pal-kernel-"))
    try:
        (directory / "cupy").mkdir()
        (directory / "cupy" / "math_constants.h").write_text(_CONSTANTS)
        (directory / "kernel.cpp").write_text(source)
        # Contraction would make the results depend on the host's instruction set.
        options = ["-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC", f"-I{directory}"]
        command = [compiler, *options, str(directory / "kernel.cpp"), "-o", str(directory / "kernel.so")]
        subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603
        return ctypes.CDLL(str(directory / "kernel.so"))
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"The host compiler rejected the kernel:\n{error.stderr}") from error
    finally:
        shutil.rmtree(directory, ignore_errors=True)


class HostKernel:
    """Counterpart of cupy.ElementwiseKernel for float64 parameters and one float64 output."""

    def __init__(
        self, in_params: str, out_params: str, operation: str, name: str = "kernel", preamble: str = ""
    ) -> None:
        """Generate the loop around a kernel. It is compiled when first called."""
        self._inputs = [self._parameter(declaration) for declaration in in_params.split(",")]
        output = self._parameter(out_params)
        arguments = ", ".join(f"const double* _{name}" for name in self._inputs)
        loads = " ".join(f"const double {name} = _{name}[_i];" for name in self._inputs)
        self._source = (
            f"{_PRELUDE}{preamble}\n"
            f'extern "C" void kernel(long long _n, {arguments}, double* _{output}) {{\n'
            f"for (long long _i = 0; _i < _n; _i++) {{ {loads} double& {output} = _{output}[_i]; {operation} }}\n}}\n"
        )

    @staticmethod
    def _parameter(declaration: str) -> str:
        """Return the name from a declaration such as float64 x."""
        kind, name = declaration.split()
        if kind != "float64":
            raise TypeError(f"Unsupported kernel parameter type: {kind}")
        return name

    def __call__(self, *operands: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Evaluate the kernel over the broadcast operands, rejecting those that CuPy rejects."""
        if len(operands) != len(self._inputs):
            raise TypeError("Wrong number of arguments")
        if any(isinstance(operand, np.ndarray) and operand.dtype != np.float64 for operand in operands):
            raise TypeError("Type is mismatched")
        if not any(isinstance(operand, np.ndarray) for operand in operands):
            raise ValueError("Loop size is undecided")
        arrays = [np.ascontiguousarray(item) for item in np.broadcast_arrays(*(np.asarray(x, float) for x in operands))]
        shape = np.broadcast_shapes(*(np.shape(operand) for operand in operands))
        result = np.empty(shape)
        function = _compile(self._source).kernel
        function.restype = None
        function.argtypes = [ctypes.c_longlong] + [ctypes.c_void_p] * (len(arrays) + 1)
        function(result.size, *(array.ctypes.data for array in arrays), result.ctypes.data)
        return result
