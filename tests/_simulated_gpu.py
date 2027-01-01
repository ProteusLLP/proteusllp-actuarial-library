"""Small, strict CPU simulation of selected CuPy contracts for PAL tests.

This is a test double, not a CUDA emulator. No NumPy fallback is provided for
unlisted operations. Extend the lists only after checking the CuPy API.
Run in a fresh interpreter with python -m tests._simulated_gpu.
"""

from __future__ import annotations

import functools
import os
import sys
import types
import typing as t

import numpy as np
import pytest
from numpy.lib.mixins import NDArrayOperatorsMixin
from scipy import special

# Metadata operations do not move device data.
_METADATA = {"shape", "ndim", "size", "issubdtype", "can_cast", "result_type", "finfo", "iinfo"}
_FUNCTIONS = set(
    """
    abs absolute add all allclose any arange argmax argmin argsort array_equal
    bincount broadcast_arrays broadcast_to ceil clip concatenate copy copyto
    count_nonzero cumprod cumsum divide empty empty_like equal exp expm1 floor full full_like
    sin cos hypot flip roll greater greater_equal isclose isfinite isinf isnan less less_equal log log1p
    logical_and logical_not logical_or max maximum mean min minimum multiply
    nan_to_num negative nonzero not_equal ones ones_like power prod repeat reshape
    round around searchsorted sign sort sqrt square squeeze stack std subtract
    logaddexp percentile quantile remainder float_power floor_divide partition nancumsum nancumprod gradient
    divmod modf reciprocal
    sum take take_along_axis transpose true_divide unique var where zeros zeros_like
    bitwise_and bitwise_or bitwise_xor left_shift right_shift invert
    diag diagonal eye moveaxis swapaxes matmul dot tril column_stack vstack
    angle atleast_1d digitize fix i0 imag interp iscomplex isin isneginf isposinf isreal
    polyval ravel real real_if_close sinc
    """.split()
)
_METHODS = {
    "astype",
    "copy",
    "flatten",
    "ravel",
    "reshape",
    "transpose",
    "swapaxes",
    "sum",
    "mean",
    "min",
    "max",
    "std",
    "var",
    "all",
    "any",
    "argmin",
    "argmax",
    "argsort",
    "sort",
    "cumsum",
    "nonzero",
    "clip",
    "repeat",
    "take",
    "dot",
    "searchsorted",
}
_SPECIAL = {
    "ndtr",
    "ndtri",
    "erf",
    "erfc",
    "erfcx",
    "erfinv",
    "erfcinv",
    "gammainc",
    "gammaincc",
    "gammaincinv",
    "gammainccinv",
    "gammaln",
    "gamma",
    "betainc",
    "betaincinv",
    "betaln",
    "digamma",
    "log_ndtr",
    "expit",
    "logit",
    "xlogy",
    "xlog1py",
    "stdtr",
    "stdtrit",
}
_RNG = {
    "uniform",
    "normal",
    "standard_normal",
    "gamma",
    "beta",
    "exponential",
    "poisson",
    "binomial",
    "negative_binomial",
    "standard_t",
    "chisquare",
    "randint",
    "random_sample",
    "random",
    "permutation",
    "lognormal",
    "multivariate_normal",
    "choice",
    "noncentral_chisquare",
    "hypergeometric",
    "multinomial",
    "dirichlet",
    "logseries",
}
_TRANSFERS: list[int] = []


def _unwrap(value: t.Any, *, allow_host: bool = False) -> t.Any:
    """Unwrap simulated arrays only inside a backend operation."""
    if isinstance(value, DeviceArray):
        return value._data
    if isinstance(value, np.ndarray) and not allow_host:
        raise TypeError("Mixed host/device arrays: transfer with cupy.asarray first")
    if isinstance(value, tuple):
        return tuple(_unwrap(item, allow_host=allow_host) for item in value)
    if isinstance(value, list):
        return [_unwrap(item, allow_host=allow_host) for item in value]
    if isinstance(value, dict):
        return {key: _unwrap(item, allow_host=allow_host) for key, item in value.items()}
    return value


def _wrap(value: t.Any) -> t.Any:
    """Wrap array and NumPy scalar results without leaking their host storage."""
    if isinstance(value, (np.ndarray, np.generic)):
        return DeviceArray(value)
    if isinstance(value, tuple):
        return tuple(_wrap(item) for item in value)
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def _call(function: t.Callable[..., t.Any], *args: t.Any, **kwargs: t.Any) -> t.Any:
    """Evaluate a supported device operation on its hidden CPU storage."""
    if function is np.where and not isinstance(args[0], DeviceArray):
        # CuPy calls condition.astype, which a Python bool does not have.
        raise AttributeError("CuPy where requires a device-array condition")
    result = function(*_unwrap(args), **_unwrap(kwargs))
    if isinstance(result, (bool, int, float, complex)):
        return DeviceArray(np.asarray(result))
    return _wrap(result)


class DeviceArray(NDArrayOperatorsMixin):
    """Distinct device array with no implicit NumPy conversion."""

    __array_priority__ = 100

    def __init__(self, value: t.Any) -> None:
        """Store numeric values without exposing an array protocol."""
        self._data = np.asarray(value)
        if self._data.dtype.kind not in "biufc":
            raise TypeError("Simulated GPU supports numeric and boolean dtypes only")

    def __array__(self, dtype: t.Any = None, copy: bool | None = None) -> t.NoReturn:
        raise TypeError("Implicit conversion to a NumPy array is not allowed; use asnumpy")

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *args: t.Any, **kwargs: t.Any) -> t.Any:
        # Let PAL wrappers handle their own dispatch, rather than unwrapping them.
        if any(
            hasattr(arg, "__array_ufunc__") and not isinstance(arg, (DeviceArray, np.ndarray, np.generic))
            for arg in args
        ):
            return NotImplemented
        if ufunc.__name__ not in _FUNCTIONS or getattr(np, ufunc.__name__, None) is not ufunc:
            return NotImplemented
        if method == "reduce" and "where" in kwargs:
            raise TypeError("CuPy ufunc.reduce does not support where")
        return _call(getattr(ufunc, method), *args, **kwargs)

    def __array_function__(self, func: t.Any, types_: tuple[type, ...], args: tuple, kwargs: dict) -> t.Any:
        if not all(issubclass(cls, (DeviceArray, np.ndarray)) for cls in types_):
            return NotImplemented
        if func.__name__ in _METADATA:
            return func(*_unwrap(args, allow_host=True), **_unwrap(kwargs, allow_host=True))
        if func.__name__ not in _FUNCTIONS or getattr(np, func.__name__, None) is not func:
            return NotImplemented
        return _call(func, *args, **kwargs)

    def __getattr__(self, name: str) -> t.Any:
        if name in {"shape", "ndim", "size", "dtype", "nbytes", "strides"}:
            return getattr(self._data, name)
        if name == "T":
            return _wrap(self._data.T)
        if name in _METHODS:
            return functools.partial(_call, getattr(self._data, name))
        raise AttributeError(f"Unimplemented simulated device array attribute: {name}")

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, index: t.Any) -> t.Any:
        return _wrap(self._data[_unwrap(index)])

    def __setitem__(self, index: t.Any, value: t.Any) -> None:
        self._data[_unwrap(index)] = _unwrap(value)

    def __bool__(self) -> bool:
        return bool(self._data)

    def __int__(self) -> int:
        return int(self._data)

    def __index__(self) -> int:
        return self._data.__index__()

    def __float__(self) -> float:
        return float(self._data)

    def item(self, *args: t.Any) -> t.Any:
        """Extract a scalar, as CuPy permits."""
        return self._data.item(*args)

    def get(self) -> np.ndarray:
        """Perform a tracked device-to-host array copy."""
        _TRANSFERS.append(self._data.nbytes)
        return self._data.copy()

    def tolist(self) -> list:
        """Perform an explicit host transfer to a Python list."""
        return self.get().tolist()


class RandomState:
    """Subset of the CuPy legacy random-generator interface."""

    __module__ = "cupy.random"

    def __init__(self, seed: int) -> None:
        """Seed the CPU random generator used by this test double."""
        self._rng = np.random.RandomState(seed)

    def __getattr__(self, name: str) -> t.Any:
        if name not in _RNG:
            raise AttributeError(f"Unimplemented simulated CuPy RNG method: {name}")
        return functools.partial(_call, getattr(self._rng, name))


def _asarray(value: t.Any, dtype: t.Any = None, order: str | None = None) -> DeviceArray:
    """Transfer host data to the simulated device or reuse an existing array."""
    if isinstance(value, DeviceArray) and dtype is None and order is None:
        return value
    raw = np.asarray(_unwrap(value, allow_host=True), dtype=dtype, order=order)
    return DeviceArray(raw if isinstance(value, DeviceArray) else raw.copy())


def _asnumpy(value: t.Any) -> np.ndarray:
    """Copy a simulated device array to independent host storage."""
    return value.get() if isinstance(value, DeviceArray) else np.asarray(value)


def install() -> types.ModuleType:
    """Install test-only CuPy modules before importing PAL."""
    if "pal" in sys.modules or "cupy" in sys.modules:
        raise RuntimeError("Install the simulator in a fresh Python process")
    os.environ["PAL_USE_GPU"] = "1"
    cupy = types.ModuleType("cupy")
    cupy.__path__ = []
    cupy.ndarray = DeviceArray
    cupy.asarray = _asarray
    cupy.asnumpy = _asnumpy
    cupy.array = lambda value, **kwargs: DeviceArray(np.array(_unwrap(value, allow_host=True), **kwargs))
    for name in (
        "number",
        "integer",
        "floating",
        "bool_",
        "dtype",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
        "inf",
        "nan",
        "pi",
        "newaxis",
        "ufunc",
        "generic",
    ):
        setattr(cupy, name, getattr(np, name))
    for name in _METADATA:
        setattr(cupy, name, getattr(np, name))
    for name in _FUNCTIONS:
        setattr(cupy, name, functools.partial(_call, getattr(np, name)))
    random = types.ModuleType("cupy.random")
    random.RandomState = RandomState
    random.Generator = np.random.Generator  # type alias only; PAL uses RandomState
    cupy.random = random
    cupy.linalg = types.ModuleType("cupy.linalg")
    for name in ("cholesky", "eigh", "eigvalsh", "inv", "lstsq", "norm", "solve", "slogdet"):
        setattr(cupy.linalg, name, functools.partial(_call, getattr(np.linalg, name)))
    cupy.linalg.LinAlgError = np.linalg.LinAlgError
    cupyx = types.ModuleType("cupyx")
    cupyx.__path__ = []
    cupyx.scipy = types.ModuleType("cupyx.scipy")
    cupyx.scipy.__path__ = []
    cupyx.scipy.special = types.ModuleType("cupyx.scipy.special")
    for name in _SPECIAL:
        setattr(cupyx.scipy.special, name, functools.partial(_call, getattr(special, name)))
    sys.modules.update(
        {
            "cupy": cupy,
            "cupy.random": random,
            "cupy.linalg": cupy.linalg,
            "cupyx": cupyx,
            "cupyx.scipy": cupyx.scipy,
            "cupyx.scipy.special": cupyx.scipy.special,
        }
    )
    return cupy


def main() -> int:
    """Run selected backend regression tests in an isolated interpreter."""
    install()
    return pytest.main(
        [
            "-q",
            "tests/simulated_gpu_checks.py",
            "tests/test_backend_dispatch.py",
            "tests/test_inverse_gaussian_cdf_stability.py",
            "tests/test_catastrophe_example_replication.py",
            "tests/test_container_singleton_order.py",
            "tests/test_variable_io.py::test_nested_singleton_constants_are_independent_of_group_order",
            "tests/test_variable_io.py::test_nested_one_scenario_claims_require_matching_axes",
            "tests/test_variable_io.py::test_single_scenario_import_preserves_coupling",
            "tests/test_variable_io.py::test_nonzero_singleton_simulation_id_is_rejected",
            "tests/test_variable_io.py::test_singleton_constants_still_require_matching_simulated_ids",
            "tests/test_generalized_dirichlet_tail_density.py",
            "tests/test_masked_ufunc_evaluation.py",
            "tests/test_numpy_coupling_edge_cases.py",
            "tests/test_numpy_unusual_paths.py",
            "tests/test_copula_dependence_measures.py::test_bivariate_gaussian_cdf_keeps_relative_accuracy_in_the_joint_lower_tail",
            "tests/test_copula_dependence_measures.py::test_cdf_is_a_copula[gaussian]",
            "tests/test_copula_dependence_measures.py::test_cdf_is_a_copula[gaussian_negative]",
            "tests/test_copula_dependence_measures.py::test_blomqvist_beta_is_four_c_half_half_minus_one[gaussian]",
            "tests/test_copula_dependence_measures.py::test_blomqvist_beta_is_four_c_half_half_minus_one[gaussian_negative]",
            "tests/test_copula_dependence_measures.py::test_blomqvist_beta_is_four_c_half_half_minus_one[plackett]",
            "tests/test_copula_dependence_measures.py::test_blomqvist_beta_is_four_c_half_half_minus_one[plackett_negative]",
            "tests/test_copula_dependence_measures.py::test_pair_copula_cdf_differentiates_to_the_conditional_distribution[gaussian-0]",
            "tests/test_copula_dependence_measures.py::test_pair_copula_cdf_differentiates_to_the_conditional_distribution[gaussian-90]",
            "tests/test_copula_dependence_measures.py::test_pair_copula_cdf_differentiates_to_the_conditional_distribution[gaussian-180]",
            "tests/test_copula_dependence_measures.py::test_pair_copula_cdf_differentiates_to_the_conditional_distribution[gaussian-270]",
            "tests/test_copula_dependence_measures.py::test_rotated_pair_copula_cdf_follows_the_documented_identities[gaussian]",
            "tests/test_count_quantile_constants.py",
            "tests/test_plackett_sampling_extremes.py",
            "tests/test_reciprocal_and_log_gamma_sampling.py::test_fixed_parameters_sample_on_the_generators_backend",
            "tests/test_reciprocal_and_log_gamma_sampling.py::test_stochastic_parameters_stay_aligned_and_coupled",
            "tests/test_reciprocal_and_log_gamma_sampling.py::test_direct_gamma_samplers_keep_zero_shape_scenarios_nan",
            "tests/test_reciprocal_and_log_gamma_sampling.py::test_log_gamma_zero_mc_scale_remains_nan",
            "tests/test_reciprocal_and_log_gamma_sampling.py::test_compound_mean_matches_theory",
            "tests/test_mm1_cdf_extremes.py",
            "tests/test_event_array_function_dispatch.py",
            "tests/test_correlation_anderson.py",
            "tests/test_correlation_higham_strabic.py",
            "tests/test_correlation_gpu.py",
            "tests/test_frequency_severity_invariants.py",
            "tests/test_model_selection_constants.py",
            "tests/test_nested_upsample.py",
            "tests/test_stochastic_chain_invariants.py",
            "tests/test_dimension_cumulative_coupling.py",
            "tests/test_stochastic_review_regressions.py",
            "tests/test_odp_example_moments.py",
            "tests/test_spectral_risk_measures.py",
            "tests/test_exponential_risk_extremes.py",
            "tests/test_uncertainty_likelihoods.py::test_fitted_likelihood_covariance_and_parameter_coupling",
            "tests/test_uncertainty_likelihoods.py::test_mbbefd_fitted_likelihood_and_joint_uncertainty",
            # Sampling through create_random_generator, including stochastic parameters.
            "tests/test_distribution_parameter_chains.py",
            "tests/test_frequency_severity_preflight.py",
            "tests/test_stochastic_parameter_lifetimes.py",
            "tests/test_coupling_contract.py::test_distribution_chains_preserve_all_ancestors",
            "tests/test_coupling_contract.py::test_mixture_prevalidates_all_stochastic_parameter_axes_before_rng_use",
            "tests/test_stochastic_axis_validation.py::test_distribution_generate_checks_parameter_length_before_rng_use",
            "tests/test_geometric.py::test_geometric_generation[False]",
            "tests/test_nonnumeric_stochastic.py::test_categorical_distribution_and_frequency_severity_model",
            "tests/test_nonnumeric_stochastic.py::test_uniform_dates_are_inclusive_and_have_exact_cdf",
            "tests/test_fitting_uncertainty.py::test_lognormal_information_and_coupled_predictive_simulation",
            "tests/test_fitting_uncertainty.py::test_gamma_joint_uncertainty_preserves_parameter_correlation",
            "tests/test_fitting_uncertainty.py::test_censored_and_truncated_gpd_uses_full_likelihood_and_fixed_location",
            "tests/test_fitting_uncertainty.py::test_known_scale_pareto_information_matches_analytic_value",
            "tests/test_fitting_uncertainty.py::test_fit_populates_uncertainty_when_requested",
            "tests/test_fitting_uncertainty.py::test_regular_families_support_uncertainty",
            "tests/test_fitting_uncertainty.py::test_negative_binomial_size_and_probability_have_joint_uncertainty_and_coupling",
            "tests/test_fitting_uncertainty.py::test_gpd_joint_draws_remain_within_support_without_independent_clipping",
            "tests/test_fitting_uncertainty.py::test_gev_joint_shape_scale_location_and_support_remain_feasible",
            "tests/test_model_averaging.py::test_aicc_fitting_matches_information_criterion_weights",
            "tests/test_model_averaging.py::test_joint_parameter_uncertainty_and_persistent_model_choice",
            "tests/test_model_averaging.py::test_compound_generation_uses_standard_parameter_expansion",
            "tests/test_normal_fit_units.py::test_normal_information_and_coupling_respect_units",
            "tests/test_student_fit_units.py::test_student_information_and_simulation_coupling_respect_units",
            "tests/test_vine_copulas.py::test_mixed_vine_preserves_margins_and_apply_coupling",
            "tests/test_vine_copulas.py::test_independent_vine_uses_one_coordinate_per_margin",
            "tests/test_vine_copulas.py::test_extended_families_in_higher_trees",
            "tests/test_vine_copulas.py::test_compact_and_regular_vine_equivalence",
            "tests/test_vine_copulas.py::test_compact_truncated_vine",
            "tests/test_vine_copulas.py::test_regular_vine_rotations_keep_edge_orientation",
            "tests/test_extreme_value_small_products.py",
            "tests/test_extreme_value_probability.py",
            "tests/test_clayton_near_independence.py",
            "tests/test_coupling_copies.py",
            "tests/test_copula_preflight.py",
            "tests/test_coupling_group_updates.py",
            "tests/test_event_evaluation.py",
            "tests/test_permutation_contract.py",
            "tests/test_tied_ranks.py",
            "tests/test_elementwise_functions.py",
            "tests/test_copula_ties.py::test_row_order_of_a_table_does_not_create_dependence",
            "tests/test_copula_ties.py::test_constant_variable_passes_no_dependence_to_its_group",
            "tests/test_copula_ties.py::test_random_ties_do_not_change_the_ranking_of_distinct_values",
            "tests/test_copula_ties.py::test_events_follow_their_tied_aggregate",
            "tests/test_copula_ties.py::test_tie_order_is_reproducible_with_the_random_seed",
            "tests/test_copula_ties.py::test_variables_without_ties_draw_no_random_numbers",
            "tests/test_scenario_selection_coupling.py",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
