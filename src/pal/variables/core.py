"""Multi-dimensional stochastic variables for actuarial modeling.

This module provides the ProteusVariable class, which represents multi-dimensional
stochastic variables commonly used in actuarial and risk modeling. A ProteusVariable
can contain different types of stochastic objects across multiple dimensions,
enabling complex risk factor modeling.

Key features:
- Multi-dimensional stochastic variables with named dimensions
- Support for various stochastic types (StochasticScalar, FreqSevSims, etc.)
- Mathematical operations across dimensions and simulations
- Correlation analysis and upsampling capabilities
- Export functionality for analysis and reporting

NOTE: CSV, Parquet and DataFrame round-trips support nested value hierarchies.
      Legacy from_dict and from_series are still limited; see issue #170 for
      further serialization work.

The ProteusVariable is designed for actuarial applications such as:
- Multi-factor risk modeling (e.g., frequency, severity, inflation)
- Portfolio-level aggregation across risk dimensions
- Scenario analysis with correlated risk factors
- Capital modeling with interdependent variables

Example:
    >>> from pal.stochastic_scalar import StochasticScalar
    >>> from pal.frequency_severity import FreqSevSims
    >>>
    >>> # Create a multi-dimensional risk variable
    >>> risk_var = ProteusVariable(
    ...     dim_name="insurance_risk",
    ...     values={
    ...         "frequency": StochasticScalar([10, 12, 8, 15]),
    ...         "severity": StochasticScalar([5000, 6000, 4500, 7000]),
    ...         "expense_ratio": StochasticScalar([0.3, 0.32, 0.28, 0.35])
    ...     }
    ... )
    >>> total_cost = (
    ...     risk_var["frequency"]
    ...     * risk_var["severity"]
    ...     * (1 + risk_var["expense_ratio"])
    ... )
"""

# standard library imports
from __future__ import annotations

import typing as t
from numbers import Number

# third-party imports
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.stats

from .. import maths as pnp
from .._array_functions import (
    acts_across_columns,
    flatten,
    is_elementwise,
    require_known_order,
    require_operand,
    split_output,
)

# local imports
from .._compat import Self
from .._maths import asnumpy, scalar_or_array, xp
from .._value_arrays import whole_positions
from ..couplings import (
    ProteusStochasticVariable,
    _is_scalar_constant,
    couple_stochastic_results,
    validate_stochastic_axes,
)
from ..frequency_severity import FreqSevSims
from ..stochastic_scalar import StochasticScalar
from ..types import VectorLike
from ._common import T
from .plotting import _PlottingMixin
from .tabular import _TabularMixin


def _format_number(val: int | float) -> str:
    """Format a numerical value for display.

    Args:
        val: Value to format or assign.

    Returns:
        Formatted string with magnitude-dependent precision.
    """
    if isinstance(val, int) or abs(val) >= 100:
        return f"{val:,.0f}"
    if abs(val) >= 1:
        return f"{val:,.4f}"
    return f"{val:.6g}"


def _resample_freqsev(value: FreqSevSims, indices: StochasticScalar) -> FreqSevSims:
    """Select complete frequency-severity simulations using positional indices.

    Args:
        value: Value to convert, compare or assign.
        indices: Selected simulation positions.

    Returns:
        Frequency-severity object containing the claims of the selected simulations.
    """
    source_counts = xp.bincount(value.sim_index, minlength=value.n_sims)
    source_starts = xp.cumsum(source_counts) - source_counts

    target_indices = whole_positions(indices.values)
    # A copula can relabel events without placing them back in simulation order.
    source_order = xp.argsort(value.sim_index, kind="stable")
    target_counts = source_counts[target_indices]
    target_starts = source_starts[target_indices]

    new_sim_index = xp.repeat(xp.arange(indices.n_sims, dtype=int), target_counts)
    target_event_starts = xp.cumsum(target_counts) - target_counts
    within_target_offsets = xp.arange(new_sim_index.size, dtype=int) - xp.repeat(target_event_starts, target_counts)
    source_positions = source_order[xp.repeat(target_starts, target_counts) + within_target_offsets]

    result = FreqSevSims(
        sim_index=new_sim_index,
        values=value.values[asnumpy(source_positions) if isinstance(value.values, np.ndarray) else source_positions],
        n_sims=indices.n_sims,
    )
    couple_stochastic_results((result,), (indices,))
    return result


class ProteusVariable(_PlottingMixin[T], _TabularMixin, t.Generic[T]):
    """A generic, homogeneous container for multivariate variables in simulations.

        ProteusVariable is a hierarchical structure that holds multiple variables of
        the same type (homogeneous container). Each instance must contain either all
        scalars, all vectors (like StochasticScalar), or all nested ProteusVariable
        instances.

    Attributes:
        dim_name: Name of the outer dimension of the variable.
        dimensions: Ordered keys identifying the entries of the variable.
        n_sims: Number of simulations represented by the object.
        values: Stored values in simulation or dimension order.


    Notes:
                - All values in a single instance must be the same type.
                - Nested ProteusVariable instances enable hierarchical structures.
                - Prefer NumPy/SciPy functions for statistics, e.g. ``np.mean(var)``.

    Examples:
        >>> # Homogeneous scalar container
        >>> scalar_risks = ProteusVariable(
        ...     dim_name="risk_amounts",
        ...     values={"fire": 100000, "flood": 200000}  # All int
        ... )

        >>> # Homogeneous vector container
        >>> vector_risks = ProteusVariable(
        ...     dim_name="stochastic_losses",
        ...     values={
        ...         "fire": StochasticScalar([100, 200, 300]),
        ...         "flood": StochasticScalar([150, 250, 350])
        ...     }  # All StochasticScalar
        ... )

        >>> # Homogeneous nested container
        >>> nested_risks = ProteusVariable(
        ...     dim_name="regions",
        ...     values={
        ...         "north": scalar_risks,
        ...         "south": scalar_risks
        ...     }  # All ProteusVariable instances
        ... )

        >>> # INVALID - mixing types not allowed
        >>> # mixed = ProteusVariable(values={"a": 100, "b": StochasticScalar([1])})
        >>> # This would violate homogeneity and cause type errors

    Statistical operations should be performed using NumPy and SciPy functions
    directly on ProteusVariable instances. For example::

        np.percentile(variable, p)
        np.mean(variable)
        pal.stats.tvar(variable, p)
    """

    dim_name: str
    values: dict[str, T]
    dimensions: list[str]

    def __init__(
        self,
        dim_name: str,
        values: dict[str, T],
    ):
        """Initialize a ProteusVariable.

        Args:
            dim_name: Name of the dimension.
            values: A dict containing variables that must
                support PAL variable operations.

        Raises:
            TypeError: If values is not a mapping.
            ValueError: If dimension names repeat within the hierarchy or stochastic
                simulation counts do not match.
        """
        self.dim_name: str = dim_name
        # The mapping mutability contract is tracked in
        # https://github.com/ProteusLLP/proteusllp-actuarial-library/issues/20.
        self.values = values
        self.dimensions = [dim_name]
        self._dimension_set = set(self.dimensions)
        # Ensure that values is a mapping type
        if not isinstance(values, dict):  # type: ignore[redundant-expr]
            raise TypeError(f"Expected a mapping (dict-like) for 'values', got {type(values).__name__}")
        self.n_sims = None
        has_constant = False
        for value in values.values():
            if isinstance(value, ProteusVariable):
                if self.dim_name in value._dimension_set:
                    raise ValueError("Duplicate dimension names in ProteusVariable hierarchy.")
                for dimension in value.dimensions:
                    if dimension not in self._dimension_set:
                        self._dimension_set.add(dimension)
                        self.dimensions.append(dimension)
                if value.n_sims == 1:
                    # A one-scenario child can contain a claim set or just scalar constants.
                    pending: list[object] = [value]
                    while pending:
                        entry = pending.pop()
                        if isinstance(entry, ProteusVariable):
                            if entry.n_sims != 1:
                                break
                            pending.extend(reversed(entry.values.values()))
                        elif isinstance(entry, ProteusStochasticVariable) and not _is_scalar_constant(entry):
                            break
                    else:
                        has_constant = True
                        continue
            elif not isinstance(value, ProteusStochasticVariable) or _is_scalar_constant(value):
                has_constant = True
                continue

            if self.n_sims not in (None, value.n_sims):
                raise ValueError("Number of simulations do not match.")
            self.n_sims = value.n_sims

        if self.n_sims is None and has_constant:
            self.n_sims = 1

    def __len__(self) -> int:
        """Return the number of elements in the variable.

        Returns:
            Number of top-level dimension entries.
        """
        return len(self.values)

    def __array__(self, dtype: t.Any = None, copy: bool | None = None) -> npt.NDArray[t.Any]:
        """Convert ProteusVariable to numpy array for basic operations.

        This method enables ProteusVariable to work with numpy functions like
        np.sum(), making it VectorLike protocol compliant. Current implementation
        provides basic functionality by concatenating all values into a 1D array.

        NOTE: This is a simplified implementation. Complex nested container
              scenarios and multi-dimensional operations need architectural
              decisions about data representation and operation semantics.
              See: https://github.com/ProteusLLP/proteusllp-actuarial-library/issues/23

        Args:
            dtype: Optional data type for the resulting array.
            copy: Whether NumPy requires a copy of the resulting host array.

        Returns:
            A numpy array created by concatenating all values.

        Raises:
            NotImplementedError: For mismatched simulation lengths or other
                               complex scenarios requiring architectural decisions.
        """
        # For basic 1D operations like np.sum(), concatenate all values
        arrays = [np.asarray(value) for value in self.values.values()]

        # If we have any scalars (0D arrays), convert them to 1D arrays with single
        # element
        processed_arrays: list[npt.NDArray[t.Any]] = []
        for arr in arrays:
            if arr.ndim == 0:
                # Convert scalar to 1D array with single element
                processed_arrays.append(np.array([arr.item()]))
            else:
                processed_arrays.append(arr)

        # Now check if all 1D arrays have the same length (simulation dimension)
        lengths = [len(arr) for arr in processed_arrays]
        if len(set(lengths)) > 1:
            raise NotImplementedError(
                "Array conversion not supported for ProteusVariable with "
                "mismatched simulation lengths. Use .upsample() first."
            )

        # Concatenate arrays - this creates a 1D array suitable for np.sum()
        result = np.concatenate(processed_arrays)

        if dtype is not None:
            result = result.astype(dtype)

        if copy is True:
            return result.copy()

        return result

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs: t.Any, **kwargs: t.Any) -> ProteusVariable[T]:
        """Handle numpy universal functions applied to ProteusVariable objects.

        This method enables ProteusVariable objects to work with numpy ufuncs by
        recursively applying the ufunc to the hierarchical structure of values.

        Args:
            ufunc: The numpy universal function to apply.
            method: The method name (only "__call__" is supported).
            *inputs: Input arguments to the ufunc.
            **kwargs: Keyword arguments to pass to the ufunc.

        Returns:
            A new ProteusVariable with the ufunc applied to its values.

        Raises:
            NotImplementedError: If method is not "__call__".
            TypeError: If ``out`` is supplied, as every entry would be written to the same
                destination, or ``where`` is a ProteusVariable.
        """
        if method != "__call__":
            raise NotImplementedError(f"Method {method} not implemented for ProteusVariable.")
        if any(destination is not None for destination in kwargs.get("out", ())):
            raise TypeError(f"np.{ufunc.__name__} does not support out= for a ProteusVariable")
        if isinstance(kwargs.get("where"), ProteusVariable):
            raise TypeError(f"np.{ufunc.__name__} does not support a ProteusVariable as where=; use np.where")

        def recursive_apply(*items: t.Any, **kwargs: t.Any) -> t.Any:
            """Apply the NumPy operation recursively to matching variable entries.

            Args:
                *items: Named dimension entries used to construct the variable.
                **kwargs: Keyword arguments supplied by the caller or NumPy dispatch.

            Returns:
                Recursively constructed variable containing the ufunc results, or the
                result of applying the ufunc to leaf operands.

            Raises:
                TypeError: If no compatible variable is present or dimension structures
                    cannot be aligned.
            """
            # If none of the items is a ProteusVariable (i.e. a container), then
            # assume they are leaf nodes (e.g., numbers or stochastic types) and
            # simply call ufunc.
            if not any(isinstance(item, ProteusVariable) for item in items):
                # For stochastic types that implement __array_ufunc__, this call will
                # automatically delegate to their own __array_ufunc__.
                return ufunc(*items, **kwargs)

            # Otherwise, at least one of the items is a container.
            # We assume that the container structure is consistent across items.

            first_container = items[[i for i, item in enumerate(items) if isinstance(item, ProteusVariable)][0]]

            # if the first container is a ProteusVariable, we can assume that
            # all other items are also ProteusVariables or compatible types.
            if not isinstance(first_container, ProteusVariable):
                raise TypeError(f"No {type(self).__name__} found in inputs, cannot apply ufunc.")

            # Process dictionary containers.
            if isinstance(
                first_container.values,  # type: ignore[reportUnknownMemberType]
                dict,
            ):
                new_data: dict[str, t.Any] = {}
                # Iterate over each key in the container.
                # Type ignore: Runtime type narrowing - we're intentionally checking
                # types at runtime to handle heterogeneous inputs from numpy ufuncs
                for key in first_container.values:  # type: ignore[reportUnknownMemberType]  # noqa: E501
                    new_items: list[t.Any] = []
                    for item in items:
                        # Assumes that data types are homogeneous across nodes ie. if
                        # the parent ProteusVariable contains dicts, then children
                        # should also contain dicts.
                        if isinstance(item, ProteusVariable):
                            # Type ignore: Runtime type checking for structural
                            # validation. We need to verify dict structure at runtime
                            # for ufunc recursion
                            vals = item.values  # type: ignore[reportUnknownMemberType]
                            if not isinstance(vals, dict):  # type: ignore[redundant-expr]
                                raise TypeError(
                                    f"Expected dict values in {type(self).__name__}, but got {type(vals).__name__}."  # type: ignore[reportArgumentType]  # noqa: E501
                                )
                            new_items.append(vals[key])
                        else:
                            new_items.append(item)
                    new_data[key] = recursive_apply(*new_items, **kwargs)
                # Return ProteusVariable without type parameter: The type is determined
                # at runtime through recursive_apply, not statically knowable
                return ProteusVariable(first_container.dim_name, new_data)

            # In case data is not a dict, try applying ufunc directly.
            # Type ignore: Return type depends on runtime ufunc behavior and value
            # types, not statically determinable in this dynamic dispatch context
            return ufunc(first_container.values, **kwargs)  # type: ignore[return-value]

        # Type ignore: recursive_apply's return type is determined at runtime based on
        # the actual ufunc and input types - this method handles arbitrary numpy
        # operations with dynamic type resolution
        return recursive_apply(*inputs, **kwargs)  # type: ignore[return-value]

    def __array_function__(
        self,
        func: t.Any,
        _: tuple[t.Any, ...],
        args: tuple[t.Any, ...],
        kwargs: dict[str, t.Any],
    ) -> t.Any:
        """Handle numpy array functions applied to ProteusVariable objects.

        This method enables ProteusVariable objects to work with numpy array functions
        by extracting the underlying values, applying the function, and reconstructing
        the ProteusVariable with the result.

        Elementwise functions, such as np.clip and np.interp, are applied to each
        entry separately and keep its coupling, as arithmetic does.

        Special handling for mean(): Returns a ProteusVariable where each key's value
        is replaced by its mean, preserving the original structure.

        Args:
            func: The numpy array function to apply.
            _: Tuple of types involved in the operation (unused).
            args: Positional arguments to the function.
            kwargs: Keyword arguments to pass to the function.

        Returns:
            Function result, either a variable preserving its dimension structure or
            a scalar or array according to the requested operation.

        Raises:
            NotImplementedError: If the array function is not supported, or PAL cannot
                tell which simulation or entry each value belongs to.
            TypeError: If an output destination is supplied to an elementwise function, or
                a second ProteusVariable is supplied by keyword to any other function.
            ValueError: If the result does not have one column for each entry.
        """
        # Special handling for mean() to preserve ProteusVariable structure
        operands = (*args, *kwargs.values())
        if func.__name__ == "mean" and len(operands) == 1 and operands[0] is self:
            mean_values: dict[str, T] = {}
            for key, value in self.values.items():
                # Use pnp.mean() for all values to ensure consistent behavior
                # across all PAL types (StochasticScalar, FreqSevSims, etc.)
                mean_values[key] = pnp.mean(value)

            return ProteusVariable(dim_name=self.dim_name, values=mean_values)

        if is_elementwise(func, args, kwargs):
            args, kwargs, output = split_output(func, args, kwargs)
            if output is not None:
                raise TypeError(f"np.{func.__name__} does not support out= for a ProteusVariable")
            return self._apply_to_entries(func, args, kwargs)

        require_operand(func, self, operands)
        if any(isinstance(value, ProteusVariable) and value is not self for value in kwargs.values()):
            raise TypeError(f"np.{func.__name__} does not support a second ProteusVariable as a keyword argument")
        # For the ProteusVariable itself, stack its dictionary values as columns
        columns = xp.column_stack(
            [
                value.values if isinstance(value, ProteusStochasticVariable) else xp.atleast_1d(xp.asarray(value))
                for value in self.values.values()
            ]
        )
        parsed_args = [columns if arg is self else arg for arg in args]
        kwargs = {name: columns if value is self else value for name, value in kwargs.items()}

        if "axis" in kwargs:
            # Nothing to do here as the axis is already specified.
            pass
        else:
            if func.__name__ in ["cumsum", "cumprod", "diff"]:
                # For functions that need axis specification, add axis=1 to kwargs
                kwargs["axis"] = 1
            elif func.__name__ in ["sum", "mean", "std", "var"]:
                # For reduction operations, check the type of values to determine axis
                # behavior...
                first_value = next(iter(self.values.values())) if self.values else None

                # Check if we have vector-like values (StochasticScalar, FreqSevSims,
                # etc.)
                if first_value is not None and isinstance(first_value, VectorLike):
                    # Vector-like values: use axis=1 to sum across dimensions (row-wise)
                    # This preserves simulation structure for StochasticScalar objects
                    kwargs["axis"] = 1

                # In case this if doesn't match, for scalar values, use default (no
                # axis) which will return a scalar result.
            else:
                # In all other cases, do not specify axis and let numpy decide
                pass

        temp = func(*parsed_args, **kwargs)
        if isinstance(temp, bool):
            # Comparisons of complete arrays, such as np.array_equal.
            return temp

        if any(isinstance(value, FreqSevSims) for value in self.values.values()) and (
            temp.ndim == 2 or (temp.ndim == 1 and kwargs.get("axis") in (1, -1))
        ):
            # The rows are events, and must not be mistaken for simulations.
            raise NotImplementedError(
                f"np.{func.__name__} is not supported for a ProteusVariable containing events. "
                "Aggregate the events of each entry first."
            )

        # Handle 0D (scalar), 1D and 2D results
        if temp.ndim == 0:
            # If result is scalar (0D), return the scalar directly
            return temp.item()

        if temp.ndim == 1:
            # Check if this is a reduction result from vector-like values
            first_value = next(iter(self.values.values())) if self.values else None

            if (
                func.__name__ in ["sum", "mean", "std", "var"]
                and first_value is not None
                and isinstance(first_value, VectorLike)
            ):
                # Reduction of vector-like values: return a single StochasticScalar
                result = StochasticScalar(temp)

                stochastic_inputs = (
                    value for value in self.values.values() if isinstance(value, ProteusStochasticVariable)
                )
                couple_stochastic_results((result,), stochastic_inputs)
                return result

            # Other 1D results: distribute evenly across keys
            n_keys = len(self.values.keys())
            if len(temp) == self.n_sims != n_keys:
                raise NotImplementedError(
                    f"np.{func.__name__} across the entries of a ProteusVariable is not supported. "
                    "Combine the entries with elementwise operations such as np.maximum instead."
                )
            if self.n_sims not in (None, 1) and len(temp) == n_keys * self.n_sims:
                require_known_order(func)
            chunk_size = len(temp) // n_keys
            return ProteusVariable(
                self.dim_name,
                {
                    key: StochasticScalar(temp[i * chunk_size : (i + 1) * chunk_size])
                    for i, key in enumerate(self.values.keys())
                },
            )

        if temp.ndim == 2:
            if len(temp) == self.n_sims != 1:
                require_known_order(func)
            if temp.shape[1] != len(self.values):
                raise ValueError(
                    f"np.{func.__name__} returns {temp.shape[1]} columns for the {len(self.values)} entries of a "
                    "ProteusVariable"
                )
            # If result is 2D, use columns
            columns = {key: StochasticScalar(temp[:, i]) for i, key in enumerate(self.values.keys())}
            result = ProteusVariable(self.dim_name, columns)
            if acts_across_columns(func, args, kwargs):
                # Functions of each row, such as dimension prefixes, preserve
                # scenario rows; functions over the simulation axis do not.
                stochastic_inputs = (
                    value for value in self.values.values() if isinstance(value, ProteusStochasticVariable)
                )
                couple_stochastic_results(columns.values(), stochastic_inputs)
            return result

        # This should be unreachable - we've handled 0D, 1D, and 2D arrays
        raise NotImplementedError(
            f"Unexpected array dimensionality: {temp.ndim}D array returned by "
            f"{func.__name__}. Only 0D (scalar), 1D, and 2D arrays are supported."
        )

    @staticmethod
    def _apply_to_entries(func: t.Any, args: tuple[t.Any, ...], kwargs: dict[str, t.Any]) -> t.Any:
        """Apply an elementwise NumPy function to each entry of its variables.

        Args:
            func: NumPy function to apply.
            args: Positional arguments, in which variables may be nested in lists.
            kwargs: Keyword arguments, in which variables may be nested in lists.

        Returns:
            Variable containing the result for each entry, or the result itself if
            no argument is a ProteusVariable.

        Raises:
            ValueError: If the variables do not have the same entries.
        """
        variables = [value for value in flatten((*args, *kwargs.values())) if isinstance(value, ProteusVariable)]
        if not variables:
            return scalar_or_array(func(*args, **kwargs))
        first = variables[0]
        if any(variable.values.keys() != first.values.keys() for variable in variables):
            raise ValueError(f"np.{func.__name__} requires variables with the same entries")

        def entry(value: t.Any, key: str) -> t.Any:
            """Select the entry of each variable in an argument.

            Args:
                value: Argument of the function.
                key: Label of the entry.

            Returns:
                The argument with variables replaced by their entries.
            """
            if isinstance(value, ProteusVariable):
                return value.values[key]
            if isinstance(value, (list, tuple)):
                return [entry(item, key) for item in value]
            return value

        return ProteusVariable(
            first.dim_name,
            {
                key: ProteusVariable._apply_to_entries(
                    func,
                    tuple(entry(value, key) for value in args),
                    {name: entry(value, key) for name, value in kwargs.items()},
                )
                for key in first.values
            },
        )

    def __bool__(self) -> bool:
        """Evaluate the truth value according to the variable's semantics.

        Returns:
            Never returns a truth value.

        Raises:
            ValueError: Always, because the truth value of a variable is ambiguous.
        """
        raise ValueError(
            "ProteusVariable does not have a single truth value. Use explicit checks on its values instead."
        )

    def __iter__(self) -> t.Iterator[T]:
        """Iterate over the values in the variable.

        Returns:
            Iterator over top-level dimension values in insertion order.
        """
        return iter(self.values.values())

    def __contains__(self, value: object) -> bool:
        """Check if value is in the container.

        Required for Sequence protocol compatibility.

        Args:
            value: Value to convert, compare or assign.

        Returns:
            True if a top-level value compares equal to the supplied value.
        """
        return value in self.values.values()

    def __reversed__(self) -> t.Iterator[T]:
        """Return a reverse iterator over the values.

        Required for Sequence protocol compatibility.

        Returns:
            Iterator over top-level values in reverse insertion order.
        """
        return reversed(list(self.values.values()))

    def __repr__(self) -> str:
        """Return a developer-facing representation of the object.

        Returns:
            String representation of the dimension hierarchy and its entries.
        """
        lines = [f"ProteusVariable ({self.dim_name}):"]
        max_key_len = max(len(k) for k in self.values)
        for key, val in self.values.items():
            if isinstance(val, ProteusVariable):
                nested = repr(val).replace("\n", "\n  ")
                lines.append(f"  {key}: {nested}")
            elif isinstance(val, (int, float)):
                lines.append(f"  {key:<{max_key_len}}  {_format_number(val):>14}")
            else:
                lines.append(f"  {key:<{max_key_len}}  {val!r}")
        return "\n".join(lines)

    # Arithmetic operations
    def __add__(self, other: t.Any) -> Self:
        """Add the other operand to this object.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing self plus other, evaluated recursively.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a + b))

    def __radd__(self, other: t.Any) -> Self:
        """Add this object to the left operand.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing other plus self, evaluated recursively.
        """
        return self.__add__(other)

    def __sub__(self, other: t.Any) -> Self:
        """Subtract the other operand from this object.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing self minus other, evaluated recursively.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a - b))

    def __rsub__(self, other: t.Any) -> Self:
        """Subtract this object from the left operand.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing other minus self, evaluated recursively.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: b - a))

    def __mul__(self, other: t.Any) -> Self:
        """Multiply this object by the other operand.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing the elementwise product of self and other.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a * b))

    def __rmul__(self, other: t.Any) -> Self:
        """Multiply the left operand by this object.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing the elementwise product of other and self.
        """
        return self.__mul__(other)

    def __truediv__(self, other: t.Any) -> Self:
        """Divide this object by the other operand.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing self divided by other, evaluated recursively.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a / b))

    def __rtruediv__(self, other: t.Any) -> Self:
        """Divide the left operand by this object.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing other divided by self, evaluated recursively.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: b / a))

    def __pow__(self, other: t.Any) -> Self:
        """Raise this object to the other operand's power.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing self raised to the power other, evaluated recursively.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a**b))

    def __rpow__(self, other: t.Any) -> Self:
        """Raise the left operand to this object's power.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable containing other raised to the power self, evaluated recursively.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: b**a))

    def __neg__(self) -> Self:
        """Return the negation of the variable.

        Returns:
            Variable containing the negated leaf values.
        """
        return t.cast(Self, self._binary_operation(self, lambda a, _: -a))

    # Comparison operations
    def __lt__(self, other: t.Any) -> Self:
        """Compare whether this object is less than the other operand.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable of elementwise less-than comparisons.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a < b))

    def __rlt__(self, other: t.Any) -> Self:
        """Perform the reflected less-than comparison.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable of elementwise comparisons testing other less than or equal to self.
        """
        return self.__ge__(other)

    def __le__(self, other: t.Any) -> Self:
        """Compare whether this object is less than or equal to the other operand.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable of elementwise less-than-or-equal comparisons.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a <= b))

    def __rle__(self, other: t.Any) -> Self:
        """Perform the reflected less-than-or-equal comparison.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable of elementwise comparisons testing other strictly less than self.
        """
        return self.__gt__(other)

    def __gt__(self, other: t.Any) -> Self:
        """Compare whether this object is greater than the other operand.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable of elementwise greater-than comparisons.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a > b))

    def __rgt__(self, other: t.Any) -> Self:
        """Perform the reflected greater-than comparison.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable of elementwise comparisons testing other greater than or equal to
            self.
        """
        return self.__le__(other)

    def __ge__(self, other: t.Any) -> Self:
        """Compare whether this object is greater than or equal to the other operand.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable of elementwise greater-than-or-equal comparisons.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a >= b))

    def __rge__(self, other: t.Any) -> Self:
        """Perform the reflected greater-than-or-equal comparison.

        Args:
            other: Scalar or variable operand to combine with this variable.

        Returns:
            Variable of elementwise comparisons testing other strictly greater than self.
        """
        return self.__lt__(other)

    # Equality operations
    def __eq__(self, other: object) -> Self:  # type: ignore[override]
        """Compare the operands for equality at corresponding entries.

        Args:
            other: Scalar or variable operand to compare with this variable.

        Returns:
            Variable of elementwise equality comparisons.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a == b))

    def __ne__(self, other: object) -> Self:  # type: ignore[override]
        """Compare the operands for inequality at corresponding entries.

        Args:
            other: Scalar or variable operand to compare with this variable.

        Returns:
            Variable of elementwise inequality comparisons.
        """
        return t.cast(Self, self._binary_operation(other, lambda a, b: a != b))

    def _stochastic_getitem(self, selector: StochasticScalar | FreqSevSims) -> StochasticScalar | FreqSevSims:
        """Select a container entry separately for each simulation or event.

        String selectors refer to named entries. Integer selectors refer to
        entry positions, as for ordinary indexing.

        Args:
            selector: Stochastic selector identifying the dimension entry for each simulation or event.

        Returns:
            Stochastic scalar or frequency-severity object containing the selected
            simulation or event values.

        Raises:
            IndexError: If a positional selector is out of range.
            KeyError: If a named selector does not exist.
            TypeError: If selectors or leaf types or dtypes are incompatible, or nested
                selection is requested.
            ValueError: If the variable is empty or simulation counts or event indices do
                not match.
        """
        if not self.values:
            raise ValueError("Cannot select from an empty ProteusVariable")

        labels = selector.values
        keys = list(self.values)
        if labels.dtype.kind in "iu":
            # Keep numeric selectors on the active array backend, and check
            # unsigned values before any narrowing cast could wrap them.
            if labels.dtype.kind == "u":
                invalid = labels >= len(keys)
            else:
                invalid = (labels < -len(keys)) | (labels >= len(keys))
            if bool(xp.any(invalid)):
                raise IndexError("Stochastic ProteusVariable index is out of range")
            positions = labels.astype(xp.intp) % len(keys)
        elif labels.dtype.kind in "US":
            host_labels = asnumpy(labels)
            lookup = {name: i for i, name in enumerate(keys)}
            missing = set(np.unique(host_labels)) - lookup.keys()
            if missing:
                raise KeyError(f"Unknown {self.dim_name} keys: {sorted(missing)!r}")
            positions = xp.asarray(
                np.fromiter((lookup[name] for name in host_labels), dtype=np.intp, count=len(host_labels))
            )
        else:
            raise TypeError("Stochastic ProteusVariable keys must contain strings or integers")

        leaves = t.cast(list[t.Any], list(self.values.values()))
        is_event_values = all(isinstance(x, FreqSevSims) for x in leaves)
        if any(isinstance(x, ProteusVariable) for x in leaves):
            raise TypeError("Stochastic selection of nested ProteusVariables is not supported")
        if is_event_values and isinstance(selector, FreqSevSims):
            for value in leaves:
                if value.n_sims != selector.n_sims or not bool(xp.array_equal(value.sim_index, selector.sim_index)):
                    raise ValueError("Event selectors require matching event indices")
        elif not is_event_values and any(isinstance(x, FreqSevSims) for x in leaves):
            raise TypeError("ProteusVariable entries must have a common stochastic type")

        if isinstance(selector, StochasticScalar) and is_event_values:
            event_indices: list[t.Any] = []
            event_values: list[t.Any] = []
            for i, value in enumerate(leaves):
                if value.n_sims != selector.n_sims:
                    raise ValueError("Simulation counts do not match")
                mask = positions[value.sim_index] == i
                if not bool(xp.any(mask)):
                    continue
                event_indices.append(value.sim_index[mask])
                event_values.append(value.values[asnumpy(mask) if isinstance(value.values, np.ndarray) else mask])
            first = leaves[0]
            if event_indices:
                indices = xp.concatenate(event_indices)
                event_dtype = np.result_type(*(x.dtype for x in event_values))
                if event_dtype.kind in "USMm":
                    values = np.concatenate([asnumpy(x) for x in event_values]).astype(event_dtype, copy=False)
                elif event_dtype.kind in "biufc":
                    values = xp.concatenate([xp.asarray(x) for x in event_values]).astype(event_dtype, copy=False)
                else:
                    raise TypeError("Selected event values must have compatible dtypes")
                order = xp.argsort(indices, kind="stable")
                values = values[asnumpy(order) if isinstance(values, np.ndarray) else order]
                indices = indices[order]
            else:
                indices = xp.asarray([], dtype=int)
                values = first.values[:0]
            result: StochasticScalar | FreqSevSims = FreqSevSims(indices, values, selector.n_sims)
        else:
            # Select one leaf at each scenario or event, retaining the input shape.
            first = leaves[0]
            selected_indices = [i for i in range(len(leaves)) if bool(xp.any(positions == i))]
            dtypes = [
                value.values.dtype if isinstance(value, ProteusStochasticVariable) else np.asarray(value).dtype
                for value in (leaves[i] for i in selected_indices)
            ]
            if not dtypes:
                first = leaves[0]
                dtypes = [
                    first.values.dtype if isinstance(first, ProteusStochasticVariable) else np.asarray(first).dtype
                ]
            try:
                dtype = np.result_type(*dtypes)
            except TypeError as exc:
                raise TypeError("Stochastic lookup values must have compatible dtypes") from exc
            if dtype.kind == "O":
                raise TypeError("Stochastic lookup values must have compatible dtypes")
            use_host = dtype.kind in "USMm"
            chosen = (np if use_host else xp).empty(len(positions), dtype=dtype)
            for i, value in enumerate(leaves):
                mask = positions == i
                if not bool(xp.any(mask)):
                    continue
                target = asnumpy(mask) if use_host else mask
                if isinstance(value, FreqSevSims):
                    source = value.values
                    selected = source[asnumpy(mask) if isinstance(source, np.ndarray) else mask]
                elif isinstance(value, StochasticScalar):
                    if value.n_sims == 1:
                        selected = value.values[0]
                    elif value.n_sims == selector.n_sims:
                        if isinstance(selector, FreqSevSims):
                            source_idx = selector.sim_index[mask]
                            if isinstance(value.values, np.ndarray):
                                source_idx = asnumpy(source_idx)
                            selected = value.values[source_idx]
                        else:
                            selected = value.values[asnumpy(mask) if isinstance(value.values, np.ndarray) else mask]
                    else:
                        raise ValueError("Simulation counts do not match")
                else:
                    selected = value
                if use_host and isinstance(selected, xp.ndarray):
                    selected = asnumpy(selected)
                chosen[target] = selected
            if isinstance(selector, FreqSevSims):
                result = FreqSevSims(selector.sim_index, chosen, selector.n_sims)
            else:
                result = StochasticScalar(chosen)

        stochastic_leaves = (
            value for value in leaves if isinstance(value, ProteusStochasticVariable) and value.n_sims == result.n_sims
        )
        couple_stochastic_results((result,), (selector, *stochastic_leaves))
        return result

    @t.overload
    def __getitem__(self, key: int | str) -> T: ...

    @t.overload
    def __getitem__(self, key: StochasticScalar | FreqSevSims) -> StochasticScalar | FreqSevSims: ...

    def __getitem__(self, key: int | str | StochasticScalar | FreqSevSims) -> T | StochasticScalar | FreqSevSims:
        """Retrieve the selected entry or entries.

        Args:
            key: Key identifying a member of the variable.

        Returns:
            Selected dimension entry, or stochastic values selected per simulation or
            event.

        Raises:
            TypeError: If key is not an integer, string or supported stochastic selector.
        """
        if isinstance(key, (StochasticScalar, FreqSevSims)):
            return self._stochastic_getitem(key)
        # Positional access follows mutable dictionary insertion order; see
        # https://github.com/ProteusLLP/proteusllp-actuarial-library/issues/181.
        if isinstance(key, int):
            return list(self.values.values())[key]
        if isinstance(key, str):  # type: ignore[redundant-expr]
            return self.values[key]
        raise TypeError(f"Key must be an integer or string, got {type(key).__name__}.")

    def __setitem__(self, key: int | str, value: T) -> None:
        """Assign a value to the selected dimension entry.

        Args:
            key: Key identifying a member of the variable.
            value: Value to convert, compare or assign.

        Raises:
            TypeError: If key is neither an integer nor a string.
        """
        if isinstance(key, int):
            dict_key = list(self.values.keys())[key]
            self.values[dict_key] = value
        elif isinstance(key, str):
            self.values[key] = value
        else:
            raise TypeError(f"Key must be an integer or string, got {type(key).__name__}.")

    def count(self, value: T) -> int:
        """Count occurrences of value in the container.

        Required for Sequence protocol compatibility.

        Args:
            value: Value to convert, compare or assign.

        Returns:
            Number of top-level values equal to the supplied value.
        """
        return list(self.values.values()).count(value)

    def index(self, value: T, start: int = 0, stop: int | None = None) -> int:
        """Return index of first occurrence of value.

        Required for Sequence protocol compatibility.

        Args:
            value: Value to convert, compare or assign.
            start: First position included in the selection.
            stop: Exclusive end position of the selection.

        Returns:
            Position of the first matching value in the requested range.

        Raises:
            ValueError: If value is not found.
        """
        values_list = list(self.values.values())
        if stop is None:
            stop = len(values_list)
        try:
            return values_list.index(value, start, stop)
        except ValueError as error:
            raise ValueError(f"{value!r} is not in ProteusVariable") from error

    def get_value_at_sim(self, sim_no: int | StochasticScalar) -> ProteusVariable[T | StochasticScalar]:
        """Get values at specific simulation number(s).

        Selecting with a StochasticScalar draws a new set of simulations. The
        selected values are coupled to sim_no, and so to each other, but not to
        the variable they were selected from.

        Args:
            sim_no: Simulation index(es) to extract. Can be a single numeric value,
                a list of integers, or a VectorLike object such as StochasticScalar.

        Returns:
            A new ProteusVariable with values at the specified simulation indices.
        """
        # The distinction between simulation and dimension indexing, including
        # nested variables, is tracked in issue #182.
        return ProteusVariable(
            dim_name=self.dim_name,
            values={k: self._get_value_at_sim_helper(v, sim_no) for k, v in self.values.items()},
        )

    def upsample(self, n_sims: int) -> ProteusVariable[T]:
        """Upsample stochastic leaves recursively while preserving coupling groups.

        Args:
            n_sims: Number of simulations on the scenario axis.

        Returns:
            Upsampled variable with coupling groups preserved, or self if already large
            enough.
        """
        if self.n_sims == n_sims:
            return self
        return self._upsample(n_sims, {})

    def _upsample(
        self,
        n_sims: int,
        group_indices: dict[int, StochasticScalar],
    ) -> ProteusVariable[T]:
        """Expand the variable to the requested simulation count.

        Args:
            n_sims: Number of simulations on the scenario axis.
            group_indices: Indices identifying the members of each group.

        Returns:
            New variable with stochastic leaves expanded to n_sims.

        Raises:
            ValueError: If a stochastic leaf has no simulation count.
        """
        new_values: dict[str, t.Any] = {}

        for key, value in self.values.items():
            if isinstance(value, ProteusVariable):
                new_values[key] = value._upsample(n_sims, group_indices)
                continue

            if isinstance(value, StochasticScalar):
                if value.n_sims is None:
                    raise ValueError(f"Variable {key} has None n_sims, cannot upsample")
                group_id = id(value.coupled_variable_group)
                if group_id not in group_indices:
                    group_indices[group_id] = StochasticScalar(xp.arange(n_sims, dtype=int) % value.n_sims)
                new_values[key] = value[group_indices[group_id]]
                continue

            if isinstance(value, FreqSevSims):
                group_id = id(value.coupled_variable_group)
                if group_id not in group_indices:
                    group_indices[group_id] = StochasticScalar(xp.arange(n_sims, dtype=int) % value.n_sims)
                new_values[key] = _resample_freqsev(value, group_indices[group_id])
                continue

            new_values[key] = value

        return ProteusVariable(dim_name=self.dim_name, values=new_values)  # type: ignore[arg-type, return-value]

    def sum(self) -> T:
        """Return the sum across the outer dimension.

        Returns:
            Sum of the top-level values.
        """
        return sum(self)  # type: ignore[arg-type]

    @t.overload
    def any(self: ProteusVariable[StochasticScalar]) -> StochasticScalar: ...

    @t.overload
    def any(self: ProteusVariable[ProteusVariable[T]]) -> ProteusVariable[t.Any]: ...

    @t.overload
    def any(self) -> bool | StochasticScalar | ProteusVariable[t.Any]: ...

    def any(self) -> bool | StochasticScalar | ProteusVariable[t.Any]:
        """Check whether any entry is nonzero across the outer dimension.

        Nested dimensions and simulation counts must match, and entries must be
        numerical or boolean scalars or stochastic scalars.

        Returns:
            A boolean for each simulation, retaining any remaining named
            dimensions. For ordinary scalar entries, return a Python bool.
            An empty dimension returns False.
        """
        return self._logical_reduce(xp.logical_or, False)

    @t.overload
    def all(self: ProteusVariable[StochasticScalar]) -> StochasticScalar: ...

    @t.overload
    def all(self: ProteusVariable[ProteusVariable[T]]) -> ProteusVariable[t.Any]: ...

    @t.overload
    def all(self) -> bool | StochasticScalar | ProteusVariable[t.Any]: ...

    def all(self) -> bool | StochasticScalar | ProteusVariable[t.Any]:
        """Check whether every entry is nonzero across the outer dimension.

        Nested dimensions and simulation counts must match, and entries must be
        numerical or boolean scalars or stochastic scalars.

        Returns:
            A boolean for each simulation, retaining any remaining named
            dimensions. For ordinary scalar entries, return a Python bool.
            An empty dimension returns True.
        """
        return self._logical_reduce(xp.logical_and, True)

    def _logical_reduce(
        self, operation: t.Callable[..., t.Any], identity: bool
    ) -> bool | StochasticScalar | ProteusVariable[t.Any]:
        """Reduce aligned entries without reducing the simulation axis.

        Args:
            operation: Elementwise logical operation.
            identity: Result for an empty dimension.

        Returns:
            Reduced value with its remaining dimensions and simulations.
        """
        pending: list[tuple[StochasticScalar, tuple[StochasticScalar, ...]]] = []

        def reduce_entries(entries: list[t.Any]) -> bool | StochasticScalar | ProteusVariable[t.Any]:
            """Reduce one set of aligned entries.

            Args:
                entries: Values at corresponding positions across the outer dimension.

            Returns:
                Logical reduction of those values.

            Raises:
                ValueError: If nested dimensions or simulation counts do not match.
                TypeError: If entries are not numerical scalars or stochastic scalars.
            """
            if not entries:
                return identity

            first = entries[0]
            if any(isinstance(entry, ProteusVariable) for entry in entries):
                if not isinstance(first, ProteusVariable) or not all(
                    isinstance(entry, ProteusVariable)
                    and entry.dim_name == first.dim_name
                    and entry.values.keys() == first.values.keys()
                    for entry in entries
                ):
                    raise ValueError("Nested variable dimensions and labels must match.")
                return ProteusVariable(
                    first.dim_name,
                    {key: reduce_entries([entry.values[key] for entry in entries]) for key in first.values},
                )

            sources = tuple(entry for entry in entries if isinstance(entry, StochasticScalar))
            if not all(
                isinstance(entry, (Number, np.bool_))
                or (isinstance(entry, StochasticScalar) and entry.values.dtype.kind in "biufc")
                for entry in entries
            ):
                raise TypeError("Logical reductions require numerical or boolean scalar entries.")
            if not sources:
                return all(bool(entry) for entry in entries) if identity else any(bool(entry) for entry in entries)

            validate_stochastic_axes(sources)
            result: t.Any = identity
            for entry in entries:
                operand = entry.values if isinstance(entry, StochasticScalar) else bool(entry)
                result = operation(result, operand)
            reduced = StochasticScalar(result)
            pending.append((reduced, sources))
            return reduced

        try:
            result = reduce_entries(list(self.values.values()))
            # Couple only after all nested reductions have succeeded.
            for reduced, sources in pending:
                couple_stochastic_results((reduced,), sources)
            return result
        finally:
            # The recursive helper forms a closure cycle. Do not let its
            # pending list retain simulation buffers until cyclic collection.
            pending.clear()

    def validate_freqsev_consistency(self, _is_nested: bool = False) -> tuple[bool, str, npt.NDArray[t.Any] | None]:
        """Validate that all FreqSevSims have consistent sim_index.

        When a ProteusVariable contains multiple FreqSevSims objects, operations like
        sum() or aggregation require that all FreqSevSims have identical simulation
        indices for meaningful results. This method recursively checks for that
        consistency across nested ProteusVariable structures.

        All leaf values in the ProteusVariable tree must be FreqSevSims with matching
        simulation indices. Nested ProteusVariable structures are supported and will
        be recursively validated.

        Use this validation before performing aggregation operations on ProteusVariable
        instances containing FreqSevSims to ensure the results will be valid.

        Args:
            _is_nested: Internal parameter for tracking recursion depth.
                       Do not set manually.

        Returns:
            A tuple of (is_valid, error_message, sim_index):
            - is_valid: True if all leaf values are FreqSevSims with matching sim_index,
                       or if there are 0 FreqSevSims (trivially consistent)
            - error_message: Empty string if valid, descriptive error message otherwise
            - sim_index: Representative sim_index array if valid and FreqSevSims found,
                        None if no FreqSevSims or invalid

        Example:
            >>> freq_sev_1 = FreqSevSims([0, 1, 2], [10, 20, 30], 3)
            >>> freq_sev_2 = FreqSevSims([0, 1, 2], [15, 25, 35], 3)
            >>> var = ProteusVariable(
            ...     "losses", {"fire": freq_sev_1, "flood": freq_sev_2}
            ... )
            >>> is_valid, msg, sim_idx = var.validate_freqsev_consistency()
            >>> if is_valid:
            ...     total = var.sum()  # Safe to sum
        """
        try:
            reference_sim_index: npt.NDArray[t.Any] | None = None

            for key, value in self.values.items():
                if isinstance(value, FreqSevSims):
                    if reference_sim_index is None:
                        reference_sim_index = value.sim_index
                    elif not np.array_equal(value.sim_index, reference_sim_index):
                        return False, f"Simulation index mismatch at key {key}", None
                elif isinstance(value, ProteusVariable):
                    # Recursively validate nested ProteusVariable
                    is_valid, error, nested_sim_index = value.validate_freqsev_consistency(_is_nested=True)
                    if not is_valid:
                        return False, error, None
                    # Check consistency with current level's sim_index
                    if nested_sim_index is not None:
                        if reference_sim_index is None:
                            reference_sim_index = nested_sim_index
                        elif not np.array_equal(nested_sim_index, reference_sim_index):
                            return (
                                False,
                                f"Simulation index mismatch at key {key}",
                                None,
                            )
                else:
                    # Found a non-FreqSevSims, non-ProteusVariable value
                    level = "Immediate" if not _is_nested else "Nested"
                    return (
                        False,
                        f"{level} value for key {key} is {type(value).__name__}, not FreqSevSims",
                        None,
                    )

            return True, "", reference_sim_index

        except Exception as e:
            return False, f"Error validating FreqSevSims consistency: {str(e)}", None

    @classmethod
    def from_dict(
        cls,
        data: dict[str, list[float]],
    ) -> ProteusVariable[StochasticScalar]:
        """Create a ProteusVariable from a dictionary.

        This method currently has significant limitations and will be replaced
        with a more comprehensive serialization system.

        Current Limitations:
        - Only supports one-dimensional variables
        - Always creates StochasticScalar values from float lists
        - Cannot preserve generic type information
        - No support for nested structures or other value types

        Args:
            data: Dictionary mapping dimension labels to lists of float values

        Returns:
            ProteusVariable with StochasticScalar values created from the data

        For type-preserving object persistence, see
        https://github.com/ProteusLLP/proteusllp-actuarial-library/issues/170.
        """
        # Type ignore: Classmethods can't preserve generic type parameters.
        # This always creates StochasticScalar values regardless of T.
        result = cls(  # type: ignore[arg-type]
            dim_name="Dim1",
            values={str(label): StochasticScalar(data[label]) for label in data.keys()},  # type: ignore[arg-type]
        )
        result.n_sims = max([len(v) for v in data.values()])

        return result  # type: ignore

    @classmethod
    def from_series(cls, data: pd.Series) -> ProteusVariable[float]:
        """Create a ProteusVariable from a pandas Series.

        This method currently has significant limitations and will be replaced
        with a more comprehensive serialization system.

        Current Limitations:
        - Only supports one-dimensional variables
        - Creates scalar values, not StochasticScalar
        - Cannot preserve generic type information
        - Limited to single simulation (n_sims=1)

        Args:
            data: Pandas Series with values to load

        Returns:
            ProteusVariable with scalar values from the Series

        For type-preserving object persistence, see
        https://github.com/ProteusLLP/proteusllp-actuarial-library/issues/170.
        """
        # Type ignore: Classmethods can't preserve generic type parameters.
        # The values type depends on the Series content, not the generic T.
        result = cls(  # type: ignore[arg-type]
            dim_name=str(data.index.name),
            values={str(label): data[label] for label in data.index},  # type: ignore[arg-type]
        )
        result.n_sims = 1

        return result  # type: ignore

    def correlation_matrix(self, correlation_type: str = "spearman") -> npt.NDArray[np.float64]:
        """Compute correlation matrix between variables.

        Args:
            correlation_type: Correlation statistic to calculate.

        Returns:
            Pairwise correlation matrix in top-level dimension order.

        Raises:
            ValueError: If the requested correlation statistic is unsupported.
            TypeError: If the first entry has no values attribute.
        """
        # validate type
        correlation_type = correlation_type.lower()
        if correlation_type not in ["linear", "spearman", "kendall"]:
            raise ValueError(
                f"Invalid correlation_type: '{correlation_type}'. Must be one of: 'linear', 'spearman', 'kendall'"
            )
        if not hasattr(self[0], "values"):
            raise TypeError(f"First element must have 'values' attribute, got {type(self[0]).__name__}")
        n = len(self.values)
        values: list[npt.NDArray[t.Any]] = [asnumpy(getattr(self[i], "values", self[i])) for i in range(n)]

        if correlation_type == "kendall":
            result = np.empty((n, n), dtype=float)
            for i in range(n):
                for j in range(i, n):
                    tau = float(
                        scipy.stats.kendalltau(values[i], values[j]).statistic  # type: ignore[arg-type]
                    )
                    result[i, j] = tau
                    result[j, i] = tau
            return result

        if correlation_type == "spearman":
            values = [
                scipy.stats.rankdata(value)  # type: ignore[misc]
                for value in values
            ]

        return np.atleast_2d(np.corrcoef(values))

    def _binary_operation(
        self,
        other: object,
        operation: t.Callable[[t.Any, t.Any], t.Any],
    ) -> t.Any:
        """Apply the binary operation recursively to aligned dimension entries.

        Args:
            other: Scalar or variable operand to combine with this variable.
            operation: Binary operation to apply to matching leaves.

        Returns:
            Variable containing the recursively combined dimension entries.

        Raises:
            ValueError: If variable dimensions do not match.
        """
        if isinstance(other, ProteusVariable):
            if self.dimensions != other.dimensions:
                raise ValueError("Dimensions of the two variables do not match.")
            return ProteusVariable(
                dim_name=self.dim_name,
                values={
                    # Type ignore: Runtime type checking - values is dict-like at this
                    # point. We've had to lean on runtime checks here over static.
                    key: operation(value, other.values[key])  # type: ignore[index]
                    for key, value in self.values.items()
                },
            )
        return ProteusVariable(
            dim_name=self.dim_name,
            values={key: operation(value, other) for key, value in self.values.items()},
        )

    def _get_value_at_sim_helper(
        self,
        x: T,
        sim_no: int | StochasticScalar,
    ) -> T | StochasticScalar:
        """Helper method to get value at simulation for a single element.

        Args:
            x: Input value or array to evaluate.
            sim_no: Index of the simulation to extract.

        Returns:
            Selected simulation value, resampled stochastic object or recursively
            selected variable.

        Raises:
            TypeError: If the input value type does not support simulation selection.
        """
        if isinstance(x, ProteusVariable):
            # Type ignore: Private helper method with runtime type checks ensures
            # correct return type based on isinstance branching - static analyzer cannot
            # infer the precise type through the generic parameter T
            return x.get_value_at_sim(sim_no)  # pyright: ignore[reportReturnType, reportUnknownVariableType]

        if isinstance(x, StochasticScalar) or isinstance(x, FreqSevSims):
            # Handle StochasticScalar and FreqSevSims types
            if isinstance(sim_no, StochasticScalar):
                # Extract all values and return a new StochasticScalar with those
                # indices
                if isinstance(x, FreqSevSims):
                    return _resample_freqsev(x, sim_no)
                indices = whole_positions(sim_no.values)
                if x.n_sims == 1:
                    # A single value is a constant, and the same in every simulation.
                    indices = xp.zeros_like(indices)
                selected = StochasticScalar(x.values[asnumpy(indices) if isinstance(x.values, np.ndarray) else indices])
                couple_stochastic_results((selected,), (sim_no,))
                return selected

            if x.n_sims <= 1:
                # If n_sims is 1 or None, return the value directly
                return x

            # Handle the main case: extract value at specific simulation index
            if isinstance(sim_no, int):  # type: ignore[redundant-expr]
                # Type ignore: numpy array indexing returns element type which is compatible
                # with T | StochasticScalar in practice but type checker can't infer this
                return x.values[sim_no]  # type: ignore[return-value]

            return x

        if isinstance(x, Number):  # type: ignore[uneccesaryIsInstance]
            # If x is a numeric type, return it directly
            return x

        raise TypeError(
            f"Unsupported type for value at simulation: {type(x).__name__}.\n"
            f"Value: {x}\n"
            f"Expected one of: ProteusVariable, StochasticScalar, FreqSevSims, or "
            f"Number."
        )
