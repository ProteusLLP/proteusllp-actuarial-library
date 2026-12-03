"""Type definitions and protocols for the PAL library.

Defines common type aliases, protocols, and configuration classes used
throughout the library for type safety and consistency.
"""

# standard library
from __future__ import annotations

import dataclasses
import itertools
import typing as t
from enum import Enum

# third party
import numpy.typing as npt

# project
from ._compat import Self
from ._maths import create_random_generator
from ._maths import xp as np

__all__ = [
    "ArithmeticProtocol",
    "Config",
    "DistributionLike",
    "DistributionParameter",
    "Numeric",
    "NumericLike",
    "NumericProtocol",
    "RandomGenerator",
    "SamplingMethod",
    "ScipyNumeric",
    "VectorLike",
]

Numeric = float | int | np.number

# Type alias for scipy special functions and numpy random generators
# These functions expect more restrictive types than our general Numeric type.
# They don't accept complex numbers, _NumericProtocol objects, or general
# np.number types.
ScipyNumeric = float | int | np.floating | np.integer

# Type alias for distribution parameters - clean type for documentation
if t.TYPE_CHECKING:
    from .qmc import RandomizedQMCGenerator
    from .stochastic_scalar import StochasticScalar

DistributionParameter = t.Union[int, float, "StochasticScalar"]
RandomGenerator = t.Union[np.random.Generator, np.random.RandomState, "RandomizedQMCGenerator"]

T_value = t.TypeVar("T_value")
T_co = t.TypeVar("T_co", covariant=True)


class SamplingMethod(str, Enum):
    """Sampling methods for stochastic simulation.

    MC uses independent pseudorandom draws. RQMC uses randomized, scrambled
    Sobol sequences to improve coverage of the unit hypercube.

    Attributes:
        MC: Pseudorandom Monte Carlo sampling, also selected by the string mc.
        RQMC: Randomized quasi-Monte Carlo sampling using scrambled Sobol sequences.
    """

    MC = "pseudo"
    """Pseudorandom Monte Carlo sampling (also selected by the string `"mc"`)."""

    RQMC = "rqmc"
    """Randomized quasi-Monte Carlo sampling using scrambled Sobol sequences."""

    @property
    def description(self) -> str:
        """A short explanation of the sampling method."""
        if self is SamplingMethod.MC:
            return "Pseudorandom Monte Carlo sampling"
        return "Randomized quasi-Monte Carlo sampling using scrambled Sobol sequences"


@dataclasses.dataclass
class Config:
    """Configuration class for PAL.

    Attributes:
        n_sims: Number of simulations represented by the object.
        qmc_dimensions: Number of Sobol dimensions per randomized block.
        rng: Configured random generator instance.
        sampling_method: Configured pseudorandom or randomized quasi-Monte Carlo sampling method.
        seed: Seed used to initialize the random number generator.
    """

    n_sims: int = 10000
    seed: int = 123456789
    sampling_method: SamplingMethod = SamplingMethod.MC
    qmc_dimensions: int = 32
    rng: RandomGenerator = dataclasses.field(init=False)

    _uid_counter = itertools.count(1)

    def __post_init__(self) -> None:
        """Initialize the random number generator from the configured seed."""
        self.rng = create_random_generator(self.seed)


@t.runtime_checkable
class ArithmeticProtocol(t.Protocol):
    """Base protocol for objects that support arithmetic operations.

    Defines common arithmetic operations shared by both scalar and vector types.
    """

    # Arithmetic operations
    def __add__(self, other: t.Any) -> Self:
        """Add the other operand to this object.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Sum of this object and other.
        """
        ...

    def __radd__(self, other: t.Any) -> Self:
        """Add this object to the left operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Sum of other and this object.
        """
        ...

    def __sub__(self, other: t.Any) -> Self:
        """Subtract the other operand from this object.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Difference between this object and other.
        """
        ...

    def __rsub__(self, other: t.Any) -> Self:
        """Subtract this object from the left operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Difference between other and this object.
        """
        ...

    def __mul__(self, other: t.Any) -> Self:
        """Multiply this object by the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Product of this object and other.
        """
        ...

    def __rmul__(self, other: t.Any) -> Self:
        """Multiply the left operand by this object.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Product of other and this object.
        """
        ...

    def __truediv__(self, other: t.Any) -> Self:
        """Divide this object by the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Quotient of this object divided by other.
        """
        ...

    def __rtruediv__(self, other: t.Any) -> Self:
        """Divide the left operand by this object.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Quotient of other divided by this object.
        """
        ...

    def __pow__(self, other: t.Any) -> Self:
        """Raise this object to the other operand's power.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            This object raised to the power other.
        """
        ...

    def __rpow__(self, other: t.Any) -> Self:
        """Raise the left operand to this object's power.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Other raised to the power of this object.
        """
        ...

    def __neg__(self) -> t.Any:
        """Return the additive inverse.

        Returns:
            Additive inverse of this object.
        """
        ...


@t.runtime_checkable
class NumericProtocol(ArithmeticProtocol, t.Protocol):
    """Protocol for scalar-like objects that support numeric operations.

    Comparison operations return bool (scalar semantics).
    """

    # Comparison operations (scalar semantics - return bool)
    def __lt__(self, other: t.Any) -> bool:
        """Compare whether this object is less than the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            True if this object is less than other.
        """
        ...

    def __le__(self, other: t.Any) -> bool:
        """Compare whether this object is less than or equal to the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            True if this object is less than or equal to other.
        """
        ...

    def __gt__(self, other: t.Any) -> bool:
        """Compare whether this object is greater than the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            True if this object is greater than other.
        """
        ...

    def __ge__(self, other: t.Any) -> bool:
        """Compare whether this object is greater than or equal to the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            True if this object is greater than or equal to other.
        """
        ...

    # Equality operations (scalar semantics - return bool)
    def __eq__(self, other: t.Any) -> bool:
        """Compare the operands for equality.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            True if the operands compare equal.
        """
        ...

    def __ne__(self, other: t.Any) -> bool:
        """Compare the operands for inequality.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            True if the operands compare unequal.
        """
        ...


@t.runtime_checkable
class SupportsArray(t.Protocol):
    """Protocol for objects that support numpy array operations.

    This protocol defines the complete interface for objects that can interact
    with numpy, including conversion to arrays and handling numpy operations.
    It encompasses all three numpy protocol methods for full numpy integration.

    Array Protocol Methods in PAL:
    -----------------------------

    **__array__ method:**
    - **Purpose**: Converts an object to a numpy array for basic array operations
    - **When called**: When np.asarray(obj) or similar conversion functions are used
    - **Return type**: Always returns a numpy array (npt.NDArray)
    - **Usage**: Simple array conversion, enables basic numpy compatibility

    **__array_function__ method:**
    - **Purpose**: Handles numpy function dispatch - intercepts numpy function calls
    - **When called**: When numpy functions like np.sum(), np.mean(), etc. are called
    - **Return type**: Can return any type (scalars, arrays, custom objects)
    - **Usage**: Custom behavior for numpy functions

    **__array_ufunc__ method:**
    - **Purpose**: Handles numpy universal functions (element-wise operations)
    - **When called**: When ufuncs like np.exp(), np.add() are used, or operators +, -
    - **Return type**: Typically returns same type as input (Self) for type preservation
    - **Usage**: Preserves custom types through element-wise operations

    The key distinctions:
    - __array__ is for conversion to numpy arrays
    - __array_function__ is for array functions (np.sum, np.mean, etc.)
    - __array_ufunc__ is for element-wise ufuncs (np.exp, np.add, +, -, etc.)
    """

    def __array__(self, dtype: t.Any = None) -> npt.NDArray[t.Any]:
        """Convert to numpy array for compatibility with numpy functions.

        Args:
            dtype: Requested data type for the converted or reduced array.

        Returns:
            NumPy array representation, cast to dtype when supplied.
        """
        ...

    def __array_function__(
        self,
        func: t.Any,
        _: tuple[type, ...],
        args: tuple[t.Any, ...],
        kwargs: dict[str, t.Any],
    ) -> t.Any:
        """Handle numpy function dispatch to preserve object semantics.

        Args:
            func: Array function to dispatch.
            _: Types participating in NumPy dispatch; unused by PAL's implementation.
            args: Positional arguments supplied by the caller or NumPy dispatch.
            kwargs: Keyword arguments supplied by the caller or NumPy dispatch.

        Returns:
            Result of the dispatched array function, or NotImplemented.
        """
        ...

    def __array_ufunc__(
        self,
        ufunc: t.Any,
        method: t.Literal["__call__", "reduce", "reduceat", "accumulate", "outer", "at"],
        *inputs: t.Any,
        **kwargs: t.Any,
    ) -> t.Any:
        """Handle numpy ufuncs to preserve type through element-wise operations.

        Args:
            ufunc: NumPy universal function to apply.
            method: Method of the universal function to invoke.
            *inputs: Input operands supplied to the NumPy universal function.
            **kwargs: Keyword arguments supplied by the caller or NumPy dispatch.

        Returns:
            Result of the dispatched universal function, or NotImplemented.
        """
        ...


@t.runtime_checkable
class VectorOperations(ArithmeticProtocol, t.Protocol):
    """Protocol for objects with vector-like operation semantics.

    This protocol defines vector-style operations where:
    - Comparison operations return Self (element-wise)
    - Support for len() to get the vector size
    - No requirement for numpy integration

    This is the base for both VectorLikeProtocol (which adds numpy support)
    and ProteusLike (container protocol without numpy support).
    """

    # Comparison operations (vector semantics - return Self)
    def __lt__(self, other: t.Any) -> Self:
        """Compare whether this object is less than the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Elementwise less-than comparison in the same vector-like type.
        """
        ...

    def __le__(self, other: t.Any) -> Self:
        """Compare whether this object is less than or equal to the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Elementwise less-than-or-equal comparison in the same vector-like type.
        """
        ...

    def __gt__(self, other: t.Any) -> Self:
        """Compare whether this object is greater than the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Elementwise greater-than comparison in the same vector-like type.
        """
        ...

    def __ge__(self, other: t.Any) -> Self:
        """Compare whether this object is greater than or equal to the other operand.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Elementwise greater-than-or-equal comparison in the same vector-like type.
        """
        ...

    # Equality operations (vector semantics - return Self)
    # Note: These override object.__eq__ and object.__ne__ which return bool,
    # but vector types need to return Self for element-wise comparisons
    def __eq__(self, other: t.Any) -> Self:  # type: ignore[override]
        """Compare the operands for equality.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Elementwise equality comparison in the same vector-like type.
        """
        ...

    def __ne__(self, other: t.Any) -> Self:  # type: ignore[override]
        """Compare the operands for inequality.

        Args:
            other: Other operand of the arithmetic or comparison operation.

        Returns:
            Elementwise inequality comparison in the same vector-like type.
        """
        ...

    # Length support
    def __len__(self) -> int:
        """Return the number of entries.

        Returns:
            Number of vector entries.
        """
        ...


@t.runtime_checkable
class VectorLike(VectorOperations, SupportsArray, t.Protocol[T_co]):
    """Protocol for vector-like PAL objects.

    Use this for PAL objects that behave like a vector of simulations (for example
    `StochasticScalar`). Vector-like semantics are:

    - arithmetic preserves the type (operations return `Self`)
    - comparisons are element-wise and return `Self`
    - objects can be converted to arrays via numpy protocols (`__array__`,
        `__array_function__`, and `__array_ufunc__`)
    """


# All methods are inherited from:
# - VectorOperations: comparison ops, __len__, __array_ufunc__
# - SupportsArray: __array__
# - ArithmeticProtocol (via VectorOperations): arithmetic ops


# Union type that includes both the basic numeric types and objects implementing
# the scalar protocol (comparison operations return bool)
NumericLike = Numeric | NumericProtocol


# Generic typing of VectorLike and reduction results is tracked in
# https://github.com/ProteusLLP/proteusllp-actuarial-library/issues/183.


@t.runtime_checkable
class SequenceLike(t.Protocol[T_value]):
    """Protocol for sequence-like objects."""

    def __len__(self) -> int:
        """Return the number of entries.

        Returns:
            Number of sequence entries.
        """
        ...

    def __getitem__(self, index: int) -> T_value:
        """Retrieve the selected entry or entries.

        Args:
            index: Index or slice selecting entries.

        Returns:
            Entry at the specified index.
        """
        ...

    def __iter__(self) -> t.Iterator[T_value]:
        """Iterate over the entries in their stored order.

        Returns:
            Iterator over entries in stored order.
        """
        ...

    def __contains__(self, value: object) -> bool:
        """Test whether the object is a member of the collection.

        Args:
            value: Value to convert, compare or assign.

        Returns:
            True if the sequence contains value.
        """
        ...

    def __reversed__(self) -> t.Iterator[T_value]:
        """Iterate over the entries in reverse order.

        Returns:
            Iterator over entries in reverse order.
        """
        ...

    def count(self, value: T_value) -> int:
        """Count occurrences of the supplied value.

        Args:
            value: Value to convert, compare or assign.

        Returns:
            Number of occurrences of value.
        """
        ...

    def index(self, value: T_value, start: int = 0, stop: int | None = None) -> int:
        """Find the first matching value within the specified index range.

        Args:
            value: Value to convert, compare or assign.
            start: First position included in the selection.
            stop: Exclusive end position of the selection.

        Returns:
            Index of the first matching value in the specified range.
        """
        ...


@t.runtime_checkable
class ProteusLike(VectorOperations, SequenceLike[T_value], t.Protocol):
    """Generic protocol for multi-dimensional stochastic variable containers.

    ProteusLike is a generic protocol that is covariant with respect to the type
    of values it contains. This ensures type safety and predictability:
    - ProteusLike[NumericLike] contains scalar values, operations return scalars
    - ProteusLike[VectorLike] contains vector values, operations return vectors
    - ProteusLike[StochasticScalar] contains stochastic scalars, preserves type

    Key Characteristics:
    --------------------
    1. **Type Preservation**: The type parameter T_value determines what type
       operations like mean() return. If you store scalars, you get scalars
       back. If you store vectors, you get vectors back.

    2. **Container Nature**: ProteusLike objects are containers that hold multiple
       stochastic variables or scalars, indexed by dimension names.

    3. **Mathematical Operations**: They support vectorized arithmetic operations
       that preserve the container type (ProteusLike[T] + ProteusLike[T] =
       ProteusLike[T]).

    4. **Iteration**: When iterated, they yield values of type T_value.

    5. **Nesting Support**: ProteusLike[ProteusLike[T]] enables hierarchical
       structures for multi-dimensional risk modeling.

    Usage Examples:
    --------------
    ```python
    # Type hints show the covariance
    def analyze_scalars(var: ProteusLike[NumericLike]) -> NumericLike:
        return var.mean()  # Returns NumericLike

    def analyze_vectors(var: ProteusLike[VectorLike]) -> VectorLike:
        return var.mean()  # Returns VectorLike

    def combine_risks(
        var1: ProteusLike[T_value],
        var2: ProteusLike[T_value]
    ) -> ProteusLike[T_value]:
        return var1 + var2  # Type preserved

    # Nested structures
    def process_nested(
        var: ProteusLike[ProteusLike[StochasticScalar]]
    ) -> ProteusLike[StochasticScalar]:
        # Work with hierarchical risk structures
        return var["region"]["peril"]
    ```

    Implementation Note:
    -------------------
    Classes should NOT inherit from this protocol. Instead, they should implement
    the required methods and attributes. The protocol is used purely for static
    type checking:

    ```python
    class ProteusVariable:  # Note: NO inheritance from ProteusLike
        def __init__(self, dim_name: str, values: dict[str, T]):
            self.dim_name = dim_name
            self.values = values
            self.n_sims = self._calculate_n_sims()

    ```

    Attributes:
        n_sims: Number of simulations represented by the object.
        values: Stored values in simulation or dimension order.
    """

    n_sims: int | None
    values: t.Mapping[str, T_value]

    def __getitem__(self, key: int | str) -> T_value:
        """Override SequenceLike.__getitem__ to support both int and str indexing.

        ProteusLike containers support both:
        - Integer indexing: Access by position in iteration order
        - String indexing: Access by dimension name (e.g., obj["region"])

        This override is necessary because SequenceLike protocol only supports
        int indexing, but ProteusLike containers are mapping-like and need
        string key access for dimension names.

        Args:
            key: Key identifying a member of the variable.

        Returns:
            Entry identified by its integer position or string key.
        """
        ...

    def upsample(self, n_sims: int) -> ProteusLike[t.Any]:
        """Upsample the variable to match the specified number of simulations.

        Args:
            n_sims: The number of simulations to upsample to.

        Returns:
            A new instance of self with the upsampled values.
        """
        ...


T_distribution = t.TypeVar("T_distribution", bound="ScipyNumeric | npt.NDArray[np.floating]")


class DistributionLike(t.Protocol[T_distribution]):
    """Generic protocol for distribution-like objects.

    This protocol is generic over the type of values the distribution operates on,
    and `cdf()`/`invcdf()` preserve that input type.

    Examples:
        >>> def eval_at_point(dist: DistributionLike[float], value: float) -> float:
        ...     return dist.cdf(value)
    """

    def cdf(self, x: T_distribution) -> T_distribution:
        """Compute cumulative distribution function.

        Args:
            x: Value at which to evaluate the distribution's probability function.

        Returns:
            Cumulative probabilities at x.
        """
        ...

    def invcdf(self, u: T_distribution) -> T_distribution:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability to convert to a quantile.

        Returns:
            Quantiles corresponding to u.
        """
        ...

    def generate(self, n_sims: int | None = None, rng: RandomGenerator | None = None) -> ProteusLike[T_distribution]:
        """Generate random samples from the distribution.

        Args:
            n_sims: Number of simulations. Uses config.n_sims if None.
            rng: Random number generator.

        Returns:
            Generated samples.
        """
        ...
