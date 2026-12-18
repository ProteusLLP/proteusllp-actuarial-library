"""Parameter validation and sampling helpers shared by the multivariate distributions."""

from __future__ import annotations

import typing as t

import numpy as np
import numpy.typing as npt

from .._correlation_preparation import RepairMode, prepare_correlation_matrix
from .._maths import asnumpy, to_backend, xp
from ..couplings import couple_stochastic_results
from ..qmc import RandomizedQMCGenerator  # noqa: F401  (forward reference in RandomGenerator)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator
from ..variables import ProteusVariable
from ._types import DensityResult, MatrixInput, MultivariateInput, MultivariateParameter


def _is_numpy_rng(rng: RandomGenerator) -> bool:
    """Return whether a generator produces NumPy arrays.

    Args:
        rng: Random number generator supplying the simulation draws.

    Returns:
        True if the generator belongs to NumPy, otherwise False.
    """
    return type(rng).__module__.startswith("numpy")


def _rng_value(value: t.Any, rng: RandomGenerator) -> t.Any:
    """Place a value on the array backend used by the supplied generator.

    Args:
        value: Value to inspect or evaluate.
        rng: Random number generator supplying the simulation draws.

    Returns:
        The value converted to the generator's backend when necessary.
    """
    if _is_numpy_rng(rng):
        return asnumpy(value) if isinstance(value, xp.ndarray) else value
    return to_backend(value)


def _sequence_values(parameter: MultivariateParameter) -> tuple[list[DistributionParameter], list[str] | None]:
    """Return the values and optional names from a vector parameter.

    Args:
        parameter: Parameter value to validate or convert.

    Returns:
        Component values and their names if the input is a named variable, otherwise None for
        names.
    """
    if isinstance(parameter, ProteusVariable):
        return list(parameter.values.values()), list(parameter.values)
    values = list(parameter)
    return values, None


def _validate_parameter_vector(
    parameter: MultivariateParameter,
    name: str,
    *,
    minimum_length: int = 1,
) -> tuple[list[DistributionParameter], list[str] | None]:
    """Validate and unpack a vector of scalar or stochastic parameters.

    Args:
        parameter: Parameter value to validate or convert.
        name: Name identifying the parameter or dimension.
        minimum_length: Minimum permitted number of components.

    Returns:
        Validated component values and optional component names.

    Raises:
        ValueError: If the vector is too short or has nonfinite values.
    """
    values, names = _sequence_values(parameter)
    if len(values) < minimum_length:
        raise ValueError(f"{name} must contain at least {minimum_length} value(s).")
    for value in values:
        raw = value.values if isinstance(value, StochasticScalar) else value
        backend_value = xp.asarray(to_backend(raw))
        if bool(xp.any(~xp.isfinite(backend_value))):
            raise ValueError(f"{name} values must be finite.")
    return values, names


def _validate_positive_parameter_vector(
    parameter: MultivariateParameter,
    name: str,
    *,
    minimum_length: int = 1,
) -> tuple[list[DistributionParameter], list[str] | None]:
    """Validate and unpack a strictly positive parameter vector.

    Args:
        parameter: Parameter value to validate or convert.
        name: Name identifying the parameter or dimension.
        minimum_length: Minimum permitted number of components.

    Returns:
        Validated positive component values and optional component names.

    Raises:
        ValueError: If any component is nonpositive.
    """
    values, names = _validate_parameter_vector(parameter, name, minimum_length=minimum_length)
    for value in values:
        raw = value.values if isinstance(value, StochasticScalar) else value
        backend_value = xp.asarray(to_backend(raw))
        if bool(xp.any(backend_value <= 0)):
            raise ValueError(f"{name} values must be positive.")
    return values, names


def _parameter_n_sims(parameters: t.Iterable[DistributionParameter]) -> int | None:
    """Return the common simulation count of stochastic parameters.

    Args:
        parameters: Distribution parameters resolved to the simulation axis.

    Returns:
        Common stochastic simulation count, or None if all parameters are fixed.

    Raises:
        ValueError: If stochastic parameters have inconsistent simulation counts.
    """
    result: int | None = None
    for parameter in parameters:
        if not isinstance(parameter, StochasticScalar):
            continue
        if result is None:
            result = parameter.n_sims
        elif parameter.n_sims != result:
            raise ValueError("Stochastic parameters must have the same number of simulations.")
    return result


def _parameter_matrix(
    parameters: t.Sequence[DistributionParameter],
    n_sims: int,
    rng: RandomGenerator,
) -> t.Any:
    """Broadcast vector parameters across simulations on the generator backend.

    Args:
        parameters: Distribution parameters resolved to the simulation axis.
        n_sims: Number of simulations to generate.
        rng: Random number generator supplying the simulation draws.

    Returns:
        Backend matrix with one parameter per row and one simulation per column.

    Raises:
        ValueError: If stochastic parameters have incompatible simulation counts.
    """
    rows: list[t.Any] = []
    for parameter in parameters:
        if isinstance(parameter, StochasticScalar):
            if parameter.n_sims != n_sims:
                raise ValueError(
                    "The number of simulations in each stochastic parameter must "
                    "match the requested number of simulations."
                )
            rows.append(_rng_value(parameter.values, rng))
        else:
            backend = np if _is_numpy_rng(rng) else xp
            rows.append(backend.full(n_sims, parameter, dtype=float))
    backend = np if _is_numpy_rng(rng) else xp
    return backend.stack(rows, axis=0)


def _active_parameter_matrix(parameters: t.Sequence[DistributionParameter], n_sims: int) -> t.Any:
    """Broadcast vector parameters across simulations on PAL's active backend.

    Args:
        parameters: Distribution parameters resolved to the simulation axis.
        n_sims: Number of simulations to generate.

    Returns:
        Active-backend matrix of parameters broadcast across simulations.

    Raises:
        ValueError: If stochastic parameter and observation simulation counts differ.
    """
    rows: list[t.Any] = []
    for parameter in parameters:
        if isinstance(parameter, StochasticScalar):
            if parameter.n_sims != n_sims:
                raise ValueError("Stochastic parameters and observations must have the same number of simulations.")
            rows.append(parameter.values)
        else:
            rows.append(xp.full(n_sims, parameter, dtype=float))
    return xp.stack(rows, axis=0)


def _validate_matrix(matrix: npt.ArrayLike, dimension: int, name: str) -> t.Any:
    """Return the Cholesky factor of a symmetric positive-definite matrix.

    Args:
        matrix: Matrix to validate or transform.
        dimension: Number of components or matrix dimension.
        name: Name identifying the parameter or dimension.

    Returns:
        Lower-triangular Cholesky factor on the active backend.

    Raises:
        ValueError: If the matrix has the wrong dimensions, nonfinite entries, is asymmetric or
            is not positive definite.
    """
    values = xp.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape != (dimension, dimension):
        raise ValueError(f"{name} must be a {dimension} by {dimension} matrix.")
    if bool(xp.any(~xp.isfinite(values))):
        raise ValueError(f"{name} values must be finite.")
    if not bool(xp.allclose(values, values.T)):
        raise ValueError(f"{name} must be symmetric.")
    if float(xp.linalg.eigvalsh(values).min().item()) <= 0:
        raise ValueError(f"{name} must be positive definite.")
    try:
        return xp.linalg.cholesky(values)
    except xp.linalg.LinAlgError as error:
        raise ValueError(f"{name} must be positive definite.") from error


def _prepare_elliptical_scale(
    matrix: npt.ArrayLike,
    dimension: int,
    name: str,
    *,
    repair: RepairMode,
    weights: npt.ArrayLike | None,
    pattern: t.Sequence[tuple[int, int]] | None,
) -> tuple[t.Any, t.Any, t.Any, bool]:
    """Repair correlations while retaining each component's scale.

    Args:
        matrix: Matrix to validate or transform.
        dimension: Number of components or matrix dimension.
        name: Name identifying the parameter or dimension.
        repair: Whether to repair a correlation matrix that is not positive semidefinite.
        weights: Optional weights for the correlation matrix repair.
        pattern: Optional correlation constraints or missing-entry pattern for matrix repair.

    Returns:
        Cholesky factor, adjusted correlation matrix, adjusted scale matrix and a flag
        indicating whether repair was required.

    Raises:
        ValueError: If the scale matrix has the wrong dimensions, nonfinite entries or a
            nonpositive diagonal.
    """
    values = xp.asarray(matrix, dtype=xp.float64)
    if values.ndim != 2 or values.shape != (dimension, dimension):
        raise ValueError(f"{name} must be a {dimension} by {dimension} matrix.")
    if not bool(xp.all(xp.isfinite(values))):
        raise ValueError(f"{name} values must be finite.")
    diagonal = xp.diag(values)
    if not bool(xp.all(diagonal > 0)):
        raise ValueError(f"{name} must have a strictly positive diagonal.")
    standard_deviations = xp.sqrt(diagonal)
    outer_scale = standard_deviations[:, None] * standard_deviations[None, :]
    correlations = values / outer_scale
    adjusted, changed = prepare_correlation_matrix(
        correlations,
        repair=repair,
        weights=weights,
        pattern=pattern,
        name=f"{name} correlation matrix",
    )
    adjusted_scale = adjusted * outer_scale
    chol = xp.linalg.cholesky(adjusted_scale)
    return chol, adjusted, adjusted_scale, changed


def _observation_matrix(x: MultivariateInput, dimension: int) -> tuple[t.Any, list[StochasticScalar]]:
    """Return observations with components in rows and simulations in columns.

    Args:
        x: Vector or matrix of evaluation points, according to the distribution.
        dimension: Number of components or matrix dimension.

    Returns:
        Observation matrix with components in rows and simulations in columns, and the
        stochastic inputs used for coupling.

    Raises:
        ValueError: If the observation dimensions do not match the distribution.
    """
    stochastic_inputs: list[StochasticScalar] = []
    if isinstance(x, ProteusVariable):
        if len(x) != dimension:
            raise ValueError(f"x must contain {dimension} components.")
        values = list(x.values.values())
        stochastic_inputs = [value for value in values if isinstance(value, StochasticScalar)]
        n_sims = _parameter_n_sims(stochastic_inputs) or 1
        rows = [
            value.values if isinstance(value, StochasticScalar) else xp.full(n_sims, value, dtype=float)
            for value in values
        ]
        return xp.stack(rows, axis=0), stochastic_inputs

    values = xp.asarray(x, dtype=float)
    if values.ndim == 1:
        if values.shape[0] != dimension:
            raise ValueError(f"x must contain {dimension} components.")
        return values[:, xp.newaxis], stochastic_inputs
    if values.ndim == 2 and values.shape[0] == dimension:
        return values, stochastic_inputs
    raise ValueError(f"x must have shape ({dimension},) or ({dimension}, n_sims).")


def _density_result(values: t.Any, stochastic_inputs: t.Iterable[DistributionParameter]) -> DensityResult:
    """Wrap simulation-varying density values and preserve their coupling.

    Args:
        values: Resolved component values used in the joint calculation.
        stochastic_inputs: Stochastic parameter inputs whose simulation alignment must be preserved.

    Returns:
        A scalar for a single fixed evaluation, otherwise a stochastic scalar coupled to the
        stochastic inputs.
    """
    inputs = [value for value in stochastic_inputs if isinstance(value, StochasticScalar)]
    result = xp.asarray(values)
    if result.size == 1 and not inputs:
        return float(result.item())
    wrapped = StochasticScalar(result.reshape(-1))
    couple_stochastic_results((wrapped,), inputs)
    return wrapped


def _validate_degrees_of_freedom(df: DistributionParameter, dimension: int) -> None:
    """Validate degrees of freedom for a nonsingular matrix distribution.

    Args:
        df: Degrees of freedom of the matrix distribution.
        dimension: Number of components or matrix dimension.

    Raises:
        ValueError: If degrees of freedom are nonfinite or do not exceed dimension minus one.
    """
    raw = df.values if isinstance(df, StochasticScalar) else df
    values = xp.asarray(to_backend(raw), dtype=float)
    if bool(xp.any(~xp.isfinite(values))) or bool(xp.any(values <= dimension - 1)):
        raise ValueError(f"df must be finite and greater than {dimension - 1}.")


def _matrix_observations(
    x: MatrixInput,
    dimension: int,
) -> tuple[t.Any, list[StochasticScalar]]:
    """Return matrix observations with simulations in the leading dimension.

    Args:
        x: Vector or matrix of evaluation points, according to the distribution.
        dimension: Number of components or matrix dimension.

    Returns:
        Observation array with shape (n_sims, dimension, dimension) and the stochastic inputs
        used for coupling.

    Raises:
        ValueError: If the observation matrices have incompatible row, column or array
            dimensions.
    """
    stochastic_inputs: list[StochasticScalar] = []
    if isinstance(x, ProteusVariable):
        if len(x) != dimension:
            raise ValueError(f"x must contain {dimension} rows.")
        matrix_values: list[list[t.Any]] = []
        raw_values: list[t.Any] = []
        for row in x:
            if not isinstance(row, ProteusVariable) or len(row) != dimension:
                raise ValueError(f"Each row of x must contain {dimension} columns.")
            values = list(row.values.values())
            raw_values.extend(values)
            matrix_values.append(values)
        stochastic_inputs = [value for value in raw_values if isinstance(value, StochasticScalar)]
        n_sims = _parameter_n_sims(stochastic_inputs) or 1
        rows = [
            xp.stack(
                [
                    value.values if isinstance(value, StochasticScalar) else xp.full(n_sims, value, dtype=float)
                    for value in row
                ],
                axis=0,
            )
            for row in matrix_values
        ]
        return xp.moveaxis(xp.stack(rows, axis=0), -1, 0), stochastic_inputs

    values = xp.asarray(x, dtype=float)
    if values.ndim == 2 and values.shape == (dimension, dimension):
        return values[xp.newaxis, :, :], stochastic_inputs
    if values.ndim == 3 and values.shape[1:] == (dimension, dimension):
        return values, stochastic_inputs
    raise ValueError(f"x must have shape ({dimension}, {dimension}), or (n_sims, {dimension}, {dimension}).")


def _positive_definite_support(observations: t.Any) -> tuple[t.Any, t.Any]:
    """Return positive-definite support flags and finite safe observations.

    Args:
        observations: Observed component vectors in the model's component order.

    Returns:
        Boolean support flags and safe matrices suitable for numerical factorization.
    """
    finite = xp.all(xp.isfinite(observations), axis=(1, 2))
    identity = xp.eye(observations.shape[1], dtype=float)
    safe = xp.where(finite[:, xp.newaxis, xp.newaxis], observations, identity)
    symmetric = xp.all(xp.isclose(safe, xp.swapaxes(safe, 1, 2)), axis=(1, 2))
    positive_definite = xp.linalg.eigvalsh(safe)[:, 0] > 0
    valid = finite & symmetric & positive_definite
    # Unsupported finite points may be singular, so mask them before solves.
    safe = xp.where(valid[:, xp.newaxis, xp.newaxis], safe, identity)
    return valid, safe
