"""Base classes for vector and matrix distributions."""

from __future__ import annotations

import typing as t
from abc import ABC, abstractmethod

import numpy as np

from .._maths import to_backend
from ..config import config
from ..couplings import couple_stochastic_results
from ..qmc import RandomizedQMCGenerator  # noqa: F401  (forward reference in RandomGenerator)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator
from ..variables import ProteusVariable
from ._helpers import _parameter_n_sims
from ._types import DensityResult, MatrixInput, MatrixResult, MultivariateInput, MultivariateResult


class MultivariateDistributionBase(ABC):
    """Base class for distributions whose samples contain several components.

    Attributes:
        component_names: Ordered labels for the vector components or matrix rows and columns.
        dim_name: Name of the output component dimension.
        dimension: Number of vector components or matrix rows and columns.
    """

    dimension: int

    def __init__(
        self,
        dimension: int,
        *,
        component_names: t.Sequence[str] | None = None,
        dim_name: str = "component",
    ) -> None:
        """Initialize a multivariate distribution.

        Args:
            dimension: Number of components in each generated sample.
            component_names: Optional names for the components.
            dim_name: Name of the component dimension.

        Raises:
            ValueError: If component_names has the wrong length or contains duplicate names.
        """
        self.dimension = dimension
        self.dim_name = dim_name
        if component_names is None:
            self.component_names = [f"component_{index + 1}" for index in range(dimension)]
        else:
            self.component_names = list(component_names)
            if len(self.component_names) != dimension:
                raise ValueError(f"component_names must contain {dimension} names.")
            if len(set(self.component_names)) != dimension:
                raise ValueError("component_names must be unique.")

    @property
    @abstractmethod
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Return scalar and stochastic parameters used by the distribution."""

    @abstractmethod
    def _generate_matrix(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate samples with components in rows and simulations in columns.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Backend array with components in rows and simulations in columns.
        """

    @abstractmethod
    def logpdf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint log density as a scalar for a fixed observation or a coupled stochastic
            scalar for simulation-indexed inputs.
        """

    def pdf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint density as a scalar or a coupled stochastic scalar.
        """
        result = self.logpdf(x)
        if isinstance(result, StochasticScalar):
            return t.cast(StochasticScalar, np.exp(result))
        return float(np.exp(result))

    def generate(
        self,
        n_sims: int | None = None,
        rng: RandomGenerator | None = None,
    ) -> MultivariateResult:
        """Generate random samples from the distribution.

        Args:
            n_sims: Number of simulations. Uses the configured value when omitted.
            rng: Random number generator. Uses the configured generator when omitted.

        Returns:
            A named variable containing one stochastic scalar per component.

        Raises:
            ValueError: If n_sims is nonpositive or differs from the stochastic parameter
                simulation count.
            RuntimeError: If the sampler returns an invalid sample shape.
        """
        if n_sims is None:
            n_sims = config.n_sims
        if n_sims < 1:
            raise ValueError(f"n_sims must be >= 1, got {n_sims}")
        parameter_n_sims = _parameter_n_sims(self._parameters)
        if parameter_n_sims is not None and parameter_n_sims != n_sims:
            raise ValueError(
                "The number of simulations in stochastic parameters must match the requested number of simulations."
            )
        if rng is None:
            rng = config.rng

        samples = self._generate_matrix(n_sims, rng)
        active_samples = to_backend(samples)
        if active_samples.shape != (self.dimension, n_sims):
            raise RuntimeError("A multivariate sampler returned an invalid sample shape.")
        components = {name: StochasticScalar(active_samples[index]) for index, name in enumerate(self.component_names)}
        result = ProteusVariable[StochasticScalar](self.dim_name, components)
        stochastic_parameters = (p for p in self._parameters if isinstance(p, StochasticScalar))
        couple_stochastic_results(components.values(), stochastic_parameters, n_sims=n_sims)
        return result


class MatrixDistributionBase(ABC):
    """Base class for distributions whose samples are square matrices.

    Attributes:
        column_dim_name: Name of the output matrix column dimension.
        component_names: Ordered labels for the vector components or matrix rows and columns.
        dimension: Number of vector components or matrix rows and columns.
        row_dim_name: Name of the output matrix row dimension.
    """

    dimension: int

    def __init__(
        self,
        dimension: int,
        *,
        component_names: t.Sequence[str] | None = None,
        row_dim_name: str = "row",
        column_dim_name: str = "column",
    ) -> None:
        """Initialize a matrix distribution.

        Args:
            dimension: Number of rows and columns in each generated matrix.
            component_names: Optional names used for both matrix axes.
            row_dim_name: Name of the row dimension.
            column_dim_name: Name of the column dimension.

        Raises:
            ValueError: If row and column dimension names coincide or component_names has the
                wrong length or duplicate entries.
        """
        self.dimension = dimension
        self.row_dim_name = row_dim_name
        self.column_dim_name = column_dim_name
        if row_dim_name == column_dim_name:
            raise ValueError("row_dim_name and column_dim_name must be different.")
        if component_names is None:
            self.component_names = [f"component_{index + 1}" for index in range(dimension)]
        else:
            self.component_names = list(component_names)
            if len(self.component_names) != dimension:
                raise ValueError(f"component_names must contain {dimension} names.")
            if len(set(self.component_names)) != dimension:
                raise ValueError("component_names must be unique.")

    @property
    @abstractmethod
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Return scalar and stochastic parameters used by the distribution."""

    @abstractmethod
    def _generate_matrices(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate samples with shape ``(dimension, dimension, n_sims)``.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Backend array of square matrix samples with simulations on the final axis.
        """

    @abstractmethod
    def logpdf(self, x: MatrixInput) -> DensityResult:
        """Compute the matrix-variate log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Matrix-variate log density as a scalar or a coupled stochastic scalar.
        """

    def pdf(self, x: MatrixInput) -> DensityResult:
        """Compute the matrix-variate probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Matrix-variate density as a scalar or a coupled stochastic scalar.
        """
        result = self.logpdf(x)
        if isinstance(result, StochasticScalar):
            return t.cast(StochasticScalar, np.exp(result))
        return float(np.exp(result))

    def generate(
        self,
        n_sims: int | None = None,
        rng: RandomGenerator | None = None,
    ) -> MatrixResult:
        """Generate random positive-definite matrices.

        Args:
            n_sims: Number of simulations. Uses the configured value when omitted.
            rng: Random number generator. Uses the configured generator when omitted.

        Returns:
            A named row-by-column variable with a stochastic scalar at each entry.

        Raises:
            ValueError: If n_sims is nonpositive or differs from the stochastic parameter
                simulation count.
            RuntimeError: If the sampler returns an invalid sample shape.
        """
        if n_sims is None:
            n_sims = config.n_sims
        if n_sims < 1:
            raise ValueError(f"n_sims must be >= 1, got {n_sims}")
        parameter_n_sims = _parameter_n_sims(self._parameters)
        if parameter_n_sims is not None and parameter_n_sims != n_sims:
            raise ValueError(
                "The number of simulations in stochastic parameters must match the requested number of simulations."
            )
        if rng is None:
            rng = config.rng

        samples = to_backend(self._generate_matrices(n_sims, rng))
        expected_shape = (self.dimension, self.dimension, n_sims)
        if samples.shape != expected_shape:
            raise RuntimeError("A matrix sampler returned an invalid sample shape.")
        rows = {
            row_name: ProteusVariable[StochasticScalar](
                self.column_dim_name,
                {
                    column_name: StochasticScalar(samples[row_index, column_index])
                    for column_index, column_name in enumerate(self.component_names)
                },
            )
            for row_index, row_name in enumerate(self.component_names)
        }
        result = ProteusVariable[ProteusVariable[StochasticScalar]](self.row_dim_name, rows)
        stochastic_parameters = (p for p in self._parameters if isinstance(p, StochasticScalar))
        leaves = (entry for row in rows.values() for entry in row.values.values())
        couple_stochastic_results(leaves, stochastic_parameters, n_sims=n_sims)
        return result
