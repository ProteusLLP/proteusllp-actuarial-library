"""Wishart and inverse Wishart matrix distributions."""

from __future__ import annotations

import typing as t

import numpy as np
import numpy.typing as npt

from .._maths import special, xp
from ..qmc import (
    RandomizedQMCGenerator,  # noqa: F401  (forward reference in RandomGenerator)
    _draw_scenarios,
)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator
from ._helpers import (
    _density_result,
    _is_numpy_rng,
    _matrix_observations,
    _parameter_n_sims,
    _positive_definite_support,
    _rng_value,
    _validate_degrees_of_freedom,
    _validate_matrix,
)
from ._types import DensityResult, MatrixInput
from .base import MatrixDistributionBase


def _bartlett_factor(
    df: DistributionParameter,
    dimension: int,
    n_sims: int,
    rng: RandomGenerator,
) -> t.Any:
    """Generate lower-triangular Bartlett factors on the RNG backend.

    Args:
        df: Degrees of freedom of the matrix distribution.
        dimension: Number of components or matrix dimension.
        n_sims: Number of simulations to generate.
        rng: Random number generator supplying the simulation draws.

    Returns:
        Lower-triangular Bartlett factors with one matrix per simulation.
    """
    backend = np if _is_numpy_rng(rng) else xp
    if isinstance(df, StochasticScalar):
        df_values = _rng_value(df.values, rng)
    else:
        df_values = backend.full(n_sims, df, dtype=float)
    factor = backend.tril(
        _draw_scenarios(rng, "standard_normal", size=(n_sims, dimension, dimension), scenario_axis=0), k=-1
    )
    diagonal_df = df_values[:, None] - backend.arange(dimension)[None, :]
    diagonal = backend.sqrt(_draw_scenarios(rng, "gamma", diagonal_df / 2, 2.0, scenario_axis=0))
    indices = backend.arange(dimension)
    factor[:, indices, indices] = diagonal
    return factor


class Wishart(MatrixDistributionBase):
    r"""Wishart distribution over positive-definite matrices.

    If :math:`S\sim W_p(\nu,\Sigma)`, its density is

    .. math::

        f(S) = \frac{|S|^{(\nu-p-1)/2}
        \exp\{-\operatorname{tr}(\Sigma^{-1}S)/2\}}
        {2^{\nu p/2}|\Sigma|^{\nu/2}\Gamma_p(\nu/2)},

    for positive-definite :math:`S`, where :math:`\nu>p-1` and
    :math:`\Sigma` is positive definite. The mean is
    :math:`\operatorname{E}[S]=\nu\Sigma`.

    References:
        Eaton, M. L. (1983). Multivariate Statistics: A Vector Space Approach.
        Wiley.

    Attributes:
        df: Degrees of freedom of the matrix distribution.
        scale: Scale matrix of the matrix distribution.
    """

    def __init__(
        self,
        df: DistributionParameter,
        scale: npt.ArrayLike,
        *,
        component_names: t.Sequence[str] | None = None,
        row_dim_name: str = "row",
        column_dim_name: str = "column",
    ) -> None:
        """Initialize a Wishart distribution.

        Args:
            df: Degrees of freedom of the matrix distribution.
            scale: Positive-definite scale matrix for the matrix distribution.
            component_names: Names of the simulated components, in their parameter-vector order.
            row_dim_name: Name of the matrix row dimension.
            column_dim_name: Name of the matrix column dimension.

        Raises:
            ValueError: If scale is not square.
        """
        scale_values = xp.asarray(scale, dtype=float)
        if scale_values.ndim != 2 or scale_values.shape[0] != scale_values.shape[1]:
            raise ValueError("scale must be a square matrix.")
        dimension = scale_values.shape[0]
        self.df = df
        self.scale = scale_values
        self._chol = _validate_matrix(scale_values, dimension, "scale")
        _validate_degrees_of_freedom(df, dimension)
        self._scale_inverse = xp.linalg.solve(scale_values, xp.eye(dimension))
        self._log_determinant = 2 * xp.sum(xp.log(xp.diag(self._chol)))
        super().__init__(
            dimension,
            component_names=component_names,
            row_dim_name=row_dim_name,
            column_dim_name=column_dim_name,
        )

    @property
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Resolve the parameters needed for joint simulation."""
        return (self.df,)

    def _generate_matrices(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate the matrix-valued draws for each simulation.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Backend array of square matrix samples with simulations on the final axis.
        """
        backend = np if _is_numpy_rng(rng) else xp
        factor = _bartlett_factor(self.df, self.dimension, n_sims, rng)
        chol = _rng_value(self._chol, rng)
        transformed = backend.matmul(chol[None, :, :], factor)
        samples = backend.matmul(transformed, backend.swapaxes(transformed, 1, 2))
        return backend.moveaxis(samples, 0, -1)

    def logpdf(self, x: MatrixInput) -> DensityResult:
        """Compute the joint log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint log density as a scalar for a fixed observation or a coupled stochastic
            scalar for simulation-indexed inputs.

        Raises:
            ValueError: If observations and stochastic parameters have incompatible simulation
                counts.
        """
        observations, stochastic_inputs = _matrix_observations(x, self.dimension)
        parameter_n_sims = _parameter_n_sims(self._parameters) or 1
        n_sims = max(observations.shape[0], parameter_n_sims)
        if observations.shape[0] not in (1, n_sims):
            raise ValueError("Observations and stochastic parameters must have compatible simulation counts.")
        observations = xp.broadcast_to(observations, (n_sims, self.dimension, self.dimension))
        valid, safe = _positive_definite_support(observations)
        raw_df = self.df.values if isinstance(self.df, StochasticScalar) else xp.full(n_sims, self.df)
        df = xp.broadcast_to(raw_df, (n_sims,))
        _, log_determinant = xp.linalg.slogdet(safe)
        trace = xp.einsum("ij,sji->s", self._scale_inverse, safe)
        result = (
            0.5 * (df - self.dimension - 1) * log_determinant
            - 0.5 * trace
            - 0.5 * df * self.dimension * np.log(2)
            - 0.5 * df * self._log_determinant
            - special.multigammaln(df / 2, self.dimension)
        )
        result = xp.where(valid, result, -xp.inf)
        return _density_result(result, (*stochastic_inputs, *self._parameters))


class InverseWishart(MatrixDistributionBase):
    r"""Inverse Wishart distribution over positive-definite matrices.

    If :math:`S\sim W_p^{-1}(\nu,\Psi)`, its density is

    .. math::

        f(S) = \frac{|\Psi|^{\nu/2}
        \exp\{-\operatorname{tr}(\Psi S^{-1})/2\}}
        {2^{\nu p/2}|S|^{(\nu+p+1)/2}\Gamma_p(\nu/2)},

    for positive-definite :math:`S`. When :math:`\nu>p+1`, its mean is

    .. math::

        \operatorname{E}[S] = \frac{\Psi}{\nu-p-1}.

    References:
        Axen, S. D. (2023). Efficiently generating inverse-Wishart matrices
        and their Cholesky factors. arXiv:2310.15884.

    Attributes:
        df: Degrees of freedom of the matrix distribution.
        scale: Scale matrix of the matrix distribution.
    """

    def __init__(
        self,
        df: DistributionParameter,
        scale: npt.ArrayLike,
        *,
        component_names: t.Sequence[str] | None = None,
        row_dim_name: str = "row",
        column_dim_name: str = "column",
    ) -> None:
        """Initialize an inverse Wishart distribution.

        Args:
            df: Degrees of freedom of the matrix distribution.
            scale: Positive-definite scale matrix for the matrix distribution.
            component_names: Names of the simulated components, in their parameter-vector order.
            row_dim_name: Name of the matrix row dimension.
            column_dim_name: Name of the matrix column dimension.

        Raises:
            ValueError: If scale is not square.
        """
        scale_values = xp.asarray(scale, dtype=float)
        if scale_values.ndim != 2 or scale_values.shape[0] != scale_values.shape[1]:
            raise ValueError("scale must be a square matrix.")
        dimension = scale_values.shape[0]
        self.df = df
        self.scale = scale_values
        self._chol = _validate_matrix(scale_values, dimension, "scale")
        _validate_degrees_of_freedom(df, dimension)
        self._log_determinant = 2 * xp.sum(xp.log(xp.diag(self._chol)))
        super().__init__(
            dimension,
            component_names=component_names,
            row_dim_name=row_dim_name,
            column_dim_name=column_dim_name,
        )

    @property
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Resolve the parameters needed for joint simulation."""
        return (self.df,)

    def _generate_matrices(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate the matrix-valued draws for each simulation.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Backend array of square matrix samples with simulations on the final axis.
        """
        backend = np if _is_numpy_rng(rng) else xp
        factor = _bartlett_factor(self.df, self.dimension, n_sims, rng)
        chol = _rng_value(self._chol, rng)
        right_hand_side = backend.broadcast_to(chol.T, (n_sims, self.dimension, self.dimension))
        solved = backend.linalg.solve(factor, right_hand_side)
        samples = backend.matmul(backend.swapaxes(solved, 1, 2), solved)
        return backend.moveaxis(samples, 0, -1)

    def logpdf(self, x: MatrixInput) -> DensityResult:
        """Compute the joint log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Joint log density as a scalar for a fixed observation or a coupled stochastic
            scalar for simulation-indexed inputs.

        Raises:
            ValueError: If observations and stochastic parameters have incompatible simulation
                counts.
        """
        observations, stochastic_inputs = _matrix_observations(x, self.dimension)
        parameter_n_sims = _parameter_n_sims(self._parameters) or 1
        n_sims = max(observations.shape[0], parameter_n_sims)
        if observations.shape[0] not in (1, n_sims):
            raise ValueError("Observations and stochastic parameters must have compatible simulation counts.")
        observations = xp.broadcast_to(observations, (n_sims, self.dimension, self.dimension))
        valid, safe = _positive_definite_support(observations)
        raw_df = self.df.values if isinstance(self.df, StochasticScalar) else xp.full(n_sims, self.df)
        df = xp.broadcast_to(raw_df, (n_sims,))
        _, log_determinant = xp.linalg.slogdet(safe)
        scale = xp.broadcast_to(self.scale, (n_sims, self.dimension, self.dimension))
        solved = xp.linalg.solve(safe, scale)
        trace = xp.sum(xp.diagonal(solved, axis1=1, axis2=2), axis=1)
        result = (
            0.5 * df * self._log_determinant
            - 0.5 * (df + self.dimension + 1) * log_determinant
            - 0.5 * trace
            - 0.5 * df * self.dimension * np.log(2)
            - special.multigammaln(df / 2, self.dimension)
        )
        result = xp.where(valid, result, -xp.inf)
        return _density_result(result, (*stochastic_inputs, *self._parameters))
