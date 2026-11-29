"""Elliptical copulas: Gaussian and Student's t."""

from __future__ import annotations

import typing as t
from abc import ABC

import numpy.typing as npt

from .. import ProteusVariable, StochasticScalar
from .._correlation_preparation import RepairMode, prepare_correlation_matrix
from .._maths import special
from .._maths import xp as np
from ..qmc import (
    RandomizedQMCGenerator,  # noqa: F401  (forward reference in RandomGenerator)
    _draw_scenarios,
)
from ..types import RandomGenerator
from ._numerics import _student_t_cdf
from .base import Copula


class EllipticalCopula(Copula, ABC):
    """A base class to represent an elliptical copula.

    Attributes:
        correlation_matrix: Correlation matrix specifying the elliptical or extremal-t dependence.
        dimension: Number of uniform margins, the size of the correlation matrix.
    """

    _matrix: npt.NDArray[np.floating]
    _chol: npt.NDArray[np.floating]

    def __init__(
        self,
        matrix: npt.NDArray[np.floating] | list[list[float]],
        *args: t.Any,
        matrix_type: str = "linear",
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
        **kwargs: t.Any,
    ) -> None:
        """Initialize an elliptical copula.

        Args:
            matrix: Correlation matrix or a factor when matrix_type="chol".
            matrix_type: "linear" for correlations or "chol" for a factor.
            repair: Higham repair by default; "none" rejects invalid inputs.
            weights: Optional positive vector of Higham row/column weights.
            pattern: Optional correlations to hold fixed during repair.
            *args: Retained for compatibility with subclasses.
            **kwargs: Retained for compatibility with subclasses.
        """
        _matrix = np.asarray(matrix, dtype=float)
        if _matrix.ndim != 2 or _matrix.shape[0] != _matrix.shape[1]:
            raise ValueError("Matrix must be square")
        if matrix_type == "linear":
            correlations = _matrix
        elif matrix_type == "chol":
            correlations = _matrix @ _matrix.T
        else:
            raise ValueError("matrix_type must be 'linear' or 'chol'")

        adjusted, self.was_repaired = prepare_correlation_matrix(
            correlations,
            repair=repair,
            weights=weights,
            pattern=pattern,
            name="Copula correlation matrix",
        )
        # Preserve the exact coefficients used by the factor independently
        # of the existing mutable correlation_matrix attribute.
        self._adjusted_correlation_matrix = adjusted.copy()
        self.correlation_matrix = adjusted
        self.dimension = int(adjusted.shape[0])
        if matrix_type == "chol" and not self.was_repaired:
            # A supplied factor already represents the requested correlations.
            self._chol = _matrix.copy()
        else:
            self._chol = np.linalg.cholesky(adjusted)
        self._matrix = _matrix.copy()

    @property
    def adjusted_correlation_matrix(self) -> t.Any:
        """The correlations actually used for simulation, as a copy."""
        return self._adjusted_correlation_matrix.copy()


class GaussianCopula(EllipticalCopula):
    r"""Gaussian (Normal) Copula.

    The Gaussian copula has the cumulative distribution function:

    .. math::

        C(u_1, \ldots, u_d) = \Phi_R\left(\Phi^{-1}(u_1), \ldots, \Phi^{-1}(u_d)\right)

    where :math:`\Phi` is the standard normal CDF, :math:`\Phi^{-1}` is its inverse,
    and :math:`\Phi_R` is the multivariate normal CDF with correlation matrix :math:`R`.

    The Gaussian copula is an elliptical copula that models dependence through
    a multivariate normal distribution.
    """

    def __init__(
        self,
        matrix: npt.NDArray[np.floating] | list[list[float]],
        matrix_type: str = "linear",
        *,
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
    ) -> None:
        """Initialize a Gaussian copula with optional correlation repair.

        Higham repair is automatic when required and raises a UserWarning.
        Inspect adjusted_correlation_matrix to see the coefficients used.

        Args:
            matrix: Matrix supplied for correlation validation or repair.
            matrix_type: Whether the matrix contains correlations or rank correlations.
            pattern: Optional structural constraints on correlation matrix repair.
            repair: Whether and how to repair an invalid correlation matrix.
            weights: Optional weights controlling correlation matrix repair.
        """
        super().__init__(
            matrix,
            matrix_type=matrix_type,
            repair=repair,
            weights=weights,
            pattern=pattern,
        )

    def _transform_to_uniform(self, unnormalised_samples: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Transform normal samples to uniform using CDF.

        Args:
            unnormalised_samples: Latent copula samples before transformation to uniform margins.
        """
        return special.ndtr(unnormalised_samples)

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from the Gaussian copula.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.
        """
        return self._generate_base(n_sims, rng)

    def _generate_unnormalised(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate the latent multivariate samples before uniform transformation.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.
        """
        n_vars = self.correlation_matrix.shape[0]
        normal_samples = _draw_scenarios(rng, "standard_normal", size=(n_vars, n_sims), scenario_axis=1)
        return self._chol.dot(normal_samples)


class StudentsTCopula(EllipticalCopula):
    r"""Student's T Copula.

    The cumulative distribution function (CDF) is:

    .. math::

        C(u_1, \ldots, u_d) = t_{\nu,R}\left(t_{\nu}^{-1}(u_1), \ldots, t_{\nu}^{-1}(u_d)\right)

    where :math:`t_\nu` is the univariate Student's t CDF with :math:`\nu` degrees of freedom,
    :math:`t_\nu^{-1}` is its inverse, and :math:`t_{\nu,R}` is the multivariate Student's t
    CDF with :math:`\nu` degrees of freedom and correlation matrix :math:`R`.

    The Student's t copula exhibits symmetric tail dependence, making it useful for
    modeling joint extreme events. The upper and lower tail dependence coefficients are given by:

    .. math::

        \lambda_U = \lambda_L = 2\,t_{\nu+1}\left(-\sqrt{\frac{(\nu+1)(1-\rho)}{1+\rho}}\right)

    where :math:`\nu` is the degrees of freedom and :math:`\rho` is the correlation parameter.

    Attributes:
        dof: Degrees of freedom of the Student's t copula.
    """

    def __init__(
        self,
        matrix: npt.NDArray[np.float64] | list[list[float]],
        dof: float,
        matrix_type: str = "linear",
        *,
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
    ) -> None:
        """Initialize a Student's t copula with automatic Higham repair.

        Raises UserWarning if correlation coefficients require adjustment.

        Args:
            dof: Degrees of freedom of the Student's t distribution.
            matrix: Matrix supplied for correlation validation or repair.
            matrix_type: Whether the matrix contains correlations or rank correlations.
            pattern: Optional structural constraints on correlation matrix repair.
            repair: Whether and how to repair an invalid correlation matrix.
            weights: Optional weights controlling correlation matrix repair.
        """
        super().__init__(
            matrix,
            matrix_type=matrix_type,
            repair=repair,
            weights=weights,
            pattern=pattern,
        )
        if dof <= 0:
            raise ValueError("Degrees of Freedom must be positive")
        self.dof = dof

    def _transform_to_uniform(self, unnormalised_samples: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Transform t-distributed samples to uniform using CDF.

        Args:
            unnormalised_samples: Latent copula samples before transformation to uniform margins.
        """
        return _student_t_cdf(unnormalised_samples, self.dof)

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from the Student's T copula.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.
        """
        return self._generate_base(n_sims, rng)

    def _generate_unnormalised(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate the latent multivariate samples before uniform transformation.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.
        """
        n_vars = self.correlation_matrix.shape[0]
        normal_samples = self._chol.dot(_draw_scenarios(rng, "standard_normal", size=(n_vars, n_sims), scenario_axis=1))
        chi_samples = np.sqrt(rng.gamma(self.dof / 2, 2 / self.dof, size=n_sims))
        return normal_samples / chi_samples[np.newaxis, :]
