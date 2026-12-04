"""Elliptical copulas: Gaussian and Student's t."""

from __future__ import annotations

import typing as t
from abc import ABC

import numpy.typing as npt
import scipy.stats

from .. import ProteusVariable, StochasticScalar
from .._correlation_preparation import RepairMode, prepare_correlation_matrix
from .._maths import asnumpy, special
from .._maths import xp as np
from ..qmc import (
    RandomizedQMCGenerator,  # noqa: F401  (forward reference in RandomGenerator)
    _draw_scenarios,
)
from ..types import RandomGenerator
from ._measures import Measure, PairSpec, pair_parameter_matrix, student_t_spearman_rho_matrix
from ._numerics import _bivariate_normal_cdf, _bivariate_t_cdf, _student_t_cdf, _student_t_ppf
from .base import Copula

# SciPy's type stubs give the arguments of the frozen multivariate normal and t
# distributions, and the cdf option maxpts, the wrong types.
_multivariate_normal: t.Any = scipy.stats.multivariate_normal
_multivariate_t: t.Any = scipy.stats.multivariate_t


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
            *args: Retained for compatibility with subclasses.
            matrix_type: "linear" for correlations or "chol" for a factor.
            repair: Higham repair by default; "none" rejects invalid inputs.
            weights: Optional positive vector of Higham row/column weights.
            pattern: Optional correlations to hold fixed during repair.
            **kwargs: Retained for compatibility with subclasses.

        Raises:
            ValueError: If matrix is not square or matrix_type is unsupported.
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

    Its Kendall's tau is :math:`\tau = \tfrac{2}{\pi}\arcsin\rho` and its
    Spearman's rho is :math:`\rho_S = \tfrac{6}{\pi}\arcsin\tfrac{\rho}{2}`.
    Use :meth:`from_kendall_tau_matrix` or :meth:`from_spearman_rho_matrix` to
    build the copula from rank correlations. The Gaussian copula has no tail
    dependence unless :math:`\rho = 1`.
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
            matrix_type: Whether matrix contains correlations (linear) or a Cholesky factor (chol).
            repair: Whether and how to repair an invalid correlation matrix.
            weights: Optional weights controlling correlation matrix repair.
            pattern: Optional structural constraints on correlation matrix repair.
        """
        super().__init__(
            matrix,
            matrix_type=matrix_type,
            repair=repair,
            weights=weights,
            pattern=pattern,
        )

    @classmethod
    def from_kendall_tau_matrix(
        cls,
        tau_matrix: npt.ArrayLike,
        *,
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
    ) -> GaussianCopula:
        r"""Create a Gaussian copula from a matrix of Kendall's :math:`\tau`.

        Each correlation is :math:`\rho = \sin(\pi\tau/2)`. Rank correlations
        estimated pair by pair do not always give a positive semidefinite
        correlation matrix, so the usual repair options apply.

        Args:
            tau_matrix: Symmetric matrix of Kendall's tau values. Its diagonal is ignored.
            repair: Whether and how to repair an invalid correlation matrix.
            weights: Optional weights controlling correlation matrix repair.
            pattern: Optional structural constraints on correlation matrix repair.

        Returns:
            The Gaussian copula whose pairs have those rank correlations.
        """
        matrix = pair_parameter_matrix("kendall_tau", tau_matrix, "gaussian", diagonal=1.0)
        return cls(matrix, repair=repair, weights=weights, pattern=pattern)

    @classmethod
    def from_spearman_rho_matrix(
        cls,
        rho_matrix: npt.ArrayLike,
        *,
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
    ) -> GaussianCopula:
        r"""Create a Gaussian copula from a matrix of Spearman's :math:`\rho_S`.

        Each correlation is :math:`\rho = 2\sin(\pi\rho_S/6)`. Rank correlations
        estimated pair by pair do not always give a positive semidefinite
        correlation matrix, so the usual repair options apply.

        Args:
            rho_matrix: Symmetric matrix of Spearman's rho values. Its diagonal is ignored.
            repair: Whether and how to repair an invalid correlation matrix.
            weights: Optional weights controlling correlation matrix repair.
            pattern: Optional structural constraints on correlation matrix repair.

        Returns:
            The Gaussian copula whose pairs have those rank correlations.
        """
        matrix = pair_parameter_matrix("spearman_rho", rho_matrix, "gaussian", diagonal=1.0)
        return cls(matrix, repair=repair, weights=weights, pattern=pattern)

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the Gaussian correlation of variables i and j.
        """
        return PairSpec("gaussian", float(self.correlation_matrix[i, j]))

    def _cdf(self, points: t.Any) -> t.Any:
        """Evaluate the multivariate normal distribution at the normal scores.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Joint Gaussian copula cumulative probabilities at the supplied points.
        """
        scores = special.ndtri(points)
        if points.shape[1] == 2:
            return _bivariate_normal_cdf(scores[:, 0], scores[:, 1], float(self.correlation_matrix[0, 1]))
        result = _multivariate_normal.cdf(
            asnumpy(scores),
            mean=None,
            cov=asnumpy(self.correlation_matrix),
            allow_singular=True,
            abseps=1e-6,
            releps=1e-6,
        )
        return np.asarray(result, dtype=float).reshape(-1)

    def _transform_to_uniform(self, unnormalised_samples: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Transform normal samples to uniform using CDF.

        Args:
            unnormalised_samples: Latent copula samples before transformation to uniform margins.

        Returns:
            Uniform margins obtained by applying the standard normal CDF.
        """
        return special.ndtr(unnormalised_samples)

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from the Gaussian copula.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Named variable containing coupled uniform stochastic scalars.
        """
        return self._generate_base(n_sims, rng)

    def _generate_unnormalised(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate the latent multivariate samples before uniform transformation.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Correlated standard normal samples with variables in rows and simulations in
            columns.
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

    Its Kendall's tau is :math:`\tau = \tfrac{2}{\pi}\arcsin\rho` for every
    degrees of freedom, so :meth:`from_kendall_tau_matrix` is the usual way to
    choose the correlations from data (Demarta and McNeil, 2005). Spearman's
    rho depends on the degrees of freedom. It is evaluated from a series in
    the correlation, :math:`\rho_S = (6/\pi) E[\arcsin(\rho T)]`, whose
    coefficients are moments of a random variable :math:`T` that depends only on
    :math:`\nu`, and for correlations near one from an exact expansion in
    :math:`1 - \rho^2`. :meth:`from_spearman_rho_matrix` inverts it. Use
    :meth:`from_tail_dependence_matrix` to choose the correlations from tail
    dependence coefficients.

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
            matrix: Matrix supplied for correlation validation or repair.
            dof: Degrees of freedom of the Student's t distribution.
            matrix_type: Whether matrix contains correlations (linear) or a Cholesky factor (chol).
            repair: Whether and how to repair an invalid correlation matrix.
            weights: Optional weights controlling correlation matrix repair.
            pattern: Optional structural constraints on correlation matrix repair.

        Raises:
            ValueError: If dof is not positive.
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

    @classmethod
    def from_kendall_tau_matrix(
        cls,
        tau_matrix: npt.ArrayLike,
        dof: float,
        *,
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
    ) -> StudentsTCopula:
        r"""Create a Student's t copula from a matrix of Kendall's :math:`\tau`.

        Each correlation is :math:`\rho = \sin(\pi\tau/2)`. Rank correlations
        estimated pair by pair do not always give a positive semidefinite
        correlation matrix, so the usual repair options apply.

        Args:
            tau_matrix: Symmetric matrix of Kendall's tau values. Its diagonal is ignored.
            dof: Degrees of freedom of the Student's t distribution.
            repair: Whether and how to repair an invalid correlation matrix.
            weights: Optional weights controlling correlation matrix repair.
            pattern: Optional structural constraints on correlation matrix repair.

        Returns:
            The Student's t copula whose pairs have those rank correlations.
        """
        matrix = pair_parameter_matrix("kendall_tau", tau_matrix, "students_t", dof, diagonal=1.0)
        return cls(matrix, dof, repair=repair, weights=weights, pattern=pattern)

    @classmethod
    def from_spearman_rho_matrix(
        cls,
        rho_matrix: npt.ArrayLike,
        dof: float,
        *,
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
    ) -> StudentsTCopula:
        r"""Create a Student's t copula from a matrix of Spearman's :math:`\rho_S`.

        Unlike the Gaussian copula, whose correlation is :math:`2\sin(\pi\rho_S/6)`,
        the Student's t copula's Spearman's rho depends on the degrees of freedom.
        Each correlation is found by inverting the series for
        :meth:`spearman_rho`. Rank correlations estimated pair by pair do not
        always give a positive semidefinite correlation matrix, so the usual
        repair options apply.

        Args:
            rho_matrix: Symmetric matrix of Spearman's rho values. Its diagonal is ignored.
            dof: Degrees of freedom of the Student's t distribution.
            repair: Whether and how to repair an invalid correlation matrix.
            weights: Optional weights controlling correlation matrix repair.
            pattern: Optional structural constraints on correlation matrix repair.

        Returns:
            The Student's t copula whose pairs have those rank correlations.

        Notes:
            The underlying calculation raises ValueError if a rank correlation cannot be attained.
        """
        matrix = pair_parameter_matrix("spearman_rho", rho_matrix, "students_t", dof, diagonal=1.0)
        return cls(matrix, dof, repair=repair, weights=weights, pattern=pattern)

    @classmethod
    def from_tail_dependence_matrix(
        cls,
        tail_dependence_matrix: npt.ArrayLike,
        dof: float,
        *,
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
    ) -> StudentsTCopula:
        r"""Create a Student's t copula from a matrix of tail dependence coefficients.

        The upper and lower tail dependence coefficients of the Student's t
        copula are equal, so one matrix specifies both. For a given degrees of
        freedom each coefficient determines the correlation of its pair.

        Args:
            tail_dependence_matrix: Symmetric matrix of tail dependence
                coefficients in :math:`[0, 1]`. Its diagonal is ignored.
            dof: Degrees of freedom of the Student's t distribution.
            repair: Whether and how to repair an invalid correlation matrix.
            weights: Optional weights controlling correlation matrix repair.
            pattern: Optional structural constraints on correlation matrix repair.

        Returns:
            The Student's t copula whose pairs have those tail dependence coefficients.
        """
        matrix = pair_parameter_matrix("upper_tail_dependence", tail_dependence_matrix, "students_t", dof, diagonal=1.0)
        return cls(matrix, dof, repair=repair, weights=weights, pattern=pattern)

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec containing the correlation and degrees of freedom of the selected
            Student's t margin.
        """
        return PairSpec("students_t", float(self.correlation_matrix[i, j]), float(self.dof))

    def _pair_measure_matrix(self, measure: Measure) -> npt.NDArray[t.Any]:
        """Evaluate a dependence measure for every pair of variables.

        Spearman's rho of every pair is summed together from the series, which
        is far faster than evaluating one pair at a time for a large matrix.

        Args:
            measure: The measure to evaluate.

        Returns:
            Symmetric matrix of the requested pairwise dependence measure.
        """
        if measure == "spearman_rho":
            return student_t_spearman_rho_matrix(self.correlation_matrix, float(self.dof))
        return super()._pair_measure_matrix(measure)

    def _cdf(self, points: t.Any) -> t.Any:
        """Evaluate the multivariate Student's t distribution at the t scores.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Joint Student's t copula cumulative probabilities at the supplied points.
        """
        scores = _student_t_ppf(points, self.dof)
        if points.shape[1] == 2:
            return _bivariate_t_cdf(scores[:, 0], scores[:, 1], float(self.correlation_matrix[0, 1]), self.dof)
        distribution = _multivariate_t(shape=asnumpy(self.correlation_matrix), df=self.dof, allow_singular=True)
        return np.asarray(distribution.cdf(asnumpy(scores), maxpts=10_000 * points.shape[1]), dtype=float).reshape(-1)

    def _transform_to_uniform(self, unnormalised_samples: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Transform t-distributed samples to uniform using CDF.

        Args:
            unnormalised_samples: Latent copula samples before transformation to uniform margins.

        Returns:
            Uniform margins obtained by applying the Student's t CDF.
        """
        return _student_t_cdf(unnormalised_samples, self.dof)

    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate samples from the Student's T copula.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Named variable containing coupled uniform stochastic scalars.
        """
        return self._generate_base(n_sims, rng)

    def _generate_unnormalised(self, n_sims: int, rng: RandomGenerator) -> npt.NDArray[np.floating]:
        """Generate the latent multivariate samples before uniform transformation.

        Args:
            n_sims: Number of simulations on the scenario axis.
            rng: Random number generator supplying the draws.

        Returns:
            Correlated Student's t samples with variables in rows and simulations in
            columns.
        """
        n_vars = self.correlation_matrix.shape[0]
        normal_samples = self._chol.dot(_draw_scenarios(rng, "standard_normal", size=(n_vars, n_sims), scenario_axis=1))
        chi_samples = np.sqrt(rng.gamma(self.dof / 2, 2 / self.dof, size=n_sims))
        return normal_samples / chi_samples[np.newaxis, :]
