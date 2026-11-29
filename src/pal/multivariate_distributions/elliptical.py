"""Multivariate normal and Student's t distributions."""

from __future__ import annotations

import typing as t

import numpy as np
import numpy.typing as npt

from .._correlation_preparation import RepairMode
from .._maths import special, to_backend, xp
from ..qmc import (
    RandomizedQMCGenerator,  # noqa: F401  (forward reference in RandomGenerator)
    _draw_scenarios,
)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator
from ._helpers import (
    _active_parameter_matrix,
    _density_result,
    _observation_matrix,
    _parameter_matrix,
    _parameter_n_sims,
    _prepare_elliptical_scale,
    _rng_value,
    _validate_parameter_vector,
)
from ._types import DensityResult, MultivariateInput, MultivariateParameter
from .base import MultivariateDistributionBase


class MultivariateNormal(MultivariateDistributionBase):
    r"""Multivariate normal distribution.

    For a :math:`d`-dimensional random vector :math:`X`, the density is

    .. math::

        f(x) = \frac{\exp\left(-\tfrac12(x-\mu)^\mathsf{T}
        \Sigma^{-1}(x-\mu)\right)}
        {(2\pi)^{d/2}|\Sigma|^{1/2}},

    where :math:`\mu` is the mean vector and :math:`\Sigma` is a symmetric
    positive-definite covariance matrix.

    Parameters:
        mean: Mean of each component.
        covariance: Covariance matrix :math:`\Sigma`.
        component_names: Optional names for the components.
        dim_name: Name of the component dimension.
        repair: "higham" (default) repairs invalid correlations, warning when changed;
            "none" requires a valid matrix.
        weights: Optional positive vector of Higham row/column weights.
        pattern: Optional index pairs of correlations to hold fixed.
    """

    def __init__(
        self,
        mean: MultivariateParameter,
        covariance: npt.ArrayLike,
        *,
        component_names: t.Sequence[str] | None = None,
        dim_name: str = "component",
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
    ) -> None:
        """Initialize with automatic Higham repair of invalid correlations.

        If adjustment is needed, a UserWarning identifies the repair. The
        covariance diagonal is preserved.

        Args:
            component_names: Names of the simulated components, in their parameter-vector order.
            covariance: Covariance matrix of the component vector.
            dim_name: Name of the dimension indexing the simulated components.
            mean: Mean vector in component order.
            pattern: Optional correlation constraints or missing-entry pattern for matrix repair.
            repair: Whether to repair a correlation matrix that is not positive semidefinite.
            weights: Optional weights for the correlation matrix repair.
        """
        self.mean, parameter_names = _validate_parameter_vector(mean, "mean")
        super().__init__(
            len(self.mean),
            component_names=parameter_names if component_names is None else component_names,
            dim_name=dim_name,
        )
        (
            self._chol,
            self._adjusted_correlation_matrix,
            self._adjusted_covariance_matrix,
            self.was_repaired,
        ) = _prepare_elliptical_scale(
            covariance,
            self.dimension,
            "covariance",
            repair=repair,
            weights=weights,
            pattern=pattern,
        )

    @property
    def adjusted_correlation_matrix(self) -> t.Any:
        """The correlation matrix used by this distribution, as a copy."""
        return self._adjusted_correlation_matrix.copy()

    @property
    def adjusted_covariance_matrix(self) -> t.Any:
        """The covariance matrix used by this distribution, as a copy."""
        return self._adjusted_covariance_matrix.copy()

    @property
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Resolve the parameters needed for joint simulation."""
        return tuple(self.mean)

    def _generate_matrix(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate a simulation-by-component matrix of joint draws.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        mean = _parameter_matrix(self.mean, n_sims, rng)
        chol = _rng_value(self._chol, rng)
        normal = _draw_scenarios(rng, "standard_normal", size=(self.dimension, n_sims), scenario_axis=1)
        return mean + chol @ normal

    def logpdf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        observations, stochastic_inputs = _observation_matrix(x, self.dimension)
        n_sims = max(observations.shape[1], _parameter_n_sims(self.mean) or 1)
        if observations.shape[1] not in (1, n_sims):
            raise ValueError("Observations and stochastic parameters must have compatible simulation counts.")
        observations = xp.broadcast_to(observations, (self.dimension, n_sims))
        mean = _active_parameter_matrix(self.mean, n_sims)
        centred = observations - mean
        solved = xp.linalg.solve(self._chol, centred)
        quadratic = xp.sum(solved**2, axis=0)
        log_determinant = 2 * xp.sum(xp.log(xp.diag(self._chol)))
        result = -0.5 * (self.dimension * np.log(2 * np.pi) + log_determinant + quadratic)
        return _density_result(result, (*stochastic_inputs, *self._parameters))


class MultivariateStudentsT(MultivariateDistributionBase):
    r"""Multivariate Student's t distribution.

    The density of a :math:`d`-dimensional random vector is

    .. math::

        f(x) = \frac{\Gamma((\nu+d)/2)}
        {\Gamma(\nu/2)(\nu\pi)^{d/2}|\Sigma|^{1/2}}
        \left(1+\frac{(x-\mu)^\mathsf{T}\Sigma^{-1}(x-\mu)}{\nu}
        \right)^{-(\nu+d)/2},

    where :math:`\nu>0` is the degrees of freedom and :math:`\Sigma` is the
    scale matrix. When :math:`\nu>2`, the covariance matrix is
    :math:`\nu\Sigma/(\nu-2)`.

    Parameters:
        nu: Degrees of freedom :math:`\nu`.
        mean: Location of each component.
        scale: Symmetric positive-definite scale matrix :math:`\Sigma`.
        component_names: Optional names for the components.
        dim_name: Name of the component dimension.
        repair: "higham" (default) repairs invalid correlations, warning when changed;
            "none" requires a valid matrix.
        weights: Optional positive vector of Higham row/column weights.
        pattern: Optional index pairs of correlations to hold fixed.

    Attributes:
        nu: Degrees of freedom of the multivariate Student's t distribution.
    """

    def __init__(
        self,
        nu: DistributionParameter,
        mean: MultivariateParameter,
        scale: npt.ArrayLike,
        *,
        component_names: t.Sequence[str] | None = None,
        dim_name: str = "component",
        repair: RepairMode = "higham",
        weights: npt.ArrayLike | None = None,
        pattern: t.Sequence[tuple[int, int]] | None = None,
    ) -> None:
        """Initialize with automatic Higham repair of invalid correlations.

        If adjustment is needed, a UserWarning identifies the repair. The
        scale-matrix diagonal is preserved.

        Args:
            component_names: Names of the simulated components, in their parameter-vector order.
            dim_name: Name of the dimension indexing the simulated components.
            mean: Mean vector in component order.
            nu: Degrees of freedom of the Student's t distribution.
            pattern: Optional correlation constraints or missing-entry pattern for matrix repair.
            repair: Whether to repair a correlation matrix that is not positive semidefinite.
            scale: Positive-definite scale matrix for the matrix distribution.
            weights: Optional weights for the correlation matrix repair.
        """
        raw_nu = nu.values if isinstance(nu, StochasticScalar) else nu
        backend_nu = xp.asarray(to_backend(raw_nu))
        if bool(xp.any(~xp.isfinite(backend_nu))) or bool(xp.any(backend_nu <= 0)):
            raise ValueError("nu must be finite and positive.")
        self.nu = nu
        self.mean, parameter_names = _validate_parameter_vector(mean, "mean")
        super().__init__(
            len(self.mean),
            component_names=parameter_names if component_names is None else component_names,
            dim_name=dim_name,
        )
        (
            self._chol,
            self._adjusted_correlation_matrix,
            self._adjusted_scale_matrix,
            self.was_repaired,
        ) = _prepare_elliptical_scale(
            scale,
            self.dimension,
            "scale",
            repair=repair,
            weights=weights,
            pattern=pattern,
        )

    @property
    def adjusted_correlation_matrix(self) -> t.Any:
        """The correlation matrix used by this distribution, as a copy."""
        return self._adjusted_correlation_matrix.copy()

    @property
    def adjusted_scale_matrix(self) -> t.Any:
        """The Student's t scale matrix used for simulation, as a copy."""
        return self._adjusted_scale_matrix.copy()

    @property
    def _parameters(self) -> tuple[DistributionParameter, ...]:
        """Resolve the parameters needed for joint simulation."""
        return (self.nu, *self.mean)

    def _generate_matrix(self, n_sims: int, rng: RandomGenerator) -> t.Any:
        """Generate a simulation-by-component matrix of joint draws.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.
        """
        mean = _parameter_matrix(self.mean, n_sims, rng)
        nu = _rng_value(self.nu.values if isinstance(self.nu, StochasticScalar) else self.nu, rng)
        chol = _rng_value(self._chol, rng)
        normal = chol @ _draw_scenarios(rng, "standard_normal", size=(self.dimension, n_sims), scenario_axis=1)
        chi_scale = rng.gamma(nu / 2, 2 / nu, size=n_sims)
        return mean + normal / chi_scale[None, :] ** 0.5

    def logpdf(self, x: MultivariateInput) -> DensityResult:
        """Compute the joint log probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
        """
        observations, stochastic_inputs = _observation_matrix(x, self.dimension)
        parameter_n_sims = _parameter_n_sims(self._parameters) or 1
        n_sims = max(observations.shape[1], parameter_n_sims)
        if observations.shape[1] not in (1, n_sims):
            raise ValueError("Observations and stochastic parameters must have compatible simulation counts.")
        observations = xp.broadcast_to(observations, (self.dimension, n_sims))
        mean = _active_parameter_matrix(self.mean, n_sims)
        nu_values = self.nu.values if isinstance(self.nu, StochasticScalar) else xp.full(n_sims, self.nu)
        centred = observations - mean
        solved = xp.linalg.solve(self._chol, centred)
        quadratic = xp.sum(solved**2, axis=0)
        log_determinant = 2 * xp.sum(xp.log(xp.diag(self._chol)))
        result = (
            special.gammaln((nu_values + self.dimension) / 2)
            - special.gammaln(nu_values / 2)
            - 0.5 * (self.dimension * xp.log(nu_values * np.pi) + log_determinant)
            - 0.5 * (nu_values + self.dimension) * xp.log1p(quadratic / nu_values)
        )
        return _density_result(result, (*stochastic_inputs, *self._parameters))
