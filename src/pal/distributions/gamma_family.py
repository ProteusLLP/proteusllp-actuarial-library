"""Gamma, inverse Gaussian and related positive-support distributions."""

from __future__ import annotations

import typing as t

import numpy as np
from scipy.stats import geninvgauss

from .._compat import override
from .._gig import _gig_log_probabilities
from .._maths import scalar_or_array, special, xp
from .._severity_probability import _inverse_weibull_terms
from ..couplings import couple_stochastic_results, validate_stochastic_axes
from ..fitting import OptimizerMethod, UncertaintyMethod, fit_distribution, mean_excess
from ..fitting_remaining import fit_remaining, mean_excess_remaining
from ..qmc import (
    _rng_value,
    _sample_generalized_inverse_gaussian,
    _sample_inverse_gaussian,
    _sample_rng,
    _sample_shifted_gamma,
)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator

if t.TYPE_CHECKING:
    from ..fitting import FitResult
    from ..multivariate_distributions import Dirichlet as Dirichlet
    from ..multivariate_distributions import GeneralizedDirichlet as GeneralizedDirichlet
    from ..multivariate_distributions import InverseWishart as InverseWishart
    from ..multivariate_distributions import InvertedDirichlet as InvertedDirichlet
    from ..multivariate_distributions import InvertedGeneralizedDirichlet as InvertedGeneralizedDirichlet
    from ..multivariate_distributions import MatrixDistributionBase as MatrixDistributionBase
    from ..multivariate_distributions import Multinomial as Multinomial
    from ..multivariate_distributions import MultivariateDistributionBase as MultivariateDistributionBase
    from ..multivariate_distributions import MultivariateNormal as MultivariateNormal
    from ..multivariate_distributions import MultivariateStudentsT as MultivariateStudentsT
    from ..multivariate_distributions import Wishart as Wishart
from ..qmc import RandomizedQMCGenerator  # noqa: F401  (forward reference in RandomGenerator)
from ._common import ReturnType, _special_call
from .base import DistributionBase


class Gamma(DistributionBase):
    r"""Gamma Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \frac{1}{\Gamma(\alpha)} \gamma\left(\alpha, \frac{x-\mu}{\theta}\right), \quad x > \mu

    where :math:`\Gamma(\alpha)` is the gamma function, :math:`\gamma(\alpha, z)` is the
    lower incomplete gamma function, :math:`\alpha` is the shape parameter,
    :math:`\theta` is the scale parameter, and :math:`\mu` is the location parameter.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Gamma]:
        """Fit this distribution by maximum likelihood, with truncation and censoring.

        Args:
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Gamma conditional mean excess at each threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        alpha: DistributionParameter,
        theta: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize gamma distribution.

        Args:
            alpha: Shape parameter.
            theta: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(alpha=alpha, theta=theta, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Gamma cumulative probabilities at x.
        """
        self._validate_probability_inputs(x)
        alpha, theta, loc = self._params.values()
        return _special_call(special.gammainc, alpha, (x - loc) / theta)  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Gamma quantiles at u.
        """
        self._validate_probability_inputs(u)
        alpha, theta, loc = self._params.values()
        result = _special_call(special.gammaincinv, alpha, u) * theta + loc
        return result

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the distribution's backend-specific sampling routine.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Gamma random draws as a stochastic scalar.
        """
        alpha, theta, loc = self._param_values
        return StochasticScalar(_sample_shifted_gamma(rng, n_sims, alpha, theta, loc))


class TransformedGamma(DistributionBase):
    r"""Transformed Gamma (generalized Gamma) distribution.

    If :math:`G\sim\mathrm{Gamma}(\alpha,1)`, then
    :math:`X=\mathrm{loc}+\theta G^{1/\tau}`.
    Gamma is recovered at ``tau=1`` and Weibull at ``alpha=1``.
    """

    def __init__(
        self,
        alpha: DistributionParameter,
        theta: DistributionParameter,
        tau: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize the transformed Gamma distribution.

        Args:
            alpha: Positive underlying Gamma shape.
            theta: Positive scale.
            tau: Positive transformation power.
            loc: Location shift.

        Raises:
            ValueError: If alpha, theta or tau contains a nonpositive or nonfinite value.
        """
        super().__init__(alpha=alpha, theta=theta, tau=tau, loc=loc)
        for name in ("alpha", "theta", "tau"):
            value = self._params[name]
            raw = xp.asarray(value.values if isinstance(value, StochasticScalar) else value)
            if not bool(xp.all(xp.isfinite(raw) & (raw > 0))):
                raise ValueError(f"{name} must be positive and finite")

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[TransformedGamma]:
        """Fit the three positive parameters with location fixed at zero.

        Args:
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the conditional mean excess.

        Args:
            threshold: Attachment level or array of attachment levels.

        Returns:
            Transformed Gamma conditional mean excess at each threshold.
        """
        return mean_excess(self, threshold)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point.

        Returns:
            Transformed Gamma cumulative probabilities at x.
        """
        self._validate_probability_inputs(x)

        def evaluate(value: t.Any, alpha: t.Any, theta: t.Any, tau: t.Any, loc: t.Any) -> t.Any:
            """Evaluate the transformed Gamma CDF on backend arrays.

            Args:
                value: Loss.
                alpha: Gamma shape.
                theta: Loss scale.
                tau: Transformation power.
                loc: Location shift.

            Returns:
                Transformed Gamma cumulative probabilities on the active backend.
            """
            z = xp.maximum((value - loc) / theta, 0.0)
            return special.gammainc(alpha, z**tau)

        return t.cast(ReturnType, _special_call(evaluate, x, *self._params.values()))

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute a population quantile.

        Args:
            u: Cumulative probability.

        Returns:
            Transformed Gamma quantiles at u.
        """
        self._validate_probability_inputs(u)

        def evaluate(prob: t.Any, alpha: t.Any, theta: t.Any, tau: t.Any, loc: t.Any) -> t.Any:
            """Transform the underlying Gamma quantile.

            Args:
                prob: Cumulative probability.
                alpha: Gamma shape.
                theta: Loss scale.
                tau: Transformation power.
                loc: Location shift.

            Returns:
                Transformed Gamma quantiles on the active backend.
            """
            return loc + theta * special.gammaincinv(alpha, prob) ** (1 / tau)

        return t.cast(ReturnType, _special_call(evaluate, u, *self._params.values()))

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Sample the underlying unit-scale Gamma and transform it.

        Args:
            n_sims: Number of simulations.
            rng: MC or randomized QMC generator.

        Returns:
            Transformed Gamma random draws as a stochastic scalar.
        """
        alpha, theta, tau, loc = self._param_values
        samples = _sample_rng(rng, "gamma", n_sims, alpha, 1.0)
        return StochasticScalar(_rng_value(loc, rng) + _rng_value(theta, rng) * samples ** (1 / _rng_value(tau, rng)))


class InverseTransformedGamma(DistributionBase):
    r"""Inverse transformed Gamma (inverse generalized Gamma) distribution.

    If :math:`G\sim\mathrm{Gamma}(\alpha,1)`, then
    :math:`X=\mathrm{loc}+\theta G^{-1/\tau}`.
    Inverse Gamma is recovered at ``tau=1`` and inverse Weibull at ``alpha=1``.
    A positive raw moment of order r exists exactly when ``r < alpha * tau``.
    """

    def __init__(
        self,
        alpha: DistributionParameter,
        theta: DistributionParameter,
        tau: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize the inverse transformed Gamma distribution.

        Args:
            alpha: Positive underlying Gamma shape.
            theta: Positive scale.
            tau: Positive transformation power.
            loc: Location shift.

        Raises:
            ValueError: If alpha, theta or tau contains a nonpositive or nonfinite value.
        """
        super().__init__(alpha=alpha, theta=theta, tau=tau, loc=loc)
        for name in ("alpha", "theta", "tau"):
            value = self._params[name]
            raw = xp.asarray(value.values if isinstance(value, StochasticScalar) else value)
            if not bool(xp.all(xp.isfinite(raw) & (raw > 0))):
                raise ValueError(f"{name} must be positive and finite")

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseTransformedGamma]:
        """Fit the three positive parameters with location fixed at zero.

        Args:
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the conditional mean excess.

        Args:
            threshold: Attachment level or array of attachment levels.

        Returns:
            Inverse transformed Gamma conditional mean excess at each threshold.
        """
        return mean_excess(self, threshold)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point.

        Returns:
            Inverse transformed Gamma cumulative probabilities at x.
        """
        self._validate_probability_inputs(x)

        def evaluate(value: t.Any, alpha: t.Any, theta: t.Any, tau: t.Any, loc: t.Any) -> t.Any:
            """Evaluate the inverse transformed Gamma CDF on backend arrays.

            Args:
                value: Loss.
                alpha: Gamma shape.
                theta: Loss scale.
                tau: Transformation power.
                loc: Location shift.

            Returns:
                Inverse transformed Gamma cumulative probabilities on the active backend.
            """
            shifted = xp.asarray(value - loc, dtype=float)
            positive = shifted > 0
            safe = xp.where(positive, shifted, 1.0)
            z = (theta / safe) ** tau
            return xp.where(shifted <= 0, 0.0, special.gammaincc(alpha, z))

        return t.cast(ReturnType, _special_call(evaluate, x, *self._params.values()))

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute a population quantile.

        Args:
            u: Cumulative probability.

        Returns:
            Inverse transformed Gamma quantiles at u.
        """
        self._validate_probability_inputs(u)

        def evaluate(prob: t.Any, alpha: t.Any, theta: t.Any, tau: t.Any, loc: t.Any) -> t.Any:
            """Transform the underlying Gamma quantile.

            Args:
                prob: Cumulative probability.
                alpha: Gamma shape.
                theta: Loss scale.
                tau: Transformation power.
                loc: Location shift.

            Returns:
                Inverse transformed Gamma quantiles on the active backend.
            """
            return loc + theta * special.gammainccinv(alpha, prob) ** (-1 / tau)

        return t.cast(ReturnType, _special_call(evaluate, u, *self._params.values()))

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Sample the underlying unit-scale Gamma and transform it.

        Args:
            n_sims: Number of simulations.
            rng: MC or randomized QMC generator.

        Returns:
            Inverse transformed Gamma random draws as a stochastic scalar.
        """
        alpha, theta, tau, loc = self._param_values
        samples = _sample_rng(rng, "gamma", n_sims, alpha, 1.0)
        return StochasticScalar(_rng_value(loc, rng) + _rng_value(theta, rng) * samples ** (-1 / _rng_value(tau, rng)))


class NonCentralChiSquared(DistributionBase):
    r"""Noncentral chi-squared distribution.

    The noncentral chi-squared distribution with degrees of freedom
    :math:`\nu>0` and noncentrality parameter :math:`\lambda\geq0` has density

    .. math::

        f(x) = \frac{1}{2}\exp\left(-\frac{x+\lambda}{2}\right)
        \left(\frac{x}{\lambda}\right)^{\nu/4-1/2}
        I_{\nu/2-1}\left(\sqrt{\lambda x}\right),
        \qquad x>0,

    for :math:`\lambda>0`, where :math:`I_a` is the modified Bessel function
    of the first kind. Equivalently, its CDF can be written as the Poisson
    mixture

    .. math::

        F(x) = \exp\left(-\frac{\lambda}{2}\right)
        \sum_{j=0}^{\infty}
        \frac{(\lambda/2)^j}{j!}
        P\left(\frac{\nu}{2}+j,\frac{x}{2}\right),

    where :math:`P(a,z)` is the regularized lower incomplete gamma function.
    When :math:`\lambda=0`, this reduces to the central chi-squared
    distribution. Its first two moments are

    .. math::

        E[X]=\nu+\lambda,
        \qquad
        \operatorname{Var}(X)=2(\nu+2\lambda).

    Notes:
        Random generation supports both CPU and GPU execution. CDF and inverse
        CDF evaluation are currently supported on the CPU only.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        threshold: float | None = None,
    ) -> FitResult[NonCentralChiSquared]:
        """Estimate distribution parameters from observed values.

        Args:
            observations: Finite nonnegative observations or right-censoring limits.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            threshold: Optional left-truncation level; None (default) means no truncation.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_remaining(
            cls,
            observations,
            weights=weights,
            censored=censored,
            threshold=threshold,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Noncentral chi-squared conditional mean excess at each threshold.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(
        self,
        df: DistributionParameter,
        nonc: DistributionParameter,
    ) -> None:
        """Initialize a noncentral chi-squared distribution.

        Args:
            df: Positive degrees of freedom.
            nonc: Non-negative noncentrality parameter.
        """
        super().__init__(df=df, nonc=nonc)

    def _validated_params(self) -> tuple[t.Any, t.Any]:
        """Return parameters after checking the admissible region.

        Returns:
            Validated degrees of freedom and noncentrality parameter.

        Raises:
            ValueError: If df is nonpositive or nonc is negative.
        """
        df, nonc = self._param_values
        if bool(xp.any(xp.asarray(df) <= 0)):
            raise ValueError("df must be strictly positive.")
        if bool(xp.any(xp.asarray(nonc) < 0)):
            raise ValueError("nonc must be greater than or equal to 0.")
        return df, nonc

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Noncentral chi-squared cumulative probabilities at x.

        Raises:
            NotImplementedError: If the active backend is CuPy.
        """
        if xp.__name__ == "cupy":
            raise NotImplementedError("NonCentralChiSquared CDF is not supported on GPU.")
        self._validated_params()
        return _special_call(
            special.chndtr,
            x,
            self._params["df"],
            self._params["nonc"],
        )  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Noncentral chi-squared quantiles at u.

        Raises:
            NotImplementedError: If the active backend is CuPy.
        """
        if xp.__name__ == "cupy":
            raise NotImplementedError("NonCentralChiSquared inverse CDF is not supported on GPU.")
        self._validated_params()
        return _special_call(
            special.chndtrix,
            u,
            self._params["df"],
            self._params["nonc"],
        )  # type: ignore[return-value]

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate random samples on the backend used by the random generator.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Noncentral chi-squared random draws as a stochastic scalar.
        """
        df, nonc = self._validated_params()
        return StochasticScalar(_sample_rng(rng, "noncentral_chisquare", n_sims, df, nonc))


class InverseGamma(DistributionBase):
    r"""Inverse Gamma Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = 1 - \frac{1}{\Gamma(\alpha)} \gamma\left(\alpha,
            \frac{\theta}{x-\mu}\right), \quad x > \mu

    where :math:`\Gamma(\alpha)` is the gamma function,
    :math:`\gamma(\alpha, z)` is the lower incomplete gamma function,
    :math:`\alpha > 0` is the shape parameter, :math:`\theta > 0` is the
    scale parameter, and :math:`\mu` is the location parameter.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseGamma]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Inverse Gamma conditional mean excess at each threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        alpha: DistributionParameter,
        theta: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize inverse gamma distribution.

        Args:
            alpha: Shape parameter.
            theta: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(alpha=alpha, theta=theta, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse Gamma cumulative probabilities at x.
        """
        alpha, theta, loc = self._params.values()
        return _special_call(special.gammaincc, alpha, np.divide(theta, (x - loc)))  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Inverse Gamma quantiles at u.
        """
        alpha, theta, loc = self._params.values()
        return t.cast(ReturnType, np.divide(theta, _special_call(special.gammainccinv, alpha, u)) + loc)


class LogGamma(DistributionBase):
    r"""Log-gamma severity distribution, with log(X) gamma distributed.

    For X >= 1, F(x) = P(Y <= log(x)) where Y follows a Gamma
    distribution with shape alpha and scale beta. When beta >= 1,
    the expectation of X is infinite.
    """

    def __init__(self, alpha: DistributionParameter, beta: DistributionParameter) -> None:
        """Initialise a log-gamma distribution with positive parameters.

        Args:
            alpha: First shape parameter of the distribution.
            beta: Positive scale of the underlying log-loss gamma variable.
        """
        super().__init__(alpha=alpha, beta=beta)

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[LogGamma]:
        """Estimate a log-gamma distribution by maximum likelihood.

        Args:
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the expected loss in excess of the given threshold.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Log-Gamma conditional mean excess at each threshold.
        """
        return mean_excess(self, threshold)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log-gamma cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Log-Gamma cumulative probabilities at x.
        """

        def evaluate(values: t.Any, alpha: t.Any, beta: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                values: Loss values at which to evaluate the CDF.
                alpha: First shape parameter of the distribution.
                beta: Positive scale of the underlying log-loss gamma variable.

            Returns:
                Log-Gamma cumulative probabilities on the active backend.
            """
            values, alpha, beta = (xp.asarray(v) for v in (values, alpha, beta))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                z = xp.log(xp.maximum(values, 1.0)) / beta
                result = special.gammainc(alpha, z)
                return xp.where((alpha > 0) & (beta > 0), xp.where(values >= 1.0, result, 0.0), xp.nan)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute log-gamma quantiles from the inverse incomplete gamma.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Log-Gamma quantiles at u.
        """

        def evaluate(values: t.Any, alpha: t.Any, beta: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                values: Cumulative probabilities at which to evaluate the quantile.
                alpha: First shape parameter of the distribution.
                beta: Positive scale of the underlying log-loss gamma variable.

            Returns:
                Log-Gamma quantiles on the active backend.
            """
            values, alpha, beta = (xp.asarray(v) for v in (values, alpha, beta))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                result = xp.exp(beta * special.gammaincinv(alpha, values))
                valid = (alpha > 0) & (beta > 0) & (values >= 0) & (values <= 1)
                return xp.where(valid, result, xp.nan)

        return _special_call(evaluate, u, *self._params.values())


class InverseGaussian(DistributionBase):
    r"""Inverse Gaussian (Wald) Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \Phi\left(\sqrt{\frac{\lambda}{x}}
            \left(\frac{x}{\mu}-1\right)\right)
            + \exp\left(\frac{2\lambda}{\mu}\right)
            \Phi\left(-\sqrt{\frac{\lambda}{x}}
            \left(\frac{x}{\mu}+1\right)\right)

    where :math:`\Phi` is the standard normal CDF, :math:`\mu > 0` is the mean
    parameter, and :math:`\lambda > 0` is the shape parameter.

    The inverse Gaussian distribution is widely used in operational risk modeling
    (Basel II) and for first passage time problems.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseGaussian]:
        """Estimate distribution parameters by maximum likelihood.

        Args:
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Inverse Gaussian conditional mean excess at each threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        mu: DistributionParameter,
        lambda_: DistributionParameter,
    ) -> None:
        """Initialize inverse Gaussian distribution.

        Args:
            mu: Mean parameter.
            lambda_: Shape parameter.
        """
        super().__init__(mu=mu, lambda_=lambda_)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse Gaussian cumulative probabilities at x.
        """
        mu, lambda_ = self._params.values()
        sqrt_lambda_x = np.sqrt(lambda_ / x)
        term1 = _special_call(special.ndtr, sqrt_lambda_x * (x / mu - 1))
        term2 = np.exp(2 * lambda_ / mu) * _special_call(special.ndtr, -sqrt_lambda_x * (x / mu + 1))
        return term1 + term2

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Inverse CDF placeholder for the inverse Gaussian distribution.

        Numerical inversion is not yet implemented.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Never returns; inverse CDF evaluation is not implemented.

        Raises:
            NotImplementedError: Always. Use generate for random sampling.
        """
        # For inverse Gaussian, there's no closed-form inverse CDF
        # We'll need to use numerical methods or approximations
        # This is a simplified implementation that may need scipy optimize
        raise NotImplementedError(
            "Inverse CDF for InverseGaussian requires numerical methods. "
            "Use the generate() method for sampling instead."
        )

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the algorithm from Michael, Schucany, and Haas.

        Reference:
            Michael, J. R., Schucany, W. R. and Haas, R. W. (1976).
            Generating random variates using transformations with multiple roots.
            The American Statistician 30, 88-90.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Inverse Gaussian random draws as a stochastic scalar.
        """
        mu, lambda_ = self._param_values
        return StochasticScalar(_sample_inverse_gaussian(rng, n_sims, mu, lambda_))


class GeneralizedInverseGaussian(DistributionBase):
    r"""Generalized inverse Gaussian distribution.

    Let :math:`Y=X-\mu`, where :math:`\mu` is the location parameter. The
    probability density function is

    .. math::

        f_X(x) =
        \begin{cases}
        \dfrac{(\psi / \chi)^{p / 2}}
        {2K_p(\sqrt{\chi\psi})}
        y^{p-1}
        \exp\left[-\dfrac{1}{2}\left(
        \dfrac{\chi}{y}+\psi y
        \right)\right], & y>0, \\
        0, & y\leq0,
        \end{cases}

    where :math:`p\in\mathbb{R}`, :math:`\chi>0`, :math:`\psi>0`, and
    :math:`K_\nu` is the modified Bessel function of the second kind. All
    power moments of :math:`Y` exist and satisfy

    .. math::

        E[Y^r] =
        \left(\frac{\chi}{\psi}\right)^{r/2}
        \frac{K_{p+r}(\sqrt{\chi\psi})}
        {K_p(\sqrt{\chi\psi})}.

    In particular,

    .. math::

        E[X] = \mu +
        \sqrt{\frac{\chi}{\psi}}
        \frac{K_{p+1}(\sqrt{\chi\psi})}
        {K_p(\sqrt{\chi\psi})},

    and

    .. math::

        \operatorname{Var}(X) = \frac{\chi}{\psi}
        \left[
        \frac{K_{p+2}(\sqrt{\chi\psi})}
        {K_p(\sqrt{\chi\psi})}
        -
        \left(
        \frac{K_{p+1}(\sqrt{\chi\psi})}
        {K_p(\sqrt{\chi\psi})}
        \right)^2
        \right].

    This parameterisation includes the inverse Gaussian distribution with
    mean :math:`m` and shape :math:`\lambda_{IG}` when

    .. math::

        p=-\frac{1}{2},
        \qquad \chi=\lambda_{IG},
        \qquad \psi=\frac{\lambda_{IG}}{m^2}.

    Notes:
        CDF evaluation, inverse CDF evaluation, and random generation are
        currently supported on the CPU only.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[GeneralizedInverseGaussian]:
        """Fit parameters by maximum likelihood with truncation and censoring.

        Args:
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Calculate the theoretical mean residual loss above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Generalized inverse Gaussian conditional mean excess at each threshold.
        """
        return mean_excess(self, threshold)

    def __init__(
        self,
        p: DistributionParameter,
        chi: DistributionParameter,
        psi: DistributionParameter,
        loc: DistributionParameter = 0.0,
    ) -> None:
        """Initialize generalized inverse Gaussian distribution.

        Args:
            p: Index parameter.
            chi: Positive reciprocal scale parameter.
            psi: Positive scale parameter.
            loc: Location parameter.
        """
        super().__init__(p=p, chi=chi, psi=psi, loc=loc)

    def _scipy_params(self) -> tuple[t.Any, t.Any, t.Any, t.Any]:
        """Convert the GIG parameters to SciPy's parameterisation.

        Returns:
            SciPy parameters in the order p, sqrt(chi * psi), sqrt(chi / psi), loc.

        Raises:
            NotImplementedError: If the active backend is CuPy.
            ValueError: If chi or psi is nonpositive.
        """
        if xp.__name__ == "cupy":
            raise NotImplementedError("GeneralizedInverseGaussian is not supported on GPU.")

        p, chi, psi, loc = self._param_values
        if bool(np.any(chi <= 0)):
            raise ValueError("chi must be strictly positive.")
        if bool(np.any(psi <= 0)):
            raise ValueError("psi must be strictly positive.")
        scipy_shape = np.sqrt(chi * psi)
        scipy_scale = np.sqrt(chi / psi)
        return p, scipy_shape, scipy_scale, loc

    def _wrap_result(
        self,
        result: t.Any,
        argument: DistributionParameter | np.ndarray,
    ) -> ReturnType | np.ndarray:
        """Preserve array shape and stochastic coupling.

        Args:
            result: Calculated probability or quantile, before wrapping with stochastic metadata.
            argument: Probability-function input used to preserve simulation coupling.

        Returns:
            Scalar or array result, or a stochastic scalar coupled to the input and
            parameters.
        """
        candidates = (argument, *self._params.values())
        stochastic_inputs = [value for value in candidates if isinstance(value, StochasticScalar)]
        if not stochastic_inputs:
            return scalar_or_array(result)

        wrapped = StochasticScalar(result)
        couple_stochastic_results((wrapped,), stochastic_inputs)
        return wrapped

    @t.overload
    def cdf(self, x: DistributionParameter) -> ReturnType: ...

    @t.overload
    def cdf(self, x: np.ndarray) -> np.ndarray | StochasticScalar: ...

    @override
    def cdf(self, x: DistributionParameter | np.ndarray) -> ReturnType | np.ndarray:
        """Compute cumulative probabilities, reusing intervals for fixed parameters.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Generalized inverse Gaussian cumulative probabilities at x.
        """
        p, scipy_shape, scipy_scale, loc = self._scipy_params()
        validate_stochastic_axes(value for value in (x, *self._params.values()) if isinstance(value, StochasticScalar))
        values = x.values if isinstance(x, StochasticScalar) else x
        if all(np.ndim(parameter) == 0 for parameter in (p, scipy_shape, scipy_scale, loc)):
            standardized = (np.asarray(values, dtype=float) - loc) / scipy_scale
            logcdf, _ = _gig_log_probabilities(standardized, float(p), float(scipy_shape))
            result = np.exp(logcdf)
        else:
            # With stochastic parameters each scenario can have a different
            # density, so the interval integrals cannot generally be reused.
            result = geninvgauss.cdf(values, p, scipy_shape, loc=loc, scale=scipy_scale)
        return self._wrap_result(result, x)

    @t.overload
    def invcdf(self, u: DistributionParameter) -> ReturnType: ...

    @t.overload
    def invcdf(self, u: np.ndarray) -> np.ndarray | StochasticScalar: ...

    @override
    def invcdf(self, u: DistributionParameter | np.ndarray) -> ReturnType | np.ndarray:
        """Compute inverse cumulative probabilities.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Generalized inverse Gaussian quantiles at u.
        """
        p, scipy_shape, scipy_scale, loc = self._scipy_params()
        validate_stochastic_axes(value for value in (u, *self._params.values()) if isinstance(value, StochasticScalar))
        values = u.values if isinstance(u, StochasticScalar) else u
        result = geninvgauss.ppf(values, p, scipy_shape, loc=loc, scale=scipy_scale)
        return self._wrap_result(result, u)

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate random samples using SciPy's GIG sampler.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Generalized inverse Gaussian random draws as a stochastic scalar.
        """
        p, scipy_shape, scipy_scale, loc = self._scipy_params()
        return StochasticScalar(_sample_generalized_inverse_gaussian(rng, n_sims, p, scipy_shape, scipy_scale, loc))


class Exponential(DistributionBase):
    r"""Exponential Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = 1 - \exp\left(-\frac{x-\mu}{\sigma}\right), \quad x > \mu

    where :math:`\sigma > 0` is the scale parameter (mean) and :math:`\mu` is the
    location parameter.

    The exponential distribution is memoryless and commonly used to model
    waiting times.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[Exponential]:
        """Fit the distribution using right-censored, left-truncated observations.

        Args:
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Accepted for API compatibility; ignored by the analytical estimator.
            optimizer_options: Accepted for API compatibility; ignored by the analytical estimator.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Compute the mean residual loss above the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Exponential conditional mean excess at each threshold.
        """
        return mean_excess(self, threshold)

    def __init__(self, scale: DistributionParameter, loc: DistributionParameter = 0.0) -> None:
        """Initialize exponential distribution.

        Args:
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(scale=scale, loc=loc)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Evaluate the cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Exponential cumulative probabilities at x.
        """
        scale, loc = self._params.values()
        y = (x - loc) / scale
        return -np.expm1(-y)  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Exponential quantiles at u.
        """
        scale, loc = self._params.values()
        return loc + scale * (-np.log(1 - u))  # type: ignore[return-value]


class InverseExponential(DistributionBase):
    r"""Inverse Exponential Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \exp\left(-\frac{\sigma}{x-\mu}\right), \quad x > \mu

    where :math:`\sigma > 0` is the scale parameter and :math:`\mu` is the
    location parameter.
    """

    @classmethod
    def fit(
        cls,
        observations: t.Sequence[float] | np.ndarray,
        *,
        uncertainty_method: UncertaintyMethod = UncertaintyMethod.NONE,
        optimizer: OptimizerMethod | str = OptimizerMethod.L_BFGS_B,
        optimizer_options: t.Mapping[str, t.Any] | None = None,
        initial_parameters: t.Mapping[str, float] | None = None,
        threshold: float = 0.0,
        censored: t.Sequence[bool] | np.ndarray | None = None,
        weights: t.Sequence[float] | np.ndarray | None = None,
    ) -> FitResult[InverseExponential]:
        """Fit the distribution using right-censored, left-truncated observations.

        Args:
            observations: Observed positive losses; for right-censored rows supply the recorded censoring
                limit.
            uncertainty_method: Parameter uncertainty method. NONE (default) retains point estimates;
                ASYMPTOTIC estimates joint covariance where supported.
            optimizer: Numerical optimisation method; defaults to L-BFGS-B.
            optimizer_options: Additional options passed to the numerical optimiser.
            initial_parameters: Optional natural parameter starting values. Omitted parameters use
                automatic estimates; fixed parameters cannot be changed.
            threshold: Nonnegative left-truncation threshold; 0.0 (default) means no reporting
                truncation.
            censored: Boolean right-censoring indicators aligned with observations. None treats every
                observation as uncensored.
            weights: Finite nonnegative weights aligned with observations. None gives equal weights;
                zero-weight rows are excluded.

        Returns:
            FitResult containing the fitted distribution, parameters and likelihood diagnostics.
        """
        return fit_distribution(
            cls,
            observations,
            threshold=threshold,
            censored=censored,
            weights=weights,
            uncertainty_method=uncertainty_method,
            optimizer=optimizer,
            optimizer_options=optimizer_options,
            initial_parameters=initial_parameters,
        )

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Compute the mean residual loss above the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Inverse exponential conditional mean excess at each threshold.
        """
        return mean_excess(self, threshold)

    def __init__(self, scale: float, loc: float = 0) -> None:
        """Initialize inverse exponential distribution.

        Args:
            scale: Scale parameter.
            loc: Location parameter.
        """
        super().__init__(scale=scale, loc=loc)

    def _probability_terms(self, x: t.Any, index: int, *, logarithmic: bool) -> t.Any:
        """Evaluate the selected probability kernel while preserving stochastic coupling.

        Args:
            x: Value at which to evaluate the probability or density.
            index: Index selecting log density, log survival or log CDF from the probability kernel.
            logarithmic: Whether to return the logarithm rather than the probability or density.

        Returns:
            Selected probability or density, in ordinary or logarithmic form, preserving
            stochastic coupling.
        """

        def evaluate(x: t.Any, scale: t.Any, loc: t.Any) -> t.Any:
            """Evaluate the distribution formula using the resolved parameter values.

            Args:
                x: Evaluation point, or stochastic evaluation points aligned with the model simulations.
                scale: Positive scale parameter of the distribution.
                loc: Location shift applied to the distribution.

            Returns:
                Selected inverse exponential probability kernel on the active backend.
            """
            result = _inverse_weibull_terms(x, 1.0, scale, loc, module=xp)[index]
            return result if logarithmic else xp.exp(result)

        return _special_call(evaluate, x, *self._params.values())

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative probability.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse exponential cumulative probabilities at x.
        """
        return self._probability_terms(x, 2, logarithmic=False)

    def sf(self, x: DistributionParameter) -> ReturnType:
        """Compute the survival probability directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse exponential survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=False)

    def logsf(self, x: DistributionParameter) -> ReturnType:
        """Compute log survival without subtracting the CDF from one.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse exponential log survival probabilities at x.
        """
        return self._probability_terms(x, 1, logarithmic=True)

    def pdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the probability density.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse exponential probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=False)

    def logpdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the log density directly.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Inverse exponential log probability densities at x.
        """
        return self._probability_terms(x, 0, logarithmic=True)

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Evaluate the inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Inverse exponential quantiles at u.
        """
        scale, loc = self._params.values()
        return loc - scale / np.log(u)  # type: ignore[return-value]
