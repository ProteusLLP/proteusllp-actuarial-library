"""Normal, logistic, log-normal and Student's t distributions."""

from __future__ import annotations

import typing as t

import numpy as np

from .._compat import override
from .._maths import special
from .._quantile_kernels import betaincinv
from ..fitting import mean_excess
from ..fitting_remaining import mean_excess_remaining
from ..qmc import (
    _sample_students_t,
)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator

if t.TYPE_CHECKING:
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
from ._fit_base import _ContinuousFit, _SeverityFit


class Normal(_ContinuousFit):
    r"""Normal (Gaussian) Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \Phi\left(\frac{x - \mu}{\sigma}\right) =
            \frac{1}{2}\left[1 + \text{erf}\left(
            \frac{x - \mu}{\sigma\sqrt{2}}\right)\right]

    where :math:`\Phi` is the standard normal CDF, :math:`\mu` is the mean,
    and :math:`\sigma > 0` is the standard deviation.

    The probability density function is:

    .. math::

        f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
    """

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Normal mean excess for each attachment.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(self, mu: DistributionParameter, sigma: DistributionParameter) -> None:
        """Initialize normal distribution.

        Args:
            mu: Mean parameter.
            sigma: Standard deviation parameter.
        """
        super().__init__(mu=mu, sigma=sigma)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Normal cumulative probabilities at x.
        """
        self._validate_probability_inputs(x)
        mu, sigma = self._params.values()
        arg = (x - mu) / sigma
        return _special_call(special.ndtr, arg)  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Normal quantiles at u.
        """
        self._validate_probability_inputs(u)
        mu, sigma = self._params.values()
        return _special_call(special.ndtri, u) * sigma + mu


class Logistic(_ContinuousFit):
    r"""Logistic Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \frac{1}{1 + e^{-(x-\mu)/\sigma}}

    where :math:`\mu` is the location parameter and :math:`\sigma > 0` is the
    scale parameter.

    The logistic distribution has heavier tails than the normal distribution.
    """

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Logistic mean excess for each attachment.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(self, mu: DistributionParameter, sigma: DistributionParameter) -> None:
        """Initialize logistic distribution.

        Args:
            mu: Location parameter.
            sigma: Scale parameter.
        """
        super().__init__(mu=mu, sigma=sigma)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Logistic cumulative probabilities at x.
        """
        self._validate_probability_inputs(x)
        mu, sigma = self._params.values()
        return t.cast(ReturnType, 1 / (1 + np.exp(-(x - mu) / sigma)))

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Logistic quantiles at u.
        """
        self._validate_probability_inputs(u)
        mu, sigma = self._params.values()
        return t.cast(ReturnType, mu + sigma * np.log(u / (1 - u)))


class LogNormal(_SeverityFit):
    r"""Log-Normal Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \Phi\left(\frac{\ln(x) - \mu}{\sigma}\right)

    where :math:`\Phi` is the standard normal CDF, :math:`\mu` is the mean of
    the logarithm of the variable, and :math:`\sigma > 0` is the standard deviation
    of the logarithm.

    If :math:`Y = \ln(X)` is normally distributed with mean :math:`\mu` and
    standard deviation :math:`\sigma`, then :math:`X` follows a log-normal distribution.
    """

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return the theoretical mean loss in excess of the attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Log-normal mean excess for each attachment.
        """
        return mean_excess(self, threshold)

    def __init__(self, mu: DistributionParameter, sigma: DistributionParameter) -> None:
        """Initialize log-normal distribution.

        Args:
            mu: Mean of the logged variable.
            sigma: Standard deviation of the logged variable.
        """
        super().__init__(mu=mu, sigma=sigma)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Log-normal cumulative probabilities at x.
        """
        self._validate_probability_inputs(x)
        mu, sigma = self._params.values()
        result = _special_call(special.ndtr, (np.log(x) - mu) / sigma)
        return result

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Log-normal quantiles at u.
        """
        self._validate_probability_inputs(u)
        mu, sigma = self._params.values()
        return np.exp(_special_call(special.ndtri, u) * sigma + mu)


class StudentsT(_ContinuousFit):
    r"""Student's t Distribution.

    The cumulative distribution function (CDF) is:

    .. math::

        F(x) = \frac{1}{2} + \frac{x\Gamma\left(\frac{\nu+1}{2}\right)}
            {\sqrt{\pi\nu}\Gamma\left(\frac{\nu}{2}\right)}
            \,_2F_1\left(\frac{1}{2}, \frac{\nu+1}{2}; \frac{3}{2};
            -\frac{x^2}{\nu}\right)

    where :math:`\nu > 0` is the degrees of freedom parameter,
    :math:`\Gamma` is the gamma function, and :math:`_2F_1` is the
    hypergeometric function.

    For the non-standardized version with location :math:`\mu` and
    scale :math:`\sigma`, substitute :math:`x \to (x-\mu)/\sigma`.

    The Student's t distribution has heavier tails than the normal distribution,
    making it useful for modeling extreme events in financial and operational risk.

    The degrees of freedom nu must be positive. Location mu defaults to zero
    and scale sigma defaults to one.
    """

    def mean_excess(self, threshold: float | np.ndarray) -> float | np.ndarray:
        """Return conditional expected numeric excess above an attachment.

        Args:
            threshold: Attachment or array of attachments defining the conditional excess above the threshold.

        Returns:
            Student's t mean excess for each attachment.
        """
        return mean_excess_remaining(self, threshold)

    def __init__(
        self,
        nu: DistributionParameter,
        mu: DistributionParameter = 0.0,
        sigma: DistributionParameter = 1.0,
    ) -> None:
        """Initialize Student's t distribution.

        Args:
            nu: Degrees of freedom.
            mu: Location parameter.
            sigma: Scale parameter.
        """
        super().__init__(nu=nu, mu=mu, sigma=sigma)

    @override
    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute cumulative distribution function.

        Args:
            x: Evaluation point, or stochastic evaluation points aligned with the model simulations.

        Returns:
            Student's t cumulative probabilities at x.
        """
        nu, mu, sigma = self._params.values()
        z = (x - mu) / sigma
        # Use the relationship between t CDF and incomplete beta function
        # F(t; ν) = 1/2 + t * Γ((ν+1)/2) / (√(νπ) * Γ(ν/2)) * 2F1(...)
        # Or equivalently: F(t; ν) = 1 - 1/2 * I_{ν/(ν+t²)}(ν/2, 1/2) for t > 0
        x_pos = np.abs(z)
        p = _special_call(special.betainc, nu / 2, 0.5, nu / (nu + x_pos**2)) / 2
        result = np.where(z >= 0, 1 - p, p)
        return result  # type: ignore[return-value]

    @override
    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute inverse cumulative distribution function.

        Args:
            u: Cumulative probability in the interval from zero to one.

        Returns:
            Student's t quantiles at u.
        """
        nu, mu, sigma = self._params.values()

        # Use the relationship between t-distribution and Beta distribution
        # to support GPU execution via betaincinv.
        # For X ~ t(nu), let Y = 2 * min(u, 1-u).
        # Then |X| = sqrt(nu * (1 / I^{-1}_Y(nu/2, 1/2) - 1))

        p_tilde = np.minimum(u, 1 - u)
        y = 2 * p_tilde
        x_beta = _special_call(betaincinv, nu / 2, 0.5, y)
        x_sq = nu * (1 / x_beta - 1)
        x = np.sqrt(x_sq)
        sign = np.sign(u - 0.5)

        return mu + sigma * sign * x

    @override
    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate samples using the active backend's Student's t sampler.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator supplying the simulation draws.

        Returns:
            Stochastic scalar of Student's t draws.
        """
        nu, mu, sigma = self._param_values
        return StochasticScalar(_sample_students_t(rng, n_sims, nu, mu, sigma))
