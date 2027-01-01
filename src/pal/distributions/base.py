"""Base classes for PAL distributions."""

from __future__ import annotations

import functools
import typing as t
from abc import ABC
from copy import copy

import numpy as np

from .._array_functions import is_container
from .._maths import asnumpy
from .._value_arrays import host_values
from ..config import config
from ..couplings import ProteusStochasticVariable, couple_stochastic_results, validate_stochastic_axes
from ..qmc import (
    RandomizedQMCGenerator,  # noqa: F401  (forward reference in RandomGenerator)
    _inverse_transform_uniforms,
)
from ..stochastic_scalar import StochasticScalar
from ..types import DistributionParameter, RandomGenerator
from ._common import ReturnType

if t.TYPE_CHECKING:
    from ..frequency_severity import FreqSevSims

# Methods which take one argument, the points to evaluate.
_POINT_METHODS = ("cdf", "invcdf", "sf", "logsf", "pdf", "logpdf", "exposure_curve")

_DistributionT = t.TypeVar("_DistributionT", bound="DistributionBase")


def _distribution_of_events(distribution: _DistributionT, sim_index: t.Any) -> _DistributionT:
    """Give each event the parameters of its simulation.

    The parameters of the new distribution are indexed by event. They must not
    be coupled to the original ones, which are indexed by simulation.

    Args:
        distribution: Distribution with stochastic parameters, left unchanged.
        sim_index: Simulation index of each event.

    Returns:
        Copy of the distribution with one parameter value per event.
    """

    def at_events(parameter: t.Any) -> t.Any:
        """Select the parameter value of each event.

        Args:
            parameter: Parameter of the distribution.

        Returns:
            One value per event, or a single value for a constant parameter.
        """
        if not isinstance(parameter, StochasticScalar):
            return parameter
        if parameter.n_sims == 1:
            return parameter.values[0]
        return StochasticScalar(parameter.values[asnumpy(sim_index) if host_values(parameter.values) else sim_index])

    result = copy(distribution)
    result._params = {name: at_events(value) for name, value in distribution._params.items()}
    return result


def _evaluate_events(
    method: t.Callable[..., t.Any], distribution: DistributionBase, events: FreqSevSims
) -> FreqSevSims:
    """Evaluate a probability method at event values.

    Args:
        method: Method which evaluates a StochasticScalar.
        distribution: Distribution whose stochastic parameters have one value per simulation.
        events: Event values to evaluate.

    Returns:
        One result per event, coupled to the events and the parameters.
    """
    parameters = [value for value in distribution._params.values() if isinstance(value, StochasticScalar)]
    validate_stochastic_axes((events, *parameters))
    values: t.Any = events.values
    if len(values):
        if parameters:
            distribution = _distribution_of_events(distribution, events.sim_index)
        values = method(distribution, StochasticScalar(values))
        values = values.values if isinstance(values, StochasticScalar) else [values]
    result = type(events)(events.sim_index, values, events.n_sims)
    couple_stochastic_results((result,), (events, *parameters))
    return result


def _with_events_and_containers(method: t.Callable[..., t.Any]) -> t.Callable[..., t.Any]:
    """Extend a probability method to events and to the entries of a ProteusVariable.

    Args:
        method: Method which evaluates numbers and StochasticScalars.

    Returns:
        Method which also evaluates FreqSevSims and ProteusVariables.
    """

    @functools.wraps(method)
    def evaluate(self: DistributionBase, *args: t.Any, **kwargs: t.Any) -> t.Any:
        """Evaluate the method at any supported type of points.

        Args:
            self: Distribution to evaluate.
            *args: Points to evaluate, if not supplied by keyword.
            **kwargs: Points to evaluate, by the name of the argument.

        Returns:
            Values of the same type as the points, or a StochasticScalar if the
            points are numbers and a parameter is stochastic.
        """
        point: t.Any = next(iter((*args, *kwargs.values())), None)
        if is_container(point):
            return type(point)(point.dim_name, {key: evaluate(self, value) for key, value in point.values.items()})
        if isinstance(point, ProteusStochasticVariable) and not isinstance(point, StochasticScalar):
            return _evaluate_events(method, self, t.cast("FreqSevSims", point))
        return method(self, *args, **kwargs)

    return evaluate


class DistributionBase:
    """Abstract base class for statistical distributions."""

    def __init_subclass__(cls, **kwargs: t.Any) -> None:
        """Let the probability methods of every family evaluate events and ProteusVariables.

        Each family then only has to evaluate numbers and StochasticScalars.

        Args:
            **kwargs: Class arguments for other base classes.
        """
        super().__init_subclass__(**kwargs)
        for name in _POINT_METHODS:
            if name in vars(cls):
                setattr(cls, name, _with_events_and_containers(vars(cls)[name]))

    def __init__(self, **params: DistributionParameter) -> None:
        """Initialize distribution with parameters.

        Args:
            **params: Named distribution parameters, including stochastic parameter values.
        """
        # Store parameters in a private dictionary.
        self._params: dict[str, DistributionParameter] = params

    def _validate_probability_inputs(self, argument: DistributionParameter) -> None:
        """Reject incompatible scenario-indexed inputs before intermediate calculations.

        Args:
            argument: Probability-function input used to preserve simulation coupling.
        """
        validate_stochastic_axes(
            value for value in (argument, *self._params.values()) if isinstance(value, StochasticScalar)
        )

    def mean(self) -> ReturnType:
        """Return the population mean, conditional on any stochastic parameters.

        Returns:
            Population mean for the supplied parameters, including scenario-wise means.
        """
        from ._moments import distribution_moment

        return distribution_moment(self, "m")

    def variance(self) -> ReturnType:
        """Return the population variance, conditional on any stochastic parameters.

        Returns:
            Population variance for the supplied parameters, including scenario-wise variances.
        """
        from ._moments import distribution_moment

        return distribution_moment(self, "v")

    def sd(self) -> ReturnType:
        """Return the population standard deviation.

        Returns:
            Square root of the population variance.
        """
        return t.cast(ReturnType, np.sqrt(self.variance()))

    def skewness(self) -> ReturnType:
        """Return the standardized third central moment, or NaN if undefined.

        Returns:
            Standardized third central moment, or NaN when undefined.
        """
        from ._moments import distribution_moment

        return distribution_moment(self, "s")

    def kurtosis(self) -> ReturnType:
        """Return Pearson kurtosis (normal = 3), or NaN if undefined.

        Returns:
            Standardized fourth central moment (normal = 3), or NaN when undefined.
        """
        from ._moments import distribution_moment

        return distribution_moment(self, "k")

    def lev(self, limit: float | np.ndarray) -> float | np.ndarray:
        """Return the limited expected value of the numeric loss.

        This is the expected value of the minimum of the loss and the
        supplied limit, without a lower clamp at zero. Non-finite limits
        return NaN. Scalar parameters
        are required. Array limits retain their shape and order. Evaluation
        is deterministic on the CPU, including when simulation uses a GPU.

        Args:
            limit: Policy limit or array of limits in the same units as the loss.

        Returns:
            Expected capped loss at each supplied limit, with the input limit shape.
        """
        from .._lev import limited_expected_value

        return limited_expected_value(self, limit)

    def cdf(self, x: DistributionParameter) -> ReturnType:
        """Compute the cumulative distribution function at x.

        Args:
            x: Single value or sequence of values to evaluate.

        Returns:
            CDF value(s) - same type as input (Numeric -> Numeric,
            Sequence -> Sequence).

        Raises:
            NotImplementedError: If the subclass does not implement the CDF.
        """
        raise NotImplementedError

    def invcdf(self, u: DistributionParameter) -> ReturnType:
        """Compute the inverse cumulative distribution function at u.

        Args:
            u: Single probability or sequence of probabilities to evaluate.

        Returns:
            Quantile value(s) - same type as input (Numeric -> Numeric,
            Sequence -> Sequence).

        Raises:
            NotImplementedError: If the subclass does not implement the inverse CDF.
        """
        raise NotImplementedError

    def generate(self, n_sims: int | None = None, rng: RandomGenerator | None = None) -> StochasticScalar:
        """Generate random samples from the distribution.

        Args:
            n_sims: Number of simulations. Uses config.n_sims if None.
            rng: Random number generator.

        Returns:
            StochasticScalar: Generated samples.

        Raises:
            RuntimeError: If no random generator is configured.
            ValueError: If generated samples have an incompatible simulation count.
        """
        if n_sims is None:
            n_sims = config.n_sims

        stochastic_params = [param for param in self._params.values() if isinstance(param, StochasticScalar)]
        validate_stochastic_axes(stochastic_params, n_sims=n_sims)

        if rng is None:
            rng = config.rng
        if rng is None:
            raise RuntimeError("No random number generator is configured")

        result = self._generate(n_sims, rng)
        if result.n_sims != n_sims:
            raise ValueError("Generated result has incompatible n_sims")
        couple_stochastic_results((result,), stochastic_params, n_sims=n_sims)
        return result

    def _generate(self, n_sims: int, rng: RandomGenerator) -> StochasticScalar:
        """Generate random samples using the inverse CDF technique.

        Args:
            n_sims: Number of simulations to generate. Must be >= 1.
            rng: Random number generator to use.

        Returns:
            StochasticScalar containing the generated random samples.

        Raises:
            ValueError: If n_sims < 1.
        """
        if n_sims < 1:
            raise ValueError(f"n_sims must be >= 1, got {n_sims}")

        # Generate uniform random numbers and transform via inverse CDF
        # When n_sims >= 1, rng.uniform(size=n_sims) returns an array,
        # so invcdf also returns an array (SequenceLike) due to overload typing
        uniform_samples = _inverse_transform_uniforms(rng, n_sims)
        result = self.invcdf(StochasticScalar(uniform_samples))
        return StochasticScalar(result)

    @property
    def _param_values(
        self,
    ) -> t.Generator[t.Any, None, None]:
        """Yield parameters with stochastic values resolved to their simulation arrays.

        Yields:
            Each parameter in insertion order, resolving stochastic scalars to arrays.
        """
        # Yields parameter values; if a parameter is a StochasticScalar, its
        # 'values' are returned - which will be a numpy array otherwise we just yield
        # the parameter value directly.
        for param in self._params.values():
            yield param.values if isinstance(param, StochasticScalar) else param


class DiscreteDistributionBase(DistributionBase, ABC):
    """Abstract base class for discrete distributions."""

    # Inherits __init__, cdf, and invcdf abstract methods from DistributionBase.
    pass
