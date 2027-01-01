"""Results of public functions stay aligned with the inputs they are computed from.

Suppose reordering the simulations of every input reorders a result in the same
way. The result then has one value per simulation of the inputs, and must be
coupled to each input it depends on. Otherwise a later copula would move the
input and not the result.

The tests find the public functions of PAL and the array functions of NumPy, and
call them with generic arguments. After each successful call they reorder one
coupling group of the inputs and compare the earlier result with a new
evaluation. A result which does not follow the simulations, such as a sorted
sample, must not be coupled.

A new public function is tested without further changes if it accepts these
arguments. Otherwise the tests ask for it to be added to one of the tables below.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import pkgutil
import warnings
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import pytest

import pal
from pal import FreqSevSims, FrequencySeverityModel, ProteusVariable, StochasticScalar
from pal import distributions as pal_distributions
from pal import multivariate_distributions as pal_multivariate
from pal._maths import xp
from pal.contracts import ContractResults, XoL, XoLTower
from pal.couplings import ProteusStochasticVariable
from pal.empirical import Empirical
from pal.hyperexponential import HyperExponential
from pal.model_averaging import WeightedDistribution
from pal.risk_measures import tvar
from tests._assertions import host_values

_N_SIMS = 7
# Every simulation moves, and the permutation is not its own inverse.
_ORDER = np.array([3, 0, 5, 1, 6, 2, 4])
_VALUES = (
    np.array([0.0, 0.92, 0.17, 0.58, 0.74, 0.05, 0.43]),
    np.array([0.62, 0.21, 0.87, 0.09, 0.35, 0.51, 0.78]),
    np.array([0.44, 0.83, 0.12, 0.66, 0.27, 0.95, 0.39]),
)
# There are as many events as simulations, so that using one as the other is
# not noticed by checks of the number of values.
_SIM_INDEX = np.array([0, 1, 1, 3, 4, 5, 6])
_EVENTS = np.array([0.31, 0.52, 0.4, 0.58, 0.74, 0.05, 0.13])

Arguments = Callable[[], Sequence[Any]]


# --------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------


def _variables(value: Any, path: str = "result", depth: int = 0) -> Iterator[tuple[str, ProteusStochasticVariable]]:
    """Find the stochastic variables held by a value, with a description of each."""
    if isinstance(value, ProteusStochasticVariable):
        yield path, value
        return
    if isinstance(value, dict):
        items = [(f"{path}[{key!r}]", item) for key, item in value.items()]
    elif isinstance(value, (list, tuple)):
        items = [(f"{path}[{key}]", item) for key, item in enumerate(value)]
    elif type(value).__module__.startswith("pal.") and hasattr(value, "__dict__") and depth < 5:
        items = [(f"{path}.{key}", item) for key, item in vars(value).items()]
    else:
        return
    for name, item in items:
        yield from _variables(item, name, depth + 1)


def _contents(variable: ProteusStochasticVariable) -> tuple[np.ndarray, np.ndarray]:
    """Copy the simulation index and value of each simulation or event."""
    values = np.array(host_values(variable))
    if not isinstance(variable, FreqSevSims):
        return np.arange(len(values)), values
    index = np.array(host_values(variable.sim_index))
    # The order of the events within a simulation has no meaning.
    order = np.lexsort((values, index))
    return index[order], values[order]


def _reordered(contents: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Move contents to the new simulation order."""
    index, values = np.argsort(_ORDER)[contents[0]], contents[1]
    order = np.lexsort((values, index))
    return index[order], values[order]


def _equal(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]) -> bool:
    if not np.array_equal(first[0], second[0]):
        return False
    if first[1].dtype.kind in "biufc" and second[1].dtype.kind in "biufc":
        return bool(np.allclose(first[1], second[1], rtol=1e-9, atol=1e-12, equal_nan=True))
    return np.array_equal(first[1], second[1])


def _reorder(value: Any) -> None:
    """Reorder every coupling group of the variables held by a value, once."""
    groups = {id(variable.coupled_variable_group): variable.coupled_variable_group for _, variable in _variables(value)}
    for group in groups.values():
        group.reorder(xp.asarray(_ORDER))


def _alignment_errors(function: Callable[..., Any], arguments: Arguments) -> list[str] | None:
    """Describe results which are not coupled as they should be.

    Args:
        function: Function to call. It must not depend on random numbers.
        arguments: Creates the arguments, independent of those created before.

    Returns:
        Descriptions of the errors, or None if the function does not accept the arguments.
    """

    def evaluate(values: Sequence[Any]) -> list[tuple[str, ProteusStochasticVariable]]:
        return [(name, item) for name, item in _variables(function(*values)) if item.n_sims == _N_SIMS]

    try:
        inputs = arguments()
        original = [_contents(variable) for _, variable in evaluate(inputs)]
        _reorder(inputs := arguments())
        after_all = [_contents(variable) for _, variable in evaluate(inputs)]
    except RecursionError:
        raise
    except Exception:  # Which other arguments a function accepts is not tested here.
        return None
    if len(after_all) != len(original):
        return []  # Not one value per simulation, for example a selection.

    errors: list[str] = []
    for position in range(len(inputs)):
        inputs = arguments()
        results = evaluate(inputs)
        _reorder(inputs[position])
        try:
            expected = [_contents(variable) for _, variable in evaluate(inputs)]
        except Exception:
            return None
        if len(expected) != len(original):
            continue
        for (name, result), before, after, again in zip(results, original, after_all, expected, strict=True):
            now = _contents(result)
            if _equal(now, again):
                continue
            if _equal(after, _reordered(before)):
                errors.append(f"{name} does not move with argument {position}")
            elif not _equal(now, before):
                errors.append(f"{name} moves with argument {position} but does not follow its simulations")
    return errors


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------


def _scalar(low: float = 0.0, high: float = 1.0, stream: int = 0) -> StochasticScalar:
    return StochasticScalar(low + (high - low) * _VALUES[stream % 3])


def _integers(low: int = 0, stream: int = 0) -> StochasticScalar:
    return StochasticScalar(low + np.argsort(_VALUES[stream % 3]))


def _portfolio(first: Any, second: Any) -> ProteusVariable[Any]:
    return ProteusVariable("line", {"a": first, "b": second})


def _simplex() -> ProteusVariable[Any]:
    share = _scalar(0.1, 0.9)
    return _portfolio(share, 1 - share)


_KINDS: dict[str, Callable[[int], Any]] = {
    "scalar": lambda stream: _scalar(stream=stream),
    "mask": lambda stream: StochasticScalar(_VALUES[stream] > 0.4),
    "integers": lambda stream: _integers(stream=stream),
    "events": lambda stream: FreqSevSims(_SIM_INDEX, _EVENTS * (1 + stream), _N_SIMS),
    "portfolio": lambda stream: _portfolio(_scalar(stream=stream), _scalar(0, 2, stream + 1)),
    "event portfolio": lambda stream: _portfolio(
        FreqSevSims(_SIM_INDEX, _EVENTS * (1 + stream), _N_SIMS), FreqSevSims(_SIM_INDEX, _EVENTS[::-1], _N_SIMS)
    ),
}
_COMBINATIONS = [
    *((kind,) for kind in _KINDS),
    ("scalar", "scalar"),
    ("events", "events"),
    ("events", "scalar"),
    ("scalar", "events"),
    ("portfolio", "portfolio"),
    ("portfolio", "scalar"),
    ("scalar", "portfolio"),
    ("portfolio", "event portfolio"),
    ("scalar", "integers"),
    ("portfolio", "integers"),
    ("mask", "scalar"),
    ("mask", "scalar", "scalar"),
    ("mask", "events", "events"),
    ("scalar", "scalar", "scalar"),
]
_CONSTANTS: list[tuple[Any, ...]] = [(), (0.5,), (2,), (50.0,), (0.2, 0.6), (25.0, 75.0)]


def _create(kinds: Sequence[str], *constants: Any) -> Arguments:
    return lambda: [*(_KINDS[kind](stream) for stream, kind in enumerate(kinds)), *constants]


# --------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------

# Modules whose functions do not calculate stochastic results, or act on files or settings.
_OTHER_MODULES = (
    "pal.api",
    "pal.config",
    "pal.correlation",
    "pal.correlation_cliques",
    "pal.correlation_clustering",
    "pal.correlation_completion",
    "pal.couplings",
    "pal.data_interchange",
    "pal.examples",
    "pal.fitting",
    "pal.fitting_remaining",
    "pal.fitting_uncertainty",
    "pal.fitting_uncertainty_likelihood",
    "pal.qmc",
    "pal.serialization",
    "pal.storage",
    "pal.types",
    "pal.variable_io",
    "pal.variable_parquet",
)


def _public_objects() -> Iterator[tuple[str, Any]]:
    """Find the functions and classes defined in the public modules which calculate results."""
    for module_info in pkgutil.walk_packages(pal.__path__, "pal."):
        name = module_info.name
        if any(part.startswith("_") for part in name.split(".")) or any(
            name == other or name.startswith(f"{other}.") for other in _OTHER_MODULES
        ):
            continue
        for attribute, value in vars(importlib.import_module(name)).items():
            if not attribute.startswith("_") and getattr(value, "__module__", None) == name:
                yield f"{name}.{attribute}", value


_FUNCTIONS = {name: value for name, value in _public_objects() if inspect.isfunction(value)}
_CLASSES = {value for _, value in _public_objects() if inspect.isclass(value)}
# These return nothing, random numbers or an array of values at given points.
_OTHER_FUNCTIONS = {
    "pal.copulas.archimedean.levy_stable",
    "pal.copulas.base.apply_copula",
    "pal.dependence.empirical_copula",
}


@pytest.mark.parametrize("name", _FUNCTIONS)
def test_function_results_follow_their_inputs(name: str) -> None:
    """Each public function couples its results to every stochastic input."""
    results = {
        (kinds, constants): _alignment_errors(_FUNCTIONS[name], _create(kinds, *constants))
        for kinds in _COMBINATIONS
        for constants in _CONSTANTS
    }
    assert {call: errors for call, errors in results.items() if errors} == {}
    accepted = any(errors is not None for errors in results.values())
    if xp is np:  # Some calculations are not available on a GPU.
        assert accepted is (name not in _OTHER_FUNCTIONS), "Update the arguments or _OTHER_FUNCTIONS of this test"


# --------------------------------------------------------------------------
# Methods
# --------------------------------------------------------------------------

# Parameter ranges of each family. None stands for integers.
_PARAMETERS: dict[str, dict[str, tuple[float, float] | None]] = {
    "Bernoulli": {"p": (0.2, 0.7)},
    "Beta": {"alpha": (1, 3), "beta": (2, 4), "scale": (1, 2), "loc": (0, 0.2)},
    "Binomial": {"n": None, "p": (0.2, 0.7)},
    "Burr": {"power": (1.5, 3), "shape": (2, 4), "scale": (1, 2), "loc": (0, 0.2)},
    "Exponential": {"scale": (1, 2), "loc": (0, 0.2)},
    "GEV": {"shape": (0.1, 0.3), "scale": (1, 2), "loc": (0, 0.2)},
    "GPD": {"shape": (0.1, 0.4), "scale": (1, 2), "loc": (0, 0.2)},
    "Gamma": {"alpha": (1, 3), "theta": (1, 2), "loc": (0, 0.2)},
    "GeneralizedBetaPrime": {"a": (2, 3), "b": (1, 2), "p": (1, 2), "q": (3, 4)},
    "GeneralizedInverseGaussian": {"p": (1, 2), "chi": (1, 2), "psi": (1, 2), "loc": (0, 0.2)},
    "Geometric": {"p": (0.2, 0.7)},
    "Gumbel": {"scale": (1, 2), "loc": (0, 0.2)},
    "HyperGeometric": {"ngood": None, "nbad": None, "n_draws": None},
    "InverseBurr": {"power": (1.5, 3), "shape": (2, 4), "scale": (1, 2), "loc": (0, 0.2)},
    "InverseExponential": {"scale": (1, 2), "loc": (0, 0.2)},
    "InverseGamma": {"alpha": (2, 3), "theta": (1, 2), "loc": (0, 0.2)},
    "InverseGaussian": {"mu": (1, 2), "lambda_": (1, 2)},
    "InverseParalogistic": {"shape": (2, 4), "scale": (1, 2), "loc": (0, 0.2)},
    "InverseTransformedGamma": {"alpha": (2, 3), "theta": (1, 2), "tau": (1, 2), "loc": (0, 0.2)},
    "InverseWeibull": {"shape": (2, 3), "scale": (1, 2), "loc": (0, 0.2)},
    "LogGamma": {"alpha": (1, 3), "beta": (3, 4)},
    "LogLogistic": {"shape": (2, 4), "scale": (1, 2), "loc": (0, 0.2)},
    "LogNormal": {"mu": (0, 0.5), "sigma": (0.2, 0.4)},
    "Logistic": {"mu": (0, 1), "sigma": (1, 2)},
    "MBBEFD": {"g": (3, 8), "b": (0.2, 0.7)},
    "NegBinomial": {"n": (1, 4), "p": (0.2, 0.7)},
    "NonCentralChiSquared": {"df": (2, 4), "nonc": (1, 2)},
    "Normal": {"mu": (0, 1), "sigma": (1, 2)},
    "Paralogistic": {"shape": (2, 4), "scale": (1, 2), "loc": (0, 0.2)},
    "Pareto": {"shape": (2, 4), "scale": (0.2, 0.4)},
    "Poisson": {"mean": (1, 4)},
    "StudentsT": {"nu": (3, 6), "mu": (0, 1), "sigma": (1, 2)},
    "TransformedGamma": {"alpha": (1, 3), "theta": (1, 2), "tau": (1, 2), "loc": (0, 0.2)},
    "Uniform": {"a": (0, 0.2), "b": (1, 2)},
    "Weibull": {"shape": (1, 2), "scale": (1, 2), "loc": (0, 0.2)},
}


def _family(name: str) -> Any:
    """Create a distribution whose parameters all vary, some independently of the others."""
    return getattr(pal_distributions, name)(
        **{
            parameter: _integers(9, stream) if limits is None else _scalar(*limits, stream)
            for stream, (parameter, limits) in enumerate(_PARAMETERS[name].items())
        }
    )


def _hyperexponential() -> HyperExponential:
    weight = _scalar(0.2, 0.4)
    return HyperExponential([weight, 1 - weight], [_scalar(1, 2, 1), 2.0], _scalar(0, 0.1, 2))


def _mixture(**options: Any) -> WeightedDistribution:
    members = [pal_distributions.Gamma(_scalar(1, 2), 1.0), pal_distributions.Normal(_scalar(0, 1, 1), 1.0)]
    return WeightedDistribution(members, [0.4, 0.6], **options)


_NAMES = {"component_names": ("a", "b")}
_OBJECTS: dict[str, Callable[[], Any]] = {
    **{name: lambda name=name: _family(name) for name in _PARAMETERS},
    "HyperExponential": _hyperexponential,
    "WeightedDistribution": _mixture,
    "WeightedDistribution of chosen models": lambda: _mixture(model_indices=StochasticScalar([0, 1, 0, 1, 1, 0, 1])),
    "Empirical": lambda: Empirical([1.0, 2.0, 4.0]),
    "Categorical": lambda: pal_distributions.Categorical(["x", "y", "z"]),
    "ContinuousDistributionGenerator": lambda: pal_distributions.ContinuousDistributionGenerator(
        "gamma", [_scalar(1, 3), _scalar(1, 2, 1)]
    ),
    "DiscreteDistributionGenerator": lambda: pal_distributions.DiscreteDistributionGenerator(
        "poisson", [_scalar(1, 4)]
    ),
    "FrequencySeverityModel": lambda: FrequencySeverityModel(
        pal_distributions.Poisson(_scalar(1, 4)), pal_distributions.Gamma(_scalar(1, 2, 1), 1.0)
    ),
    "MultivariateNormal": lambda: pal_multivariate.MultivariateNormal(
        [_scalar(), _scalar(stream=1)], np.eye(2), **_NAMES
    ),
    "MultivariateStudentsT": lambda: pal_multivariate.MultivariateStudentsT(
        _scalar(3, 5), [_scalar(stream=1), 0.0], np.eye(2), **_NAMES
    ),
    "Multinomial": lambda: pal_multivariate.Multinomial(12, _simplex(), **_NAMES),
    "Dirichlet": lambda: pal_multivariate.Dirichlet([_scalar(1, 2), _scalar(1, 2, 1)], **_NAMES),
    "InvertedDirichlet": lambda: pal_multivariate.InvertedDirichlet([_scalar(1, 2), _scalar(1, 2, 1), 2.0], **_NAMES),
    "GeneralizedDirichlet": lambda: pal_multivariate.GeneralizedDirichlet(
        [_scalar(1, 2)], [_scalar(2, 3, 1)], **_NAMES
    ),
    "InvertedGeneralizedDirichlet": lambda: pal_multivariate.InvertedGeneralizedDirichlet(
        [_scalar(1, 2), _scalar(1, 2, 1)], [_scalar(2, 3, 2), 3.0], **_NAMES
    ),
    "Wishart": lambda: pal_multivariate.Wishart(_scalar(4, 6), np.eye(2), **_NAMES),
    "InverseWishart": lambda: pal_multivariate.InverseWishart(_scalar(4, 6), np.eye(2), **_NAMES),
    "XoL": lambda: XoL("layer", 0.3, 0.1, 1.0, aggregate_limit=0.9, reinstatement_cost=[1.0, 0.5]),
    "XoLTower": lambda: XoLTower([0.3, 0.2], [0.1, 0.4], [1.0, 1.0], aggregate_deductible=[0.05, 0.0]),
    "ContractResults": lambda: ContractResults(_KINDS["events"](0), _scalar(stream=1)),
    "RiskMeasureResult": lambda: tvar(_scalar(), 40.0),
    **{name: lambda name=name: _KINDS[name](0) for name in _KINDS},
}
# Abstract classes, and classes which are not calculated from simulations.
_OTHER_CLASSES = {
    "ArchimedeanCopula",
    "ClaytonCopula",
    "Copula",
    "DiscreteDistributionBase",
    "DistributionBase",
    "DistributionGeneratorBase",
    "EllipticalCopula",
    "ExtremalTCopula",
    "FrankCopula",
    "GalambosCopula",
    "GaussianCopula",
    "GumbelCopula",
    "HuslerReissCopula",
    "JoeCopula",
    "MM1Copula",
    "MatrixDistributionBase",
    "ModelAveragingResult",
    "MultivariateDistributionBase",
    "PairCopula",
    "PlackettCopula",
    "StudentsTCopula",
    "VineCopula",
    "VineEdge",
}
# Classes without other methods than those below.
_WITHOUT_METHODS = {"ContractResults", "FrequencySeverityModel"}
# SciPy before 1.16 returns the largest value of a discrete distribution for the wrong simulation
# if some probabilities are exactly one, so the points of distributions do not include one.
_POINTS: list[Arguments] = [
    *(_create((), *constants) for constants in _CONSTANTS),
    *(
        lambda kind=kind: [_KINDS[kind](2 if kind == "scalar" else 0)]
        for kind in ("scalar", "events", "portfolio", "event portfolio")
    ),
    lambda: [_simplex()],
    lambda: [(lambda count: _portfolio(count, 12 - count))(_integers(2))],
    lambda: [
        ProteusVariable("row", {"a": _portfolio(_scalar(1.1, 2), 0.1), "b": _portfolio(0.1, _scalar(1.1, 2, 1))}),
    ],
]
_POSITIONS: list[Arguments] = [lambda: [_KINDS["mask"](0)], lambda: [_KINDS["integers"](0)]]
# These depend on random numbers, which do not move with the inputs.
_RANDOM = {"generate", "sample_models"}
# Methods which estimate parameters, transfer data, or are documented to return an independent copy.
_OTHER_METHODS = {"deep_copy", "fit", "from_csv", "from_dataframe", "from_dict", "from_parquet", "from_series"}
_OTHER_METHODS |= {"print_summary", "to_csv", "to_dataframe", "to_parquet"}


def _methods(owner: Any) -> list[str]:
    """List the public methods, properties and operators of an object."""
    names = [
        name
        for name in dir(type(owner))
        if not name.startswith("_") or (callable(getattr(type(owner), name)) and name not in dir(object))
    ]
    hooks = {"__array_function__", "__array_ufunc__", "__class_getitem__", "__setstate__"}
    return [
        name
        for name in names
        if name not in _OTHER_METHODS | hooks
        and not name.startswith("show_")
        and not name.endswith("_plot")
        and (not name.startswith("_") or name.startswith("__"))
    ]


@pytest.mark.parametrize("name", _OBJECTS)
def test_method_results_follow_the_object_and_the_arguments(name: str) -> None:
    """Each method couples its results to the parameters and to the evaluation points."""
    create = _OBJECTS[name]
    errors: dict[str, set[str]] = {}
    accepted = 0
    for method in _methods(create()):
        if method in _RANDOM:
            continue

        def call(owner: Any, *arguments: Any, method: str = method) -> Any:
            attribute = getattr(owner, method)
            if callable(attribute) and not isinstance(attribute, ProteusStochasticVariable):
                return attribute(*arguments)
            if arguments:
                raise TypeError("A property has no arguments")
            return attribute

        for point in [*_POINTS, *(_POSITIONS if name in _KINDS else ())]:
            found = _alignment_errors(call, lambda point=point: [create(), *point()])
            accepted += found is not None
            if found:
                errors.setdefault(method, set()).update(found)
    assert errors == {}
    if xp is np:  # Some calculations are not available on a GPU.
        assert bool(accepted) is (name not in _WITHOUT_METHODS)


@pytest.mark.parametrize("name", [name for name, create in _OBJECTS.items() if _RANDOM & set(dir(create()))])
def test_random_samples_follow_every_parameter(name: str) -> None:
    """Samples are coupled to all stochastic parameters, which they depend on."""
    for method in sorted(_RANDOM & set(dir(_OBJECTS[name]()))):
        owner = _OBJECTS[name]()
        try:
            result = getattr(owner, method)(_N_SIMS)
        except NotImplementedError:
            if xp is np:
                raise
            pytest.skip("Not available on a GPU")
        samples = list(_variables(result))
        assert samples
        groups = {id(variable.coupled_variable_group) for _, variable in [*samples, *_variables(owner)]}
        assert len(groups) == 1


def test_every_public_class_is_covered() -> None:
    """A new class is added to the objects above, or listed as having no aligned results."""
    covered = {type(create()) for create in _OBJECTS.values()}
    others = {item.__name__ for item in _CLASSES - covered}
    assert others == _OTHER_CLASSES


# --------------------------------------------------------------------------
# NumPy
# --------------------------------------------------------------------------

_NUMPY_CONSTANTS: list[tuple[Any, ...]] = [(), (2,), (0.31, 0.6), ([2, 4],), ([0.0, 0.5], [1.0, 3.0])]
# Results which are, or are not, aligned only because of these particular arguments.
_COINCIDENCES = {
    "convolve": "a sequence of weights has one entry",
    "empty_like": "values are arbitrary",
    "repeat": "each value is repeated once",
    "roll": "the shift is a multiple of the number of simulations",
    "searchsorted": "the table is not sorted, for which the result is undefined",
    "setdiff1d": "no value is removed",
    "trim_zeros": "no simulation is zero in every entry",
    "unwrap": "no value differs from the previous one by more than pi",
}


def _numpy_functions() -> Iterator[tuple[str, Any]]:
    """Find the NumPy functions which can be applied to PAL variables."""
    for prefix, module in (("", np), ("fft.", np.fft), ("linalg.", np.linalg)):
        for name in dir(module):
            if name.startswith("_") or name.startswith("save"):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                function = getattr(module, name)
            if isinstance(function, np.ufunc) or hasattr(function, "_implementation"):
                yield prefix + name, function


def _first_parameter(function: Callable[..., Any]) -> str | None:
    """Find the name by which the first argument can be supplied, if there is one."""
    if isinstance(function, np.ufunc):
        return None
    try:
        parameter = next(iter(inspect.signature(function).parameters.values()), None)
    except ValueError:  # NumPy does not describe every function.
        return None
    return parameter.name if parameter is not None and parameter.kind is parameter.POSITIONAL_OR_KEYWORD else None


def _call_with(function: Callable[..., Any], options: dict[str, int], *arguments: Any) -> Any:
    return function(*arguments, **options)


def _call_by_keyword(function: Callable[..., Any], name: str, argument: Any) -> Any:
    return function(**{name: argument})


@pytest.mark.skipif(xp is not np, reason="CuPy implements only some of the functions")
def test_numpy_results_follow_their_inputs() -> None:
    """NumPy functions of variables are aligned and coupled, neither, or rejected."""
    errors: dict[str, set[str]] = {}
    accepted: set[str] = set()
    for name, function in _numpy_functions():
        calls: list[tuple[Arguments, dict[str, int]]] = [
            *((_create(kinds, *constants), {}) for kinds in _COMBINATIONS for constants in _NUMPY_CONSTANTS),
            *(
                (_create((kind,), *constants), {"axis": axis})
                for kind in _KINDS
                for constants in ((), (1,))
                for axis in (0, 1, -1)
            ),
            *((lambda kinds=kinds: [[0.3, 0.7], *_create(kinds)()], {}) for kinds in _COMBINATIONS),
        ]
        calculations = [(functools.partial(_call_with, function, options), arguments) for arguments, options in calls]
        if keyword := _first_parameter(function):
            by_keyword = functools.partial(_call_by_keyword, function, keyword)
            calculations.extend((by_keyword, _create((kind,))) for kind in _KINDS)
        for calculation, arguments in calculations:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                found = _alignment_errors(calculation, arguments)
            if found is not None:
                accepted.add(name)
            if found and name not in _COINCIDENCES:
                errors.setdefault(name, set()).update(found)
    assert errors == {}
    assert {"add", "clip", "cumsum", "interp", "percentile", "searchsorted", "sort", "where"} <= accepted
