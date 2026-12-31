"""Copula base class and the helper that applies a copula to stochastic variables."""

from __future__ import annotations

import typing as t
from abc import ABC, abstractmethod

import numpy
import numpy.typing as npt

from .. import ProteusVariable, StochasticScalar
from .._maths import scalar_or_array
from .._maths import xp as np
from ..config import config
from ..couplings import couple_stochastic_results
from ..frequency_severity import FreqSevSims
from ..qmc import (
    RandomizedQMCGenerator,  # noqa: F401  (forward reference in RandomGenerator)
    _draw_scenarios,
)
from ..types import RandomGenerator
from ._measures import Measure, PairSpec, pair_measure, pair_parameter
from ._rng import _backend_rng


class Copula(ABC):
    """Base class for copula implementations.

    A copula is a multivariate probability distribution that describes the
    dependence structure between random variables, separate from their individual
    marginal distributions. Copulas are used in risk modeling to simulate
    correlated stochastic variables.

    All copula implementations generate ProteusVariable containers with VectorLike
    values (typically StochasticScalar instances) that represent correlated
    uniform random samples on [0,1].

    Attributes:
        dimension: Number of uniform margins in the copula.
    """

    dimension: int
    """The dimension of the copula."""

    @abstractmethod
    def generate(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Generate correlated uniform samples from the copula.

        Args:
            n_sims: Number of simulations to generate. Uses config.n_sims if None.
            rng: Random number generator. Uses config.rng if None.

        Returns:
            ProteusVariable containing VectorLike values (typically StochasticScalar)
            with uniform marginal distributions on [0,1] and the copula's
            correlation structure.
        """
        pass

    def _generate_unnormalised(self, n_sims: int, rng: t.Any) -> npt.NDArray[np.floating]:
        """Generate samples from the multivariate distribution underlying the copula.

        The marginal distribution of the samples will not necessarily be uniform.

        Args:
            n_sims: Number of simulations to generate.
            rng: Random number generator.

        Returns:
            Array of latent multivariate samples with variables in rows and simulations in
            columns.

        Raises:
            NotImplementedError: If the subclass does not implement latent sampling.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def _transform_to_uniform(self, unnormalised_samples: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Transform unnormalised samples to uniform [0,1].

        Override this in subclasses that need custom transformations.
        Default implementation assumes samples are already uniform.

        Args:
            unnormalised_samples: Array of samples from the underlying distribution.

        Returns:
            Array of uniform samples on [0,1].
        """
        return unnormalised_samples

    def _create_result_from_uniform(
        self, uniform_samples: npt.NDArray[np.floating]
    ) -> ProteusVariable[StochasticScalar]:
        """Create ProteusVariable result from uniform samples with coupled groups.

        Args:
            uniform_samples: Array of uniform samples on [0,1].

        Returns:
            ProteusVariable with StochasticScalar values and merged coupling groups.
        """
        result = ProteusVariable[StochasticScalar](
            "dim1",
            {f"{type(self).__name__}_{i}": StochasticScalar(sample) for i, sample in enumerate(uniform_samples)},
        )
        couple_stochastic_results(result.values.values(), n_sims=len(result[0]))

        return result

    def _generate_base(
        self, n_sims: int | None = None, rng: RandomGenerator | None = None
    ) -> ProteusVariable[StochasticScalar]:
        """Base implementation of generate with common boilerplate.

        Subclasses can call this from their generate() method to avoid repetition
        while maintaining individual docstrings.

        Args:
            n_sims: Number of simulations to generate. Uses config.n_sims if None.
            rng: Random number generator. Uses config.rng if None.

        Returns:
            ProteusVariable with StochasticScalar values representing copula samples.
        """
        if n_sims is None:
            n_sims = config.n_sims
        if rng is None:
            rng = config.rng

        unnormalised = self._generate_unnormalised(n_sims, _backend_rng(rng))
        uniform_samples = self._transform_to_uniform(unnormalised)
        return self._create_result_from_uniform(uniform_samples)

    def cdf(self, u: npt.ArrayLike) -> t.Any:
        r"""Evaluate the copula, :math:`C(u_1, \ldots, u_d) = P(U_1 \le u_1, \ldots, U_d \le u_d)`.

        The result is the joint probability that every uniform margin is at or
        below its argument. It is evaluated at each point in turn, so a whole
        array of points can be evaluated at once. Joint probabilities of
        stochastic variables follow by passing their marginal probabilities,
        for example ``copula.cdf([F1.cdf(x1), F2.cdf(x2)])``.

        Most closed-form CDFs are accurate to about :math:`10^{-12}`.
        The Galambos CDF uses one-dimensional quadrature. For more than two
        dimensions, Gaussian, Student's t, Hüsler-Reiss and extremal-t use
        SciPy's multivariate integration on the CPU. Its accuracy and cost
        depend on dimension, parameters and the evaluation point.

        Args:
            u: Points in the unit hypercube. The last axis has one entry per
                dimension of the copula and the leading axes index the points.

        Returns:
            The copula at each point, with the shape of ``u`` without its last axis.

        Raises:
            ValueError: If the input has the wrong coordinate count or lies outside the
                unit hypercube.

        Notes:
            The subclass evaluator may raise NotImplementedError if no CDF is available.
        """
        points = np.asarray(u, dtype=float)
        if points.ndim == 0:
            raise ValueError("u must have one coordinate per dimension of the copula")
        width = points.shape[-1]
        dimension = getattr(self, "dimension", None)
        if dimension is not None and width != dimension:
            raise ValueError(f"{type(self).__name__} has dimension {dimension} but u has {width} coordinates")
        if not bool(np.all((points >= 0) & (points <= 1))):
            raise ValueError("u must lie in the unit hypercube [0, 1]^d")
        flat = points.reshape(-1, width)
        # Formulas are evaluated on the open interval, where logarithms are
        # finite. The copula is exactly zero when any coordinate is zero.
        # Positive subnormals have finite logarithms and must retain their value.
        interior = np.clip(flat, np.finfo(float).smallest_subnormal, 1.0 - np.finfo(float).eps / 2)
        values = np.where(np.any(flat <= 0, axis=1), 0.0, self._cdf(interior))
        return scalar_or_array(values.reshape(points.shape[:-1]))

    def _cdf(self, points: t.Any) -> t.Any:
        """Evaluate the copula at points in the open unit hypercube.

        Args:
            points: Array with one row per point and one column per dimension.

        Returns:
            Joint cumulative probabilities for points in the open unit hypercube.

        Raises:
            NotImplementedError: If the subclass does not provide a CDF.
        """
        raise NotImplementedError(f"{type(self).__name__} does not provide a CDF")

    def _pair_spec(self, i: int, j: int) -> PairSpec:
        """Describe the bivariate margin of the copula for variables i and j.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            PairSpec describing the bivariate margin of variables i and j.

        Raises:
            NotImplementedError: If the subclass does not provide pairwise dependence
                measures.
        """
        raise NotImplementedError(f"{type(self).__name__} does not provide pairwise dependence measures")

    def _pair_measure(self, measure: Measure, i: int, j: int) -> float:
        """Evaluate a dependence measure of one pair of variables.

        Args:
            measure: The measure to evaluate.
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            Value of the requested dependence measure for variables i and j.

        Raises:
            ValueError: If either index is outside the copula dimension or both indices are
                equal.
        """
        dimension = getattr(self, "dimension", None)
        for index in (i, j):
            if index < 0 or (dimension is not None and index >= dimension):
                raise ValueError(f"Variable index {index} is outside the copula's dimension")
        if i == j:
            raise ValueError("i and j must be different variables")
        return pair_measure(measure, self._pair_spec(i, j))

    def _pair_measure_matrix(self, measure: Measure) -> npt.NDArray[numpy.float64]:
        """Evaluate a dependence measure for every pair of variables.

        Args:
            measure: The measure to evaluate.

        Returns:
            Symmetric matrix of pairwise dependence measures.

        Raises:
            ValueError: If the copula dimension is unavailable.
        """
        dimension = getattr(self, "dimension", None)
        if dimension is None:
            raise ValueError(
                f"The dimension of this {type(self).__name__} is not set; pass dimension= when creating it"
            )
        result = numpy.eye(dimension)
        # Exchangeable copulas have one value for every pair.
        cache: dict[PairSpec, float] = {}
        for i in range(dimension):
            for j in range(i):
                spec = self._pair_spec(i, j)
                if spec not in cache:
                    cache[spec] = pair_measure(measure, spec)
                result[i, j] = result[j, i] = cache[spec]
        return result

    def kendall_tau(self, i: int = 0, j: int = 1) -> float:
        r"""Kendall's rank correlation :math:`\tau` between two of the copula's variables.

        Kendall's tau is the probability of concordance minus the probability
        of discordance of two independent draws. It depends only on the
        copula, and it is the usual basis for choosing copula parameters from
        data (see the ``from_kendall_tau`` constructors).

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            Kendall's tau, in :math:`[-1, 1]`.

        Notes:
            The underlying calculation raises NotImplementedError if the copula does not provide dependence measures.
        """
        return self._pair_measure("kendall_tau", i, j)

    def spearman_rho(self, i: int = 0, j: int = 1) -> float:
        r"""Spearman's rank correlation :math:`\rho_S` between two of the copula's variables.

        Spearman's rho is the linear correlation of the uniform margins,
        :math:`12 \int\!\!\int C(u, v)\,du\,dv - 3`. It has no closed form for
        most families, so it is evaluated by numerical integration.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            Spearman's rho, in :math:`[-1, 1]`.

        Notes:
            The underlying calculation raises NotImplementedError if the copula does not provide dependence measures.
        """
        return self._pair_measure("spearman_rho", i, j)

    def blomqvist_beta(self, i: int = 0, j: int = 1) -> float:
        r"""Blomqvist's medial correlation :math:`\beta` between two of the copula's variables.

        Blomqvist's beta is :math:`4\,C(\tfrac12, \tfrac12) - 1`, the
        correlation of the indicators that each variable is above its median.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            Blomqvist's beta, in :math:`[-1, 1]`.

        Notes:
            The underlying calculation raises NotImplementedError if the copula does not provide dependence measures.
        """
        return self._pair_measure("blomqvist_beta", i, j)

    def lower_tail_dependence(self, i: int = 0, j: int = 1) -> float:
        r"""Lower tail dependence coefficient :math:`\lambda_L` between two variables.

        :math:`\lambda_L = \lim_{q \to 0} P(U_j \le q \mid U_i \le q)`, the
        probability of one variable being extremely low given that the other
        is. Copulas without lower tail dependence return zero, however strong
        their dependence in the body of the distribution.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            The lower tail dependence coefficient, in :math:`[0, 1]`.

        Notes:
            The underlying calculation raises NotImplementedError if the copula does not provide dependence measures.
        """
        return self._pair_measure("lower_tail_dependence", i, j)

    def upper_tail_dependence(self, i: int = 0, j: int = 1) -> float:
        r"""Upper tail dependence coefficient :math:`\lambda_U` between two variables.

        :math:`\lambda_U = \lim_{q \to 1} P(U_j > q \mid U_i > q)`, the
        probability of one variable being extremely high given that the other
        is. Copulas without upper tail dependence return zero, however strong
        their dependence in the body of the distribution.

        Args:
            i: Index of the first variable.
            j: Index of the second variable.

        Returns:
            The upper tail dependence coefficient, in :math:`[0, 1]`.

        Notes:
            The underlying calculation raises NotImplementedError if the copula does not provide dependence measures.
        """
        return self._pair_measure("upper_tail_dependence", i, j)

    def kendall_tau_matrix(self) -> npt.NDArray[numpy.float64]:
        """Kendall's tau between every pair of the copula's variables.

        Returns:
            Symmetric matrix with ones on the diagonal.
        """
        return self._pair_measure_matrix("kendall_tau")

    def spearman_rho_matrix(self) -> npt.NDArray[numpy.float64]:
        """Spearman's rho between every pair of the copula's variables.

        Returns:
            Symmetric matrix with ones on the diagonal.
        """
        return self._pair_measure_matrix("spearman_rho")

    def blomqvist_beta_matrix(self) -> npt.NDArray[numpy.float64]:
        """Blomqvist's beta between every pair of the copula's variables.

        Returns:
            Symmetric matrix with ones on the diagonal.
        """
        return self._pair_measure_matrix("blomqvist_beta")

    def lower_tail_dependence_matrix(self) -> npt.NDArray[numpy.float64]:
        """Lower tail dependence coefficient between every pair of the copula's variables.

        Returns:
            Symmetric matrix with ones on the diagonal.
        """
        return self._pair_measure_matrix("lower_tail_dependence")

    def upper_tail_dependence_matrix(self) -> npt.NDArray[numpy.float64]:
        """Upper tail dependence coefficient between every pair of the copula's variables.

        Returns:
            Symmetric matrix with ones on the diagonal.
        """
        return self._pair_measure_matrix("upper_tail_dependence")

    def apply(self, variables: ProteusVariable[StochasticScalar] | list[StochasticScalar]) -> None:
        """Apply the copula's correlation structure to existing variables.

        This method modifies the input variables in-place to exhibit the
        correlation structure defined by this copula while preserving their
        marginal distributions. Simulations with tied values, such as years
        without a loss, are ranked in random order.

        Args:
            variables: Either a ProteusVariable containing VectorLike values or
                      a list of VectorLike instances.

        Raises:
            ValueError: If variables have inconsistent simulation counts, are already
                coupled to one another, or their number differs from the copula dimension.

        Notes:
            TypeError is raised for entries which are not StochasticScalar variables. Frequency-severity
            results must be summarised by simulation first, for example with their aggregate method.
            A rejected call leaves the variables unchanged and draws no random numbers.
        """
        variables_list = list(variables)
        # A copula built without a dimension takes it from the variables. One
        # with a dimension must not be silently changed: for MM1, Galambos and
        # Archimedean copulas that would sample a different model.
        dimension = getattr(self, "dimension", None)
        if dimension is not None and dimension != len(variables_list):
            raise ValueError(
                f"{type(self).__name__} has dimension {dimension} but was applied to {len(variables_list)} variables"
            )
        # Reject invalid variables before fixing the dimension or drawing samples.
        n_sims = _validate_marginals(variables_list)
        if dimension is None:
            self.dimension = len(variables_list)
        # Generate the copula samples
        copula_samples = [
            StochasticScalar(sample)
            for sample in self._generate_unnormalised(n_sims=n_sims, rng=_backend_rng(config.rng))
        ]
        if len(variables) != len(copula_samples):
            raise ValueError("Number of variables and copula samples do not match.")
        # Apply the copula to the variables
        apply_copula(variables_list, copula_samples)


def _require_scalars(values: list[StochasticScalar], description: str) -> None:
    """Require one value per simulation from every entry supplied to a copula.

    Args:
        values: Marginal variables or copula samples to check.
        description: Name of the entries used in the error message.

    Raises:
        TypeError: If an entry is not a StochasticScalar.
    """
    for i, value in enumerate(values):
        if not isinstance(value, StochasticScalar):  # pyright: ignore[reportUnnecessaryIsInstance]
            hint = (
                "; summarise its events by simulation first, for example with aggregate()"
                if isinstance(value, FreqSevSims)
                else ""
            )
            raise TypeError(f"{description} at position {i} is {type(value).__name__}, not StochasticScalar{hint}")


def _validate_marginals(variables: list[StochasticScalar]) -> int:
    """Check that a copula can reorder the variables, without changing them.

    Args:
        variables: Marginal variables in copula dimension order.

    Returns:
        The number of simulations shared by the variables.

    Raises:
        ValueError: If there are no variables, their simulation counts differ or
            any two are already coupled.
    """
    if not variables:
        raise ValueError("A copula must be applied to at least one variable")
    _require_scalars(variables, "Variable")
    n_sims = variables[0].n_sims
    if any(var.n_sims != n_sims for var in variables):
        raise ValueError("Variables must have the same number of simulations.")

    # Check independence in linear time.
    group_positions: dict[int, int] = {}
    for i, var in enumerate(variables):
        group_id = id(var.coupled_variable_group)
        if group_id in group_positions:
            previous = group_positions[group_id]
            raise ValueError(
                f"Cannot apply copula as the variables at positions {previous} and {i} are not independent"
            )
        group_positions[group_id] = i
    return n_sims


def _margin_order(values: npt.NDArray[t.Any]) -> npt.NDArray[t.Any]:
    """Order the simulations of a marginal variable, placing tied values at random.

    A copula says nothing about the order of tied simulations. Keeping their
    existing order would correlate the other margins with anything coupled to
    this variable that happens to be sorted, as imported tables often are.

    Args:
        values: Simulated values of the variable.

    Returns:
        Simulation positions in ascending order of value.
    """
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    # Variables without ties draw no random numbers.
    if bool(np.all(ordered[1:] > ordered[:-1])):
        return order
    keys = _draw_scenarios(_backend_rng(config.rng), "uniform", size=len(values), scenario_axis=0)
    shuffled = np.argsort(keys)
    return shuffled[np.argsort(values[shuffled], kind="stable")]


def apply_copula(
    variables: ProteusVariable[StochasticScalar] | list[StochasticScalar],
    copula_samples: ProteusVariable[StochasticScalar] | list[StochasticScalar],
) -> None:
    """Apply a reordering from a copula to a list of variables.

    Simulations with tied values in a variable are ranked in random order.
    Tied copula samples keep their existing order.

    Parameters:
        variables: List of StochasticScalar variables. Their coupling groups
            must be independent of one another.
        copula_samples: List of StochasticScalar samples from the copula.
            They may be coupled to one another, but none may share a coupling
            group with a variable being reordered.

    Raises:
        ValueError: If the number of dimensions or simulations differs, the
            marginal variables are coupled, or a copula sample is coupled to
            a marginal variable.

    Notes:
        TypeError is raised if a variable or copula sample is not a StochasticScalar.
    """
    if len(variables) != len(copula_samples):
        raise ValueError("Number of variables and copula samples do not match.")
    variables_list = list(variables)
    copula_list = list(copula_samples)
    if not variables_list:
        return

    n_sims = _validate_marginals(variables_list)
    _require_scalars(copula_list, "Copula sample")
    if any(sample.n_sims != n_sims for sample in copula_list):
        raise ValueError("Variables and copula samples must have the same number of simulations.")

    # The copula supplies the dependence ordering and must not depend on any
    # marginal that this operation might reorder. Copula samples may remain
    # coupled to *one another*, as they normally are for a generated copula.
    group_positions = {id(var.coupled_variable_group): i for i, var in enumerate(variables_list)}
    for i, sample in enumerate(copula_list):
        marginal_position = group_positions.get(id(sample.coupled_variable_group))
        if marginal_position is not None:
            raise ValueError(
                f"Copula sample at position {i} is coupled to marginal variable at position {marginal_position}"
            )

    if len(variables_list) == 1:
        return

    # Align the first variable's sorted observations to the first copula margin.
    # Keep ranks and permutations on the active array backend. Constructing a
    # NumPy stack here copies every GPU margin to the host (or raises on CuPy).
    first_order = _margin_order(variables_list[0].values)
    first_ranks = np.empty(n_sims, dtype=first_order.dtype)
    first_ranks[first_order] = np.arange(n_sims)
    # Samples of a very strong copula tie where they saturate, together in every
    # margin. A common order for those ties retains the tail dependence, which
    # random orders would destroy.
    copula_first_order = np.argsort(copula_list[0].values, kind="stable")
    sample_positions = copula_first_order[first_ranks]
    ranks = np.empty(n_sims, dtype=first_order.dtype)
    rank_values = np.arange(n_sims)

    # Process one margin at a time instead of allocating (dimension, n_sims)
    # matrices of ranks and sort indices. The first variable is unchanged.
    for var, sample in zip(variables_list[1:], copula_list[1:], strict=False):
        sample_order = np.argsort(sample.values, kind="stable")
        ranks[sample_order] = rank_values
        variable_order = _margin_order(var.values)
        re_ordering = variable_order[ranks[sample_positions]]
        for coupled in var.coupled_variable_group:
            coupled._reorder_sims(re_ordering)  # type: ignore[misc]

    # Merge coupling groups only after all permutations have been applied.
    first_group = variables_list[0].coupled_variable_group
    for var in variables_list[1:]:
        first_group.merge(var.coupled_variable_group)


_FamilyT = t.TypeVar("_FamilyT", bound="_SingleParameterCopula")


class _SingleParameterCopula(Copula):
    """Base class of copulas whose dependence is set by one parameter.

    Every pair of variables in such a copula has the same dependence, so a
    single rank correlation or tail dependence coefficient determines the
    copula. The ``from_*`` constructors find the parameter that produces a
    given value of a dependence measure.
    """

    _pair_family: t.ClassVar[str]
    _tail: t.ClassVar[t.Literal["lower", "upper"] | None] = None

    @classmethod
    @abstractmethod
    def _from_pair_parameter(cls: type[_FamilyT], parameter: float, dimension: int | None) -> _FamilyT:
        """Create the copula from its parameter.

        Args:
            parameter: Value of the copula's dependence parameter.
            dimension: Number of variables, where the copula has one.

        Returns:
            Copula of the subclass family with the requested parameter and dimension.
        """

    @classmethod
    def _from_measure(cls: type[_FamilyT], measure: Measure, value: float, dimension: int | None) -> _FamilyT:
        """Create the copula with a given value of a dependence measure.

        Args:
            measure: The dependence measure that is specified.
            value: Required value of the measure.
            dimension: Number of variables, where the copula has one.

        Returns:
            Copula whose bivariate margins attain the requested dependence measure.
        """
        return cls._from_pair_parameter(pair_parameter(measure, value, cls._pair_family), dimension)

    @classmethod
    def from_kendall_tau(cls: type[_FamilyT], tau: float, dimension: int | None = None) -> _FamilyT:
        r"""Create the copula in which every pair has the given Kendall's :math:`\tau`.

        Args:
            tau: Kendall's tau of every pair of variables.
            dimension: Number of variables.

        Returns:
            The copula with that rank correlation.

        Notes:
            The underlying calculation raises ValueError if the family cannot attain the value, for example a
            negative tau for a family with positive dependence only.
        """
        return cls._from_measure("kendall_tau", tau, dimension)

    @classmethod
    def from_spearman_rho(cls: type[_FamilyT], rho: float, dimension: int | None = None) -> _FamilyT:
        r"""Create the copula in which every pair has the given Spearman's :math:`\rho_S`.

        Args:
            rho: Spearman's rho of every pair of variables.
            dimension: Number of variables.

        Returns:
            The copula with that rank correlation.

        Notes:
            The underlying calculation raises ValueError if the family cannot attain the value.
        """
        return cls._from_measure("spearman_rho", rho, dimension)

    @classmethod
    def from_blomqvist_beta(cls: type[_FamilyT], beta: float, dimension: int | None = None) -> _FamilyT:
        r"""Create the copula in which every pair has the given Blomqvist's :math:`\beta`.

        Args:
            beta: Blomqvist's beta of every pair of variables.
            dimension: Number of variables.

        Returns:
            The copula with that medial correlation.

        Notes:
            The underlying calculation raises ValueError if the family cannot attain the value.
        """
        return cls._from_measure("blomqvist_beta", beta, dimension)

    @classmethod
    def from_tail_dependence(cls: type[_FamilyT], coefficient: float, dimension: int | None = None) -> _FamilyT:
        """Create the copula in which every pair has the given tail dependence coefficient.

        The coefficient is the lower tail dependence for a copula with lower
        tail dependence, and the upper tail dependence for a copula with upper
        tail dependence.

        Args:
            coefficient: Tail dependence coefficient of every pair of variables.
            dimension: Number of variables.

        Returns:
            The copula with that tail dependence.

        Raises:
            NotImplementedError: If the family has no tail dependence.

        Notes:
            The underlying parameter inversion may raise ValueError for unattainable coefficients.
        """
        if cls._tail is None:
            raise NotImplementedError(f"{cls.__name__} has no tail dependence to specify")
        return cls._from_measure(
            "lower_tail_dependence" if cls._tail == "lower" else "upper_tail_dependence", coefficient, dimension
        )
