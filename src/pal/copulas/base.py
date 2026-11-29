"""Copula base class and the helper that applies a copula to stochastic variables."""

from __future__ import annotations

import typing as t
from abc import ABC, abstractmethod

import numpy.typing as npt

from .. import ProteusVariable, StochasticScalar
from .._maths import xp as np
from ..config import config
from ..couplings import couple_stochastic_results
from ..qmc import RandomizedQMCGenerator  # noqa: F401  (forward reference in RandomGenerator)
from ..types import RandomGenerator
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

    def apply(self, variables: ProteusVariable[StochasticScalar] | list[StochasticScalar]) -> None:
        """Apply the copula's correlation structure to existing variables.

        This method modifies the input variables in-place to exhibit the
        correlation structure defined by this copula while preserving their
        marginal distributions.

        Args:
            variables: Either a ProteusVariable containing VectorLike values or
                      a list of VectorLike instances.

        Raises:
            TypeError: If list contains non-StochasticScalar values.
            ValueError: If variables have inconsistent simulation counts, or
                their number differs from the copula's dimension.
        """
        variables_list = list(variables)
        # A copula built without a dimension takes it from the variables. One
        # with a dimension must not be silently changed: for MM1, Galambos and
        # Archimedean copulas that would sample a different model.
        dimension = getattr(self, "dimension", None)
        if dimension is None:
            self.dimension = len(variables_list)
        elif dimension != len(variables_list):
            raise ValueError(
                f"{type(self).__name__} has dimension {dimension} but was applied to {len(variables_list)} variables"
            )
        # Generate the copula samples
        # Check that n_sims is available
        n_sims = variables_list[0].n_sims
        copula_samples = [
            StochasticScalar(sample)
            for sample in self._generate_unnormalised(n_sims=n_sims, rng=_backend_rng(config.rng))
        ]
        if len(variables) != len(copula_samples):
            raise ValueError("Number of variables and copula samples do not match.")
        # Apply the copula to the variables
        apply_copula(variables_list, copula_samples)


def apply_copula(
    variables: ProteusVariable[StochasticScalar] | list[StochasticScalar],
    copula_samples: ProteusVariable[StochasticScalar] | list[StochasticScalar],
) -> None:
    """Apply a reordering from a copula to a list of variables.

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
    """
    if len(variables) != len(copula_samples):
        raise ValueError("Number of variables and copula samples do not match.")
    variables_list = list(variables)
    copula_list = list(copula_samples)
    if not variables_list:
        return

    n_sims = variables_list[0].n_sims
    if any(var.n_sims != n_sims for var in variables_list) or any(sample.n_sims != n_sims for sample in copula_list):
        raise ValueError("Variables and copula samples must have the same number of simulations.")

    # Check independence in linear time, before mutating coupled variables.
    group_positions: dict[int, int] = {}
    for i, var in enumerate(variables_list):
        group_id = id(var.coupled_variable_group)
        if group_id in group_positions:
            previous = group_positions[group_id]
            raise ValueError(
                f"Cannot apply copula as the variables at positions {previous} and {i} are not independent"
            )
        group_positions[group_id] = i

    # The copula supplies the dependence ordering and must not depend on any
    # marginal that this operation might reorder. Copula samples may remain
    # coupled to *one another*, as they normally are for a generated copula.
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
    first_order = np.argsort(variables_list[0].values, kind="stable")
    first_ranks = np.empty(n_sims, dtype=first_order.dtype)
    first_ranks[first_order] = np.arange(n_sims)
    copula_first_order = np.argsort(copula_list[0].values, kind="stable")
    sample_positions = copula_first_order[first_ranks]
    ranks = np.empty(n_sims, dtype=first_order.dtype)
    rank_values = np.arange(n_sims)

    # Process one margin at a time instead of allocating (dimension, n_sims)
    # matrices of ranks and sort indices. The first variable is unchanged.
    for var, sample in zip(variables_list[1:], copula_list[1:], strict=False):
        sample_order = np.argsort(sample.values, kind="stable")
        ranks[sample_order] = rank_values
        variable_order = np.argsort(var.values, kind="stable")
        re_ordering = variable_order[ranks[sample_positions]]
        for coupled in var.coupled_variable_group:
            coupled._reorder_sims(re_ordering)  # type: ignore[misc]

    # Merge coupling groups only after all permutations have been applied.
    first_group = variables_list[0].coupled_variable_group
    for var in variables_list[1:]:
        first_group.merge(var.coupled_variable_group)
