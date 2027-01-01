"""Tests for frequency-severity coupling with copulas.

Integration tests combining frequency-severity modeling with copula-based
dependency structures for complex actuarial risk modeling scenarios.
"""

import numpy as np
import scipy

from pal import config
from pal._maths import create_random_generator
from pal.contracts import XoL
from pal.copulas import GumbelCopula, apply_copula
from pal.distributions import GPD, Poisson
from pal.frequency_severity import FreqSevSims, FrequencySeverityModel
from pal.variables import StochasticScalar
from tests._assertions import allclose, array_equal, host_values


def test_fs_reordering():
    x = FreqSevSims([0, 0, 1, 2, 4, 5], [10, 21, 30, 40, 50, 60], 6)
    y = FreqSevSims([0, 1, 1, 3, 5], [12, 22, 32, 42, 52], 6)
    a = x.aggregate()  # a is [31,30,40,0,50,60]
    b = y.aggregate()  # b is [12,54,0,42,0,52]
    copula_samples = [
        StochasticScalar([0, 2, 1, 5, 4, 3]),
        StochasticScalar([1, 0, 3, 2, 5, 4]),
    ]
    apply_copula([a, b], copula_samples)
    assert array_equal(a.values, [31, 30, 40, 0, 50, 60])
    assert array_equal(b.values, [0, 42, 52, 0, 54, 12])
    # expected_x
    expected_x = FreqSevSims([0, 0, 1, 2, 4, 5], [10, 21, 30, 40, 50, 60], 6)
    # expected_y
    expected_y = FreqSevSims([5, 4, 4, 1, 2], [12, 22, 32, 42, 52], 6)

    assert (expected_x.sim_index == x.sim_index).all()
    assert (expected_x.values == x.values).all()
    assert (expected_y.sim_index == y.sim_index).all()
    assert (expected_y.values == y.values).all()


def test_fs_reordering2():
    """Tests that other variables attached to FreqSevSims are correctly reordered."""
    x = FreqSevSims([0, 0, 1, 2, 4, 5], [10, 21, 30, 40, 50, 60], 6)
    y = FreqSevSims([0, 1, 1, 3, 5], [12, 22, 32, 42, 52], 6)
    x1 = x * 2
    y1 = y * 3
    a = x1.aggregate()  # a is [31,30,40,0,50,60]*2
    b = y1.aggregate()  # b is [12,54,0,42,0,52]*3
    copula_samples = [
        StochasticScalar([0, 2, 1, 5, 4, 3]),
        StochasticScalar([1, 0, 3, 2, 5, 4]),
    ]
    apply_copula([a, b], copula_samples)
    assert array_equal(a.values, [62, 60, 80, 0, 100, 120])
    assert array_equal(b.values, [0, 126, 156, 0, 162, 36])
    # expected_x
    expected_x = FreqSevSims([0, 0, 1, 2, 4, 5], [10, 21, 30, 40, 50, 60], 6)
    # expected_y
    expected_y = FreqSevSims([5, 4, 4, 1, 2], [12, 22, 32, 42, 52], 6)

    assert (expected_x.sim_index == x.sim_index).all()
    assert (expected_x.values == x.values).all()
    assert (expected_y.sim_index == y.sim_index).all()
    assert (expected_y.values == y.values).all()

    # aggregate x
    x_agg = x.aggregate()
    y_agg = y.aggregate()
    expected_x_agg = StochasticScalar([31, 30, 40, 0, 50, 60])
    expected_y_agg = StochasticScalar([0, 42, 52, 0, 54, 12])
    assert (x_agg == expected_x_agg).values.all()
    assert (y_agg == expected_y_agg).values.all()


def test_reordering_keeps_event_indices_shared_and_aligned():
    """Layer recoveries share their claims' event index before and after reordering."""
    n_sims = 6
    claims = FreqSevSims([0, 1, 1, 3, 5], [12.0, 22.0, 32.0, 42.0, 52.0], n_sims)
    # The same events held in a separate array must still be reordered once, not skipped.
    separate = FreqSevSims([0, 1, 1, 3, 5], [1.0, 2.0, 3.0, 4.0, 5.0], n_sims)
    layers = [XoL(f"Layer {i}", limit=10, excess=10.0 * i, premium=1).apply(claims).recoveries for i in range(1, 4)]
    combined = claims + separate
    total = claims.aggregate()
    assert all(layer.sim_index is claims.sim_index for layer in layers)
    assert separate.sim_index is not claims.sim_index

    first = StochasticScalar([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    copula_samples = [StochasticScalar([0, 2, 1, 5, 4, 3]), StochasticScalar([1, 0, 3, 2, 5, 4])]
    apply_copula([first, total], copula_samples)

    assert all(layer.sim_index is claims.sim_index for layer in layers)
    for item in (claims, separate, combined, *layers):
        assert array_equal(item.sim_index, claims.sim_index)
    # Every claim keeps its value and moves with its simulation.
    assert not array_equal(claims.sim_index, [0, 1, 1, 3, 5])
    assert array_equal(claims.values, [12.0, 22.0, 32.0, 42.0, 52.0])
    assert array_equal(claims.aggregate().values, total.values)
    recovered = sum(layer.aggregate().values for layer in layers)
    expected = np.clip(host_values(claims.values) - 10.0, 0, 30)
    assert allclose(recovered, np.bincount(host_values(claims.sim_index), weights=expected, minlength=n_sims))


def test_fs_reordering3():
    """Tests that other variables attached to FreqSevSims are correctly reordered."""
    config.rng = create_random_generator(123456)

    x = FrequencySeverityModel(Poisson(mean=2), GPD(shape=0.33, scale=100000, loc=0)).generate()
    y = FrequencySeverityModel(Poisson(mean=2), GPD(shape=0.33, scale=100000, loc=0)).generate()
    x1 = x * 2
    y1 = y * 3
    a = x1.aggregate()
    b = y1.aggregate()
    GumbelCopula(1.5, 2).apply([a, b])
    # check the copula has been applied correctly
    calculated_tau = scipy.stats.kendalltau(host_values(a), host_values(b)).statistic
    assert np.isclose(calculated_tau, 1 - 1 / 1.5, atol=1e-2)
    # check that when x and y are re_calculated and reaggregated, they give
    # the same result
    re_calculated_a = (x * 2).aggregate()
    re_calculated_b = (y * 3).aggregate()
    assert allclose(re_calculated_a.values, a.values, atol=1e-10)
    assert allclose(re_calculated_b.values, b.values, atol=1e-10)


def test_freqsevsims_membership_in_coupling_group() -> None:
    """Test that FreqSevSims can be checked for coupling group membership."""
    sim_index = np.array([1, 2, 2, 3, 4], dtype=int)
    fs = FreqSevSims(
        sim_index=sim_index,
        values=np.array([500.0, 700.0, 600.0, 800.0, 550.0]),
        n_sims=5,
    )

    # Should be able to check membership
    assert fs in fs.coupled_variable_group


def test_coupled_variables():
    """Test that coupled variables use identity comparison correctly."""
    x = FreqSevSims([0, 0, 1, 2, 4], [10, 21, 30, 40, 50], 6)
    y = FreqSevSims([0, 0, 1, 2, 4], [12, 22, 32, 42, 52], 6)

    # Performing an operation should merge coupling groups
    z = x + y

    # All should be in the same coupling group now
    assert x.coupled_variable_group is y.coupled_variable_group
    assert y.coupled_variable_group is z.coupled_variable_group

    # The internal dictionary in the coupling group should contain all three
    assert len(x.coupled_variable_group) == 3

    assert x in x.coupled_variable_group
    assert y in x.coupled_variable_group
    assert z in x.coupled_variable_group

    z2 = z + x
    assert x.coupled_variable_group is z2.coupled_variable_group
    assert len(x.coupled_variable_group) == 4

    y2 = FreqSevSims([0, 0, 1, 2, 4], [12, 22, 32, 42, 52], 6)

    assert y2.coupled_variable_group is not y.coupled_variable_group
    z3 = x + y2
    assert z3 in x.coupled_variable_group
