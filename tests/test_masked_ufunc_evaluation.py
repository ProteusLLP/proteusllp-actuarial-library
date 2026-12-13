"""Masked NumPy evaluation suppresses excluded errors and preserves outputs."""

import warnings

import numpy as np
import pytest

from pal import FreqSevSims, StochasticScalar
from pal._maths import xp
from tests._assertions import assert_allclose, assert_array_equal

_CASES = [
    ("sqrt", [-1.0, 4.0], None, [99.0, 2.0]),
    ("log", [0.0, np.e], None, [99.0, 1.0]),
    ("divide", [1.0, 8.0], [0.0, 2.0], [99.0, 4.0]),
    ("reciprocal", [0.0, 4.0], None, [99.0, 0.25]),
    ("power", [-1.0, 4.0], [0.5, 0.5], [99.0, 2.0]),
    ("exp", [1000.0, 0.0], None, [99.0, 1.0]),
]


def _expanded(kind: str, values: list[float]) -> list[float]:
    return [values[0], values[1], values[1]] if kind == "events" else values


def _variable(kind: str, values: list[float]) -> StochasticScalar | FreqSevSims:
    return FreqSevSims([0, 1, 1], _expanded(kind, values), 2) if kind == "events" else StochasticScalar(values)


@pytest.mark.skipif(xp is not np, reason="NumPy floating-point exception controls are CPU-specific")
@pytest.mark.parametrize("kind", ["scalar", "events"])
@pytest.mark.parametrize("raw_out", [False, True])
@pytest.mark.parametrize("operation,values,extra,expected", _CASES)
def test_excluded_domain_errors_do_not_raise(kind, raw_out, operation, values, extra, expected) -> None:
    """NumPy executes selected inputs only, for both raw and PAL destinations."""
    source = _variable(kind, values)
    destination = np.full(len(source.values), 99.0) if raw_out else _variable(kind, [99.0, 99.0])
    mask = StochasticScalar([False, True])
    arguments = () if extra is None else (xp.asarray(_expanded(kind, extra)),)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        returned = getattr(np, operation)(source, *arguments, where=mask, out=destination)
    assert returned is destination
    assert_allclose(destination, _expanded(kind, expected), rtol=1e-14, atol=0)
    if not raw_out:
        assert destination.coupled_variable_group is source.coupled_variable_group is mask.coupled_variable_group


@pytest.mark.parametrize("kind", ["scalar", "events"])
@pytest.mark.parametrize("operation,values,extra,expected", _CASES)
def test_masked_outputs_and_coupling_on_each_backend(kind, operation, values, extra, expected) -> None:
    """Device and host paths retain masked values, output identity and ancestry."""
    source = _variable(kind, values)
    destination = _variable(kind, [99.0, 99.0])
    mask = StochasticScalar([False, True])
    arguments = () if extra is None else (xp.asarray(_expanded(kind, extra)),)
    # Device execution has its own floating-point controls; check output semantics here.
    with np.errstate(all="ignore"):
        returned = getattr(np, operation)(source, *arguments, where=mask, out=destination)
    assert returned is destination
    assert_allclose(destination.values, _expanded(kind, expected), rtol=1e-14, atol=0)
    assert isinstance(destination.values, xp.ndarray)
    assert destination.coupled_variable_group is source.coupled_variable_group is mask.coupled_variable_group


@pytest.mark.skipif(xp is not np, reason="NumPy floating-point exception controls are CPU-specific")
@pytest.mark.parametrize("kind", ["scalar", "events"])
def test_selected_domain_error_keeps_destination_and_groups_unchanged(kind: str) -> None:
    """A real selected error still raises before writes or group changes."""
    source = _variable(kind, [-1.0, 4.0])
    destination = _variable(kind, [99.0, 99.0])
    mask = StochasticScalar([True, False])
    groups = tuple(value.coupled_variable_group for value in (source, destination, mask))
    with np.errstate(all="raise"), pytest.raises(FloatingPointError):
        np.sqrt(source, where=mask, out=destination)
    assert_array_equal(destination.values, _expanded(kind, [99.0, 99.0]))
    assert all(
        value.coupled_variable_group is group for value, group in zip((source, destination, mask), groups, strict=True)
    )


@pytest.mark.parametrize("kind", ["scalar", "events"])
def test_all_false_scalar_mask_preserves_every_output(kind: str) -> None:
    """A broadcast false mask keeps all destination values on either backend."""
    source = _variable(kind, [-1.0, -4.0])
    destination = _variable(kind, [99.0, 99.0])
    with np.errstate(all="raise" if xp is np else "ignore"):
        returned = np.sqrt(source, where=False, out=destination)
    assert returned is destination
    assert_array_equal(destination.values, _expanded(kind, [99.0, 99.0]))


@pytest.mark.parametrize("kind", ["scalar", "events"])
def test_multiple_outputs_respect_excluded_zero_division(kind: str) -> None:
    """Both divmod outputs preserve masked entries and one coupling group."""
    source = _variable(kind, [1.0, 7.0])
    denominator = xp.asarray(_expanded(kind, [0.0, 2.0]))
    quotient, remainder = _variable(kind, [99.0, 99.0]), _variable(kind, [99.0, 99.0])
    mask = StochasticScalar([False, True])
    with np.errstate(all="raise" if xp is np else "ignore"):
        returned = np.divmod(source, denominator, where=mask, out=(quotient, remainder))
    assert returned[0] is quotient and returned[1] is remainder
    assert_array_equal(quotient.values, _expanded(kind, [99.0, 3.0]))
    assert_array_equal(remainder.values, _expanded(kind, [99.0, 1.0]))
    assert source.coupled_variable_group is quotient.coupled_variable_group is remainder.coupled_variable_group
