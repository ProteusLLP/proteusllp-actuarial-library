"""Logical reductions release discarded simulation arrays without cyclic GC."""

import gc
import weakref

import numpy as np
import pytest

from pal import ProteusVariable, StochasticScalar
from pal._maths import asnumpy


@pytest.fixture
def no_cyclic_collection():
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.collect()
        if enabled:
            gc.enable()


@pytest.mark.parametrize("method", ["any", "all"])
@pytest.mark.parametrize("shape", ["single", "multiple", "nested"])
def test_discarded_logical_results_do_not_retain_arrays(method, shape, no_cyclic_collection):
    count = 1 if shape == "single" else 4
    values = [((np.arange(128) + k) % (k + 2) != 0) for k in range(count)]
    sources = [StochasticScalar(value) for value in values]
    entries = {str(k): source for k, source in enumerate(sources)}
    if shape == "nested":
        entries = {key: ProteusVariable("inner", {"value": source}) for key, source in entries.items()}
    variable = ProteusVariable("outer", entries)
    operation = any if method == "any" else all
    expected = [operation(bool(value[i]) for value in values) for i in range(128)]
    references = []

    def evaluate():
        result = getattr(variable, method)()
        leaf = result.values["value"] if shape == "nested" else result
        np.testing.assert_array_equal(asnumpy(leaf.values), expected)
        references.append(weakref.ref(leaf))

    for _ in range(16):
        evaluate()

    assert all(reference() is None for reference in references)
    assert len(sources[0].coupled_variable_group) == count


@pytest.mark.parametrize("method", ["any", "all"])
def test_failed_nested_reduction_releases_completed_leaves(method, monkeypatch, no_cyclic_collection):
    first = ProteusVariable("inner", {"good": StochasticScalar([True] * 8), "bad": StochasticScalar([True] * 8)})
    second = ProteusVariable("inner", {"good": StochasticScalar([False] * 8), "bad": "unsupported"})
    variable = ProteusVariable("outer", {"first": first, "second": second})
    sources = [first.values["good"], first.values["bad"], second.values["good"]]
    groups = [source.coupled_variable_group for source in sources]
    references = []
    original_init = StochasticScalar.__init__

    def track_creation(self, values):
        original_init(self, values)
        references.append(weakref.ref(self))

    def attempt():
        try:
            getattr(variable, method)()
        except TypeError:
            return
        raise AssertionError("Expected a nonnumeric nested leaf to fail")

    with monkeypatch.context() as patcher:
        patcher.setattr(StochasticScalar, "__init__", track_creation)
        attempt()

    assert len(references) == 1
    assert references[0]() is None
    assert all(source.coupled_variable_group is group for source, group in zip(sources, groups, strict=True))
