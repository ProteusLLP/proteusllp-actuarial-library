"""Tests for CPU reference cache generation and strict GPU consumption."""

import json

import pytest

from tests import _reference_cache as cache


def test_reference_cache_round_trip(tmp_path, monkeypatch):
    path = tmp_path / "references.json"
    monkeypatch.setattr(cache, "_PATH", path)
    monkeypatch.setattr(cache, "_VALUES", {})
    monkeypatch.setattr(cache, "_WRITE", True)
    assert cache.reference_value("scalar", (1.0,), lambda: 2.0) == 2.0
    assert cache.reference_value("array", (2,), lambda: [1.0, 2.0]) == [1.0, 2.0]
    cache._save()
    monkeypatch.setattr(cache, "_VALUES", json.loads(path.read_text(encoding="utf-8")))
    monkeypatch.setattr(cache, "_WRITE", False)

    def fail():
        pytest.fail("The CPU reference must not be recalculated on the GPU")

    assert cache.reference_value("scalar", (1.0,), fail) == 2.0
    assert cache.reference_value("array", (2,), fail) == [1.0, 2.0]
    with pytest.raises(AssertionError, match="Missing CPU reference"):
        cache.reference_value("missing", (), fail)


def test_reference_cache_is_optional(monkeypatch):
    monkeypatch.setattr(cache, "_PATH", None)
    assert cache.reference_value("scalar", (), lambda: 3.0) == 3.0
