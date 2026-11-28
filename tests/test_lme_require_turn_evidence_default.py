"""ingest.py's evidence-required gate defaults ON when the env var is unset."""

from __future__ import annotations

import importlib
import sys

import pytest

from archolith_bench.memory_qa.longmemeval.lib import ingest as _ingest

MODULE = "archolith_bench.memory_qa.longmemeval.lib.ingest"


def _load_module(monkeypatch: pytest.MonkeyPatch):
    """Re-execute ingest.py under the test's env (the flag is read at import); undone at teardown."""
    pkg = importlib.import_module("archolith_bench.memory_qa.longmemeval.lib")
    monkeypatch.delitem(sys.modules, MODULE)
    monkeypatch.setattr(pkg, "ingest", _ingest)
    return importlib.import_module(MODULE)


def test_require_turn_evidence_defaults_on_when_unset(monkeypatch) -> None:
    monkeypatch.delenv("LME_REQUIRE_TURN_EVIDENCE", raising=False)
    module = _load_module(monkeypatch)
    assert module.REQUIRE_TURN_EVIDENCE is True


def test_require_turn_evidence_off_when_env_zero(monkeypatch) -> None:
    monkeypatch.setenv("LME_REQUIRE_TURN_EVIDENCE", "0")
    module = _load_module(monkeypatch)
    assert module.REQUIRE_TURN_EVIDENCE is False


def test_require_turn_evidence_on_when_env_one(monkeypatch) -> None:
    monkeypatch.setenv("LME_REQUIRE_TURN_EVIDENCE", "1")
    module = _load_module(monkeypatch)
    assert module.REQUIRE_TURN_EVIDENCE is True
