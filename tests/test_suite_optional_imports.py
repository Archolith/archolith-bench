"""The filter and audit suites import without their optional sibling packages (#35)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


def _reload_without(monkeypatch, module: str, *blocked: str):
    for name in blocked:
        monkeypatch.setitem(sys.modules, name, None)  # makes `import name` raise ImportError
    monkeypatch.delitem(sys.modules, module, raising=False)
    return importlib.import_module(module)


def test_filter_suite_imports_and_refuses_clearly_without_archolith_filter(monkeypatch, tmp_path: Path) -> None:
    mod = _reload_without(monkeypatch, "archolith_bench.context_proxy.filter", "archolith_filter")
    with pytest.raises(ImportError, match="archolith-filter"):
        mod.run_filter_suite(corpora_dir=tmp_path, output_dir=tmp_path)
    with pytest.raises(ImportError, match="archolith-filter"):
        mod.apply_filter_to_history([])


def test_audit_suite_imports_and_refuses_clearly_without_archolith_mcp_audit(monkeypatch, tmp_path: Path) -> None:
    mod = _reload_without(
        monkeypatch, "archolith_bench.context_proxy.audit", "archolith_mcp_audit", "archolith_mcp_audit.comparator"
    )
    with pytest.raises(ImportError, match="archolith-audit"):
        mod.run_audit_comparison(tmp_path / "before.json", tmp_path / "after.json", output_dir=tmp_path)
