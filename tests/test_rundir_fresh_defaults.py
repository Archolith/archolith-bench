"""rundir `subdir` + CLI, and the industry suite's fresh-run-dir default (layout rule 6)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from archolith_bench.core.rundir import new_run_dir
from archolith_bench.gates.industry import run_industry_suite


def test_new_run_dir_subdir(tmp_path: Path) -> None:
    a = new_run_dir("memory_qa", "longmemeval", root=tmp_path, subdir="analysis/entropy")
    b = new_run_dir("memory_qa", "longmemeval", root=tmp_path, subdir="analysis/entropy")
    assert a != b and a.is_dir() and b.is_dir()
    assert a.parent == tmp_path / "memory_qa" / "longmemeval" / "analysis" / "entropy"


def test_new_run_dir_without_subdir_unchanged(tmp_path: Path) -> None:
    p = new_run_dir("memory_qa", "longmemeval", root=tmp_path)
    assert p.parent == tmp_path / "memory_qa" / "longmemeval"


def test_new_run_dir_still_rejects_unknown_pair(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        new_run_dir("nope", "nothing", root=tmp_path, subdir="x")


def test_rundir_cli_creates_and_prints(tmp_path: Path) -> None:
    out = subprocess.run(
        [sys.executable, "-m", "archolith_bench.core.rundir", "gates", "industry",
         "--subdir", "x", "--root", str(tmp_path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    created = Path(out)
    assert created.is_dir()
    assert created.parent == tmp_path / "gates" / "industry" / "x"


def test_industry_default_is_fresh_run_dir_each_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    run_industry_suite(launch_only=True)
    run_industry_suite(launch_only=True)
    runs = [p for p in (tmp_path / "results" / "gates" / "industry").iterdir() if p.is_dir()]
    assert len(runs) == 2
    for r in runs:
        assert (r / "industry_benchmarks.json").is_file()
        assert (r / "industry_benchmarks.md").is_file()


def test_industry_explicit_dir_is_honoured(tmp_path: Path) -> None:
    run_industry_suite(tmp_path / "given", launch_only=True)
    assert (tmp_path / "given" / "industry_benchmarks.json").is_file()
