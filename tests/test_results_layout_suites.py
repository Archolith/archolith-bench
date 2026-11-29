"""Results layout rule 6 for the suites and harness: fresh run dirs, explicit --run-id for resume."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from archolith_bench import cli
from archolith_bench.core.report import _run_dir_files, write_benchmarks_md
from tests.doubles import install_canned_send

REPO = Path(__file__).resolve().parents[1]
# A non-Menhir adapter: Menhir adapters have no offline mode, so the layout rules are driven
# through the longbench-v2 proxy A/B with its bundled fixture.
LME = ["harness", "longbench-v2", "--offline-fixture", str(REPO / "fixtures" / "longbench_v2_sample.json")]


def _runs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def test_filter_default_writes_a_fresh_run_dir_each_time(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        cli.main(["filter", "--corpora", str(REPO / "corpora"), "--format", "json"])
    runs = _runs(tmp_path / "results" / "context_proxy" / "filter")
    assert len(runs) == 2
    assert all((run / "filter_results.json").is_file() for run in runs)
    assert not (tmp_path / "results" / "filter_results.json").exists()


def test_harness_default_lands_under_the_adapters_area(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    install_canned_send(monkeypatch)
    cli.main([*LME, "--format", "json"])
    (run,) = _runs(tmp_path / "results" / "external" / "longbench_v2")
    assert json.loads((run / "harness_longbench-v2.json").read_text(encoding="utf-8"))["arms"]


def test_harness_explicit_out_creates_no_run_dir(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    install_canned_send(monkeypatch)
    cli.main([*LME, "--format", "json", "--out", str(tmp_path / "mine.json")])
    assert (tmp_path / "mine.json").is_file()
    assert not (tmp_path / "results").exists()


def test_resume_without_run_id_refuses_and_names_the_newest_run(tmp_path: Path, monkeypatch, capsys) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    install_canned_send(monkeypatch)
    cli.main([*LME, "--run-id", "first"])
    with pytest.raises(SystemExit) as exc:
        cli.main([*LME, "--resume"])
    assert exc.value.code == 2
    assert "--run-id first" in capsys.readouterr().err
    assert _runs(tmp_path / "results" / "external" / "longbench_v2") == [
        tmp_path / "results" / "external" / "longbench_v2" / "first"]


def test_run_id_is_reused_only_with_resume(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    install_canned_send(monkeypatch)
    run = tmp_path / "results" / "external" / "longbench_v2" / "r1"
    with pytest.raises(SystemExit) as exc:
        cli.main([*LME, "--resume", "--run-id", "r1"])
    assert exc.value.code == 2 and not run.exists()
    cli.main([*LME, "--run-id", "r1"])
    with pytest.raises(SystemExit) as exc:
        cli.main([*LME, "--run-id", "r1"])
    assert exc.value.code == 2
    cli.main([*LME, "--resume", "--run-id", "r1"])
    assert run.is_dir()


@pytest.mark.parametrize("run_id", ["../escape", "a/b", ".hidden", ""])
def test_run_id_must_be_a_plain_name(tmp_path: Path, monkeypatch, run_id: str) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main([*LME, "--run-id", run_id])
    assert exc.value.code == 2
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("suite", ["proxy", "stack", "filter", "audit"])
def test_context_proxy_suites_resolve_under_their_suite(tmp_path: Path, monkeypatch, suite: str) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(output_dir=None, run_id=None, resume=False)
    path = cli._resolve_output_dir(args, "context_proxy", suite)
    assert path.parent == Path("results") / "context_proxy" / suite and path.is_dir()
    assert cli._resolve_output_dir(args, "context_proxy", suite) == path


def test_report_prefers_the_newest_run_dir_and_falls_back_to_flat(tmp_path: Path) -> None:
    flat = tmp_path / "filter_results.json"
    flat.write_text("{}", encoding="utf-8")
    assert _run_dir_files(tmp_path, ("filter",), "filter_results.json")["filter_results.json"] == flat
    for run_id in ("20261129T000000Z-aaaaaa", "20261129T000001Z-bbbbbb"):
        (tmp_path / "context_proxy" / "filter" / run_id).mkdir(parents=True)
        (tmp_path / "context_proxy" / "filter" / run_id / "filter_results.json").write_text("{}", encoding="utf-8")
    newest = _run_dir_files(tmp_path, ("filter",), "filter_results.json")["filter_results.json"]
    assert newest.parent.name == "20261129T000001Z-bbbbbb"


def test_report_renders_from_run_dirs_only(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    cli.main(["filter", "--corpora", str(REPO / "corpora"), "--format", "json"])
    out = tmp_path / "BENCHMARKS.md"
    write_benchmarks_md(tmp_path / "results", out)
    assert "## Filter Suite" in out.read_text(encoding="utf-8")
