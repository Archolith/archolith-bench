"""Served-Menhir provenance: helper sources, CLI wiring, and the CI orchestrator record."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import pytest

from archolith_bench import cli as cli_module
from archolith_bench.core.evidence import served_menhir_commit_label, served_menhir_provenance
from archolith_bench.memory_qa.longmemeval.ci import orchestrator
from tests.doubles import StubPhase3Client

URL = "http://127.0.0.1:18090"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=str(root), text=True, capture_output=True, check=True,
    ).stdout.strip()


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "menhir"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "a.txt").write_text("x", encoding="utf-8")
    _git(root, "add", "a.txt")
    _git(root, "commit", "-q", "-m", "init")
    return root


def test_checkout_source_full_sha_clean(repo: Path) -> None:
    prov = served_menhir_provenance(menhir_url=URL, menhir_root=repo, launched_from_root=True)
    assert prov["source"] == "checkout"
    assert prov["commit"] == _git(repo, "rev-parse", "HEAD")
    assert len(prov["commit"]) == 40
    assert prov["dirty"] is False
    assert prov["url"] == URL
    assert prov["root"] == str(repo)


def test_asserted_root_when_not_launched(repo: Path) -> None:
    prov = served_menhir_provenance(menhir_url=URL, menhir_root=repo)
    assert prov["source"] == "asserted-root"
    assert served_menhir_commit_label(prov) == prov["commit"] + " (asserted)"


def test_unknown_without_root() -> None:
    prov = served_menhir_provenance(menhir_url=URL, launched_from_root=True)
    assert prov == {"commit": "unknown", "dirty": None, "root": None, "url": URL, "source": "unknown"}
    assert served_menhir_commit_label(prov) == "unknown"


def test_dirty_detection_and_label(repo: Path) -> None:
    (repo / "a.txt").write_text("changed", encoding="utf-8")
    prov = served_menhir_provenance(menhir_url=URL, menhir_root=repo, launched_from_root=True)
    assert prov["dirty"] is True
    assert served_menhir_commit_label(prov) == prov["commit"] + "+dirty"


def test_non_git_root_is_unknown_commit(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    prov = served_menhir_provenance(menhir_url=URL, menhir_root=plain)
    assert prov["commit"] == "unknown"
    assert prov["dirty"] is None
    assert served_menhir_commit_label(prov) == "unknown"


def test_non_git_export_inside_another_repo_is_unknown(repo: Path) -> None:
    # A git-archive export sitting inside some other checkout must not inherit its commit.
    export = repo / "pin-export"
    export.mkdir()
    prov = served_menhir_provenance(menhir_url=URL, menhir_root=export, launched_from_root=True)
    assert prov["commit"] == "unknown"
    assert prov["dirty"] is None


def test_memory_harness_writes_provenance(monkeypatch, tmp_path: Path, repo: Path, capsys) -> None:
    class FakeHttpMenhirClient:
        def __init__(self, url, **kwargs):  # noqa: ANN001, ANN003
            pass

        def close(self) -> None:
            pass

    class MockABResult:
        model = "test"
        arms: dict = {}
        deltas: dict = {}

    def write_evidence(ab, out_path, output_format="markdown"):  # noqa: ANN001
        Path(out_path).write_text(json.dumps({"benchmark_id": "x"}), encoding="utf-8")

    published: dict = {}
    monkeypatch.setattr("archolith_bench.harness.HttpMenhirClient", FakeHttpMenhirClient)
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    monkeypatch.setattr("archolith_bench.harness.run_memory_ab", lambda *a, **kw: MockABResult())
    monkeypatch.setattr("archolith_bench.harness.write_harness_evidence", write_evidence)
    monkeypatch.setattr("archolith_bench.harness.ab_result_to_dict", lambda *a, **kw: {})
    monkeypatch.setattr(cli_module, "_publish_cli_evidence", lambda *a, **kw: published.update(kw))

    def args_for(root: Path | None, out: Path) -> argparse.Namespace:
        return argparse.Namespace(
            benchmark_id="longmemeval-menhir", list_adapters=False, arms="menhir_recall",
            offline_fixture=None, menhir_url=URL, menhir_root=root, model="m", recall_limit=10,
            confirm_menhir_reset=True, dry_run_menhir_reset=False, recall_only=False,
            namespace_template="lme-{question_id}", format="json", output_dir=tmp_path, out=out,
            publish_evidence=None, public_copy=False, command_text="t", scorer="containment",
            judge_api_key="", judge_model="j", judge_url=None, resume=False, subset=None, limit=None,
        )

    out = tmp_path / "asserted.json"
    cli_module._run_harness(args_for(repo, out))
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["menhir_provenance"]["source"] == "asserted-root"
    assert written["menhir_provenance"]["commit"] == _git(repo, "rev-parse", "HEAD")
    assert published["artifact"]["menhir_provenance"] == written["menhir_provenance"]
    assert published["menhir_provenance"] == written["menhir_provenance"]
    assert "--menhir-root" not in capsys.readouterr().err

    out2 = tmp_path / "unknown.json"
    cli_module._run_harness(args_for(None, out2))
    written2 = json.loads(out2.read_text(encoding="utf-8"))
    assert written2["menhir_provenance"]["source"] == "unknown"
    assert "--menhir-root" in capsys.readouterr().err


def test_phase3_harness_writes_provenance(monkeypatch, tmp_path: Path, repo: Path) -> None:
    from archolith_bench.harness import get_adapter

    published: dict = {}
    monkeypatch.setattr("archolith_bench.harness.Phase3MenhirClient", lambda url, api_key="": StubPhase3Client())
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    monkeypatch.setattr(cli_module, "_publish_cli_evidence", lambda *a, **kw: published.update(kw))
    out = tmp_path / "p3.json"
    args = argparse.Namespace(
        menhir_url=URL, menhir_root=repo, confirm_menhir_reset=True, model="m", format="json",
        out=out, output_dir=tmp_path, publish_evidence=None, public_copy=False,
    )
    try:
        cli_module._run_phase3_harness(args, get_adapter("menhir-phase3"))
    except SystemExit:
        pass  # the stub may not satisfy every gate; the evidence file is written before the exit
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["menhir_provenance"]["source"] == "asserted-root"
    assert published["artifact"]["menhir_provenance"]["commit"] == _git(repo, "rev-parse", "HEAD")


def test_orchestrator_records_checkout_provenance(repo: Path) -> None:
    config = orchestrator.OrchestratorConfig(
        pr_number=1, head_sha="abc", menhir_dir=str(repo), menhir_port=18123,
    )
    prov = orchestrator._menhir_provenance(config)
    assert prov["source"] == "checkout"
    assert prov["url"] == "http://127.0.0.1:18123"
    assert prov["commit"] == _git(repo, "rev-parse", "HEAD")
    assert prov["root"] == str(repo)


def test_orchestrator_without_menhir_dir_is_unknown() -> None:
    prov = orchestrator._menhir_provenance(orchestrator.OrchestratorConfig(pr_number=1, head_sha="abc"))
    assert prov["source"] == "unknown"
    assert prov["commit"] == "unknown"


def _fake_menhir(monkeypatch, package_dir: Path) -> None:
    import sys
    import types

    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    mod = types.ModuleType("menhir")
    mod.__file__ = str(package_dir / "__init__.py")
    monkeypatch.setitem(sys.modules, "menhir", mod)


def test_in_process_provenance_reads_menhir_checkout(monkeypatch, repo: Path) -> None:
    from archolith_bench.core.evidence import menhir_code_provenance

    _fake_menhir(monkeypatch, repo / "src" / "menhir")
    prov = menhir_code_provenance()
    assert prov["commit"] != "unknown"
    assert Path(prov["root"]).resolve() == repo.resolve()


def test_in_process_export_inside_foreign_repo_is_unknown(monkeypatch, repo: Path) -> None:
    # A Menhir export nested in another checkout must not be stamped with that checkout's commit.
    from archolith_bench.core.evidence import menhir_code_provenance

    _fake_menhir(monkeypatch, repo / ".tmp" / "menhir-pin" / "src" / "menhir")
    prov = menhir_code_provenance()
    assert prov == {"commit": "unknown", "dirty": None, "root": None}


def test_checkout_state_tracked_only_ignores_untracked(repo: Path) -> None:
    from archolith_bench.core.evidence import checkout_state

    (repo / "new.txt").write_text("u", encoding="utf-8")
    assert checkout_state(repo)["dirty"] is True
    assert checkout_state(repo, include_untracked=False)["dirty"] is False
    assert checkout_state(repo, short=True)["commit"] == _git(repo, "rev-parse", "--short", "HEAD")


def test_checkout_state_cli(repo: Path, capsys) -> None:
    from archolith_bench.core import evidence

    assert evidence._main(["checkout-state", str(repo)]) == 0
    assert capsys.readouterr().out.split() == [_git(repo, "rev-parse", "HEAD"), "false"]
    assert evidence._main(["checkout-state", str(repo / "nested-export"), "--tracked-only"]) == 0
    assert capsys.readouterr().out.split() == ["unknown", "null"]


def test_staged_menhir_commit_refuses_parent_repo_commit(repo: Path) -> None:
    from archolith_bench.memory_qa.longmemeval.staged import __main__ as staged_cli

    export = repo / "pin-export"
    export.mkdir()
    assert staged_cli._menhir_commit(str(export)) is None
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "new.txt").write_text("u", encoding="utf-8")
    assert staged_cli._menhir_commit(str(repo)) == head  # untracked files do not count
    (repo / "a.txt").write_text("changed", encoding="utf-8")
    assert staged_cli._menhir_commit(str(repo)) == head + "+dirty"


def test_build_and_research_identities_refuse_parent_repo_commit(repo: Path) -> None:
    import os

    from archolith_bench.memory_qa.longmemeval.build import pipeline
    from archolith_bench.structured_state.scalar_research import dependency_scalar_bridge_measurement as dsb

    export = repo / "pin-export"
    export.mkdir()
    assert pipeline.git_facts(str(export), dict(os.environ), ["*.py"]) == ("unknown", False, 0, [])
    assert dsb._git_identity(export) == {"head": "unknown", "dirty": "unknown"}
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "b.py").write_text("x = 1\n", encoding="utf-8")
    assert pipeline.git_facts(str(repo), dict(os.environ), ["*.py"]) == (head, True, 1, ["b.py"])
    assert dsb._git_identity(repo) == {"head": head, "dirty": True}
