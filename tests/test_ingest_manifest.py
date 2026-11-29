"""ADR 0011 ingestion manifest: parts, census parsing, package provenance, and the build hook."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from archolith_bench.core import ingest_manifest as core
from archolith_bench.memory_qa.longmemeval.lib import ingest_manifest as im
from tests.test_build_pipeline import run_build


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=str(root),
                          text=True, capture_output=True, check=True).stdout.strip()


def _repo(root: Path) -> Path:
    root.mkdir(parents=True)
    _git(root, "init", "-q")
    (root / "a.txt").write_text("x", encoding="utf-8")
    _git(root, "add", "a.txt")
    _git(root, "commit", "-q", "-m", "init")
    return root


def _provenance(path: Path) -> Path:
    path.write_text(json.dumps({
        "identity": {"container": "c", "menhir_commit": "m"},
        "attempt_count": 2,
        "latest_attempt": {"attempt": 2, "extract_model": "gpt-6-luna"},
        "phases": [
            {"phase": "ingest-graph", "status": "interrupted"},
            {"phase": "ingest-graph", "status": "completed", "effective_settings": {"segmentation": "adaptive"}},
        ],
    }), encoding="utf-8")
    return path


def _rows(path: Path) -> Path:
    path.write_text(json.dumps([
        {"question_id": "q1", "namespace": "lme-q1", "question_type": "multi-session", "turns": 10,
         "episodes": 4, "turn_evidence": 10, "typed_assertions": 3, "drain_timed_out": False},
        {"question_id": "q2", "namespace": "lme-q2", "question_type": "knowledge-update", "turns": 6,
         "episodes": 2, "turn_evidence": 6, "typed_assertions": None, "drain_timed_out": True},
    ]), encoding="utf-8")
    return path


def test_rows_and_provenance_parts(tmp_path: Path) -> None:
    rows = im.rows_part(_rows(tmp_path / "manifest.json"))
    assert rows["item_count"] == 2 and len(rows["sha256"]) == 64
    assert rows["totals"]["turns"] == 16 and rows["totals"]["typed_assertions"] == 3
    assert rows["question_type_distribution"] == {"knowledge-update": 1, "multi-session": 1}
    assert rows["namespaces"] == ["lme-q1", "lme-q2"] and rows["drain_timed_out_items"] == 1

    prov = im.provenance_part(_provenance(tmp_path / "graph-provenance-c.json"))
    assert prov["ingest_phase"]["status"] == "completed"  # the latest ingest phase, not the first
    assert prov["latest_attempt"]["attempt"] == 2 and prov["identity"]["container"] == "c"


def test_missing_inputs_are_recorded_unavailable(tmp_path: Path) -> None:
    assert im.rows_part(tmp_path / "nope.json")["available"] is False
    assert core.usage_part(None)["available"] is False
    usage = core.usage_part(tmp_path / "run_llm_usage.json")
    assert usage["available"] is False and "not written" in usage["reason"]


def test_census_parses_plain_cypher_output(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = {
        "nodes_total": "count(n)\n67924\n",
        "relationships_total": "count(r)\n117224\n",
        "nodes_by_label": 'label, count(*)\n"Entity", 12929\n"Episodic", 28450\n',
        "relationships_by_type": 'type(r), count(*)\n"RELATES_TO", 18332\n',
        "entity_embedding_size": "size(n.name_embedding)\n1536\n",
    }
    seen: list[dict] = []

    def fake_run(cmd, env=None, **kwargs):  # noqa: ANN001, ANN003
        seen.append(env)
        key = next(k for k, q in core.CENSUS_QUERIES.items() if cmd[-1] == q)
        return SimpleNamespace(returncode=0, stdout=answers[key])

    monkeypatch.setattr(core.subprocess, "run", fake_run)
    census = core.graph_census("menhir-lme-x", {"LME_NEO4J_PW": "secret"})
    assert census["nodes_total"] == 67924 and census["relationships_total"] == 117224
    assert census["nodes_by_label"] == {"Entity": 12929, "Episodic": 28450}
    assert census["relationships_by_type"] == {"RELATES_TO": 18332}
    assert census["entity_embedding_size"] == 1536
    assert all(env["NEO4J_PASSWORD"] == "secret" for env in seen)


def test_census_failure_is_unavailable_not_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core.subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=1, stdout=""))
    census = core.graph_census("menhir-lme-x", {})
    assert census["available"] is False and "nodes_total" in census["reason"]


def test_package_records_name_their_commit_source(tmp_path: Path) -> None:
    tree = _repo(tmp_path / "graphiti")
    editable = core.package_record({"installed": True, "version": "0.31.2.post3", "direct_url": {
        "url": tree.resolve().as_uri(), "dir_info": {"editable": True}}})
    assert editable["install"] == "editable" and editable["commit"] == _git(tree, "rev-parse", "HEAD")

    vcs = core.package_record({"installed": True, "version": "1", "direct_url": {
        "url": "https://github.com/x/y", "vcs_info": {"vcs": "git", "commit_id": "f" * 40}}})
    assert vcs["commit"] == "f" * 40

    wheel = core.package_record({"installed": True, "version": "0.3.12", "direct_url": None,
                                "record_sha256": "a" * 64})
    assert wheel["install"] == "index-or-wheel" and wheel["commit"].startswith("unavailable")
    assert wheel["record_sha256"] == "a" * 64  # the content identity a wheel install still has
    assert core.package_record({"installed": False}) == {"installed": False}


def test_package_versions_runs_the_serving_interpreter(tmp_path: Path) -> None:
    import sys

    found = core.package_versions(sys.executable, tmp_path)
    # Whatever this interpreter has installed, every package gets a record and nothing raises.
    assert set(found) == set(core.PACKAGES)
    assert core.package_versions(str(tmp_path / "no-python.exe"), tmp_path)["available"] is False


def test_write_then_snapshot_then_rewrite_keeps_snapshots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "graph_census", lambda container, env: {"available": True, "nodes_total": 1})
    monkeypatch.setattr(core, "package_versions", lambda py, root: {"archolith-menhir": {"installed": False}})
    menhir, bench = _repo(tmp_path / "menhir"), _repo(tmp_path / "bench")
    out = tmp_path / "ingestion-manifest-c.json"
    argv = ["write", "--out", str(out), "--provenance", str(_provenance(tmp_path / "graph-provenance-c.json")),
            "--rows", str(_rows(tmp_path / "manifest.json")), "--menhir-py", "py",
            "--menhir-root", str(menhir), "--bench-root", str(bench), "--neo4j-container", "c",
            "--neo4j-image", "neo4j:5.26-community", "--embed-model", "text-embedding-3-small"]
    assert im.main(argv) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema_version"] == core.SCHEMA_VERSION and doc["kind"] == "lme-build"
    assert doc["code"]["menhir"]["commit"] == _git(menhir, "rev-parse", "HEAD")
    assert doc["code"]["menhir"]["source"] == "checkout"
    assert doc["graph"]["kept"] is True and doc["graph"]["census"]["nodes_total"] == 1
    assert doc["graph"]["namespaces"] == ["lme-q1", "lme-q2"]
    assert doc["ingest"]["item_count"] == 2 and doc["graph_provenance"]["attempt_count"] == 2
    assert doc["llm_usage"]["available"] is False
    assert set(doc["unavailable"]) == set(core.UNAVAILABLE)

    archive = tmp_path / "snap.tar.gz"
    archive.write_bytes(b"graph")
    assert im.main(["add-snapshot", str(out), str(archive), "--label", "base"]) == 0
    assert im.main(argv) == 0  # a resumed build rewrites the manifest
    snaps = json.loads(out.read_text(encoding="utf-8"))["snapshots"]
    assert [s["label"] for s in snaps] == ["base"] and snaps[0]["bytes"] == 5


def test_build_writes_the_manifest_after_phase_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = run_build(tmp_path, monkeypatch)
    assert b.error is None and b.result == 0
    assert b.index("run_provenance.py phase-end") < b.index("ingest_manifest.py write")
    call = b.call("ingest_manifest.py write")
    assert call.cmd[0] == "bench-python"
    assert "--neo4j-container" in call.cmd and call.cmd[call.cmd.index("--neo4j-container") + 1] == "menhir-lme-test"
    assert call.cmd[call.cmd.index("--menhir-py") + 1] == "frontier-python"
    assert call.env["LME_NEO4J_PW"] == "pw"
    assert "--llm-usage" not in call.cmd  # no telemetry db in the fake build, so no usage file


def test_manifest_failure_does_not_fail_a_finished_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    b = run_build(tmp_path, monkeypatch, failing="ingest_manifest.py")
    assert b.error is None and b.result == 0


def test_core_requires_kept_and_protects_shared_sections(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="kept"):
        core.build_manifest(kind="x", graph={})
    with pytest.raises(ValueError, match="shared"):
        core.build_manifest(kind="x", graph={"kept": False}, sections={"graph": {}})
    doc = core.build_manifest(kind="memory-harness", graph={"kept": False, "namespaces": ["a"]},
                              sections={"inputs": {"limit": 1}})
    assert doc["code"]["packages"]["available"] is False  # Menhir not launched by this run
    assert doc["code"]["menhir"]["available"] is False and doc["inputs"] == {"limit": 1}


def test_safe_writer_warns_instead_of_raising(tmp_path: Path, capsys) -> None:
    assert core.write_ingest_manifest_safely(tmp_path / "m.json", kind="x", graph={}) is None
    assert "ingestion manifest not written" in capsys.readouterr().err


def test_retry_failed_rewrites_the_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.test_lme_retry_failed import run_retry

    b = run_retry(tmp_path, monkeypatch)
    assert b.error is None and b.result == 0
    phase_end = max(i for i, e in enumerate(b.order) if "phase-end" in e and "retry-failed" in e)
    manifest = next(i for i, e in enumerate(b.order) if "ingest_manifest.py write" in e)
    assert phase_end < manifest


def test_rewrite_keeps_snapshots_only_for_the_same_graph(tmp_path: Path, capsys) -> None:
    out = tmp_path / "m.json"
    graph = {"kept": True, "neo4j_container": "menhir-lme-a", "volume": "v"}
    core.write_ingest_manifest(out, kind="lme-build", graph=dict(graph))
    archive = tmp_path / "snap.tar.gz"
    archive.write_bytes(b"g")
    core.add_snapshot(out, archive, "base")

    core.write_ingest_manifest(out, kind="lme-build", graph=dict(graph))  # resume: same graph
    assert [s["label"] for s in core.read_json(out)["snapshots"]] == ["base"]

    core.write_ingest_manifest(out, kind="lme-build", graph={**graph, "neo4j_container": "menhir-lme-b"})
    assert core.read_json(out)["snapshots"] == []  # another graph must not inherit them
    assert "different graph" in capsys.readouterr().err


def test_ledger_kept_follows_confirmed_resets_only() -> None:
    ledger = core.IngestLedger()
    assert ledger.kept is False and ledger.graph()["namespaces"] == []
    for namespace in ("a", "b", "a"):
        ledger.wrote(namespace)
    assert ledger.written == ["a", "b"] and ledger.kept is True
    ledger.removed("a", True)
    ledger.removed("b", None)  # a reset that reports nothing is not a confirmed removal
    assert ledger.kept is True
    ledger.removed("b", False)
    assert ledger.kept is True
    ledger.removed("b", True)
    assert ledger.kept is False
    assert ledger.graph(neo4j_container="c") == {
        "kept": False, "namespaces": ["a", "b"], "reset_confirmed": ["a", "b"], "neo4j_container": "c"}


def test_status_is_recorded_and_checked() -> None:
    assert core.build_manifest(kind="x", graph={"kept": True})["status"] == "completed"
    assert core.build_manifest(kind="x", graph={"kept": True}, status="failed")["status"] == "failed"
    with pytest.raises(ValueError, match="status"):
        core.build_manifest(kind="x", graph={"kept": True}, status="partial")
