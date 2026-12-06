"""build --rebuild: Menhir's ingest-reextract on the existing graph (CLI flags, pipeline.rebuild, manifest section)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from archolith_bench.core import neo4j as core_neo4j
from archolith_bench.memory_qa.longmemeval.build import __main__ as build_cli
from archolith_bench.memory_qa.longmemeval.build import pipeline
from archolith_bench.memory_qa.longmemeval.lib import ingest_manifest as im

from .test_build_pipeline import BOLT, PORT, Build, Call, dies, make_frontier, make_settings
from .test_ingest_manifest import _provenance, _repo, _rows

DEFAULT_BUILD = str(Path(__file__).resolve().parents[1] / "builds" / "default.yaml")
NAME = "menhir-lme-test"
SHA = "abc123def456"

DRY_OUT = {"approval_sha": SHA, "run_id": "rid", "episodes": [1, 2, 3], "namespaces": ["lme-a", "lme-b"],
           "entity_scopes": {}, "estimate": {"usd": 2.5}}
APPLY_OUT = {"state": "APPLIED", "spent_usd": 1.25, "max_spend_usd": 5.0, "run_id": "rid",
             "erased": {"lme-a": {"episodes": 3}, "lme-b": {"episodes": 1}}, "erase_refused": {},
             "scope_restored": True, "episodes": [{"id": i} for i in range(3)], "results": [1, 2]}
REFUSED_OUT = {**APPLY_OUT, "state": "INCOMPLETE", "erased": {"lme-a": {"episodes": 3}},
               "erase_refused": {"lme-b": "has anchored turns"}}
IDENTITY = {"container": NAME, "graphiti_replay_capture": 1, "menhir_commit": "old1234"}


# ---------------------------------------------------------------------------
# pipeline.rebuild against fakes (no docker, no network)
# ---------------------------------------------------------------------------

def run_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, approval_sha: str | None = None,
                running: bool = True, refuse_check: bool = False, serving: bool = False,
                identity: dict | None = IDENTITY, exit_code: int = 0, output: dict | None = None,
                stderr: str = "", costs: tuple[float | None, ...] = (10.0, 12.5), **over: str) -> Build:
    frontier = make_frontier(tmp_path / "frontier")
    settings = make_settings(tmp_path, frontier)
    settings.update({"LME_REBUILD": "1", "LME_REBUILD_RUN_NAME": "r1", "LME_REBUILD_MAX_SPEND": "5", **over})
    if approval_sha:
        settings["LME_REBUILD_APPROVAL_SHA"] = approval_sha
    build = Build(settings, frontier)
    results = Path(settings["LME_RESULTS_DIR"])
    results.mkdir(parents=True, exist_ok=True)
    Path(settings["LME_MANIFEST_PATH"]).write_text(json.dumps(
        [{"namespace": "lme-a"}, {"namespace": "lme-b"}, {"namespace": "lme-a"}]), encoding="utf-8")
    (results / "mcp_telemetry.db").write_bytes(b"")
    if identity is not None:
        (results / f"graph-provenance-{NAME}.json").write_text(json.dumps({"identity": identity}), encoding="utf-8")
    remaining_costs = list(costs)
    stdout = output if output is not None else (APPLY_OUT if approval_sha else DRY_OUT)

    def fake_run(cmd, env=None, cwd=None, **kwargs):
        build.calls.append(Call(list(cmd), env, {"cwd": cwd, **kwargs}))
        build.order.append("run|" + " ".join(str(c) for c in cmd))
        rc, out = 0, ""
        if "fingerprint" in cmd:
            out = "digest"
        elif cmd[0] == "git" and "--show-toplevel" in cmd:
            out = str(cwd)
        elif cmd[0] == "git" and "rev-parse" in cmd:
            out = "abc123"
        elif "check-retry" in cmd:
            build.record = Path(cmd[cmd.index("check-retry") + 2]).read_text(encoding="utf-8")
            rc = 1 if refuse_check else 0
        elif "summarize_llm_usage.py" in " ".join(map(str, cmd)):
            cost = remaining_costs.pop(0)
            if cost is None:
                rc = 1
            else:
                Path(cmd[cmd.index("--output") + 1]).write_text(
                    json.dumps({"available": True, "cost_usd": cost}), encoding="utf-8")
        elif len(cmd) > 1 and cmd[1] == "ingest-reextract":
            kwargs["stdout"].write(json.dumps(stdout).encode())
            kwargs["stderr"].write(stderr.encode())
            rc = exit_code
        return type("R", (), {"returncode": rc, "stdout": out})()

    monkeypatch.setattr(pipeline.subprocess, "run", fake_run)
    monkeypatch.setattr(pipeline, "http_ok", lambda url: serving)
    monkeypatch.setattr(core_neo4j, "probe", lambda spec, env: core_neo4j.Neo4jState(True, True, running))
    monkeypatch.setattr(core_neo4j, "wait_ready", lambda spec, env: True)
    monkeypatch.setattr(pipeline, "openai_key", lambda s, env: "sk-test")
    try:
        build.result = pipeline.rebuild(build.settings, "1", {"PATH": "x"})
    except BaseException as exc:  # noqa: BLE001 - Die is the outcome under test
        build.error = exc
    return build


def run_dir(b: Build) -> Path:
    return Path(b.settings["LME_RESULTS_DIR"]) / "rebuild-r1"


def flag(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_dry_run_invokes_the_cli_without_apply_and_records_nothing(tmp_path, monkeypatch, capsys):
    b = run_rebuild(tmp_path, monkeypatch)
    assert b.error is None and b.result == 0
    cmd = b.call("frontier-menhir ingest-reextract").cmd
    assert cmd[:3] == ["frontier-menhir", "ingest-reextract", f"bolt://localhost:{BOLT}"]
    assert "--apply" not in cmd and "--approval-sha" not in cmd and "--offline-snapshot" not in cmd
    assert json.loads((run_dir(b) / "dry.json").read_text(encoding="utf-8")) == DRY_OUT
    assert not b.has("phase-start") and not b.has("phase-end") and not b.has("ingest_manifest.py write")
    assert not (run_dir(b) / "apply.json").exists()
    err = capsys.readouterr().err
    assert SHA in err and "--approval-sha " + SHA in err and "estimate" in err


def test_reextract_gets_the_namespaces_run_files_and_the_builds_menhir_env(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path, monkeypatch)
    call = b.call("ingest-reextract")
    cmd = call.cmd
    assert [cmd[i + 1] for i, c in enumerate(cmd) if c == "--namespace"] == ["lme-a", "lme-b"]
    assert flag(cmd, "--run-name") == "r1" and flag(cmd, "--max-spend") == "5"
    assert flag(cmd, "--run-db") == (run_dir(b) / "run.db").as_posix()
    assert flag(cmd, "--journal-db") == (run_dir(b) / "journal.db").as_posix()
    results = Path(b.settings["LME_RESULTS_DIR"])
    assert Path(call.env["MENHIR_MCP_TELEMETRY_DB"]) == results / "mcp_telemetry.db"
    assert call.env["MENHIR_BENCH_ACTIVE_RUN_ID"] == results.name
    assert call.env["NEO4J_URI"] == f"bolt://localhost:{BOLT}"
    assert call.env["MENHIR_GRAPHITI_REPLAY_CAPTURE"] == "1"
    assert Path(call.kwargs["cwd"]) == b.frontier
    assert not b.serves and not b.has("docker run") and not b.has("lib/ingest.py")


def test_apply_passes_apply_approval_and_offline_snapshot(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path, monkeypatch, approval_sha=SHA)
    assert b.error is None and b.result == 0
    cmd = b.call("ingest-reextract").cmd
    assert "--apply" in cmd and "--offline-snapshot" in cmd and flag(cmd, "--approval-sha") == SHA
    assert [cmd[i + 1] for i, c in enumerate(cmd) if c == "--namespace"] == ["lme-a", "lme-b"]
    assert (run_dir(b) / "apply.json").is_file() and (run_dir(b) / "apply.err").is_file()


@pytest.mark.parametrize("noncanonical", ["0", "1"])
def test_check_retry_always_gets_noncanonical(tmp_path, monkeypatch, noncanonical):
    b = run_rebuild(tmp_path, monkeypatch, LME_NONCANONICAL=noncanonical)
    assert "--noncanonical" in b.call("check-retry").cmd
    record = json.loads(b.record)
    assert set(record) == set(pipeline.RETRY_RECORD_KEYS) and record["graphiti_replay_capture"] == 1
    assert not list(Path(b.settings["LME_RESULTS_DIR"]).glob(".graph-retry-*"))


def test_provenance_refusal_stops_before_the_cli(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path, monkeypatch, refuse_check=True)
    assert isinstance(b.error, pipeline.Die) and "refused this rebuild" in b.error.message
    assert not b.has("ingest-reextract")


@pytest.mark.parametrize("identity", [
    {"container": NAME},
    {"container": NAME, "graphiti_replay_capture": 0},
    {"container": NAME, "graphiti_replay_capture": False},
])
def test_refuses_a_graph_without_replay_capture(tmp_path, monkeypatch, identity):
    b = run_rebuild(tmp_path, monkeypatch, identity=identity, approval_sha=SHA)
    assert isinstance(b.error, pipeline.Die) and "graphiti_replay_capture" in b.error.message
    assert not b.has("ingest-reextract") and not b.has("phase-start")


def test_refuses_without_provenance(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path, monkeypatch, identity=None)
    assert isinstance(b.error, pipeline.Die) and "no readable graph provenance" in b.error.message


def test_never_starts_a_stopped_graph(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path, monkeypatch, running=False)
    assert isinstance(b.error, pipeline.Die) and "never creates or starts" in b.error.message
    assert not b.has("check-retry") and not b.has("ingest-reextract")


def test_refuses_while_something_serves_the_menhir_port(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path, monkeypatch, serving=True, approval_sha=SHA)
    assert isinstance(b.error, pipeline.Die) and f"http://localhost:{PORT}" in b.error.message
    assert not b.has("ingest-reextract") and not b.has("phase-start")


def test_an_empty_manifest_is_a_refusal(tmp_path, monkeypatch):
    frontier = make_frontier(tmp_path / "frontier")
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    with dies("no namespaces to re-extract"):
        pipeline.rebuild_namespaces(make_settings(tmp_path, frontier, LME_MANIFEST_PATH=empty.as_posix()))


def test_apply_success_ends_the_phase_then_writes_the_manifest_with_the_summary(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path, monkeypatch, approval_sha=SHA)
    assert b.error is None and b.result == 0
    start = b.call("phase-start", "--phase rebuild").cmd
    for setting in ("run_name=r1", f"approval_sha={SHA}", "max_spend=5", "from_menhir_commit=old1234",
                    "to_menhir_commit=abc123", "to_surface_digest=digest", "noncanonical=1"):
        assert setting in start
    steps = [b.index("phase-start", "--phase rebuild"), b.index("ingest-reextract"),
             b.index("phase-end", "--phase rebuild"), b.index("ingest_manifest.py write")]
    assert steps == sorted(steps)
    assert "completed" in b.call("phase-end", "--phase rebuild").cmd
    manifest = b.call("ingest_manifest.py write").cmd
    assert flag(manifest, "--rebuild") == (run_dir(b) / "rebuild-summary.json").as_posix()
    # Skipped on purpose: Menhir restores scope and episodes keep their embeddings.
    assert not b.has("promote.py") and not b.has("backfill_episode_embeddings.py")


def test_summary_holds_the_result_without_the_episode_lists(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path, monkeypatch, approval_sha=SHA)
    summary = json.loads((run_dir(b) / "rebuild-summary.json").read_text(encoding="utf-8"))
    assert summary == {
        "label": "re-extracted in place (not a fresh ingest)", "run_name": "r1", "approval_sha": SHA,
        "exit_code": 0, "state": "APPLIED", "spent_usd": 1.25, "spend_delta_usd": 2.5, "max_spend_usd": 5.0,
        "from_menhir_commit": "old1234", "to_menhir_commit": "abc123", "to_surface_digest": "digest",
        "namespaces": 2, "erased_namespaces": 2, "erase_refused_count": 0, "erase_refused": {},
        "scope_restored": True,
    }


def test_spend_delta_is_after_minus_before_and_none_when_either_is_missing(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path, monkeypatch, approval_sha=SHA, costs=(10.0, 10.75))
    assert json.loads((run_dir(b) / "usage-before.json").read_text(encoding="utf-8"))["cost_usd"] == 10.0
    assert json.loads((run_dir(b) / "usage-after.json").read_text(encoding="utf-8"))["cost_usd"] == 10.75
    assert json.loads((run_dir(b) / "rebuild-summary.json").read_text(encoding="utf-8"))["spend_delta_usd"] == 0.75
    for costs in ((None, 3.0), (3.0, None)):
        b = run_rebuild(tmp_path / str(costs[0]), monkeypatch, approval_sha=SHA, costs=costs)
        assert b.result == 0
        assert json.loads((run_dir(b) / "rebuild-summary.json").read_text(encoding="utf-8"))["spend_delta_usd"] is None


def test_incomplete_rebuild_leaves_the_phase_open_writes_the_manifest_and_names_refusals(
        tmp_path, monkeypatch, capsys):
    b = run_rebuild(tmp_path, monkeypatch, approval_sha=SHA, exit_code=3, output=REFUSED_OUT)
    assert b.error is None and b.result == 3
    assert not b.has("phase-end")
    summary = json.loads((run_dir(b) / "rebuild-summary.json").read_text(encoding="utf-8"))
    assert summary["state"] == "INCOMPLETE" and summary["exit_code"] == 3
    assert summary["erase_refused"] == {"lme-b": "has anchored turns"} and summary["erased_namespaces"] == 1
    assert flag(b.call("ingest_manifest.py write").cmd, "--rebuild") == (run_dir(b) / "rebuild-summary.json").as_posix()
    err = capsys.readouterr().err
    assert "lme-b: has anchored turns" in err and "1 refused" in err and "resume" in err


@pytest.mark.parametrize("code", [2, 1])
def test_refused_or_failed_reextract_dies_with_stderr_and_writes_no_manifest(tmp_path, monkeypatch, code):
    b = run_rebuild(tmp_path, monkeypatch, approval_sha=SHA, exit_code=code, output={},
                    stderr="Refused: namespace lme-a has an attached runtime")
    assert isinstance(b.error, pipeline.Die)
    assert "Refused: namespace lme-a has an attached runtime" in b.error.message and f"exit {code}" in b.error.message
    assert not b.has("phase-end") and not b.has("ingest_manifest.py write")
    summary = json.loads((run_dir(b) / "rebuild-summary.json").read_text(encoding="utf-8"))
    assert summary["exit_code"] == code and summary["state"] is None


def test_a_failed_dry_run_dies_with_stderr_and_one_without_a_sha_is_refused(tmp_path, monkeypatch):
    b = run_rebuild(tmp_path / "failed", monkeypatch, exit_code=2, stderr="Refused: unknown namespace")
    assert isinstance(b.error, pipeline.Die) and "Refused: unknown namespace" in b.error.message
    b = run_rebuild(tmp_path / "nosha", monkeypatch, output={"run_id": "x"})
    assert isinstance(b.error, pipeline.Die) and "no approval_sha" in b.error.message


@pytest.mark.parametrize("bad", [{"LME_REBUILD_RUN_NAME": ""}, {"LME_REBUILD_RUN_NAME": "a/b"},
                                 {"LME_REBUILD_MAX_SPEND": ""}, {"LME_REBUILD_MAX_SPEND": "-1"},
                                 {"LME_REBUILD_MAX_SPEND": "nan"}, {"LME_REBUILD_APPROVAL_SHA": "x y"}])
def test_the_pipeline_rechecks_the_rebuild_settings(tmp_path, monkeypatch, bad):
    b = run_rebuild(tmp_path, monkeypatch, **bad)
    assert isinstance(b.error, pipeline.Die) and not b.has("ingest-reextract")


def test_main_dispatches_rebuild_before_retry(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "read_settings", lambda stream, env: {"LME_REBUILD": "1", "LME_RETRY_FAILED": "1"})
    monkeypatch.setattr(pipeline, "rebuild", lambda s, limit, base: seen.append("rebuild") or 0)
    monkeypatch.setattr(pipeline, "retry_failed", lambda s, limit, base: seen.append("retry") or 0)
    assert pipeline.main(["1"]) == 0 and seen == ["rebuild"]


# ---------------------------------------------------------------------------
# build CLI
# ---------------------------------------------------------------------------

REBUILD = ["--rebuild", "--rebuild-run-name", "r1", "--rebuild-max-spend", "5"]


def _launched_env(monkeypatch, tmp_path, argv, environ):
    seen = {}

    def fake_run(cmd, env=None, cwd=None, input=None):
        seen.update(env)
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(build_cli.subprocess, "run", fake_run)
    assert build_cli.main(["--build", DEFAULT_BUILD, "--results-dir", str(tmp_path), *argv], environ=environ) == 0
    return seen


@pytest.mark.parametrize("argv, text", [
    (["--rebuild"], "--rebuild-run-name"),
    (["--rebuild", "--rebuild-run-name", "r1"], "--rebuild-max-spend"),
    (["--rebuild", "--rebuild-run-name", "", "--rebuild-max-spend", "5"], "--rebuild-run-name"),
    (["--rebuild", "--rebuild-run-name", "a b", "--rebuild-max-spend", "5"], "--rebuild-run-name"),
    (["--rebuild", "--rebuild-run-name", "r1", "--rebuild-max-spend", "-1"], "--rebuild-max-spend"),
    (["--rebuild", "--rebuild-run-name", "r1", "--rebuild-max-spend", "inf"], "--rebuild-max-spend"),
    (["--rebuild", "--rebuild-run-name", "r1", "--rebuild-max-spend", "x"], "--rebuild-max-spend"),
    ([*REBUILD, "--approval-sha", "no good"], "--approval-sha"),
    (["--rebuild-run-name", "r1"], "applies only to --rebuild"),
    (["--rebuild-max-spend", "5"], "applies only to --rebuild"),
    (["--approval-sha", SHA], "applies only to --rebuild"),
])
def test_cli_rejects_bad_or_stray_rebuild_flags(argv, text, capsys):
    assert build_cli.main(["--build", DEFAULT_BUILD, *argv], environ={}) == 2
    assert text in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--resume"], ["--fresh"], ["--retry-failed"], ["--check"],
                                   ["--reset-file", "x"], ["--stop-after-items", "2"]])
def test_cli_rebuild_is_exclusive_with_the_other_modes(extra, capsys):
    assert build_cli.main(["--build", DEFAULT_BUILD, *REBUILD, *extra], environ={}) == 2
    assert "--rebuild is mutually exclusive" in capsys.readouterr().err


def test_cli_rebuild_flags_reach_the_pipeline(monkeypatch, tmp_path):
    env = _launched_env(monkeypatch, tmp_path, REBUILD, {})
    assert env["LME_REBUILD"] == "1" and env["LME_REBUILD_RUN_NAME"] == "r1" and env["LME_REBUILD_MAX_SPEND"] == "5"
    assert "LME_REBUILD_APPROVAL_SHA" not in env
    env = _launched_env(monkeypatch, tmp_path, [*REBUILD, "--approval-sha", SHA], {})
    assert env["LME_REBUILD_APPROVAL_SHA"] == SHA


def test_cli_inherited_rebuild_exports_are_ignored(monkeypatch, tmp_path):
    inherited = {"LME_REBUILD": "1", "LME_REBUILD_RUN_NAME": "r", "LME_REBUILD_MAX_SPEND": "9",
                 "LME_REBUILD_APPROVAL_SHA": SHA}
    env = _launched_env(monkeypatch, tmp_path, [], inherited)
    assert not [name for name in env if name.startswith("LME_REBUILD")]
    env = _launched_env(monkeypatch, tmp_path, REBUILD, inherited)
    assert "LME_REBUILD_APPROVAL_SHA" not in env and env["LME_REBUILD_RUN_NAME"] == "r1"


# ---------------------------------------------------------------------------
# lib/ingest_manifest.py write --rebuild
# ---------------------------------------------------------------------------

def test_manifest_write_adds_the_rebuild_section_and_keeps_kind_and_snapshots(tmp_path, monkeypatch):
    from archolith_bench.core import ingest_manifest as core

    monkeypatch.setattr(core, "graph_census", lambda container, env: {"available": True, "nodes_total": 1})
    monkeypatch.setattr(core, "package_versions", lambda py, root: {"archolith-menhir": {"installed": False}})
    menhir, bench = _repo(tmp_path / "menhir"), _repo(tmp_path / "bench")
    out = tmp_path / "ingestion-manifest-c.json"
    argv = ["write", "--out", str(out), "--provenance", str(_provenance(tmp_path / "graph-provenance-c.json")),
            "--rows", str(_rows(tmp_path / "manifest.json")), "--menhir-py", "py",
            "--menhir-root", str(menhir), "--bench-root", str(bench), "--neo4j-container", "c",
            "--neo4j-image", "neo4j:5.26-community"]
    assert im.main(argv) == 0
    assert "rebuild" not in json.loads(out.read_text(encoding="utf-8"))

    archive = tmp_path / "snap.tar.gz"
    archive.write_bytes(b"graph")
    assert im.main(["add-snapshot", str(out), str(archive), "--label", "base"]) == 0
    summary = {"label": "re-extracted in place (not a fresh ingest)", "state": "APPLIED", "erase_refused": {}}
    summary_path = tmp_path / "rebuild-summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    assert im.main([*argv, "--rebuild", str(summary_path)]) == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["rebuild"] == summary and doc["kind"] == "lme-build"
    assert [s["label"] for s in doc["snapshots"]] == ["base"]
    assert doc["ingest"]["item_count"] == 2
