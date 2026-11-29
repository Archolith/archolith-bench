"""Every paid-ingest path writes one ingestion manifest (cli harnesses and scripts)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from archolith_bench import cli as cli_module
from archolith_bench.core import ingest_manifest as im
from archolith_bench.core.ingest_manifest_paths import manifest_path_for
from tests.doubles import StubPhase3Client, StubScalarStateClient

URL = "http://127.0.0.1:18090"
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture()
def calls(monkeypatch) -> list[dict]:
    """Capture manifest builds without probing git/docker; the file is still written."""
    seen: list[dict] = []
    real = im.write_ingest_manifest_safely

    def spy(out, **kwargs):  # noqa: ANN001, ANN003
        seen.append({"out": Path(out), **kwargs})
        return real(out, **{**kwargs, "bench_root": REPO})

    monkeypatch.setattr(im, "write_ingest_manifest_safely", spy)
    return seen


def _manifest(path: Path) -> dict:
    assert path.is_file(), f"manifest not written: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_manifest_path_for_rules(tmp_path: Path, monkeypatch) -> None:
    assert manifest_path_for(None, tmp_path / "x.json", area="a", benchmark="b") == tmp_path / "x.json"
    out = tmp_path / "res.json"
    assert manifest_path_for(out, None, area="a", benchmark="b") == tmp_path / "res.ingestion-manifest.json"
    monkeypatch.setattr("archolith_bench.core.ingest_manifest_paths.REPO_ROOT", tmp_path)
    fresh = manifest_path_for(None, None, area="a", benchmark="b")
    assert fresh.name == "ingestion-manifest.json"
    assert fresh.parent.parent == tmp_path / "results" / "a" / "b"


def test_memory_harness_writes_manifest(monkeypatch, tmp_path: Path, calls) -> None:
    class FakeClient:
        def __init__(self, url, **kwargs):  # noqa: ANN001, ANN003
            pass

        def close(self) -> None:
            pass

    class AB:
        model = "test"
        arms: dict = {}
        deltas: dict = {}

    def fake_run_memory_ab(*a, **kw):  # noqa: ANN002, ANN003, ANN202
        # Records what run_memory_ab records (test_ingest_ledger_paths drives the real one).
        ledger = kw["ledger"]
        if ledger is not None:
            ledger.wrote("g1")
            if kw["reset_confirmed"] and not kw["dry_run_reset"]:
                ledger.removed("g1", True)
        return AB()

    monkeypatch.setattr("archolith_bench.harness.HttpMenhirClient", FakeClient)
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    monkeypatch.setattr("archolith_bench.harness.run_memory_ab", fake_run_memory_ab)
    monkeypatch.setattr("archolith_bench.harness.write_harness_evidence",
                        lambda ab, p, output_format="markdown": Path(p).write_text("{}", encoding="utf-8"))
    monkeypatch.setattr("archolith_bench.harness.ab_result_to_dict", lambda *a, **kw: {})
    monkeypatch.setattr(cli_module, "_publish_cli_evidence", lambda *a, **kw: None)

    def run(out: Path, *, reset: bool, recall_only: bool, dry: bool = False) -> None:
        cli_module._run_harness(argparse.Namespace(
            benchmark_id="longmemeval-menhir", list_adapters=False, arms="menhir_recall",
            offline_fixture=None, menhir_url=URL, menhir_root=None, model="m", recall_limit=10,
            confirm_menhir_reset=reset, dry_run_menhir_reset=dry, recall_only=recall_only,
            namespace_template="lme-{question_id}", format="json", output_dir=tmp_path, out=out,
            publish_evidence=None, public_copy=False, command_text="t", scorer="containment",
            judge_api_key="", judge_model="j", judge_url=None, resume=False, subset=None, limit=3,
        ))

    keep = tmp_path / "keep" / "ev.json"
    keep.parent.mkdir()
    run(keep, reset=False, recall_only=False)
    doc = _manifest(keep.parent / "ev.ingestion-manifest.json")
    assert doc["kind"] == "memory-harness"
    assert doc["status"] == "completed"
    assert doc["graph"]["kept"] is True
    assert doc["graph"]["namespaces"] == ["g1"]
    assert doc["code"]["menhir"]["url"] == URL
    assert doc["inputs"]["limit"] == 3
    assert doc["inputs"]["resume"] is False
    assert doc["inputs"]["record_turn_evidence"] is True
    assert len(calls) == 1

    reset = tmp_path / "reset" / "ev.json"
    reset.parent.mkdir()
    run(reset, reset=True, recall_only=False)
    graph = _manifest(reset.parent / "ev.ingestion-manifest.json")["graph"]
    assert graph["kept"] is False
    assert graph["reset_confirmed"] == ["g1"]

    recall = tmp_path / "recall" / "ev.json"
    recall.parent.mkdir()
    run(recall, reset=False, recall_only=True)
    assert not (recall.parent / "ev.ingestion-manifest.json").exists()
    assert len(calls) == 2

    dry = tmp_path / "dry" / "ev.json"
    dry.parent.mkdir()
    run(dry, reset=True, recall_only=False, dry=True)  # a dry-run reset only prints
    assert _manifest(dry.parent / "ev.ingestion-manifest.json")["graph"]["kept"] is True


def test_phase3_harness_writes_manifest(monkeypatch, tmp_path: Path, calls) -> None:
    from archolith_bench.harness import get_adapter

    class ConfirmingPhase3Client(StubPhase3Client):
        def reset_phase3(self, namespace: str) -> dict:
            return {**super().reset_phase3(namespace), "ok": True}

    monkeypatch.setattr("archolith_bench.harness.Phase3MenhirClient",
                        lambda url, api_key="": ConfirmingPhase3Client())
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    monkeypatch.setattr(cli_module, "_publish_cli_evidence", lambda *a, **kw: None)
    out = tmp_path / "p3.json"
    args = argparse.Namespace(
        menhir_url=URL, menhir_root=None, confirm_menhir_reset=True, model="m", format="json",
        out=out, output_dir=tmp_path, publish_evidence=None, public_copy=False,
    )
    try:
        cli_module._run_phase3_harness(args, get_adapter("menhir-phase3"))
    except SystemExit:
        pass  # gates may fail on the stub; the manifest is written before the exit
    doc = _manifest(tmp_path / "p3.ingestion-manifest.json")
    assert doc["kind"] == "phase3-harness"
    assert doc["status"] == "completed"
    assert doc["graph"]["kept"] is False
    namespaces = doc["graph"]["namespaces"]
    assert namespaces[0].startswith("phase3-bench-")
    assert len(namespaces) > 1 and all(ns.startswith("phase3-scn-") for ns in namespaces[1:])
    assert doc["graph"]["reset_confirmed"] == namespaces
    assert len(calls) == 1


@pytest.mark.parametrize("no_cleanup", [False, True])
def test_scalar_state_harness_writes_manifest(monkeypatch, tmp_path: Path, calls, no_cleanup: bool) -> None:
    from archolith_bench.harness import get_adapter

    class ConfirmingScalarClient(StubScalarStateClient):
        def reset(self, group_id: str) -> bool:
            super().reset(group_id)
            return True

    stub = ConfirmingScalarClient()
    monkeypatch.setattr("archolith_bench.harness.HttpMenhirClient", lambda url, api_key="": stub)
    monkeypatch.setattr(
        "archolith_bench.structured_state.scalar_state_view.scalar_bolt.ScalarBoltReader",
        lambda uri, user="neo4j", password="": stub)
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    monkeypatch.setattr(cli_module, "_publish_cli_evidence", lambda *a, **kw: None)
    out = tmp_path / f"ss{int(no_cleanup)}" / "ss.json"
    out.parent.mkdir()
    args = argparse.Namespace(
        menhir_url=URL, menhir_root=None, confirm_menhir_reset=True, model="m", format="json",
        out=out, output_dir=tmp_path, publish_evidence=None, public_copy=False,
        neo4j_uri="bolt://127.0.0.1:17999", neo4j_user="neo4j", neo4j_password="x",
        scalar_max_wait_s=0.0, scalar_no_cleanup=no_cleanup, scalar_fixture="default",
    )
    try:
        cli_module._run_scalar_state_harness(args, get_adapter("menhir-scalar-state"))
    except SystemExit:
        pass
    doc = _manifest(out.parent / "ss.ingestion-manifest.json")
    assert doc["kind"] == "scalar-state-harness"
    assert doc["graph"]["kept"] is no_cleanup
    assert len(doc["graph"]["namespaces"]) == 1
    assert doc["inputs"]["fixture"] == "default"
    assert len(calls) == 1


def test_bootstrap_hygiene_writes_manifest(monkeypatch, tmp_path: Path, calls) -> None:
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    def fake_bootstrap(*a, ledger, **kw):  # noqa: ANN002, ANN003, ANN202
        ledger.wrote("bh-a")
        ledger.removed("bh-a", True)
        return {"fixture": "f", "passed": True, "metrics": {}}

    monkeypatch.setattr("archolith_bench.menhir_ladders.run_bootstrap_hygiene", fake_bootstrap)
    monkeypatch.setattr("archolith_bench.menhir_ladders.print_summary", lambda *a, **kw: None)
    out = tmp_path / "bh.json"
    cli_module.main(["menhir", "bootstrap-hygiene", "--menhir-url", URL, "--confirm-menhir-reset",
                     "--out", str(out)])
    doc = _manifest(tmp_path / "bh.ingestion-manifest.json")
    assert doc["kind"] == "bootstrap-hygiene"
    assert doc["graph"]["kept"] is False
    assert doc["graph"]["namespaces"] == ["bh-a"]
    assert doc["code"]["menhir"]["url"] == URL
    assert len(calls) == 1


# ---- scripts ----

def _load_script(name: str):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(f"_script_{name}", REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_probe_phase3_sum_rate_writes_manifest(monkeypatch, tmp_path: Path, calls) -> None:
    mod = _load_script("probe_phase3_sum_rate")
    monkeypatch.setattr(mod, "Phase3MenhirClient", lambda url, api_key="": StubPhase3Client())
    monkeypatch.setattr(mod, "run_sum", lambda *a, **kw: 0)
    target = tmp_path / "m" / "ingestion-manifest.json"
    rc = mod.main(["--menhir-url", URL, "--n", "1", "--label", "t", "--ingest-manifest", str(target)])
    assert rc == 0
    doc = _manifest(target)
    assert doc["kind"] == "phase3-sum-rate-probe"
    assert doc["graph"]["kept"] is True
    assert doc["graph"]["namespaces"] == ["sumrate-t-*"]
    assert len(calls) == 1


def test_scalar_phase_d_script_writes_manifest_next_to_out(monkeypatch, tmp_path: Path, calls) -> None:
    mod = _load_script("scalar_phase_d")
    stub = StubScalarStateClient()

    class Result:
        questions: list = []
        warnings: list = []
        metrics = {
            "primary_over_correct_views": {"correct_view_rows": 0, "answer_improved": 0,
                                           "answer_improved_rate": 0, "wrongful_suppression": 0},
            "coverage_all_questions": {"total_questions": 0, "current_state_detected": 0,
                                       "subject_resolved": 0, "slot_overlap": 0, "view_correct": 0,
                                       "stale_in_baseline": 0, "answer_improved": 0},
            "controls_clean": True, "control_violations": [],
        }

    class Bolt:
        def __init__(self, *a, **kw):  # noqa: ANN002, ANN003
            pass

        def read_scalar_views(self, ns):  # noqa: ANN001, ANN201
            return [object()]

        def close(self) -> None:
            pass

    stub.record_turn_evidence = lambda ns, body, turn_key=None: {"turn_id": "t"}
    stub.ingest = lambda *a, **kw: {}
    stub.reset = lambda ns: None
    monkeypatch.setattr(mod, "HttpMenhirClient", lambda url: stub)
    monkeypatch.setattr(mod, "PhaseDBoltReader", Bolt)
    monkeypatch.setattr(mod, "run_phase_d", lambda *a, **kw: Result())
    monkeypatch.setattr(mod, "phase_d_result_to_dict", lambda r: {"ok": True})
    monkeypatch.setattr(mod, "assert_not_production", lambda u: None)
    monkeypatch.setattr(mod, "assert_not_prod", lambda u: None)
    monkeypatch.setattr(sys, "argv", ["scalar_phase_d", "--menhir-url", URL, "--neo4j-uri",
                                      "bolt://127.0.0.1:17999", "--max-wait-s", "0",
                                      "--settle-s", "0", "--out", str(tmp_path / "pd.json")])
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert exc.value.code == 0
    doc = _manifest(tmp_path / "pd.ingestion-manifest.json")
    assert doc["kind"] == "scalar-phase-d"
    assert doc["graph"]["kept"] is True
    assert len(calls) == 1


def test_sprint_manifest_writer_uses_container_and_census(monkeypatch, tmp_path: Path, calls) -> None:
    mod = _load_script("run_longitudinal_sprint_bench")
    monkeypatch.setattr(mod, "graph_settings",
                        lambda graph, env: {"neo4j_name": "menhir-sprint-v2", "bolt": "18195"})
    monkeypatch.setattr(im, "graph_census", lambda container, env: {"available": True, "container": container})
    args = argparse.Namespace(graph="builds/sprint-v2.yaml", arms="a", repeats=1, model="m",
                              server_chat_model="s")
    prov = {"fixture_path": "f.json", "fixture_sha256": "x", "run_id": "r", "menhir_commit": "abc"}
    path = mod._write_sprint_ingest_manifest(tmp_path, args, prov, {"campaign": {"stopped_early": False}})
    assert path == tmp_path / "ingestion-manifest.json"
    doc = _manifest(path)
    assert doc["kind"] == "sprint-v2"
    assert doc["graph"]["kept"] is True
    assert doc["graph"]["neo4j_container"] == "menhir-sprint-v2"
    assert doc["graph"]["census"]["container"] == "menhir-sprint-v2"
    assert doc["code"]["menhir"] == prov
    assert len(calls) == 1
