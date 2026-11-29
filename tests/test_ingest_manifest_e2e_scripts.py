"""The scalar-state E2E scripts record whether their graph is kept, and the shell passes that on."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from archolith_bench.core import ingest_manifest as im
from tests.doubles import StubScalarStateClient

URL = "http://127.0.0.1:18090"
REPO = Path(__file__).resolve().parents[1]
SHELL = REPO / "scripts" / "run_scalar_state_e2e.sh"
CENSUS = {"available": True, "sentinel": "census-read"}


def _load_script(name: str):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(f"_e2e_script_{name}", REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Result:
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


class _Bolt:
    def __init__(self, *a, **kw):  # noqa: ANN002, ANN003
        pass

    def read_scalar_views(self, ns):  # noqa: ANN001, ANN201
        return [object()]

    def close(self) -> None:
        pass


def _drive(monkeypatch, tmp_path: Path, extra: list[str], *, fail: bool = False) -> dict:
    mod = _load_script("scalar_phase_d")
    stub = StubScalarStateClient()
    census_calls: list[tuple] = []

    def census(container, env):  # noqa: ANN001, ANN202
        census_calls.append((container, env.get("LME_NEO4J_PW")))
        return CENSUS

    def boom(*a, **kw):  # noqa: ANN002, ANN003
        raise RuntimeError("ingest exploded")

    stub.record_turn_evidence = boom if fail else (lambda ns, body, turn_key=None: {"turn_id": "t"})
    stub.ingest = lambda *a, **kw: {}
    stub.reset = lambda ns: None
    monkeypatch.setattr(mod, "HttpMenhirClient", lambda url: stub)
    monkeypatch.setattr(mod, "PhaseDBoltReader", _Bolt)
    monkeypatch.setattr(mod, "run_phase_d", lambda *a, **kw: _Result())
    monkeypatch.setattr(mod, "phase_d_result_to_dict", lambda r: {"ok": True})
    monkeypatch.setattr(mod, "assert_not_production", lambda u: None)
    monkeypatch.setattr(mod, "assert_not_prod", lambda u: None)
    monkeypatch.setattr(im, "graph_census", census)
    real = im.write_ingest_manifest_safely
    monkeypatch.setattr(im, "write_ingest_manifest_safely",
                        lambda out, **kw: real(out, **{**kw, "bench_root": REPO}))
    monkeypatch.setattr(sys, "argv", ["scalar_phase_d", "--menhir-url", URL, "--neo4j-uri",
                                      "bolt://127.0.0.1:17999", "--neo4j-password", "pw-x",
                                      "--max-wait-s", "0", "--settle-s", "0",
                                      "--out", str(tmp_path / "pd.json"), *extra])
    if fail:
        with pytest.raises(RuntimeError, match="ingest exploded"):
            mod.main()
    else:
        with pytest.raises(SystemExit) as exc:
            mod.main()
        assert exc.value.code == 0
    doc = json.loads((tmp_path / "pd.ingestion-manifest.json").read_text(encoding="utf-8"))
    doc["_census_calls"] = census_calls
    return doc


def test_phase_d_standalone_graph_is_kept(monkeypatch, tmp_path: Path) -> None:
    doc = _drive(monkeypatch, tmp_path, [])
    assert doc["graph"]["kept"] is True
    assert doc["status"] == "completed"
    assert "neo4j_container" not in doc["graph"]
    assert doc["_census_calls"] == []


def test_phase_d_graph_ephemeral_is_not_kept(monkeypatch, tmp_path: Path) -> None:
    doc = _drive(monkeypatch, tmp_path, ["--graph-ephemeral"])
    assert doc["graph"]["kept"] is False


def test_phase_d_container_is_recorded_and_censused(monkeypatch, tmp_path: Path) -> None:
    doc = _drive(monkeypatch, tmp_path, ["--neo4j-container", "c", "--graph-ephemeral"])
    assert doc["graph"]["neo4j_container"] == "c"
    assert doc["graph"]["census"] == CENSUS
    assert doc["_census_calls"] == [("c", "pw-x")]


def test_phase_d_failed_ingest_still_writes_failed_manifest(monkeypatch, tmp_path: Path) -> None:
    doc = _drive(monkeypatch, tmp_path, ["--graph-ephemeral"], fail=True)
    assert doc["status"] == "failed"
    assert doc["graph"]["kept"] is False
    assert doc["outputs"] == {}


def test_shell_passes_manifest_args_to_all_four_scripts() -> None:
    text = SHELL.read_text(encoding="utf-8")
    assert 'MANIFEST_ARGS=(--neo4j-container "${SS_NEO4J_NAME}")' in text
    assert re.search(r'\[ "\$\{KEEP\}" = "true" \] \|\| MANIFEST_ARGS\+=\(--graph-ephemeral\)', text)
    for script in ("diagnose_mentions_provenance.py", "scalar_leads_authority_live.py",
                   "scalar_view_authority_live.py", "scalar_phase_d.py"):
        start = text.index(script)
        call = text[start:text.index("RC=$?", start)]
        assert '"${MANIFEST_ARGS[@]}"' in call, script
        assert '--neo4j-password "${SS_NEO4J_PW}"' in call, script
