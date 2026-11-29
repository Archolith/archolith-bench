"""Every bench path that ingests into a Menhir graph writes an ingestion manifest (Menhir ADR 0011).

The manifest is what lets a later run reuse a paid ingest instead of rebuilding it. This test
scans non-test bench code for ingest primitives and the library entry points that wrap them.
Each file that matches must name the file that writes its manifest, or sit on the exempt list
with a reason. A new ingest path fails here until it does one or the other.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ("archolith_bench", "scripts")

# Ingest primitives, plus the library entry points that call them for a harness or script.
INGEST = re.compile(
    r"\.(ingest|ingest_raw|run_phase3|add_episode)\(|/api/memory|queue_episode"
    r"|\b(run_memory_ab|run_phase3|run_scalar_state|run_phase_d|run_scenario_suite"
    r"|run_bootstrap_hygiene|run_l4_artifacts|run_l4_benchmark|BootstrapHygieneRunner)\("
)

# Ingesting file -> the file that writes its manifest.
WRITERS = {
    "archolith_bench/memory_qa/longmemeval/lib/ingest.py": "archolith_bench/memory_qa/longmemeval/build/pipeline.py",
    "archolith_bench/memory_qa/longmemeval/memory_ab.py": "archolith_bench/cli.py",
    "archolith_bench/consolidation/phase3/menhir_phase3.py": "archolith_bench/cli.py",
    "archolith_bench/consolidation/phase3/phase3_scenarios.py": "archolith_bench/cli.py",
    "archolith_bench/structured_state/scalar_state_view/menhir_scalar_state.py": "archolith_bench/cli.py",
    "archolith_bench/structured_state/scalar_state_view/scalar_phase_d.py": "scripts/scalar_phase_d.py",
    "archolith_bench/artifacts/bootstrap_hygiene/runner.py": "archolith_bench/cli.py",
    "archolith_bench/menhir_ladders.py": "archolith_bench/cli.py",
    "archolith_bench/cli.py": "archolith_bench/cli.py",
    "scripts/diagnose_mentions_provenance.py": "scripts/diagnose_mentions_provenance.py",
    "scripts/probe_phase3_sum_rate.py": "scripts/probe_phase3_sum_rate.py",
    "scripts/probe_rrf_scale.py": "scripts/probe_rrf_scale.py",
    "scripts/run_r1_live.py": "scripts/run_r1_live.py",
    "scripts/scalar_leads_authority_live.py": "scripts/scalar_leads_authority_live.py",
    "scripts/scalar_phase_d.py": "scripts/scalar_phase_d.py",
    "scripts/scalar_view_authority_live.py": "scripts/scalar_view_authority_live.py",
}

EXEMPT = {
    "archolith_bench/clients/menhir_client.py": "the HTTP client primitive; its callers write the manifest",
    "archolith_bench/memory_qa/longmemeval/staged/menhir_system.py":
        "the BackendClient primitive; only lib/ingest.py ingests through it",
    "archolith_bench/artifacts/l4/runner.py":
        "seeds artifacts through ArtifactService with no LLM extraction, so there is no paid ingest to reuse",
}

# Paths that ingest without a primitive this scan can see.
OTHER_WRITERS = {
    "scripts/run_longitudinal_sprint_bench.py": "the sprint's agents write memories over MCP add_memory",
}


def _ingesting_files() -> set[str]:
    found = set()
    for top in SCANNED:
        for path in (ROOT / top).rglob("*.py"):
            if "__pycache__" in path.parts or "fixtures" in path.parts:
                continue
            if INGEST.search(path.read_text(encoding="utf-8", errors="replace")):
                found.add(path.relative_to(ROOT).as_posix())
    return found


def test_every_ingest_path_writes_a_manifest_or_is_exempt() -> None:
    unmapped = sorted(_ingesting_files() - WRITERS.keys() - EXEMPT.keys())
    assert not unmapped, (
        f"these files ingest into Menhir but name no manifest writer: {unmapped}. Call "
        "core.ingest_manifest.write_ingest_manifest_safely after the ingest (see "
        "ADDING-A-BENCHMARK.md) and add the file to WRITERS, or to EXEMPT with a reason."
    )


def test_named_writers_write_the_manifest() -> None:
    for writer in sorted(set(WRITERS.values()) | OTHER_WRITERS.keys()):
        text = (ROOT / writer).read_text(encoding="utf-8")
        assert "write_ingest_manifest" in text, f"{writer} is named as a manifest writer but never writes one"


def test_the_lists_hold_no_stale_entries() -> None:
    live = _ingesting_files()
    stale = sorted((WRITERS.keys() | EXEMPT.keys()) - live)
    assert not stale, f"no longer ingest; drop them from the lists: {stale}"
