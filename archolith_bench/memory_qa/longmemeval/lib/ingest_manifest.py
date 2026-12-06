"""Ingestion manifest for one LongMemEval graph build (Menhir ADR 0011, section 7).

The build runs this by path at the end of ``post_ingest``, while Neo4j still serves the graph.
The shared sections (code, graph and census, usage, snapshots, unavailable) come from
``archolith_bench.core.ingest_manifest``; this adds the build's own:

* ``services``: Neo4j image, embedding model, reranker provider;
* ``graph_provenance``: path and sha256 of ``graph-provenance-<name>.json``, its identity,
  latest attempt and ingest phase;
* ``ingest``: the per-question manifest rows' item count, question types, namespaces and totals;
* ``rebuild`` (only with ``--rebuild``): what an in-place re-extraction did (``build --rebuild``).

Verbs::

    ingest_manifest.py write --out M --provenance P --rows R [--llm-usage U] --menhir-py PY
        --menhir-root DIR --bench-root DIR --neo4j-container NAME --neo4j-image IMG
        [--neo4j-volume V] [--embed-model M] [--reranker-provider P] [--kind K] [--rebuild SUMMARY.json]
    ingest_manifest.py add-snapshot M ARCHIVE [--label L]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run by path, as the build runs its lib tools
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from archolith_bench.core import ingest_manifest as core  # noqa: E402
from archolith_bench.core.evidence import served_menhir_provenance  # noqa: E402

# Summed across the per-question rows ingest.py writes.
ROW_TOTAL_KEYS = (
    "turns", "episodes", "ready", "failed_remaining", "failed_requeued", "provider_requeued",
    "enrichment_llm_tasks", "processing_attempts", "turn_evidence", "typed_assertions",
    "scalar_views", "scalar_history_views", "user_founded_scalar_views", "scalar_states_written",
    "consolidation_llm_calls", "event_llm_calls", "scalar_llm_calls", "user_turns_submitted",
)


def provenance_part(path: Path) -> dict[str, Any]:
    ref = core.file_ref(path)
    if "sha256" not in ref:
        return ref
    document = core.read_json(path)
    phases = [p for p in document.get("phases") or [] if p.get("phase") == "ingest-graph"]
    return {
        **ref,
        "identity": document.get("identity"),
        "noncanonical": bool(document.get("noncanonical")),
        "attempt_count": document.get("attempt_count"),
        "latest_attempt": document.get("latest_attempt"),
        "ingest_phase": phases[-1] if phases else None,
        "surface": document.get("surface"),
    }


def rows_part(path: Path) -> dict[str, Any]:
    ref = core.file_ref(path)
    if "sha256" not in ref:
        return ref
    rows = [row for row in core.read_json(path) if isinstance(row, dict)]
    totals = {key: sum(int(row.get(key) or 0) for row in rows) for key in ROW_TOTAL_KEYS}
    by_type: dict[str, int] = {}
    for row in rows:
        qtype = str(row.get("question_type") or "")
        by_type[qtype] = by_type.get(qtype, 0) + 1
    return {
        **ref,
        "item_count": len(rows),
        "question_type_distribution": dict(sorted(by_type.items())),
        "question_ids": [str(row.get("question_id") or "") for row in rows],
        "namespaces": [str(row.get("namespace") or "") for row in rows],
        "drain_timed_out_items": sum(1 for row in rows if row.get("drain_timed_out")),
        "totals": totals,
    }


def build(args: argparse.Namespace, env: dict[str, str]) -> dict[str, Any]:
    rows = rows_part(Path(args.rows))
    sections = {
        "services": {"embed_model": args.embed_model, "reranker_provider": args.reranker_provider},
        "graph_provenance": provenance_part(Path(args.provenance)),
        "ingest": rows,
    }
    if args.rebuild:
        sections["rebuild"] = core.read_json(Path(args.rebuild))
    return core.build_manifest(
        kind=args.kind,
        graph={"kept": True, "neo4j_container": args.neo4j_container, "neo4j_image": args.neo4j_image,
               "volume": args.neo4j_volume, "namespaces": rows.get("namespaces", [])},
        menhir=served_menhir_provenance(menhir_url=args.menhir_url, menhir_root=Path(args.menhir_root),
                                        launched_from_root=True),
        menhir_py=args.menhir_py, menhir_root=args.menhir_root,
        census=True, env=env,
        llm_usage=args.llm_usage,
        bench_root=args.bench_root,
        sections=sections,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="verb", required=True)
    write = sub.add_parser("write", help="write the manifest for a finished build")
    write.add_argument("--out", required=True)
    write.add_argument("--kind", default="lme-build")
    write.add_argument("--provenance", required=True, help="graph-provenance-<name>.json")
    write.add_argument("--rows", required=True, help="the build's per-question manifest JSON")
    write.add_argument("--llm-usage", help="run_llm_usage.json, when the build wrote one")
    write.add_argument("--menhir-py", required=True, help="the serving tree's Python interpreter")
    write.add_argument("--menhir-root", required=True, help="the serving Menhir tree")
    write.add_argument("--menhir-url")
    write.add_argument("--bench-root", required=True)
    write.add_argument("--neo4j-container", required=True)
    write.add_argument("--neo4j-image", required=True)
    write.add_argument("--neo4j-volume")
    write.add_argument("--embed-model")
    write.add_argument("--reranker-provider")
    write.add_argument("--rebuild", help="rebuild-summary.json of an in-place re-extraction, recorded as `rebuild`")
    snap = sub.add_parser("add-snapshot", help="record a preserved archive's sha256 and size")
    snap.add_argument("manifest")
    snap.add_argument("archive")
    snap.add_argument("--label")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.verb == "write":
        print(core.write_document(Path(args.out), build(args, dict(os.environ))))
    else:
        try:
            core.add_snapshot(Path(args.manifest), Path(args.archive), args.label)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
