"""Ingestion manifest for one LongMemEval graph build (Menhir ADR 0011, section 7).

One versioned JSON record per built graph that says what produced it and what it contains, so
a kept graph can be reused, compared or migrated without a hand-written manifest:

* code: Menhir and bench checkouts (``checkout_state``), the Menhir and graphiti-fork package
  versions read from the serving venv, and the graphiti fork's commit when the install records
  one;
* configuration: the build's latest attempt and its ingest phase settings, from
  ``graph-provenance-<name>.json``;
* inputs: the fixture hash, item and question-type counts, namespaces;
* outputs: per-question totals from the ingest manifest rows, and a whole-graph census
  (nodes by label, relationships by type, embedding size) read from Neo4j;
* cost: ``run_llm_usage.json`` when the build wrote one;
* snapshots: archives added later with ``add-snapshot`` (sha256 and size);
* ``unavailable``: what ADR 0011 asks for that this build cannot record, with the reason.

Every input file is referenced by path and sha256. A part that cannot be read is recorded as
``{"available": false, "reason": ...}``; nothing is guessed.

Verbs::

    ingest_manifest.py write --out M --provenance P --rows R [--llm-usage U] --menhir-py PY
        --menhir-root DIR --bench-root DIR --neo4j-container NAME --neo4j-image IMG
        [--embed-model M] [--reranker-provider P]
    ingest_manifest.py add-snapshot M ARCHIVE [--label L]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # run by path, as the build runs its lib tools
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from archolith_bench.core import neo4j as core_neo4j  # noqa: E402
from archolith_bench.core.evidence import checkout_state  # noqa: E402

SCHEMA_VERSION = "ingest-manifest/1"

PACKAGES = ("archolith-menhir", "archolith-graphiti-core")

# Summed across the per-question rows ingest.py writes.
ROW_TOTAL_KEYS = (
    "turns", "episodes", "ready", "failed_remaining", "failed_requeued", "provider_requeued",
    "enrichment_llm_tasks", "processing_attempts", "turn_evidence", "typed_assertions",
    "scalar_views", "scalar_history_views", "user_founded_scalar_views", "scalar_states_written",
    "consolidation_llm_calls", "event_llm_calls", "scalar_llm_calls", "user_turns_submitted",
)

# ADR 0011 replay material the bench cannot observe: Menhir would have to capture it while it
# runs, and what to keep is the ADR's open owner decision 2 (replay material and retention).
UNAVAILABLE = {
    "raw_extraction_payloads": "pre-resolution LLM extraction requests/responses are not captured by Menhir",
    "per_call_sampling_parameters": "Menhir does not record per-call temperature/seed/settings",
    "provider_system_fingerprint": "Menhir does not record the provider's system_fingerprint per call",
    "rejected_merge_candidates": "rejected entity-resolution candidates are not persisted by Menhir",
}

# RECORD lists a hash for every installed file, so its sha256 identifies the installed build
# even when pip recorded no commit (a wheel install).
_PACKAGE_PROBE = r"""
import hashlib, json, importlib.metadata as m
out = {}
for name in %r:
    try:
        dist = m.distribution(name)
    except m.PackageNotFoundError:
        out[name] = {"installed": False}
        continue
    raw = dist.read_text("direct_url.json")
    record = dist.read_text("RECORD")
    out[name] = {"installed": True, "version": dist.version, "direct_url": json.loads(raw) if raw else None,
                 "record_sha256": hashlib.sha256(record.encode("utf-8")).hexdigest() if record else None}
print(json.dumps(out))
"""

CENSUS_QUERIES = {
    "nodes_total": "MATCH (n) RETURN count(n)",
    "relationships_total": "MATCH ()-[r]->() RETURN count(r)",
    "nodes_by_label": "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) ORDER BY label",
    "relationships_by_type": "MATCH ()-[r]->() RETURN type(r), count(*) ORDER BY type(r)",
    "entity_embedding_size": (
        "MATCH (n:Entity) WHERE n.name_embedding IS NOT NULL RETURN size(n.name_embedding) LIMIT 1"
    ),
}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason}


def file_ref(path: Path) -> dict[str, Any]:
    """``{path, sha256, bytes}`` for an input or snapshot file, or unavailable when absent."""
    if not path.is_file():
        return {"path": path.as_posix(), **_unavailable("file not found")}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": path.as_posix(), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ---- code ----

def package_versions(menhir_py: str, root: Path) -> dict[str, Any]:
    """Versions of the Menhir and graphiti-fork packages in the serving interpreter.

    ``commit`` is the VCS commit pip recorded (``direct_url.json``), the checkout commit for an
    editable install of a local tree, or unavailable with the reason (e.g. a wheel install).
    """
    try:
        proc = subprocess.run([menhir_py, "-I", "-c", _PACKAGE_PROBE % (PACKAGES,)], cwd=str(root),
                              capture_output=True, text=True, check=False)
    except OSError as exc:
        return _unavailable(f"cannot run {menhir_py}: {exc}")
    if proc.returncode != 0:
        return _unavailable(f"package probe failed (rc {proc.returncode}): {(proc.stderr or '').strip()[-300:]}")
    try:
        found = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return _unavailable("package probe printed no JSON")
    return {name: _package_record(found.get(name) or {"installed": False}) for name in PACKAGES}


def _package_record(info: dict[str, Any]) -> dict[str, Any]:
    if not info.get("installed"):
        return {"installed": False}
    record: dict[str, Any] = {"installed": True, "version": info.get("version"),
                              "record_sha256": info.get("record_sha256")}
    direct = info.get("direct_url") or {}
    url = str(direct.get("url") or "")
    vcs = direct.get("vcs_info") or {}
    if vcs.get("commit_id"):
        record.update(install="vcs", url=url, commit=vcs["commit_id"])
    elif (direct.get("dir_info") or {}).get("editable") and url.startswith("file:"):
        tree = Path(_file_url_path(url))
        state = checkout_state(tree)
        record.update(install="editable", tree=tree.as_posix(), commit=state["commit"], dirty=state["dirty"])
    elif direct:
        record.update(install="direct-url", url=url, commit="unavailable: direct_url.json records no commit")
    else:
        record.update(install="index-or-wheel",
                      commit="unavailable: installed without direct_url.json (no VCS information)")
    return record


def _file_url_path(url: str) -> str:
    from urllib.parse import unquote, urlparse

    path = unquote(urlparse(url).path)
    # file:///C:/x parses to /C:/x on Windows.
    if len(path) > 2 and path[0] == "/" and path[2] == ":":
        path = path[1:]
    return path


# ---- graph census ----

def _cypher(container: str, query: str, env: dict[str, str]) -> list[list[str]] | None:
    cenv = {**env, "NEO4J_PASSWORD": core_neo4j.password(env)}
    cmd = ["docker", "exec", "-e", "NEO4J_PASSWORD", container, "cypher-shell", "-u", "neo4j",
           "--format", "plain", query]
    try:
        proc = subprocess.run(cmd, env=cenv, capture_output=True, text=True, check=False, timeout=600)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    if not lines:
        return None
    return [_split_row(line) for line in lines[1:]]  # line 0 is the column header


def _split_row(line: str) -> list[str]:
    head, _, tail = line.rpartition(",")
    cells = [head, tail] if head else [tail]
    return [cell.strip().strip('"') for cell in cells]


def graph_census(container: str, env: dict[str, str]) -> dict[str, Any]:
    """Whole-graph counts from the build's Neo4j container (read-only queries)."""
    out: dict[str, Any] = {"available": True, "container": container}
    for key, query in CENSUS_QUERIES.items():
        rows = _cypher(container, query, env)
        if rows is None:
            return _unavailable(f"cypher-shell query failed for {key} on {container}")
        try:
            if key.endswith("_by_label") or key.endswith("_by_type"):
                out[key] = {row[0]: int(row[1]) for row in rows if len(row) == 2}
            else:
                out[key] = int(rows[0][-1]) if rows else None
        except ValueError:
            return _unavailable(f"unparseable cypher-shell output for {key}")
    return out


# ---- inputs and outputs from the build's own records ----

def provenance_part(path: Path) -> dict[str, Any]:
    ref = file_ref(path)
    if "sha256" not in ref:
        return ref
    document = _read_json(path)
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
    ref = file_ref(path)
    if "sha256" not in ref:
        return ref
    rows = [row for row in _read_json(path) if isinstance(row, dict)]
    totals = {key: sum(int(row.get(key) or 0) for row in rows) for key in ROW_TOTAL_KEYS}
    by_type: dict[str, int] = {}
    for row in rows:
        by_type[str(row.get("question_type") or "")] = by_type.get(str(row.get("question_type") or ""), 0) + 1
    return {
        **ref,
        "item_count": len(rows),
        "question_type_distribution": dict(sorted(by_type.items())),
        "question_ids": [str(row.get("question_id") or "") for row in rows],
        "namespaces": [str(row.get("namespace") or "") for row in rows],
        "drain_timed_out_items": sum(1 for row in rows if row.get("drain_timed_out")),
        "totals": totals,
    }


def usage_part(path: Path | None) -> dict[str, Any]:
    if path is None:
        return _unavailable("no LLM usage summary for this build")
    ref = file_ref(path)
    if "sha256" not in ref:
        return {**ref, "reason": "run_llm_usage.json was not written (no telemetry db, or the summary failed)"}
    return {**ref, "summary": _read_json(path)}


def build(args: argparse.Namespace, env: dict[str, str]) -> dict[str, Any]:
    menhir_root, bench_root = Path(args.menhir_root), Path(args.bench_root)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _now(),
        "references": {"adr": "Menhir ADR 0011 (deterministic, versioned, replayable ingestion), section 7"},
        "code": {
            "menhir_checkout": {"root": menhir_root.as_posix(), **checkout_state(menhir_root)},
            "bench_checkout": {"root": bench_root.as_posix(), **checkout_state(bench_root)},
            "packages": package_versions(args.menhir_py, menhir_root),
        },
        "services": {
            "neo4j_container": args.neo4j_container,
            "neo4j_image": args.neo4j_image,
            "embed_model": args.embed_model,
            "reranker_provider": args.reranker_provider,
        },
        "graph_provenance": provenance_part(Path(args.provenance)),
        "ingest": rows_part(Path(args.rows)),
        "graph_census": graph_census(args.neo4j_container, env),
        "llm_usage": usage_part(Path(args.llm_usage) if args.llm_usage else None),
        "snapshots": [],
        "unavailable": dict(UNAVAILABLE),
    }


def _write_atomic(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def add_snapshot(manifest: Path, archive: Path, label: str | None) -> dict[str, Any]:
    document = _read_json(manifest)
    ref = file_ref(archive)
    if "sha256" not in ref:
        raise SystemExit(f"snapshot archive not found: {archive}")
    document.setdefault("snapshots", []).append({**ref, "label": label, "added_at": _now()})
    _write_atomic(manifest, document)
    return document


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="verb", required=True)
    write = sub.add_parser("write", help="write the manifest for a finished build")
    write.add_argument("--out", required=True)
    write.add_argument("--provenance", required=True, help="graph-provenance-<name>.json")
    write.add_argument("--rows", required=True, help="the build's per-question manifest JSON")
    write.add_argument("--llm-usage", help="run_llm_usage.json, when the build wrote one")
    write.add_argument("--menhir-py", required=True, help="the serving tree's Python interpreter")
    write.add_argument("--menhir-root", required=True, help="the serving Menhir tree")
    write.add_argument("--bench-root", required=True)
    write.add_argument("--neo4j-container", required=True)
    write.add_argument("--neo4j-image", required=True)
    write.add_argument("--embed-model")
    write.add_argument("--reranker-provider")
    snap = sub.add_parser("add-snapshot", help="record a preserved archive's sha256 and size")
    snap.add_argument("manifest")
    snap.add_argument("archive")
    snap.add_argument("--label")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.verb == "write":
        out = Path(args.out)
        document = build(args, dict(os.environ))
        # A resumed build rewrites the manifest; snapshots recorded against the graph survive.
        if out.is_file():
            document["snapshots"] = list(_read_json(out).get("snapshots") or [])
        _write_atomic(out, document)
        print(args.out)
    else:
        add_snapshot(Path(args.manifest), Path(args.archive), args.label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
