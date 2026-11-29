"""Ingestion manifest: the record every bench ingest writes (Menhir ADR 0011, section 7).

An ingest is the paid part of a benchmark. The manifest says what produced a graph and what it
holds, so a kept graph can be reused instead of paying for the ingest again, and a thrown-away
one still leaves its cost and provenance behind. Every bench or fixture path that ingests into
Menhir (or Graphiti directly) calls :func:`write_ingest_manifest` once per run;
``tests/test_ingest_manifest_rule.py`` holds new ingest paths to that.

Shared sections, filled here: ``code`` (Menhir provenance, bench checkout, the serving venv's
Menhir and graphiti-fork packages), ``graph`` (kept or not, container, volume, namespaces and an
optional whole-graph census), ``llm_usage``, ``snapshots`` (kept across rewrites) and
``unavailable``. A caller adds its own sections (inputs, outputs, run settings) through
``sections``. A part that cannot be read is ``{"available": false, "reason": ...}``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from archolith_bench.core import neo4j as core_neo4j
from archolith_bench.core.evidence import checkout_state

SCHEMA_VERSION = "ingest-manifest/1"

PACKAGES = ("archolith-menhir", "archolith-graphiti-core")

BENCH_ROOT = Path(__file__).resolve().parents[2]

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


STATUSES = ("completed", "failed")


@dataclass
class IngestLedger:
    """What a run actually wrote and actually removed, recorded as it happens.

    Required because ``kept`` taken from cleanup flags was wrong both ways: a dry-run or failed
    reset left a graph recorded as gone, and an external teardown removed one recorded as kept.
    Ingest code calls :meth:`wrote` for each namespace it writes into and :meth:`removed` with the
    reset's own success result; a run that raises still has the record so far.
    """

    written: list[str] = field(default_factory=list)
    reset_confirmed: list[str] = field(default_factory=list)

    def wrote(self, namespace: str) -> None:
        if namespace not in self.written:
            self.written.append(namespace)

    def removed(self, namespace: str, ok: object) -> None:
        """Record a reset; only an explicit ``True`` counts (``None`` or a failure does not)."""
        if ok is True and namespace not in self.reset_confirmed:
            self.reset_confirmed.append(namespace)

    @property
    def kept(self) -> bool:
        """True when any written namespace was not confirmed removed."""
        return any(ns not in self.reset_confirmed for ns in self.written)

    def graph(self, **extra: Any) -> dict[str, Any]:
        """The manifest ``graph`` section for this ledger, plus *extra* keys (container, uri...)."""
        return {"kept": self.kept, "namespaces": list(self.written),
                "reset_confirmed": list(self.reset_confirmed), **extra}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def unavailable(reason: str) -> dict[str, Any]:
    return {"available": False, "reason": reason}


def file_ref(path: Path | str) -> dict[str, Any]:
    """``{path, sha256, bytes}`` for an input or snapshot file, or unavailable when absent."""
    path = Path(path)
    if not path.is_file():
        return {"path": path.as_posix(), **unavailable("file not found")}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": path.as_posix(), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---- code ----

def package_versions(menhir_py: str, root: Path | str) -> dict[str, Any]:
    """Versions of the Menhir and graphiti-fork packages in the serving interpreter.

    ``commit`` is the VCS commit pip recorded (``direct_url.json``), the checkout commit for an
    editable install of a local tree, or unavailable with the reason (e.g. a wheel install).
    """
    try:
        proc = subprocess.run([menhir_py, "-I", "-c", _PACKAGE_PROBE % (PACKAGES,)], cwd=str(root),
                              capture_output=True, text=True, check=False)
    except OSError as exc:
        return unavailable(f"cannot run {menhir_py}: {exc}")
    if proc.returncode != 0:
        return unavailable(f"package probe failed (rc {proc.returncode}): {(proc.stderr or '').strip()[-300:]}")
    try:
        found = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return unavailable("package probe printed no JSON")
    return {name: package_record(found.get(name) or {"installed": False}) for name in PACKAGES}


def package_record(info: dict[str, Any]) -> dict[str, Any]:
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
    path = unquote(urlparse(url).path)
    if len(path) > 2 and path[0] == "/" and path[2] == ":":  # file:///C:/x parses to /C:/x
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
    """Whole-graph counts from a Neo4j container (read-only queries via ``docker exec``)."""
    out: dict[str, Any] = {"available": True, "container": container}
    for key, query in CENSUS_QUERIES.items():
        rows = _cypher(container, query, env)
        if rows is None:
            return unavailable(f"cypher-shell query failed for {key} on {container}")
        try:
            if key.endswith("_by_label") or key.endswith("_by_type"):
                out[key] = {row[0]: int(row[1]) for row in rows if len(row) == 2}
            else:
                out[key] = int(rows[0][-1]) if rows else None
        except ValueError:
            return unavailable(f"unparseable cypher-shell output for {key}")
    return out


# ---- the manifest ----

def usage_part(path: Path | str | None) -> dict[str, Any]:
    if path is None:
        return unavailable("this run has no LLM usage summary for the ingest")
    ref = file_ref(path)
    if "sha256" not in ref:
        return {**ref, "reason": "LLM usage summary was not written"}
    return {**ref, "summary": read_json(path)}


def build_manifest(
    *,
    kind: str,
    graph: dict[str, Any],
    menhir: dict[str, Any] | None = None,
    menhir_py: str | None = None,
    menhir_root: Path | str | None = None,
    census: bool = False,
    env: dict[str, str] | None = None,
    llm_usage: Path | str | None = None,
    sections: dict[str, Any] | None = None,
    bench_root: Path | str = BENCH_ROOT,
    status: str = "completed",
) -> dict[str, Any]:
    """The manifest document; see the module docstring for the sections.

    *kind* names the path (``lme-build``, ``memory-harness``, ``f5``...). *graph* must say
    whether the graph is ``kept`` for reuse. *menhir* is the run's Menhir provenance
    (``served_menhir_provenance`` or ``menhir_code_provenance``); *menhir_py* (with
    *menhir_root*) is the interpreter that served it, when the run launched it. *census* reads
    the graph from ``graph["neo4j_container"]``, which must still be up. *status* is
    ``completed``, or ``failed`` for a run that raised after it started ingesting.
    """
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, not {status!r}")
    if "kept" not in graph:
        raise ValueError("graph['kept'] is required: a reader must know whether the graph can be reused")
    graph = dict(graph)
    if census:
        container = graph.get("neo4j_container")
        graph["census"] = (graph_census(container, dict(env if env is not None else os.environ))
                           if container else unavailable("no Neo4j container named"))
    else:
        graph.setdefault("census", unavailable("this run did not read the graph (no census requested)"))
    if menhir_py:
        packages = package_versions(menhir_py, menhir_root or BENCH_ROOT)
    else:
        packages = unavailable("this run did not launch Menhir, so its serving packages were not probed")
    document: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "status": status,
        "generated_at": _now(),
        "references": {"adr": "Menhir ADR 0011 (deterministic, versioned, replayable ingestion), section 7"},
        "code": {
            "menhir": menhir if menhir is not None else unavailable("no Menhir provenance given"),
            "bench_checkout": {"root": Path(bench_root).as_posix(), **checkout_state(bench_root)},
            "packages": packages,
        },
        "graph": graph,
        "llm_usage": usage_part(llm_usage),
        "snapshots": [],
        "unavailable": dict(UNAVAILABLE),
    }
    for key, value in (sections or {}).items():
        if key in document:
            raise ValueError(f"section {key!r} is a shared manifest section")
        document[key] = value
    return document


def _write_atomic(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _graph_identity(document: dict[str, Any]) -> tuple | None:
    graph = document.get("graph") or {}
    if not (graph.get("neo4j_container") or graph.get("volume")):
        return None  # nothing names the graph, so a rewrite cannot be shown to be the same one
    return document.get("kind"), graph.get("neo4j_container"), graph.get("volume")


def write_document(out: Path | str, document: dict[str, Any]) -> Path:
    """Write *document*. A rewrite of the same graph (e.g. a resumed build) keeps its snapshots.

    Snapshots are kept only when the old manifest names the same kind, container and volume;
    otherwise they belong to another graph and are dropped with a warning.
    """
    out = Path(out)
    if out.is_file():
        try:
            previous = read_json(out)
            snapshots = list(previous.get("snapshots") or [])
        except (OSError, ValueError, AttributeError):
            previous, snapshots = {}, []
        identity = _graph_identity(document)
        if snapshots and identity is not None and identity == _graph_identity(previous):
            document["snapshots"] = snapshots
        elif snapshots:
            print(f"WARN: {out}: dropping {len(snapshots)} snapshot(s) recorded for a different graph",
                  file=sys.stderr)
    _write_atomic(out, document)
    return out


def write_ingest_manifest(out: Path | str, **kwargs: Any) -> Path:
    """Build (see :func:`build_manifest`) and write the manifest to *out*."""
    return write_document(out, build_manifest(**kwargs))


def write_ingest_manifest_safely(out: Path | str, **kwargs: Any) -> Path | None:
    """:func:`write_ingest_manifest` for a run whose ingest already finished: a failure warns.

    Required because a manifest error must not throw away a result that has already been paid
    for; the warning names the missing manifest instead.
    """
    try:
        return write_ingest_manifest(out, **kwargs)
    except Exception as exc:  # noqa: BLE001 - see docstring
        print(f"WARNING: ingestion manifest not written ({out}): {exc}", file=sys.stderr)
        return None


def add_snapshot(manifest: Path | str, archive: Path | str, label: str | None = None) -> dict[str, Any]:
    """Record a preserved archive (sha256 and size) in an existing manifest."""
    document = read_json(manifest)
    ref = file_ref(archive)
    if "sha256" not in ref:
        raise FileNotFoundError(f"snapshot archive not found: {archive}")
    document.setdefault("snapshots", []).append({**ref, "label": label, "added_at": _now()})
    _write_atomic(Path(manifest), document)
    return document
