"""Serve a Menhir tree over an already-built graph for one staged run (replaces recall_ab.sh).

The tree's own source is served (``PYTHONPATH=<tree>/src``), with the tree's venv when it has one,
over the Neo4j a build YAML names. It never creates, resets or writes the graph; the server is
stopped when the run ends.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..build.config import apply_env_overrides, resolve_yaml, resolved_record
from ....core import neo4j as core_neo4j
from ....core.serve import ServeError, http_ok, serve_bin  # noqa: F401 - re-exported for callers


def graph_settings(build_yaml: str | Path, environ: dict[str, str]) -> dict[str, str]:
    """The graph a build YAML (plus its LME_* env overrides) built: bolt port and embedder."""
    config, _, _ = apply_env_overrides(resolve_yaml(build_yaml), environ)
    return {
        "bolt": str(config["container"]["bolt"]),
        "neo4j_name": str(config["container"]["neo4j_name"]),
        "embed_model": str(config["extraction"]["embed_model"]),
        "service_tier": str(config["extraction"]["service_tier"]),
        "neo4j_password": core_neo4j.password(environ),
    }


# The build-side facts a served run records about its graph (provenance identity keys).
GRAPH_BUILD_KEYS = ("menhir_commit", "bench_commit", "surface_digest")


def graph_record(build_yaml: str | Path, environ: dict[str, str], results_dir: str | Path | None) -> dict:
    """What a served run read: the build id and Neo4j name of ``build_yaml``, plus the commits
    and surface digest its build recorded in ``<results_dir>/graph-provenance-<name>.json``.

    The served tree's commit is recorded separately (``menhir_commit``); this is the graph's
    build. Facts that cannot be read are recorded as None (``provenance: None``), never guessed.
    """
    config, overrides, _ = apply_env_overrides(resolve_yaml(build_yaml), environ)
    name = str(config["container"]["neo4j_name"])
    record: dict = {"build_id": resolved_record(build_yaml, config, overrides)["build_id"], "neo4j_name": name,
                    "provenance": None, **{f"build_{k}": None for k in GRAPH_BUILD_KEYS}}
    if not results_dir:
        return record
    path = Path(results_dir) / f"graph-provenance-{name}.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return record
    ident = doc.get("identity") if isinstance(doc.get("identity"), dict) else doc
    record["provenance"] = path.name
    for key in GRAPH_BUILD_KEYS:
        record[f"build_{key}"] = ident.get(key) or None
    return record
