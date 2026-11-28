"""Serve a Menhir tree over an already-built graph for one staged run (replaces recall_ab.sh).

The tree's own source is served (``PYTHONPATH=<tree>/src``), with the tree's venv when it has one,
over the Neo4j a build YAML names. It never creates, resets or writes the graph; the server is
stopped when the run ends.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ..build.config import apply_env_overrides, resolve_yaml, resolved_record
from ..core import serve as core_serve
from ..core.serve import Launch, ServeError, http_ok, serve_bin  # noqa: F401 - re-exported for callers

# config.sh's default for LME_NEO4J_PW (a local throwaway graph password, not a credential).
_DEFAULT_NEO4J_PW = "lmedata123"


def graph_settings(build_yaml: str | Path, environ: dict[str, str]) -> dict[str, str]:
    """The graph a build YAML (plus its LME_* env overrides) built: bolt port and embedder."""
    config, _, _ = apply_env_overrides(resolve_yaml(build_yaml), environ)
    return {
        "bolt": str(config["container"]["bolt"]),
        "neo4j_name": str(config["container"]["neo4j_name"]),
        "embed_model": str(config["extraction"]["embed_model"]),
        "service_tier": str(config["extraction"]["service_tier"]),
        "neo4j_password": environ.get("LME_NEO4J_PW") or _DEFAULT_NEO4J_PW,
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


def serve_env(
    tree: Path,
    *,
    port: int,
    graph: dict[str, str],
    openai_key: str,
    log_dir: Path,
    telemetry_db: Path,
    env_file: Path,
    base: dict[str, str],
) -> dict[str, str]:
    """The recall serve's environment: recall_ab.sh's exports, read path only."""
    env = dict(base)
    env.update({
        "PYTHONPATH": str(tree / "src"),
        "ENV_FILE": str(env_file),
        "MENHIR_LOG_DIR": str(log_dir),
        "MENHIR_BENCHMARK_MODE": "1",
        "MENHIR_API_HOST": "127.0.0.1",
        "MENHIR_API_PORT": str(port),
        "MENHIR_MCP_TELEMETRY_DB": str(telemetry_db),
        "MENHIR_OPENAI_SERVICE_TIER": graph["service_tier"],
        "OTEL_SDK_DISABLED": "true",
        "LANGFUSE_TRACING_ENABLED": "false",
        "LANGFUSE_PUBLIC_KEY": "",
        "LANGFUSE_SECRET_KEY": "",
        "LANGFUSE_HOST": "",
        "MENHIR_OPERATOR_KEY": "",
        "MENHIR_AGENT_KEY": "",
        "MENHIR_READONLY_KEY": "",
        "MENHIR_API_KEY": "",
        "NEO4J_URI": f"bolt://localhost:{graph['bolt']}",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": graph["neo4j_password"],
        "NEO4J_DATABASE": "neo4j",
        # Recall embeds the query, so it needs the embedder the graph was built with.
        "GRAPHITI_EMBED_PROVIDER": "openai",
        "MEMORY_GRAPHITI_EMBED_PROVIDER": "openai",
        "OPENAI_API_KEY": openai_key,
        "OPENAI_EMBED_MODEL": graph["embed_model"],
    })
    return env


@contextmanager
def served_menhir(
    tree: Path,
    *,
    port: int,
    graph: dict[str, str],
    openai_key: str,
    out_dir: Path,
    menhir_bin: str | None,
    base: dict[str, str] | None = None,
    health_tries: int = 90,
    env_overrides: dict[str, str] | None = None,
) -> Iterator[str]:
    """Serve ``tree`` on 127.0.0.1:``port`` over ``graph``; yields the URL, stops on exit.

    ``env_overrides`` is applied after :func:`serve_env`, for callers that need the write
    path (e.g. the sprint bench turns MENHIR_BENCHMARK_MODE off so enrichment maintenance runs).
    """
    tree = Path(tree)
    if not (tree / "src" / "menhir").is_dir():
        raise ServeError(f"no src/menhir under {tree}")
    if not openai_key:
        raise ServeError("serving needs OPENAI_API_KEY (recall embeds the query)")
    log_dir = out_dir / "menhir-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    # core.serve overrides ENV_FILE with its own fresh empty file; this value is never used.
    env = serve_env(tree, port=port, graph=graph, openai_key=openai_key, log_dir=log_dir,
                    telemetry_db=out_dir / "mcp_telemetry.db", env_file=Path(os.devnull),
                    base=dict(os.environ if base is None else base))
    env.update(env_overrides or {})
    launch = Launch.tree(tree, port=port, fallback_bin=menhir_bin)
    with core_serve.served_menhir(launch, port=port, env=env, health_s=health_tries * 2,
                                  bolt_uri=f"bolt://localhost:{graph['bolt']}") as served:
        yield served.url
