"""LongMemEval graph build: checks, Neo4j, provenance, Menhir serve, ingest and post-steps.

Moved out of build_graph.sh (P4b step 5). Two callers hand it every LME_*/MENHIR_*/BENCH_* setting
on stdin: ``python -m archolith_bench.build``, which resolves them in Python (settings.py), and
build_graph.sh, which sources config.sh (the date/suburbs smokes and the archolith-fixtures KU driver). os.environ stays exactly
the set config.sh exported: children (ingest.py takes argparse defaults from it) see what they saw before.

Usage: <NUL-separated name/value pairs on stdin> pipeline.py <limit>

The settings Menhir, the attempt record and the ingest phase receive are tables of the shell
expressions build_graph.sh used. LME_RETRY_FAILED=1 (build --retry-failed) runs retry_failed instead of a build.
LME_REBUILD=1 (build --rebuild) runs rebuild: Menhir's ``ingest-reextract`` (#469) on the existing graph.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time  # noqa: F401 - tests patch pipeline.time.sleep
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

# build/__main__ spawns pipeline.py by path; only then is the repo root missing from sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from archolith_bench.core import neo4j as core_neo4j  # noqa: E402
from archolith_bench.core import serve as core_serve  # noqa: E402
from archolith_bench.core.evidence import checkout_state  # noqa: E402
from archolith_bench.core.serve import Launch, ServeError, http_ok  # noqa: E402
from archolith_bench.core.targets import ProdBoltRefused, TargetRefused  # noqa: E402
from archolith_bench.memory_qa.longmemeval.lib import run_provenance  # noqa: E402
from archolith_bench.memory_qa.longmemeval.lib.promote import manifest_namespaces  # noqa: E402

LME_DIR = Path(__file__).resolve().parents[4] / "scripts" / "longmemeval"
LIB = Path(__file__).resolve().parents[1] / "lib"


class Die(SystemExit):
    """A refusal with build_graph.sh's message and exit status 1."""

    def __init__(self, message: str) -> None:
        super().__init__(1)
        self.message = message


def log(message: str) -> None:
    print(f"[lme-build] {message}", file=sys.stderr, flush=True)


# ---- settings -------------------------------------------------------------------------------

_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-((?:[^{}]|\{[^{}]*\})*))?\}")
_MSYS_DRIVE = re.compile(r"^/([A-Za-z])(/|$)")


def expand(expr: str, s: dict[str, str]) -> str:
    """``${A}`` and ``${A:-default}`` (default may hold one nested reference), like bash ``set -u``."""

    def sub(m: re.Match[str]) -> str:
        name, default = m.group(1), m.group(2)
        value = s.get(name)
        if default is not None and not value:
            return expand(default, s)
        if value is None:
            raise Die(f"{name}: unbound variable")
        return value

    return _REF.sub(sub, expr)


def native(value: str) -> str:
    """An MSYS path (/c/Users/...) as Windows sees it. Bash converts exported values on exec;
    values read from stdin skip that, so they are converted here."""
    if os.name != "nt":
        return value
    return _MSYS_DRIVE.sub(lambda m: f"{m.group(1).upper()}:/", value)


def read_settings(stream, environ: dict[str, str]) -> dict[str, str]:
    data = stream.read()
    if isinstance(data, str):
        data = data.encode("utf-8", "surrogateescape")
    parts = data.split(b"\0")
    if not data or len(parts) % 2 != 1 or parts[-1] != b"":
        raise Die("no settings on stdin; run python -m archolith_bench.build, not this module")
    s = dict(environ)
    for i in range(0, len(parts) - 1, 2):
        s[parts[i].decode("utf-8")] = native(parts[i + 1].decode("utf-8", "surrogateescape"))
    return s


# ---- tables (shell expressions from build_graph.sh) ---------------------------------------------

# Everything the ingest Menhir and the later steps inherit, in export order, after the rows every
# served bench Menhir shares (core.serve.bench_env: log dir, telemetry, loopback API, tracing off,
# blank keys, NEO4J_*). Values that need code (the API key, ENV_FILE, the run id) are put into the
# settings under their shell names first.
MENHIR_ENV: tuple[tuple[str, str], ...] = (
    ("ENV_FILE", "${EMPTY_ENV}"),
    # LongMemEval variant: default 'oracle' (evidence-only haystacks, ~22 turns/item vs ~494 for 's').
    ("LONGMEMEVAL_VARIANT", "${LONGMEMEVAL_VARIANT:-oracle}"),
    ("LME_NEO4J_CONTAINER", "${LME_NEO4J_NAME}"),
    ("LME_NEO4J_PW", "${LME_NEO4J_PW}"),
    ("MENHIR_PERSONAL_MEMORY_SCALAR_STATE_ENABLED", "${LME_SCALAR_STATE_ENABLED}"),
    ("MENHIR_PERSONAL_MEMORY_SCALAR_HISTORY_ENABLED", "${LME_SCALAR_HISTORY_ENABLED}"),
    # Typed-scalar vote threshold (see config.sh for the grid and the 0.67-vs-2/3 trap).
    ("MENHIR_PERSONAL_MEMORY_SCALAR_THRESHOLD", "${LME_SCALAR_THRESHOLD}"),
    ("MENHIR_CANONICAL_SELF_BINDING_MODE", "${LME_CANONICAL_SELF_BINDING_MODE}"),
    ("MENHIR_GRAPHITI_REPLAY_CAPTURE", "${LME_GRAPHITI_REPLAY_CAPTURE}"),
    ("MENHIR_PERSONAL_MEMORY_CHAT_MODEL", "${LME_EXTRACT_MODEL}"),
    ("LME_REQUIRE_TURN_EVIDENCE", "${LME_REQUIRE_TURN_EVIDENCE}"),
    ("LME_STORE_ONLY_CONTEXT", "${LME_STORE_ONLY_CONTEXT}"),
    ("LME_ASSISTANT_STORE_ONLY", "${LME_ASSISTANT_STORE_ONLY}"),
    ("MENHIR_MAX_LLM_CALLS_PER_JOB", "${LME_MAX_LLM_CALLS_PER_JOB}"),
    ("MENHIR_ANCHORED_TIME_RESOLVER", "${LME_ANCHORED_TIME_RESOLVER}"),
    ("MENHIR_ANCHORED_TIME_MODEL", "${LME_ANCHORED_TIME_MODEL}"),
    ("MENHIR_ANCHORED_TIME_ATTACH_MODEL", "${LME_ANCHORED_TIME_ATTACH_MODEL}"),
    ("MENHIR_OPENAI_SERVICE_TIER", "${LME_OPENAI_SERVICE_TIER}"),
    # ingest.py uses the same value for its namespace window (one active episode per namespace).
    ("MENHIR_INGEST_CONCURRENCY", "${LME_INGEST_CONCURRENCY}"),
    ("MENHIR_PERSONAL_MEMORY_CONSOLIDATION_AUDIT_ENABLED", "${LME_CONSOLIDATION_AUDIT_ENABLED}"),
    ("MENHIR_PERSONAL_MEMORY_RECALL_AUDIT_ENABLED", "${LME_RECALL_AUDIT_ENABLED}"),
    ("MENHIR_LOG_LEVEL", "${MENHIR_LOG_LEVEL:-${LME_MENHIR_LOG_LEVEL}}"),
    ("MENHIR_BENCH_RESULTS_ROOT", "${BENCH_DIR}/results"),
    ("MENHIR_BENCH_ACTIVE_RUN_ID", "${RESULTS_DIR_NAME}"),
    ("LME_NEO4J_HTTP_URL", "http://localhost:${LME_HTTP}"),
)

_PROVIDER_ENV: dict[str, tuple[tuple[str, str], ...]] = {
    "openai": (
        ("GRAPHITI_LLM_PROVIDER", "openai"), ("MEMORY_GRAPHITI_PROVIDER", "openai"),
        ("LLM_CHAT_PROVIDER", "openai"), ("MEMORY_CHAT_PROVIDER", "openai"),
        ("GRAPHITI_RERANKER_PROVIDER", "openai"), ("MEMORY_GRAPHITI_RERANKER_PROVIDER", "openai"),
    ),
    "local": (
        ("GRAPHITI_LLM_PROVIDER", "local"), ("MEMORY_GRAPHITI_PROVIDER", "local"),
        ("LLM_CHAT_PROVIDER", "local"), ("MEMORY_CHAT_PROVIDER", "local"),
        ("GRAPHITI_RERANKER_PROVIDER", "local"), ("MEMORY_GRAPHITI_RERANKER_PROVIDER", "local"),
        ("LOCAL_LLM_BASE_URL", "${LME_EXTRACT_BASE_URL}"),
        ("LOCAL_LLM_API_KEY", "${LME_EXTRACT_API_KEY}"),
        ("LOCAL_LLM_CHAT_MODEL", "${LME_EXTRACT_MODEL}"),
    ),
}

_EMBED_ENV: tuple[tuple[str, str], ...] = (
    ("GRAPHITI_EMBED_PROVIDER", "openai"), ("MEMORY_GRAPHITI_EMBED_PROVIDER", "openai"),
    ("OPENAI_API_KEY", "${OPENAI_KEY}"),
    ("OPENAI_CHAT_MODEL", "${LME_EXTRACT_MODEL}"),
    ("OPENAI_EMBED_MODEL", "${LME_EMBED_MODEL}"),
)

# The attempt record ``run_provenance.py begin`` checks. "int" and "bool" render unquoted, as the
# heredoc did. RETRY_RECORD_KEYS is the subset ``check-retry`` compares.
ATTEMPT_RECORD: tuple[tuple[str, str, str], ...] = (
    ("container", "${LME_NEO4J_NAME}", "str"),
    ("volume", "${LME_NEO4J_VOL}", "str"),
    ("volume_pre_existed", "${VOLUME_PRE_EXISTED}", "bool"),
    ("graph_fresh", "${GRAPH_FRESH}", "bool"),
    ("require_fresh", "${LME_REQUIRE_FRESH}", "int"),
    ("resumed", "${LME_RESUME}", "int"),
    ("dataset", "${LME_DATASET}", "str"),
    ("variant", "${LONGMEMEVAL_VARIANT}", "str"),
    ("fixture_sha256", "${LME_FIXTURE_SHA256:-}", "str"),
    ("fixture_count", "${LME_FIXTURE_COUNT:-0}", "int"),
    ("fixture", "${LME_FIXTURE_PATH:-}", "str"),
    ("requested_items", "${LIMIT}", "int"),
    ("ingest_target_items", "${INGEST_TARGET}", "int"),
    ("namespace_prefix", "${LME_NS_PREFIX}", "str"),
    ("segmentation", "${LME_SEGMENTATION}", "str"),
    ("ingest_concurrency", "${LME_INGEST_CONCURRENCY}", "int"),
    ("counter_state_enabled", "${LME_COUNTER_STATE_ENABLED}", "int"),
    ("event_history_enabled", "${LME_EVENT_HISTORY_ENABLED}", "int"),
    ("scalar_state_enabled", "${LME_SCALAR_STATE_ENABLED}", "int"),
    ("scalar_history_enabled", "${LME_SCALAR_HISTORY_ENABLED}", "int"),
    ("scalar_consolidation_k", "${LME_SCALAR_CONSOLIDATION_K}", "int"),
    ("scalar_threshold", "${LME_SCALAR_THRESHOLD}", "str"),
    ("canonical_self_binding_mode", "${LME_CANONICAL_SELF_BINDING_MODE}", "str"),
    ("graphiti_replay_capture", "${LME_GRAPHITI_REPLAY_CAPTURE}", "int"),
    ("extract_model", "${LME_EXTRACT_MODEL}", "str"),
    ("anchored_time_resolver_enabled", "${LME_ANCHORED_TIME_RESOLVER}", "int"),
    ("anchored_time_model", "${LME_ANCHORED_TIME_MODEL}", "str"),
    ("anchored_time_attach_model", "${LME_ANCHORED_TIME_ATTACH_MODEL}", "str"),
    ("openai_service_tier", "${LME_OPENAI_SERVICE_TIER}", "str"),
    ("max_llm_calls_per_job", "${LME_MAX_LLM_CALLS_PER_JOB}", "int"),
    ("scalar_output_required", "${LME_REQUIRE_SCALAR_OUTPUT}", "int"),
    ("turn_evidence_required", "${LME_REQUIRE_TURN_EVIDENCE}", "int"),
    ("consolidation_audit_enabled", "${LME_CONSOLIDATION_AUDIT_ENABLED}", "int"),
    ("recall_audit_enabled", "${LME_RECALL_AUDIT_ENABLED}", "int"),
    ("menhir_log_level", "${MENHIR_LOG_LEVEL:-${LME_MENHIR_LOG_LEVEL}}", "str"),
    ("menhir_commit", "${MENHIR_COMMIT}", "str"),
    ("bench_commit", "${BENCH_COMMIT}", "str"),
    ("surface_digest", "${GRAPH_SURFACE_DIGEST}", "str"),
    ("started_at", "${STARTED_AT}", "str"),
    ("build_started_at", "${STARTED_AT}", "str"),
    ("writer_model", "${WRITER_MODEL_RECORD}", "str"),
    ("writer_granularity", "${WRITER_GRANULARITY_RECORD}", "str"),
    ("writer_prompt_sha", "${WRITER_PROMPT_SHA}", "str"),
)

# run_provenance.RETRY_BEHAVIOR_KEYS + COMMIT_KEYS + surface_digest (tests/test_lme_retry_parity.py).
RETRY_RECORD_KEYS = (
    "container", "scalar_state_enabled", "counter_state_enabled", "event_history_enabled",
    "canonical_self_binding_mode", "extract_model", "anchored_time_resolver_enabled",
    "anchored_time_model", "anchored_time_attach_model", "graphiti_replay_capture", "menhir_commit", "bench_commit", "surface_digest",
)

# ``phase-start --phase ingest-graph`` settings, after the optional fixture settings.
PHASE_SETTINGS: tuple[tuple[str, str], ...] = (
    ("menhir_commit", "${MENHIR_COMMIT}"),
    ("bench_commit", "${BENCH_COMMIT}"),
    ("menhir_dirty", "${MENHIR_DIRTY}"),
    ("bench_dirty", "${BENCH_DIRTY}"),
    ("menhir_untracked", "${MENHIR_UNTRACKED_COUNT}"),
    ("bench_untracked", "${BENCH_UNTRACKED_COUNT}"),
    ("dataset", "${LME_DATASET}"),
    ("variant", "${LONGMEMEVAL_VARIANT}"),
    ("namespace_prefix", "${LME_NS_PREFIX}"),
    ("graph_fresh", "${GRAPH_FRESH}"),
    ("volume_pre_existed", "${VOLUME_PRE_EXISTED}"),
    ("require_fresh", "${LME_REQUIRE_FRESH}"),
    ("resumed", "${LME_RESUME}"),
    ("segmentation", "${LME_SEGMENTATION}"),
    ("store_only_context", "${LME_STORE_ONLY_CONTEXT}"),
    ("assistant_store_only", "${LME_ASSISTANT_STORE_ONLY}"),
    ("embed_backfill", "${LME_EMBED_BACKFILL}"),
    ("strict_failure_policy", "zero-failed-episodes-per-namespace"),
    ("ingest_target_items", "${INGEST_TARGET}"),
    ("ingest_concurrency", "${LME_INGEST_CONCURRENCY}"),
    ("counter_state_enabled", "${LME_COUNTER_STATE_ENABLED}"),
    ("event_history_enabled", "${LME_EVENT_HISTORY_ENABLED}"),
    ("scalar_state_enabled", "${LME_SCALAR_STATE_ENABLED}"),
    ("scalar_history_enabled", "${LME_SCALAR_HISTORY_ENABLED}"),
    ("scalar_consolidation_k", "${LME_SCALAR_CONSOLIDATION_K}"),
    ("scalar_consolidation_call_budget", "${LME_SCALAR_CALL_BUDGET}"),
    ("scalar_threshold", "${LME_SCALAR_THRESHOLD}"),
    ("consolidation_audit_enabled", "${LME_CONSOLIDATION_AUDIT_ENABLED}"),
    ("recall_audit_enabled", "${LME_RECALL_AUDIT_ENABLED}"),
    ("menhir_log_level", "${MENHIR_LOG_LEVEL:-${LME_MENHIR_LOG_LEVEL}}"),
    ("turn_evidence_required", "${LME_REQUIRE_TURN_EVIDENCE}"),
    ("extract_model", "${LME_EXTRACT_MODEL}"),
    ("anchored_time_resolver_enabled", "${LME_ANCHORED_TIME_RESOLVER}"),
    ("anchored_time_model", "${LME_ANCHORED_TIME_MODEL}"),
    ("anchored_time_attach_model", "${LME_ANCHORED_TIME_ATTACH_MODEL}"),
    ("openai_service_tier", "${LME_OPENAI_SERVICE_TIER}"),
    ("max_llm_calls_per_job", "${LME_MAX_LLM_CALLS_PER_JOB}"),
)


# ---- pure steps -----------------------------------------------------------------------------

def _uint(value: str) -> bool:
    return value.isdigit()


def validate(s: dict[str, str], limit: str) -> None:
    """Refuse bad settings before Docker or any paid call. Sets INGEST_TARGET and LIMIT."""
    if s.get("LME_CANONICAL_SELF_BINDING_MODE") not in ("off", "observe", "enforce"):
        raise Die("LME_CANONICAL_SELF_BINDING_MODE must be off, observe, or enforce")
    if s.get("LME_GRAPHITI_REPLAY_CAPTURE") not in ("0", "1"):
        raise Die("LME_GRAPHITI_REPLAY_CAPTURE must be 0 or 1")
    for name in ("LME_COUNTER_STATE_ENABLED", "LME_SCALAR_STATE_ENABLED", "LME_EVENT_HISTORY_ENABLED"):
        if s.get(name) not in ("0", "1"):
            raise Die("processing lane settings must be 0 or 1")
    # Menhir removed the consolidation counter lane (2026-10-28); kept as a setting so earlier
    # graphs' provenance (counter_state_enabled=0) resumes.
    if s["LME_COUNTER_STATE_ENABLED"] != "0":
        raise Die("LME_COUNTER_STATE_ENABLED=1: Menhir removed the consolidation counter lane (2026-10-28)")
    if s["LME_EVENT_HISTORY_ENABLED"] != "0":
        raise Die("LME_EVENT_HISTORY_ENABLED=1: Menhir archived the event-history lane (2026-10-28)")
    if s.get("LME_ANCHORED_TIME_RESOLVER") not in ("0", "1"):
        raise Die("LME_ANCHORED_TIME_RESOLVER must be 0 or 1")
    # The resolver uses the extraction client, so a local endpoint would get the OpenAI model name.
    if s.get("LME_EXTRACT_PROVIDER") != "openai" and s["LME_ANCHORED_TIME_RESOLVER"] != "0":
        raise Die("anchored time needs LME_EXTRACT_PROVIDER=openai; set LME_ANCHORED_TIME_RESOLVER=0 for local extraction")
    concurrency = s.get("LME_INGEST_CONCURRENCY", "")
    if not _uint(concurrency) or int(concurrency) == 0:
        raise Die("LME_INGEST_CONCURRENCY must be a positive integer")
    if s.get("LME_RESUME") not in ("0", "1"):
        raise Die("LME_RESUME must be 0 or 1")
    stop_after = s.get("LME_INGEST_STOP_AFTER_ITEMS") or "0"
    if not _uint(stop_after):
        raise Die("LME_INGEST_STOP_AFTER_ITEMS must be a non-negative integer")
    if not _uint(limit):
        raise Die("item limit must be a non-negative integer")
    if int(stop_after) > int(limit):
        raise Die("LME_INGEST_STOP_AFTER_ITEMS cannot exceed the requested item limit")
    s["LME_INGEST_STOP_AFTER_ITEMS"] = stop_after
    s["LIMIT"] = limit
    s["INGEST_TARGET"] = stop_after if int(stop_after) > 0 else limit


def check_fixture(s: dict[str, str]) -> None:
    """A fixture is part of the graph identity: check its bytes and count against any pins."""
    path_text = s.get("LME_FIXTURE_PATH") or ""
    if not path_text:
        return
    path = Path(path_text)
    if not path.is_file():
        raise Die(f"fixture not found: {path_text}")
    raw = path.read_bytes()
    try:
        items = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Die(f"invalid fixture: {path_text} ({exc})") from exc
    if not isinstance(items, list) or len(items) < int(s["LIMIT"]):
        raise Die(f"invalid fixture: {path_text} (must be a list with at least the requested item count)")
    sha, count = hashlib.sha256(raw).hexdigest(), str(len(items))
    if s.get("LME_FIXTURE_SHA256") and s["LME_FIXTURE_SHA256"] != sha:
        raise Die("LME_FIXTURE_SHA256 does not match fixture bytes")
    if s.get("LME_FIXTURE_COUNT") and s["LME_FIXTURE_COUNT"] != count:
        raise Die("LME_FIXTURE_COUNT does not match fixture items")
    s["LME_FIXTURE_SHA256"], s["LME_FIXTURE_COUNT"] = sha, count


def check_graph_gates(s: dict[str, str], *, container_exists: bool, volume_exists: bool) -> None:
    """Resume reuses only the graph an earlier attempt built; a fresh build refuses any leftover."""
    name, vol = s["LME_NEO4J_NAME"], s["LME_NEO4J_VOL"]
    provenance = Path(s["LME_RESULTS_DIR"]) / f"graph-provenance-{name}.json"
    manifest = Path(s["LME_MANIFEST_PATH"])
    if s["LME_RESUME"] == "1":
        if not provenance.is_file():
            raise Die(f"resume refused: provenance file not found: {provenance.as_posix()}")
        if not container_exists:
            raise Die(f"resume refused: container does not exist: {name}")
        if not volume_exists:
            raise Die(f"resume refused: volume does not exist: {vol}")
        if not manifest.parent.is_dir():
            raise Die(f"resume refused: manifest directory not found: {manifest.parent.as_posix()}")
        try:
            identity = json.loads(provenance.read_text(encoding="utf-8")).get("identity") or {}
        except (OSError, ValueError, AttributeError) as exc:
            raise Die(f"resume refused: cannot read identity from {provenance.as_posix()}") from exc
        if identity.get("container", "") != name:
            raise Die(f"resume refused: provenance container '{identity.get('container', '')}' != {name}")
        if identity.get("volume", "") != vol:
            raise Die(f"resume refused: provenance volume '{identity.get('volume', '')}' != {vol}")
    elif s.get("LME_REQUIRE_FRESH") == "1":
        if volume_exists:
            raise Die(f"fresh build refused: volume already exists: {vol}")
        if container_exists:
            raise Die(f"fresh build refused: container already exists: {name}")
        if manifest.exists():
            raise Die(f"fresh build refused: manifest already exists: {manifest.as_posix()}")
        # Not deleted automatically: provenance is an audit record (--clean removes it).
        if provenance.exists():
            raise Die(
                f"fresh build refused: provenance from an earlier attempt already exists: "
                f"{provenance.as_posix()} (remove it, or re-run with --clean)"
            )


def _record_value(key: str, expr: str, kind: str, s: dict[str, str]) -> object:
    value = expand(expr, s)
    if kind == "int":
        try:
            return int(value)
        except ValueError as exc:
            raise Die(f"attempt record: {key}={value!r} is not an integer") from exc
    if kind == "bool":
        if value not in ("true", "false"):
            raise Die(f"attempt record: {key}={value!r} is not true/false")
        return value == "true"
    return value


def attempt_record(s: dict[str, str]) -> dict[str, object]:
    return {key: _record_value(key, expr, kind, s) for key, expr, kind in ATTEMPT_RECORD}


def phase_start_settings(s: dict[str, str]) -> list[str]:
    """Fixture facts only when known (build_graph.sh can run without one), then PHASE_SETTINGS."""
    args: list[str] = []
    for key, var in (("fixture", "LME_FIXTURE_PATH"), ("fixture_sha256", "LME_FIXTURE_SHA256"),
                     ("fixture_count", "LME_FIXTURE_COUNT")):
        if s.get(var):
            args += ["--setting", f"{key}={s[var]}"]
    for key, expr in PHASE_SETTINGS:
        args += ["--setting", f"{key}={expand(expr, s)}"]
    if s["LME_SEGMENTATION"] == "adaptive-writer":
        for key, var in (("writer_model", "WRITER_MODEL_RECORD"), ("writer_granularity", "WRITER_GRANULARITY_RECORD"),
                         ("writer_prompt_sha", "WRITER_PROMPT_SHA")):
            args += ["--setting", f"{key}={s[var]}"]
    return args


def menhir_env(s: dict[str, str], base: dict[str, str]) -> dict[str, str]:
    """``base`` plus every export, applied in order to both the result and ``s``."""
    provider = s.get("LME_EXTRACT_PROVIDER", "")
    if provider not in _PROVIDER_ENV:
        raise Die(f"unsupported LME_EXTRACT_PROVIDER: {provider} (expected openai or local)")
    if provider == "local" and not s.get("LME_EXTRACT_BASE_URL"):
        raise Die("LME_EXTRACT_BASE_URL is required for local extraction")
    env = dict(base)
    # No later expression references one of these names, so applying them first changes nothing.
    shared = core_serve.bench_env(
        port=int(expand("${MENHIR_PORT}", s)), bolt_uri=expand("bolt://localhost:${LME_BOLT}", s),
        neo4j_password=expand("${LME_NEO4J_PW}", s), log_dir=expand("${LME_RESULTS_DIR}/menhir-logs", s),
        telemetry_db=expand("${LME_RESULTS_DIR}/mcp_telemetry.db", s))
    env.update(shared)
    s.update(shared)
    for name, expr in (*MENHIR_ENV, *_PROVIDER_ENV[provider], *_EMBED_ENV):
        env[name] = s[name] = expand(expr, s)
    return env


def ingest_args(s: dict[str, str]) -> list[str]:
    args = [
        "--limit", s["LIMIT"],
        "--menhir-url", s["MENHIR_URL"],
        "--manifest", s["LME_MANIFEST_PATH"],
        "--segmentation", s["LME_SEGMENTATION"],
        "--namespace-window", s["LME_INGEST_CONCURRENCY"],
    ]
    if s.get("LME_FIXTURE_PATH"):
        args += ["--fixture", s["LME_FIXTURE_PATH"]]
    # Per-namespace no-progress limit; the workspace lme-bench wrapper sets it (3 h) for Flex.
    if s.get("LME_WINDOW_TIMEOUT"):
        args += ["--drain-timeout", s["LME_WINDOW_TIMEOUT"]]
    # config.sh does not export the writer settings, so they go on the command line.
    if s["LME_SEGMENTATION"] == "adaptive-writer":
        args += ["--writer-granularity", s["LME_WRITER_GRANULARITY"], "--writer-model", s["LME_WRITER_MODEL"]]
        if s.get("LME_WRITER_MAX_USD"):
            args += ["--writer-max-usd", s["LME_WRITER_MAX_USD"]]
        if s.get("LME_WRITER_RATES"):
            args += ["--writer-rates", s["LME_WRITER_RATES"]]
    if s.get("LME_RESET_FILE"):
        args += ["--reset-file", s["LME_RESET_FILE"]]
    if int(s["LME_INGEST_STOP_AFTER_ITEMS"]) > 0:
        args += ["--manifest-item-limit", s["LME_INGEST_STOP_AFTER_ITEMS"]]
    if s["LME_COUNTER_STATE_ENABLED"] == "1":
        args += ["--consolidate-counter"]
    args += ["--consolidation-k", s["LME_SCALAR_CONSOLIDATION_K"],
             "--consolidation-call-budget", s["LME_SCALAR_CALL_BUDGET"]]
    if s["LME_SCALAR_STATE_ENABLED"] == "1":
        args += ["--consolidate-scalar"]
    return args


def serving_tree_problem(s: dict[str, str]) -> str | None:
    """Why the serving tree cannot run these settings, checked before any paid work. An older
    Menhir ignores an unknown field or flag and would extract what the settings store only."""
    frontier = Path(s["MENHIR_FRONTIER"])

    def has(relative: str, needle: str) -> bool:
        try:
            return needle in (frontier / relative).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False

    if s["LME_ASSISTANT_STORE_ONLY"] == "1" and s["LME_SEGMENTATION"] != "adaptive":
        return f"LME_ASSISTANT_STORE_ONLY=1 needs LME_SEGMENTATION=adaptive (got {s['LME_SEGMENTATION']})"
    # Any module of the api package: Menhir split routes_support.py, and the field moved with it.
    api = frontier / "src" / "menhir" / "api"
    has_store_only = any(has(p.relative_to(frontier).as_posix(), "store_only") for p in api.glob("*.py"))
    if s["LME_STORE_ONLY_CONTEXT"] == "1" and not has_store_only:
        return (f"LME_STORE_ONLY_CONTEXT=1 but {s['MENHIR_FRONTIER']} has no store_only ingest (Menhir #388); "
                "set it to 0 or update the tree")
    # The name stays in feature_flags.py (as RETIRED) after the #168 freeze made the policy always on.
    if s["LME_ASSISTANT_STORE_ONLY"] == "1" and not has(
            "src/menhir/config/feature_flags.py", "MENHIR_ASSISTANT_TURNS_STORE_ONLY_ENABLED"):
        return (f"LME_ASSISTANT_STORE_ONLY=1 but {s['MENHIR_FRONTIER']} has no assistant-turn policy "
                "(MENHIR_ASSISTANT_TURNS_STORE_ONLY_ENABLED); update the tree")
    if s["LME_EMBED_BACKFILL"] == "1" and not has("scripts/backfill_episode_embeddings.py", "--require-complete"):
        return (f"LME_EMBED_BACKFILL=1 but {s['MENHIR_FRONTIER']} has no backfill --require-complete "
                "(Menhir #389); set it to 0 or update the tree")
    return None


def scalar_problem(rows: list[dict], *, expected: int, require_output: bool, history: bool) -> str | None:
    if not rows:
        return "scalar ingest validation failed: empty manifest"
    if len(rows) != expected:
        return f"scalar ingest validation failed: manifest has {len(rows)} rows, expected {expected}"
    if any(not row.get("scalar_consolidated") for row in rows):
        return "scalar ingest validation failed: at least one namespace was not consolidated"
    if sum(int(row.get("turn_evidence", 0)) for row in rows) <= 0:
        return "scalar ingest validation failed: no TurnEvidence captured"
    if sum(int(row.get("scalar_llm_calls", 0)) for row in rows) <= 0:
        return "scalar ingest validation failed: scalar perception made no LLM calls"
    if require_output:
        if sum(int(row.get("typed_assertions", 0)) for row in rows) <= 0:
            return "scalar ingest validation failed: no TypedAssertion materialized"
        if sum(int(row.get("scalar_views", 0)) for row in rows) <= 0:
            return "scalar ingest validation failed: no scalar_state View materialized"
        if history and sum(int(row.get("scalar_history_views", 0)) for row in rows) <= 0:
            return "scalar ingest validation failed: no scalar_history View materialized"
    return None


# ---- side effects ---------------------------------------------------------------------------

def _run(cmd: list[str], *, env: dict[str, str], cwd: str | None = None) -> None:
    """A step whose failure stops the build with its exit status (``set -e``)."""
    rc = subprocess.run(cmd, env=env, cwd=cwd).returncode
    if rc != 0:
        log(f"step failed (exit {rc}): {Path(cmd[1]).name if len(cmd) > 1 else cmd[0]}")
        raise SystemExit(rc)


def _out(cmd: list[str], *, env: dict[str, str]) -> tuple[int, str]:
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def neo4j_spec(s: dict[str, str]) -> core_neo4j.Neo4jSpec:
    return core_neo4j.Neo4jSpec(name=s["LME_NEO4J_NAME"], image=s["LME_NEO4J_IMAGE"], bolt=int(s["LME_BOLT"]),
                                http=int(s["LME_HTTP"]), volume=s["LME_NEO4J_VOL"], heap=s["LME_NEO4J_HEAP"])


def neo4j_env(s: dict[str, str], base: dict[str, str]) -> dict[str, str]:
    """The environment for every docker call on the build's Neo4j: the build's password, as NEO4J_AUTH."""
    spec = neo4j_spec(s)
    return core_neo4j.docker_env(spec, {**base, core_neo4j.PASSWORD_ENV: s["LME_NEO4J_PW"]})


def git_facts(repo: str, env: dict[str, str], pathspecs: list[str]) -> tuple[str, bool, int, list[str]]:
    state = checkout_state(repo)
    if state["commit"] == "unknown":
        return "unknown", False, 0, []
    _, untracked = _out(["git", "-C", repo, "ls-files", "--others", "--exclude-standard"], env=env)
    _, source = _out(["git", "-C", repo, "ls-files", "--others", "--exclude-standard", "--", *pathspecs], env=env)
    return state["commit"], bool(state["dirty"]), len(untracked.splitlines()), source.split()


def openai_key(s: dict[str, str], env: dict[str, str]) -> str:
    key = s.get("OPENAI_API_KEY") or ""
    if not key:
        code = "import sys; from dotenv import dotenv_values; print(dotenv_values(sys.argv[1]).get(sys.argv[2],''))"
        _, key = _out([s["MENHIR_FRONTIER_PY"], "-c", code, f"{s['BENCH_DIR']}/.env", "OPENAI_API_KEY"], env=env)
    if not key:
        raise Die(f"OPENAI_API_KEY is unset and absent from {s['BENCH_DIR']}/.env")
    return key


def run(s: dict[str, str], limit: str, base: dict[str, str]) -> int:
    py = s["BENCH_PY"]
    validate(s, limit)
    check_fixture(s)
    s["OPENAI_KEY"] = openai_key(s, base)
    s["MENHIR_PORT"] = s["LME_PORT_BUILD"]
    s["MENHIR_URL"] = expand("http://localhost:${MENHIR_PORT}", s)

    # ---- persistent Neo4j (reuse if already up) ----
    # "graph_fresh" must mean the DATA is new: `docker run -v` silently reattaches an existing
    # named volume, so the volume is checked before docker run would create it.
    name = s["LME_NEO4J_NAME"]
    spec, denv = neo4j_spec(s), neo4j_env(s, base)
    state = core_neo4j.probe(spec, denv)
    check_graph_gates(s, container_exists=state.container_exists, volume_exists=state.volume_exists)
    s["VOLUME_PRE_EXISTED"] = "true" if state.volume_exists else "false"
    s["GRAPH_FRESH"] = "false"
    if not state.running:
        log(f"starting existing {name}..." if state.container_exists
            else f"creating persistent Neo4j {name} (bolt {s['LME_BOLT']})...")
    try:
        fresh = core_neo4j.ensure_running(spec, denv)
    except (core_neo4j.Neo4jError, ProdBoltRefused) as e:
        raise Die(str(e)) from e
    s["GRAPH_FRESH"] = "true" if fresh else "false"
    log(f"waiting for Neo4j ({s['LME_BOLT']})...")
    if not core_neo4j.wait_ready(spec, denv):
        raise Die("Neo4j not ready")

    # ---- provenance: append an attempt, then open the ingest-graph phase ----
    results = Path(s["LME_RESULTS_DIR"])
    results.mkdir(parents=True, exist_ok=True)
    provenance = (results / f"graph-provenance-{name}.json").as_posix()
    tool = (LIB / "run_provenance.py").as_posix()
    if not Path(tool).is_file():
        raise Die(f"provenance helper missing: {tool}")
    surface_tool = (LIB / "bench_surface.py").as_posix()
    # Fingerprinted before the attempt record so `begin` can treat the digest as identity; empty
    # on failure, which run_provenance.py reads as absent.
    menhir_facts, bench_facts = code_facts(s, base)
    s["WRITER_PROMPT_SHA"] = s["WRITER_MODEL_RECORD"] = s["WRITER_GRANULARITY_RECORD"] = ""
    if s["LME_SEGMENTATION"] == "adaptive-writer":
        s["WRITER_MODEL_RECORD"] = s["LME_WRITER_MODEL"]
        s["WRITER_GRANULARITY_RECORD"] = s["LME_WRITER_GRANULARITY"]
        rc, sha = _out([py, (LIB / "memory_writer.py").as_posix(), "prompt-sha", s["LME_WRITER_GRANULARITY"]], env=base)
        if rc != 0 or not sha:
            raise Die("could not compute writer prompt sha")
        s["WRITER_PROMPT_SHA"] = sha
    s["STARTED_AT"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    attempt = results / f".graph-attempt-{name}.json"
    attempt.write_text(json.dumps(attempt_record(s), indent=2) + "\n", encoding="utf-8", newline="\n")
    begin = [py, tool, "begin", provenance, attempt.as_posix()]
    if s.get("LME_NONCANONICAL") == "1":
        begin.append("--noncanonical")
    if subprocess.run(begin, env=base).returncode != 0:
        raise Die("graph provenance refused this attempt (identity, commit, or surface mismatch); see above")
    attempt.unlink(missing_ok=True)
    # A fingerprint is evidence about a run, not a precondition for it: failure only warns.
    if subprocess.run([py, surface_tool, "attach", provenance], env=surface_env(s, base)).returncode != 0:
        log("WARNING: surface fingerprint failed; this graph will not be attributable by file")
    _run([py, tool, "phase-start", provenance, "--phase", "ingest-graph", "--manifest", s["LME_MANIFEST_PATH"],
          *phase_start_settings(s)], env=base)
    log(f"graph provenance recorded: {provenance} (graph_fresh={s['GRAPH_FRESH']})")

    untracked_preflight(s, menhir_facts, bench_facts)

    with ingest_menhir(s, base, results) as env:
        log(f"menhir healthy. ingesting {s['LIMIT']} items...")
        _run([py, (LIB / "ingest.py").as_posix(), *ingest_args(s)], env={**env, "MENHIR_FRONTIER": s["MENHIR_FRONTIER"]})
        post_ingest(s, env, provenance)
    log(f"build complete. Neo4j {name} (bolt {s['LME_BOLT']}) holds the data; manifest at {s['LME_MANIFEST_PATH']}.")
    return 0


def retry_record(s: dict[str, str]) -> dict[str, object]:
    """The attempt-record values ``run_provenance.py check-retry`` compares, rendered the same way."""
    return {key: _record_value(key, expr, kind, s) for key, expr, kind in ATTEMPT_RECORD if key in RETRY_RECORD_KEYS}


def check_retry_record(s: dict[str, str], base: dict[str, str], provenance: str, *, noncanonical: bool,
                       what: str) -> None:
    """Die unless the build's retry record matches the graph's recorded ingest behavior."""
    record = Path(s["LME_RESULTS_DIR"]) / f".graph-retry-{s['LME_NEO4J_NAME']}.json"
    record.write_text(json.dumps(retry_record(s), indent=2) + "\n", encoding="utf-8", newline="\n")
    check = [s["BENCH_PY"], (LIB / "run_provenance.py").as_posix(), "check-retry", provenance, record.as_posix()]
    if noncanonical:
        check.append("--noncanonical")
    refused = subprocess.run(check, env=base).returncode != 0
    record.unlink(missing_ok=True)
    if refused:
        raise Die(f"graph provenance refused this {what} (settings, commit, or surface mismatch); see above")


def retry_failed(s: dict[str, str], limit: str, base: dict[str, str]) -> int:
    """Re-enrich this build's FAILED episodes with the build's own settings and serve."""
    py = s["BENCH_PY"]
    validate(s, limit)
    s["OPENAI_KEY"] = openai_key(s, base)
    s["MENHIR_PORT"] = s["LME_PORT_BUILD"]
    s["MENHIR_URL"] = expand("http://localhost:${MENHIR_PORT}", s)
    name = s["LME_NEO4J_NAME"]
    # A retry works on an existing graph: it never creates, starts or resets one.
    spec, denv = neo4j_spec(s), neo4j_env(s, base)
    if not core_neo4j.probe(spec, denv).running:
        raise Die(f"{name} is not running; a retry never creates or starts the graph (docker start {name})")
    if not core_neo4j.wait_ready(spec, denv):
        raise Die("Neo4j not ready")
    results = Path(s["LME_RESULTS_DIR"])
    provenance = (results / f"graph-provenance-{name}.json").as_posix()
    tool = (LIB / "run_provenance.py").as_posix()
    menhir_facts, bench_facts = code_facts(s, base)
    untracked_preflight(s, menhir_facts, bench_facts)

    # ---- provenance: refuse a retry that would mix configurations, before Menhir starts ----
    check_retry_record(s, base, provenance, noncanonical=s.get("LME_NONCANONICAL") == "1", what="retry")

    timeout = s.get("LME_RETRY_DRAIN_TIMEOUT") or "86400"
    _run([py, tool, "phase-start", provenance, "--phase", "retry-failed",
          "--setting", f"drain_timeout={timeout}",
          "--setting", f"ingest_concurrency={s['LME_INGEST_CONCURRENCY']}",
          "--setting", f"max_llm_calls_per_job={s['LME_MAX_LLM_CALLS_PER_JOB']}",
          "--setting", f"openai_service_tier={s['LME_OPENAI_SERVICE_TIER']}",
          "--setting", f"noncanonical={s.get('LME_NONCANONICAL') or '0'}"], env=base)
    with ingest_menhir(s, base, results) as env:
        log("menhir healthy. resetting and draining FAILED episodes...")
        _run([py, (LIB / "retry_failed.py").as_posix(), s["LME_MANIFEST_PATH"], s["MENHIR_URL"],
              "--drain-timeout", timeout], env=env)
        # Success path only: a failed retry leaves the phase `started`, which the next begin marks interrupted.
        _run([py, tool, "phase-end", provenance, "--phase", "retry-failed", "--status", "completed"], env=env)
        # A retry re-enriches (and pays for) part of the graph, so the manifest is rewritten.
        write_ingest_manifest(s, env, provenance)
    log("retry pass complete.")
    return 0


REBUILD_LABEL = "re-extracted in place (not a fresh ingest)"
_REBUILD_NAME = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._-]*")
_REBUILD_SPEND = re.compile(r"[0-9]+(\.[0-9]+)?")
_REBUILD_SHA = re.compile(r"[A-Za-z0-9]+")
STDERR_TAIL_CHARS = 2000


def rebuild_arg_problem(name: str, max_spend: str, approval_sha: str | None) -> str | None:
    """Why these --rebuild values are unusable, or None. ``name`` becomes a directory name."""
    if not _REBUILD_NAME.fullmatch(name):
        return "--rebuild-run-name is required and must match [A-Za-z0-9._-]+ (not starting with '-')"
    if not _REBUILD_SPEND.fullmatch(max_spend):
        return "--rebuild-max-spend is required and must be a plain non-negative USD amount such as 5 or 2.50"
    if approval_sha is not None and not _REBUILD_SHA.fullmatch(approval_sha):
        return "--approval-sha must be alphanumeric"
    return None


def read_json_object(path: Path) -> dict:
    """The JSON object in ``path``; {} when it is absent, unreadable or not an object."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def count_of(value: object) -> object:
    return len(value) if isinstance(value, (list, dict)) else value


def stderr_tail(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-STDERR_TAIL_CHARS:].strip()
    except OSError:
        return ""


def replayed_graph_commit(provenance: str) -> str:
    """The Menhir commit that built the graph; Die unless its provenance records replay capture as on."""
    document = read_json_object(Path(provenance))
    if not document:
        raise Die(f"rebuild refused: no readable graph provenance at {provenance}")
    if run_provenance.identity_of(document).get("graphiti_replay_capture") not in (1, True, "1", "true"):
        raise Die("rebuild refused: the graph's provenance does not record graphiti_replay_capture as enabled, so "
                  "it holds no captured answers to replay; build it fresh with ingest.graphiti_replay_capture: 1")
    return str(run_provenance.commits_of(document).get("menhir_commit") or "unknown")


def rebuild_namespaces(s: dict[str, str]) -> list[str]:
    try:
        return manifest_namespaces(Path(s["LME_MANIFEST_PATH"]))
    except (OSError, ValueError, SystemExit) as exc:
        raise Die(f"rebuild refused: no namespaces to re-extract: {exc}") from exc


def reextract_command(s: dict[str, str], namespaces: list[str], run_dir: Path, approval_sha: str | None) -> list[str]:
    """``menhir ingest-reextract``; a dry run unless ``approval_sha`` is given."""
    cmd = [s["MENHIR_FRONTIER_BIN"], "ingest-reextract", f"bolt://localhost:{s['LME_BOLT']}"]
    for namespace in namespaces:
        cmd += ["--namespace", namespace]
    cmd += ["--run-name", s["LME_REBUILD_RUN_NAME"], "--max-spend", s["LME_REBUILD_MAX_SPEND"],
            "--run-db", (run_dir / "run.db").as_posix(), "--journal-db", (run_dir / "journal.db").as_posix()]
    if approval_sha:
        cmd += ["--apply", "--approval-sha", approval_sha, "--offline-snapshot"]
    return cmd


def run_reextract(s: dict[str, str], env: dict[str, str], cmd: list[str], out: Path, err: Path) -> int:
    with out.open("wb") as stdout, err.open("wb") as stderr:
        return subprocess.run(cmd, env=env, cwd=s["MENHIR_FRONTIER"], stdout=stdout, stderr=stderr).returncode


def usage_cost(s: dict[str, str], env: dict[str, str], out: Path) -> float | None:
    """The run's provider-reported LLM cost so far (summarize_llm_usage), or None when unavailable."""
    out.unlink(missing_ok=True)
    if summarize_usage(s, env, out) != 0:
        return None
    usage = read_json_object(out)
    cost = usage.get("cost_usd")
    return float(cost) if usage.get("available") and isinstance(cost, (int, float)) else None


def rebuild_summary(s: dict[str, str], applied: dict, *, exit_code: int, spend_delta: float | None,
                    from_commit: str, namespaces: int) -> dict[str, object]:
    """What a rebuild did, without Menhir's per-episode lists."""
    erased = applied.get("erased") or {}
    refused = applied.get("erase_refused") or {}
    return {
        "label": REBUILD_LABEL,
        "run_name": s["LME_REBUILD_RUN_NAME"],
        "approval_sha": s["LME_REBUILD_APPROVAL_SHA"],
        "exit_code": exit_code,
        "state": applied.get("state"),
        "spent_usd": applied.get("spent_usd"),
        "spend_delta_usd": spend_delta,
        "max_spend_usd": applied.get("max_spend_usd", float(s["LME_REBUILD_MAX_SPEND"])),
        "from_menhir_commit": from_commit,
        "to_menhir_commit": s["MENHIR_COMMIT"],
        "to_surface_digest": s["GRAPH_SURFACE_DIGEST"],
        "namespaces": namespaces,
        "erased_namespaces": len(erased),
        "erase_refused_count": len(refused),
        "erase_refused": refused,
        "scope_restored": applied.get("scope_restored"),
    }


def log_rebuild_result(summary: dict[str, object]) -> None:
    refused = summary["erase_refused"]
    log(f"rebuild {summary['state']}: spent ${summary['spent_usd']} (telemetry delta ${summary['spend_delta_usd']}) "
        f"of max ${summary['max_spend_usd']}; erased {summary['erased_namespaces']} of {summary['namespaces']} "
        f"namespaces, {len(refused)} refused")
    for namespace, reason in refused.items():
        log(f"  erase refused {namespace}: {reason}")


def rebuild_dry_run(s: dict[str, str], env: dict[str, str], namespaces: list[str], run_dir: Path) -> int:
    dry, err = run_dir / "dry.json", run_dir / "dry.err"
    rc = run_reextract(s, env, reextract_command(s, namespaces, run_dir, None), dry, err)
    if rc != 0:
        raise Die(f"ingest-reextract dry run failed (exit {rc}): {stderr_tail(err)}")
    plan = read_json_object(dry)
    sha = plan.get("approval_sha")
    if not sha:
        raise Die(f"ingest-reextract dry run printed no approval_sha; see {dry.as_posix()}")
    log(f"dry run: approval_sha={sha} episodes={count_of(plan.get('episodes'))} "
        f"namespaces={count_of(plan.get('namespaces'))} estimate={json.dumps(plan.get('estimate'))}")
    log(f"nothing changed. To apply, rerun the same command with --approval-sha {sha}")
    return 0


def rebuild_apply(s: dict[str, str], base: dict[str, str], env: dict[str, str], provenance: str,
                  namespaces: list[str], run_dir: Path, from_commit: str) -> int:
    py, tool = s["BENCH_PY"], (LIB / "run_provenance.py").as_posix()
    cost_before = usage_cost(s, env, run_dir / "usage-before.json")
    _run([py, tool, "phase-start", provenance, "--phase", "rebuild",
          "--setting", f"run_name={s['LME_REBUILD_RUN_NAME']}",
          "--setting", f"approval_sha={s['LME_REBUILD_APPROVAL_SHA']}",
          "--setting", f"max_spend={s['LME_REBUILD_MAX_SPEND']}",
          "--setting", f"from_menhir_commit={from_commit}",
          "--setting", f"to_menhir_commit={s['MENHIR_COMMIT']}",
          "--setting", f"to_surface_digest={s['GRAPH_SURFACE_DIGEST']}",
          "--setting", "noncanonical=1"], env=base)
    apply_json, apply_err = run_dir / "apply.json", run_dir / "apply.err"
    rc = run_reextract(s, env, reextract_command(s, namespaces, run_dir, s["LME_REBUILD_APPROVAL_SHA"]),
                       apply_json, apply_err)
    cost_after = usage_cost(s, env, run_dir / "usage-after.json")
    delta = None if cost_before is None or cost_after is None else round(cost_after - cost_before, 6)
    summary = rebuild_summary(s, read_json_object(apply_json), exit_code=rc, spend_delta=delta,
                              from_commit=from_commit, namespaces=len(namespaces))
    summary_path = run_dir / "rebuild-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    log_rebuild_result(summary)
    if rc == 0:
        _run([py, tool, "phase-end", provenance, "--phase", "rebuild", "--status", "completed"], env=env)
    elif rc != 3:
        raise Die(f"ingest-reextract failed (exit {rc}): {stderr_tail(apply_err)}")
    # Incomplete (3) leaves the phase `started`; the same command resumes it.
    write_ingest_manifest(s, env, provenance, rebuild=summary_path)
    if rc == 3:
        log("rebuild INCOMPLETE: rerun the same command (same --approval-sha) to resume; the manifest records the state.")
    return rc


def rebuild(s: dict[str, str], limit: str, base: dict[str, str]) -> int:
    """Re-extract this build's namespaces in place with Menhir's ``ingest-reextract`` (#469).

    Dry run without LME_REBUILD_APPROVAL_SHA, apply with it. The graph is changed in place, so
    results from it are labelled REBUILD_LABEL. Embedding backfill, promotion and date backfill are
    skipped: Menhir restores entity scope itself and episodes keep their embeddings.
    """
    validate(s, limit)
    approval_sha = s.get("LME_REBUILD_APPROVAL_SHA") or None
    problem = rebuild_arg_problem(s.get("LME_REBUILD_RUN_NAME", ""), s.get("LME_REBUILD_MAX_SPEND", ""), approval_sha)
    if problem:
        raise Die(problem)
    s["OPENAI_KEY"] = openai_key(s, base)
    s["MENHIR_PORT"] = s["LME_PORT_BUILD"]
    s["MENHIR_URL"] = expand("http://localhost:${MENHIR_PORT}", s)
    name = s["LME_NEO4J_NAME"]
    # A rebuild works on an existing graph: it never creates, starts or resets one.
    spec, denv = neo4j_spec(s), neo4j_env(s, base)
    if not core_neo4j.probe(spec, denv).running:
        raise Die(f"{name} is not running; a rebuild never creates or starts the graph (docker start {name})")
    if not core_neo4j.wait_ready(spec, denv):
        raise Die("Neo4j not ready")
    results = Path(s["LME_RESULTS_DIR"])
    provenance = (results / f"graph-provenance-{name}.json").as_posix()
    menhir_facts, bench_facts = code_facts(s, base)
    untracked_preflight(s, menhir_facts, bench_facts)
    # The rebuild runs a different Menhir commit on purpose, so code drift is allowed; every ingest
    # behavior key (replay capture included) must still match, and capture must have been on.
    check_retry_record(s, base, provenance, noncanonical=True, what="rebuild")
    from_commit = replayed_graph_commit(provenance)
    # --offline-snapshot attests that no Menhir runtime is attached to the graph.
    if http_ok(f"{s['MENHIR_URL']}/api/health"):
        raise Die(f"something serves {s['MENHIR_URL']}; stop it before a rebuild (it attests no Menhir is attached)")
    namespaces = rebuild_namespaces(s)
    run_dir = results / f"rebuild-{s['LME_REBUILD_RUN_NAME']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with menhir_build_env(s, base, results) as env:
        Path(env["MENHIR_LOG_DIR"]).mkdir(parents=True, exist_ok=True)
        if approval_sha is None:
            return rebuild_dry_run(s, env, namespaces, run_dir)
        s["LME_REBUILD_APPROVAL_SHA"] = approval_sha
        return rebuild_apply(s, base, env, provenance, namespaces, run_dir, from_commit)


def surface_env(s: dict[str, str], base: dict[str, str]) -> dict[str, str]:
    """``base`` with MENHIR_ROOT set to the serving tree, so the surface fingerprint hashes the
    code under test rather than the sibling checkout or a caller's MENHIR_ROOT (#56)."""
    return {**base, "MENHIR_ROOT": s["MENHIR_FRONTIER"]}


def code_facts(s: dict[str, str], base: dict[str, str]) -> tuple[tuple, tuple]:
    """Surface digest and both repos' git facts, recorded into ``s``.

    The Menhir facts are the serving tree's (MENHIR_FRONTIER): it serves ingest and runs the
    embedding backfill, so its commit is the code that wrote the graph. MENHIR_MAIN only lends
    its interpreter to the optional bench-side date backfill.
    """
    rc, digest = _out([s["BENCH_PY"], (LIB / "bench_surface.py").as_posix(), "fingerprint", "--digest-only"],
                      env=surface_env(s, base))
    s["GRAPH_SURFACE_DIGEST"] = digest if rc == 0 else ""
    menhir_facts = git_facts(s["MENHIR_FRONTIER"], base, ["src/**/*.py", "scripts/**/*.py", "src/**/*.sh", "scripts/**/*.sh"])
    bench_facts = git_facts(s["BENCH_DIR"], base, ["scripts/**/*.py", "archolith_bench/**/*.py", "scripts/**/*.sh"])
    s["MENHIR_COMMIT"], s["BENCH_COMMIT"] = menhir_facts[0], bench_facts[0]
    s["MENHIR_DIRTY"] = "true" if menhir_facts[1] else "false"
    s["BENCH_DIRTY"] = "true" if bench_facts[1] else "false"
    s["MENHIR_UNTRACKED_COUNT"], s["BENCH_UNTRACKED_COUNT"] = str(menhir_facts[2]), str(bench_facts[2])
    return menhir_facts, bench_facts


def untracked_preflight(s: dict[str, str], menhir_facts: tuple, bench_facts: tuple) -> None:
    # Untracked source can shadow committed modules, so the commit hash would not name the code
    # that ran. Source extensions only: a stray results JSON cannot shadow anything.
    if menhir_facts[3] or bench_facts[3]:
        log("WARNING: untracked source files detected:")
        for path in menhir_facts[3]:
            print(f"  menhir: {path}", file=sys.stderr)
        for path in bench_facts[3]:
            print(f"  bench:  {path}", file=sys.stderr)
        if s.get("LME_NONCANONICAL") != "1":
            raise Die("canonical build refused: untracked source files may shadow committed code. "
                      "Commit them, remove them, or set LME_NONCANONICAL=1.")
        log("continuing (LME_NONCANONICAL=1)")


@contextmanager
def menhir_build_env(s: dict[str, str], base: dict[str, str], results: Path) -> Iterator[dict[str, str]]:
    """``menhir_env`` for this results dir (its name is the run id); the empty ENV_FILE goes on exit."""
    with tempfile.NamedTemporaryFile(prefix="lme-empty-env-", delete=False) as handle:
        s["EMPTY_ENV"] = handle.name
    s["RESULTS_DIR_NAME"] = results.name
    try:
        yield menhir_env(s, base)
    finally:
        Path(s["EMPTY_ENV"]).unlink(missing_ok=True)


@contextmanager
def ingest_menhir(s: dict[str, str], base: dict[str, str], results: Path) -> Iterator[dict[str, str]]:
    """Serve the build's Menhir (MENHIR_FRONTIER, menhir_env) until the block exits; Neo4j persists."""
    py = s["BENCH_PY"]
    with menhir_build_env(s, base, results) as env:
        Path(env["MENHIR_LOG_DIR"]).mkdir(parents=True, exist_ok=True)
        log(f"telemetry DB: {env['MENHIR_MCP_TELEMETRY_DB']}")
        # A Menhir already on the port (a killed attempt's serve?) would answer the health check
        # while ours fails to bind, and ingest would drive the old writer.
        if http_ok(f"{s['MENHIR_URL']}/api/health"):
            raise Die(f"something already serves {s['MENHIR_URL']}; stop it before building (an earlier attempt's menhir?)")
        problem = serving_tree_problem(s)
        if problem:
            raise Die(problem)
        # Menhir ignores a retired flag, so an inherited export of one would silently run it on.
        if subprocess.run([py, "-I", (LIB / "retired_flags.py").as_posix(), "check", s["MENHIR_FRONTIER"]],
                          env=env).returncode != 0:
            raise Die(f"the environment sets flags {s['MENHIR_FRONTIER']} has retired; see above")
        log(f"starting ingest menhir on {s['MENHIR_URL']}...")
        launch = Launch.binary(s["MENHIR_FRONTIER_BIN"], cwd=Path(s["MENHIR_FRONTIER"]),
                               args=("serve", "--port", s["MENHIR_PORT"]))
        with ExitStack() as stack:
            try:
                stack.enter_context(core_serve.served_menhir(
                    launch, port=int(s["MENHIR_PORT"]), env=env, health_s=180,
                    bolt_uri=f"bolt://localhost:{s['LME_BOLT']}"))
            except (ServeError, TargetRefused, ProdBoltRefused) as e:
                raise Die(str(e)) from e
            stack.callback(log, f"stopping ingest menhir (Neo4j {s['LME_NEO4J_NAME']} stays up)...")
            yield env


def post_ingest(s: dict[str, str], env: dict[str, str], provenance: str) -> None:
    py = s["BENCH_PY"]
    # Benchmark mode runs no scheduler, so nothing repairs a READY episode whose content embedding
    # the worker failed to write. The serving tree's script embeds the gaps and fails if any remain;
    # PYTHONPATH pins that tree's src (a shared venv's editable install may point elsewhere).
    if s["LME_EMBED_BACKFILL"] == "1":
        log("backfilling missing episode content embeddings (--require-complete)...")
        _run([s["MENHIR_FRONTIER_PY"], f"{s['MENHIR_FRONTIER']}/scripts/backfill_episode_embeddings.py",
              "--require-complete"], env={**env, "PYTHONPATH": f"{s['MENHIR_FRONTIER']}/src"})
    else:
        log("embedding backfill SKIPPED (LME_EMBED_BACKFILL=0): unembedded READY episodes are not checked.")

    if s["LME_SCALAR_STATE_ENABLED"] == "1":
        rows = json.loads(Path(s["LME_MANIFEST_PATH"]).read_text(encoding="utf-8"))
        problem = scalar_problem(rows, expected=int(s["INGEST_TARGET"]),
                                 require_output=s["LME_REQUIRE_SCALAR_OUTPUT"] not in ("", "0"),
                                 history=s["LME_SCALAR_HISTORY_ENABLED"] not in ("", "0"))
        if problem:
            raise Die(problem)
        print("scalar ingest validation: PASS", flush=True)

    # Freshly extracted nodes are SESSION-scoped, and recall drops SESSION nodes unless asked to
    # include them, so build_context and plain recall would see nothing. Consolidation would promote
    # them but is off in benchmark mode and deletes one-off facts. Promote this manifest's namespaces
    # (idempotent, deletes nothing) while the ingest Menhir still serves.
    log("ingest complete. promoting SESSION -> PERSISTENT (regular memories)...")
    _run([py, (LIB / "promote.py").as_posix(), s["LME_MANIFEST_PATH"], s["MENHIR_URL"]], env=env)

    # Off by default: dates come from the ingest since Menhir 27d9bad (see config.sh LME_BACKFILL_DATES).
    if s["LME_BACKFILL_DATES"] == "1":
        log("repairing temporal grounding (backfill-dates)... [LME_BACKFILL_DATES=1]")
        revert = expand("${LME_REVERT_SNAPSHOT:-${LME_REVERT_SNAPSHOT_PATH}}", s)
        _run([s["MENHIR_MAIN_PY"], (LIB / "backfill_dates.py").as_posix()],
             env={**env, "LME_BOLT": s["LME_BOLT"], "LME_NEO4J_PW": s["LME_NEO4J_PW"],
                  "LME_NS_PREFIX": s["LME_NS_PREFIX"], "LME_REVERT_SNAPSHOT": revert})
    else:
        log("backfill-dates SKIPPED (LME_BACKFILL_DATES=0): valid_at comes from the ingest.")
        log("  verify with menhir scripts/_verify_valid_at_repair.py before trusting this graph.")

    # Closed only on the success path: an earlier failure leaves the phase `started`, which the
    # next attempt's `begin` marks `interrupted`.
    _run([py, (LIB / "run_provenance.py").as_posix(), "phase-end", provenance, "--phase", "ingest-graph",
          "--status", "completed", "--setting", f"backfill_dates={s['LME_BACKFILL_DATES']}"], env=env)

    # Ingest cost from Menhir's provider-reported usage telemetry (the expensive half of a run).
    out = Path(s["LME_RESULTS_DIR"]) / "run_llm_usage.json"
    rc = summarize_usage(s, env, out)
    if rc is not None:
        log(f"ingest LLM usage: {out.as_posix()}" if rc == 0
            else "WARNING: ingest LLM usage summary failed; cost for this build is unrecorded")
    write_ingest_manifest(s, env, provenance)


def summarize_usage(s: dict[str, str], env: dict[str, str], out: Path) -> int | None:
    """Write this run's provider-reported LLM usage (the telemetry DB) to ``out``.

    Returns the summarizer's exit status, or None when it or the telemetry DB is absent.
    """
    usage_tool, db = LIB / "summarize_llm_usage.py", Path(env["MENHIR_MCP_TELEMETRY_DB"])
    if not (usage_tool.is_file() and db.is_file()):
        return None
    return subprocess.run([s["BENCH_PY"], usage_tool.as_posix(), db.as_posix(), "--run-id",
                           env["MENHIR_BENCH_ACTIVE_RUN_ID"], "--output", out.as_posix()],
                          env=env, stdout=subprocess.DEVNULL).returncode


def write_ingest_manifest(s: dict[str, str], env: dict[str, str], provenance: str, rebuild: Path | None = None) -> None:
    """ADR 0011 ingestion manifest (core.ingest_manifest), while Neo4j still serves the graph.

    A warning, not a failure: the ingest has already completed and been paid for. ``rebuild`` is a
    rebuild summary JSON, recorded as the manifest's ``rebuild`` section.
    """
    results = Path(s["LME_RESULTS_DIR"])
    out = results / f"ingestion-manifest-{s['LME_NEO4J_NAME']}.json"
    usage = results / "run_llm_usage.json"
    cmd = [s["BENCH_PY"], (LIB / "ingest_manifest.py").as_posix(), "write", "--out", out.as_posix(),
           "--provenance", provenance, "--rows", s["LME_MANIFEST_PATH"],
           "--menhir-py", s["MENHIR_FRONTIER_PY"], "--menhir-root", s["MENHIR_FRONTIER"],
           "--bench-root", s["BENCH_DIR"], "--neo4j-container", s["LME_NEO4J_NAME"],
           "--neo4j-image", s["LME_NEO4J_IMAGE"], "--neo4j-volume", s.get("LME_NEO4J_VOL", ""),
           "--menhir-url", s.get("MENHIR_URL", ""), "--embed-model", s.get("LME_EMBED_MODEL", ""),
           "--reranker-provider", env.get("GRAPHITI_RERANKER_PROVIDER", "")]
    if usage.is_file():
        cmd += ["--llm-usage", usage.as_posix()]
    if rebuild is not None:
        cmd += ["--rebuild", rebuild.as_posix()]
    rc = subprocess.run(cmd, env=neo4j_env(s, env), stdout=subprocess.DEVNULL).returncode
    log(f"ingestion manifest: {out.as_posix()}" if rc == 0
        else "WARNING: ingestion manifest failed; this build has no ADR 0011 manifest")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: <settings on stdin> pipeline.py <limit>", file=sys.stderr)
        return 2
    base = dict(os.environ)
    try:
        settings = read_settings(sys.stdin.buffer, base)
        if settings.get("LME_REBUILD") == "1":
            return rebuild(settings, argv[0], base)
        if settings.get("LME_RETRY_FAILED") == "1":
            return retry_failed(settings, argv[0], base)
        return run(settings, argv[0], base)
    except Die as exc:
        print(f"[lme-build] ERROR: {exc.message}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
