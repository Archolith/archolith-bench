"""core.serve.bench_env and its two callers: the staged serve and the build pipeline.

The expected dicts below are today's (origin/main before reorg 2j) outputs for the same inputs, so
moving the shared rows into bench_env must change no key or value.
"""

from __future__ import annotations

from pathlib import Path

from archolith_bench.memory_qa.longmemeval.build import pipeline
from archolith_bench.core.serve import bench_env, serve_env

BENCH_KEYS = {
    "MENHIR_LOG_DIR", "MENHIR_BENCHMARK_MODE", "MENHIR_API_HOST", "MENHIR_API_PORT", "MENHIR_MCP_TELEMETRY_DB",
    "OTEL_SDK_DISABLED", "LANGFUSE_TRACING_ENABLED", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST", "MENHIR_OPERATOR_KEY", "MENHIR_AGENT_KEY", "MENHIR_READONLY_KEY", "MENHIR_API_KEY",
    "NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE",
}


def test_bench_env_keys_and_values():
    env = bench_env(port=8130, bolt_uri="bolt://localhost:7689", neo4j_password="pw",
                    log_dir="/logs", telemetry_db=Path("/t/db"))
    assert set(env) == BENCH_KEYS
    assert env["MENHIR_LOG_DIR"] == "/logs" and env["MENHIR_MCP_TELEMETRY_DB"] == str(Path("/t/db"))
    assert env["MENHIR_BENCHMARK_MODE"] == "1"
    assert env["MENHIR_API_HOST"] == "127.0.0.1" and env["MENHIR_API_PORT"] == "8130"
    assert env["OTEL_SDK_DISABLED"] == "true" and env["LANGFUSE_TRACING_ENABLED"] == "false"
    for blank in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", "MENHIR_OPERATOR_KEY",
                  "MENHIR_AGENT_KEY", "MENHIR_READONLY_KEY", "MENHIR_API_KEY"):
        assert env[blank] == ""
    assert (env["NEO4J_URI"], env["NEO4J_USER"], env["NEO4J_PASSWORD"], env["NEO4J_DATABASE"]) == (
        "bolt://localhost:7689", "neo4j", "pw", "neo4j")


def test_bench_env_benchmark_mode_off():
    env = bench_env(port=1, bolt_uri="bolt://localhost:1", neo4j_password="p", log_dir="l",
                    telemetry_db="t", benchmark_mode=False)
    assert env["MENHIR_BENCHMARK_MODE"] == "0"


def test_staged_serve_env_is_unchanged():
    tree = Path("/tree")
    env = serve_env(tree, port=8130, graph={"bolt": "7689", "service_tier": "flex", "neo4j_password": "pw",
                                            "embed_model": "text-embedding-3-small"},
                    openai_key="sk-test", log_dir=Path("/logs"), telemetry_db=Path("/out/mcp.db"),
                    env_file=Path("/envfile"), base={"PATH": "x"})
    assert env == {
        "PATH": "x",
        "PYTHONPATH": str(tree / "src"),
        "ENV_FILE": str(Path("/envfile")),
        "MENHIR_LOG_DIR": str(Path("/logs")),
        "MENHIR_BENCHMARK_MODE": "1",
        "MENHIR_API_HOST": "127.0.0.1",
        "MENHIR_API_PORT": "8130",
        "MENHIR_MCP_TELEMETRY_DB": str(Path("/out/mcp.db")),
        "MENHIR_OPENAI_SERVICE_TIER": "flex",
        "OTEL_SDK_DISABLED": "true",
        "LANGFUSE_TRACING_ENABLED": "false",
        "LANGFUSE_PUBLIC_KEY": "",
        "LANGFUSE_SECRET_KEY": "",
        "LANGFUSE_HOST": "",
        "MENHIR_OPERATOR_KEY": "",
        "MENHIR_AGENT_KEY": "",
        "MENHIR_READONLY_KEY": "",
        "MENHIR_API_KEY": "",
        "NEO4J_URI": "bolt://localhost:7689",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "pw",
        "NEO4J_DATABASE": "neo4j",
        "GRAPHITI_EMBED_PROVIDER": "openai",
        "MEMORY_GRAPHITI_EMBED_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-test",
        "OPENAI_EMBED_MODEL": "text-embedding-3-small",
    }


PIPELINE_SETTINGS = {
    "BENCH_DIR": "/bench", "LME_NEO4J_NAME": "menhir-lme-test", "LME_NEO4J_PW": "pw",
    "LME_BOLT": "7789", "LME_HTTP": "7776", "MENHIR_PORT": "8202", "EMPTY_ENV": "/tmp/empty-env",
    "RESULTS_DIR_NAME": "lme-test", "OPENAI_KEY": "sk-test", "LME_RESULTS_DIR": "/res/lme-test",
    "LME_EXTRACT_PROVIDER": "openai", "LME_EXTRACT_MODEL": "gpt-6-luna", "LME_EMBED_MODEL": "text-embedding-3-small",
    "LME_SCALAR_STATE_ENABLED": "0", "LME_SCALAR_HISTORY_ENABLED": "0", "LME_SCALAR_THRESHOLD": "2/3",
    "LME_CANONICAL_SELF_BINDING_MODE": "off", "LME_GRAPHITI_REPLAY_CAPTURE": "1", "LME_REQUIRE_TURN_EVIDENCE": "1", "LME_STORE_ONLY_CONTEXT": "1",
    "LME_ASSISTANT_STORE_ONLY": "0", "LME_MAX_LLM_CALLS_PER_JOB": "100", "LME_ANCHORED_TIME_RESOLVER": "1",
    "LME_ANCHORED_TIME_MODEL": "gpt-6-luna", "LME_ANCHORED_TIME_ATTACH_MODEL": "gpt-6-luna",
    "LME_OPENAI_SERVICE_TIER": "flex", "LME_INGEST_CONCURRENCY": "30", "LME_CONSOLIDATION_AUDIT_ENABLED": "1",
    "LME_RECALL_AUDIT_ENABLED": "1", "LME_MENHIR_LOG_LEVEL": "INFO", "LONGMEMEVAL_VARIANT": "oracle",
}

PIPELINE_ENV = {
    "PATH": "x",
    "ENV_FILE": "/tmp/empty-env",
    "LONGMEMEVAL_VARIANT": "oracle",
    "LME_NEO4J_CONTAINER": "menhir-lme-test",
    "LME_NEO4J_PW": "pw",
    "MENHIR_LOG_DIR": "/res/lme-test/menhir-logs",
    "MENHIR_BENCHMARK_MODE": "1",
    "MENHIR_API_HOST": "127.0.0.1",
    "MENHIR_API_PORT": "8202",
    "MENHIR_PERSONAL_MEMORY_SCALAR_STATE_ENABLED": "0",
    "MENHIR_PERSONAL_MEMORY_SCALAR_HISTORY_ENABLED": "0",
    "MENHIR_PERSONAL_MEMORY_SCALAR_THRESHOLD": "2/3",
    "MENHIR_CANONICAL_SELF_BINDING_MODE": "off",
    "MENHIR_GRAPHITI_REPLAY_CAPTURE": "1",
    "MENHIR_PERSONAL_MEMORY_CHAT_MODEL": "gpt-6-luna",
    "LME_REQUIRE_TURN_EVIDENCE": "1",
    "LME_STORE_ONLY_CONTEXT": "1",
    "LME_ASSISTANT_STORE_ONLY": "0",
    "MENHIR_MAX_LLM_CALLS_PER_JOB": "100",
    "MENHIR_ANCHORED_TIME_RESOLVER": "1",
    "MENHIR_ANCHORED_TIME_MODEL": "gpt-6-luna",
    "MENHIR_ANCHORED_TIME_ATTACH_MODEL": "gpt-6-luna",
    "MENHIR_OPENAI_SERVICE_TIER": "flex",
    "MENHIR_INGEST_CONCURRENCY": "30",
    "MENHIR_PERSONAL_MEMORY_CONSOLIDATION_AUDIT_ENABLED": "1",
    "MENHIR_PERSONAL_MEMORY_RECALL_AUDIT_ENABLED": "1",
    "MENHIR_LOG_LEVEL": "INFO",
    "MENHIR_MCP_TELEMETRY_DB": "/res/lme-test/mcp_telemetry.db",
    "MENHIR_BENCH_RESULTS_ROOT": "/bench/results",
    "MENHIR_BENCH_ACTIVE_RUN_ID": "lme-test",
    "OTEL_SDK_DISABLED": "true",
    "LANGFUSE_TRACING_ENABLED": "false",
    "LANGFUSE_PUBLIC_KEY": "",
    "LANGFUSE_SECRET_KEY": "",
    "LANGFUSE_HOST": "",
    "MENHIR_OPERATOR_KEY": "",
    "MENHIR_AGENT_KEY": "",
    "MENHIR_READONLY_KEY": "",
    "MENHIR_API_KEY": "",
    "NEO4J_URI": "bolt://localhost:7789",
    "NEO4J_USER": "neo4j",
    "NEO4J_PASSWORD": "pw",
    "NEO4J_DATABASE": "neo4j",
    "LME_NEO4J_HTTP_URL": "http://localhost:7776",
    "GRAPHITI_LLM_PROVIDER": "openai",
    "MEMORY_GRAPHITI_PROVIDER": "openai",
    "LLM_CHAT_PROVIDER": "openai",
    "MEMORY_CHAT_PROVIDER": "openai",
    "GRAPHITI_RERANKER_PROVIDER": "openai",
    "MEMORY_GRAPHITI_RERANKER_PROVIDER": "openai",
    "GRAPHITI_EMBED_PROVIDER": "openai",
    "MEMORY_GRAPHITI_EMBED_PROVIDER": "openai",
    "OPENAI_API_KEY": "sk-test",
    "OPENAI_CHAT_MODEL": "gpt-6-luna",
    "OPENAI_EMBED_MODEL": "text-embedding-3-small",
}


def test_pipeline_menhir_env_is_unchanged_and_written_into_the_settings():
    s = dict(PIPELINE_SETTINGS)
    env = pipeline.menhir_env(s, {"PATH": "x"})
    assert env == PIPELINE_ENV
    # Every export is also written into the settings, as before.
    for name, value in PIPELINE_ENV.items():
        if name != "PATH":
            assert s[name] == value
    assert BENCH_KEYS <= set(env)
