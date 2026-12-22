"""The LongMemEval public interface (archolith_bench/memory_qa/longmemeval/INTERFACE.md).

archolith-fixtures relies on these guarantees. Each test fails if one breaks. All offline:
every check runs `--help` or an import, and none needs Menhir installed.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LIB = "archolith_bench.memory_qa.longmemeval.lib"
RUN_TOOLS = ("run_provenance", "bench_surface", "summarize_llm_usage", "score_extract", "ledger")
BUILD_FLAGS = (
    "--build", "--fresh", "--resume", "--results-dir", "--stop-after-items", "--check", "--dry-run",
)
HARNESS_FLAGS = (
    "--menhir-url", "--recall-only", "--model", "--scorer", "--judge-model", "--format",
    "--subset", "--output-dir", "--out", "--limit", "--recall-limit", "--resume",
    "--no-recall-check",
)


# Section 5: shared names the KU analysis modules and F5 import, by module.
SHARED_NAMES = {
    "archolith_bench.harness": (
        "ABResult", "ArmResult", "TaskResult", "LLMJudgeScorer", "MemoryCheckpoint", "ab_result_to_dict",
        "checkpoint_path_for", "get_adapter", "run_memory_ab", "write_harness_evidence",
    ),
    "archolith_bench.memory_qa.longmemeval.memory_ab": ("NO_MEMORY", "SINGLE_RECALL"),
    "archolith_bench.clients.menhir_client": ("HttpMenhirClient", "VERB_FACET_MAX"),
    "archolith_bench.memory_qa.longmemeval.lib.claim_segmenter": ("is_memory_bearing_assistant_output",),
    "archolith_bench.core.api": ("acall_with_flex_retry", "openai_chat_kwargs"),
    "archolith_bench.core.pricing": ("RATES_PER_1M",),
    "archolith_bench.core.targets": ("assert_not_production",),
    "archolith_bench.core.openai_flex": ("run_flex",),
    "archolith_bench.core.serve": ("served_tree",),
}


def _help(*args: str) -> str:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")]))}
    done = subprocess.run(
        [sys.executable, *args, "--help"], capture_output=True, text=True,
        cwd=REPO_ROOT, env=env, timeout=120, check=False,
    )
    assert done.returncode == 0, f"{' '.join(args)} --help exited {done.returncode}: {done.stderr}"
    return done.stdout


def _flags_in(text: str) -> set[str]:
    return set(re.findall(r"--[a-z][a-z0-9-]*", text))


def test_recall_render_helpers_are_public() -> None:
    from archolith_bench.clients.menhir_client import (  # noqa: F401
        format_authority_record,
        is_verb_facet,
        place_verb_facets,
        recall_item_text,
    )

    for helper in (format_authority_record, is_verb_facet, place_verb_facets, recall_item_text):
        assert callable(helper)


@pytest.mark.parametrize("module", sorted(SHARED_NAMES))
def test_shared_names_import(module: str) -> None:
    import importlib

    mod = importlib.import_module(module)
    missing = [name for name in SHARED_NAMES[module] if not hasattr(mod, name)]
    assert not missing, f"{module} lost interface names: {missing}"


@pytest.mark.parametrize("tool", RUN_TOOLS)
def test_run_tool_runs_as_a_module(tool: str) -> None:
    assert "usage:" in _help("-m", f"{LIB}.{tool}")


def test_ledger_help_lists_results_flag() -> None:
    assert "--results" in _help("-m", f"{LIB}.ledger", "validate")


def test_build_cli_flags() -> None:
    missing = set(BUILD_FLAGS) - _flags_in(_help("-m", "archolith_bench.build"))
    assert not missing, f"archolith_bench.build lost documented flags: {sorted(missing)}"


def test_harness_cli_flags() -> None:
    missing = set(HARNESS_FLAGS) - _flags_in(_help("-m", "archolith_bench", "harness"))
    assert not missing, f"harness lost documented flags: {sorted(missing)}"


def test_interface_doc_names_every_guarantee() -> None:
    doc = (REPO_ROOT / "archolith_bench/memory_qa/longmemeval/INTERFACE.md").read_text(encoding="utf-8")
    for name in (*BUILD_FLAGS, *HARNESS_FLAGS, *RUN_TOOLS, "format_authority_record",
                 "recall_item_text", "is_verb_facet", "place_verb_facets",
                 *SHARED_NAMES, *(n for names in SHARED_NAMES.values() for n in names)):
        assert name in doc, f"INTERFACE.md does not mention {name}"
