"""Proxy suite: multi-turn session benchmark across experiment arms.

Ports the seed benchmark.py into the arm-aware architecture and adds
continuity tracking and restart/bootstrap scoring.

Continuity tracking (Step 3 from the original plan):
- ContinuityTracker: counts repeat file reads and diagnostics across turns,
  records decision retention and verification continuity at final turns.
- run_restart_bootstrap: replays a scenario, then starts a fresh conversation
  to score turn_one_orientation_score (does the model recover context without
  re-reading?).
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import httpx

from ..arms import ARMS, PROXY_FAMILY_ARMS, arm_initial_system_messages, arm_session_id
from ..core.api import (
    API_KEY,
    ArmPreflightError,
    accept_quality_candidate,
    get_proxy_trace,
    render_response,
    response_failure_reason,
    response_finish_reason,
    response_has_tool_calls,
    response_provider_metadata,
    response_tool_calls,
    send_chat,
    set_proxy_budget,
    snapshot_proxy_config,
    verify_arm_treatment,
)
from ..core.cache_drift import (
    CACHE_DRIFT_TRACE_FIELDS,
    enforce_append_admission_guard,
    enforce_cache_drift_guard,
    format_cache_drift_attempts,
    summarize_cache_drift,
)
from ..core.display import COLLAPSE_TOKEN_THRESHOLD, print_cross_scenario_summary, print_summary
from ..core.metrics import (
    PricingModel,
    compute_arm_cost,
    compute_turn_cost,
    estimate_messages_tokens,
    estimate_tokens,
)
from ..core.report import save_results
from ..core.scenario import Scenario, build_turn_messages, is_tool_turn
from .checkpoints import checkpoint_path, load_checkpoint, save_checkpoint
from .continuity import ContinuityTracker
from .dual_lane_acceptance import evaluate_dual_lane_acceptance, summarize_dual_lane
from .epoch_offline import EPOCH_TRACE_FIELDS
from .probes import run_fact_probes, run_task_success_checks, summarize_task_success
from .restart import run_restart_bootstrap

COLLAPSE_CONSECUTIVE_LIMIT = 2

_DUAL_LANE_TRACE_DEFAULTS = {
    "context_block_mode": "off",
    "context_block_source": "",
    "context_block_digest": "",
    "context_block_delivered": False,
    "relevant_context_delivered": False,
    "relevant_context_chars": 0,
    "relevant_context_source": "",
    "history_shaped": False,
    "history_shape_reason": "",
    "assembly_reason": "",
    "fallback_reason": "",
    "prefix_invalidated_reason": "",
    "curator_skip_reason": "",
    "bench_probe": False,
    "context_freshness_items": 0,
    "context_freshness_files": 0,
    "context_freshness_baseline_turn": 0,
    "context_freshness_current_turn": 0,
    **{field: None for field in EPOCH_TRACE_FIELDS},
    **{field: [] if field == "cache_drift_attempts" else None for field in CACHE_DRIFT_TRACE_FIELDS},
}

_HELPER_TRACE_FIELDS = (
    "extractor_prompt_tokens",
    "extractor_completion_tokens",
    "extractor_llm_calls",
    "extractor_cached_tokens",
    "curator_prompt_tokens",
    "curator_completion_tokens",
    "curator_cached_tokens",
    "embedding_tokens",
)

_HELPER_DETAIL_FIELDS = ("extractor_cache_calls",)


def _preserve_dual_lane_trace(source: dict, narrowed: dict) -> dict:
    """Copy the exact dual-lane evidence keys without inventing aliases."""
    for key, default in _DUAL_LANE_TRACE_DEFAULTS.items():
        narrowed[key] = source.get(key, default)
    return narrowed


def _normalize_proxy_trace_turn(
    raw: dict,
    *,
    session_id: str,
    turn: int,
    output_tokens: int,
    usage: dict,
) -> dict:
    """Build the canonical per-attempt trace used by normal and retry calls."""
    trace = _preserve_dual_lane_trace(raw, {
        "turn_id": raw.get("turn_id", ""),
        "proxy_turn_number": raw.get("turn_number"),
        "is_user_turn": bool(raw.get("is_user_turn", True)),
        "bench_quality_candidate": bool(raw.get("bench_quality_candidate", False)),
        "upstream_status": raw.get("upstream_status", 0),
        "assembly_mode": raw.get("assembly_mode", "unknown"),
        "input_tokens": raw.get("input_tokens", 0),
        "rewritten_tokens": raw.get("rewritten_tokens", 0),
        "savings_tokens": raw.get("savings_tokens", 0),
        "savings_ratio": raw.get("savings_ratio", 0.0),
        "facts_stored": raw.get("facts_stored", 0),
        "assembly_latency_ms": raw.get("assembly_latency_ms", 0.0),
        "extraction_latency_ms": raw.get("extraction_latency_ms", 0.0),
        "helper_telemetry_available": any(
            field in raw for field in (*_HELPER_TRACE_FIELDS, *_HELPER_DETAIL_FIELDS)
        ),
        **{field: raw.get(field, 0) or 0 for field in _HELPER_TRACE_FIELDS},
        "extractor_cache_calls": list(raw.get("extractor_cache_calls", []) or []),
        "session_id": session_id,
        "cache_hit_tokens": raw.get("cache_hit_tokens", 0),
        "cache_miss_tokens": raw.get("cache_miss_tokens", 0),
        "prompt_tokens_actual": raw.get(
            "prompt_tokens_actual", raw.get("input_tokens", 0)
        ),
        "output_tokens": output_tokens,
        "turn": turn,
        "warm_start": raw.get("warm_start"),
        "prefix_frozen": bool(raw.get("prefix_frozen", False)),
        "phase2_enabled": bool(raw.get("phase2_enabled", False)),
        "phase2_appended": bool(raw.get("phase2_appended", False)),
        "prefix_intact": raw.get("prefix_intact"),
        "prefix_invalidated": bool(raw.get("prefix_invalidated", False)),
        **{field: raw.get(field) for field in EPOCH_TRACE_FIELDS},
    })
    trace.update(response_provider_metadata(usage))
    return trace


def _upstream_cache_split(usage: dict, prompt_tokens: int) -> tuple[int, int]:
    """Extract (cache_hit, cache_miss) from an upstream usage dict.

    DeepSeek reports prompt_cache_hit_tokens / prompt_cache_miss_tokens. When
    the hit key is present we trust it and derive miss from prompt_tokens if the
    miss key is absent. When neither key is present (provider doesn't report
    cache), returns (0, 0) -- the no-cache-telemetry signal, so the arm stays
    correctly marked as having no cache data.
    """
    if not usage or "prompt_cache_hit_tokens" not in usage:
        return 0, 0
    hit = usage.get("prompt_cache_hit_tokens", 0) or 0
    miss = usage.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = max(0, prompt_tokens - hit)
    return hit, miss


def _compute_cost_summary(
    results: list[dict],
    pricing: PricingModel,
    background_passes: list[dict] | None = None,
    *,
    background_settled: bool = False,
) -> dict:
    """Proxy-arm effective cost + passthrough (direct-arm) delta.

    ``results`` are per-turn dicts carrying ``trace`` (the proxy/arm trace, with
    cache breakdown) and ``direct`` (the passthrough arm's raw token counts).
    Returns the machine-readable cost fields persisted in the run summary so the
    go/no-go verdict (proxy cheaper or not) is queryable, not buried in markdown.

    The passthrough arm has no cache breakdown, so its cost falls back to the
    full input rate -- ``passthrough_cache_data_available`` flags that.
    """
    arm_traces = [
        trace
        for result in results
        for trace in [
            *(attempt.get("trace", {}) for attempt in result.get("arm", {}).get("rejected_attempts", [])),
            result["trace"],
        ]
        if trace
    ]
    direct_attempts = [
        attempt
        for result in results
        for attempt in [
            *result["direct"].get("rejected_attempts", []),
            result["direct"],
        ]
    ]
    background_helper_traces = [
        {
            "background_prompt_tokens": item.get("prompt_tokens_used", 0) or 0,
            "background_completion_tokens": item.get("completion_tokens_used", 0) or 0,
            "background_cached_tokens": item.get("cached_tokens_used", 0) or 0,
        }
        for item in (background_passes or [])
    ]
    arm_cost = compute_arm_cost([*arm_traces, *background_helper_traces], pricing)
    passthrough_cost = compute_arm_cost(
        direct_attempts, pricing
    )

    total = arm_cost.total_effective_cost_usd
    passthrough = passthrough_cost.total_effective_cost_usd
    delta = round(total - passthrough, 6)
    ratio = round(delta / passthrough, 6) if passthrough else 0.0

    helper_usage = {
        field: sum(int(trace.get(field, 0) or 0) for trace in arm_traces)
        for field in _HELPER_TRACE_FIELDS
    }
    extractor_model_usage: dict[str, dict[str, int]] = {}
    for trace in arm_traces:
        for call in trace.get("extractor_cache_calls", []) or []:
            if not isinstance(call, dict):
                continue
            model = str(call.get("model") or "unknown")
            bucket = extractor_model_usage.setdefault(
                model,
                {"calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0},
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += int(call.get("prompt_tokens", 0) or 0)
            bucket["cached_tokens"] += int(call.get("cached_tokens", 0) or 0)
            bucket["completion_tokens"] += int(call.get("completion_tokens", 0) or 0)
    helper_usage["background_prompt_tokens"] = sum(
        int(item.get("prompt_tokens_used", 0) or 0)
        for item in (background_passes or [])
    )
    helper_usage["background_completion_tokens"] = sum(
        int(item.get("completion_tokens_used", 0) or 0)
        for item in (background_passes or [])
    )
    helper_usage["background_cached_tokens"] = sum(
        int(item.get("cached_tokens_used", 0) or 0)
        for item in (background_passes or [])
    )
    helper_prompt_tokens = (
        helper_usage["extractor_prompt_tokens"]
        + helper_usage["curator_prompt_tokens"]
        + helper_usage["embedding_tokens"]
        + helper_usage["background_prompt_tokens"]
    )
    helper_completion_tokens = (
        helper_usage["extractor_completion_tokens"]
        + helper_usage["curator_completion_tokens"]
        + helper_usage["background_completion_tokens"]
    )
    helper_trace_complete = all(
        trace.get("helper_telemetry_available", False)
        for trace in arm_traces
    ) if arm_traces else False
    background_trace_complete = (
        background_passes is not None
        and all(
            item.get("helper_telemetry_available") is True
            for item in background_passes
        )
    )

    return {
        "pricing": {
            "provider": pricing.provider,
            "input_full": pricing.input_full,
            "input_cache_hit": pricing.input_cache_hit,
            "input_cache_miss": pricing.input_cache_miss,
            "output": pricing.output,
            "helper_input": pricing.helper_input,
            "helper_cache_hit": pricing.helper_cache_hit,
            "helper_output": pricing.helper_output,
            "embedding_input": pricing.embedding_input,
            "comment": pricing.comment,
        },
        "total_effective_cost_usd": total,
        "cache_data_available": arm_cost.cache_data_available,
        "upstream_input_cost": arm_cost.upstream_input_cost,
        "upstream_output_cost": arm_cost.upstream_output_cost,
        "helper_cost": arm_cost.helper_cost,
        "helper_usage": helper_usage,
        "extractor_model_usage": extractor_model_usage,
        "helper_prompt_tokens": helper_prompt_tokens,
        "helper_completion_tokens": helper_completion_tokens,
        "helper_total_tokens": helper_prompt_tokens + helper_completion_tokens,
        "helper_cost_complete": (
            helper_trace_complete
            and background_trace_complete
            and background_settled
        ),
        "background_helper_telemetry_available": background_passes is not None,
        "background_helper_telemetry_complete": background_trace_complete,
        "background_helper_settled": background_settled,
        "passthrough_effective_cost_usd": passthrough,
        "passthrough_cache_data_available": passthrough_cost.cache_data_available,
        "cost_delta_usd": delta,
        "cost_delta_vs_passthrough": delta,
        "cost_delta_ratio": ratio,
    }


def _compute_upstream_input_reduction_ratio(total_direct_input: int, total_arm_input: int) -> float:
    """Compute final upstream input-token reduction vs direct baseline."""
    return round((total_direct_input - total_arm_input) / total_direct_input, 4) if total_direct_input else 0.0


def _select_new_trace_turn(
    trace_turns: list[dict],
    known_turn_ids: set[str],
    request_started_at: float,
) -> dict | None:
    """Select the newly-created trace for one proxy request.

    Proxy turn numbers count user turns, while benchmark loop indexes also include
    agent-solo tool continuations and probe requests. Correlating those counters can
    therefore select the wrong trace. Use the proxy's unique turn id and request
    timestamp instead.
    """
    candidates = []
    for turn in trace_turns:
        turn_id = str(turn.get("turn_id") or "")
        if not turn_id or turn_id in known_turn_ids:
            continue
        timestamp = turn.get("request_timestamp", turn.get("created_at"))
        if timestamp is not None and float(timestamp) < request_started_at - 0.5:
            continue
        candidates.append(turn)
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda turn: float(turn.get("request_timestamp", turn.get("created_at", 0.0)) or 0.0),
    )


def _wait_for_new_trace_turn(
    client: httpx.Client,
    proxy_url: str,
    session_id: str,
    known_turn_ids: set[str],
    request_started_at: float,
    *,
    poll_interval_s: float,
    timeout_s: float = 45.0,
) -> dict:
    """Poll until the exact request trace is visible; never borrow a stale turn."""
    deadline = time.monotonic() + timeout_s
    last_error = "trace not visible"
    while True:
        trace = get_proxy_trace(client, proxy_url, session_id=session_id)
        if trace.get("error"):
            last_error = str(trace["error"])
        else:
            selected = _select_new_trace_turn(
                trace.get("turns", []), known_turn_ids, request_started_at,
            )
            if selected is not None:
                return selected
            last_error = "no new trace turn matched the completed proxy request"
        if time.monotonic() >= deadline:
            raise RuntimeError(f"proxy trace correlation timed out after {timeout_s:.0f}s: {last_error}")
        time.sleep(max(0.05, poll_interval_s))


def _wait_for_background_settle(
    client: httpx.Client,
    proxy_url: str,
    session_id: str,
    *,
    poll_interval_s: float,
    timeout_s: float = 300.0,
) -> tuple[dict, bool]:
    """Wait until the existing curator worker reports no queued or active work."""
    deadline = time.monotonic() + timeout_s
    latest: dict = {}
    while True:
        latest = get_proxy_trace(client, proxy_url, session_id=session_id)
        if latest.get("error"):
            return latest, False
        worker = latest.get("background_worker")
        if not isinstance(worker, dict):
            # Older proxies cannot prove terminal helper-cost settlement.
            return latest, False
        if worker.get("settled") is True:
            return latest, True
        if time.monotonic() >= deadline:
            return latest, False
        time.sleep(max(0.05, poll_interval_s))


def _retry_proxy_call(
    *,
    client: httpx.Client,
    proxy_url: str,
    api_key: str,
    history: list[dict],
    model: str,
    session_id: str,
    arm_config: dict,
    scenario: Scenario,
    arm: str,
    turn: int,
    output_dir: Path,
    previous_prompt_tokens: int,
    poll_interval_s: float,
    expected_exact_repeats: int | None = None,
) -> tuple[str, float, dict, int, int, bool, dict]:
    """Repeat one rejected proxy response against the byte-identical prompt."""
    trace_before = get_proxy_trace(client, proxy_url, session_id=session_id)
    known_turn_ids = {
        str(item.get("turn_id"))
        for item in trace_before.get("turns", [])
        if item.get("turn_id")
    }
    started_at = time.time()
    text, latency, usage = send_chat(
        client, proxy_url, api_key, history, model,
        session_id=session_id, session_config=arm_config,
        cache_drift_guard=True,
        quality_candidate=True,
    )
    input_tokens = usage.get("prompt_tokens", estimate_messages_tokens(history))
    output_tokens = usage.get("completion_tokens", estimate_tokens(text))
    has_tool_calls = response_has_tool_calls(text, usage)
    failure_reason = response_failure_reason(text, usage)
    try:
        raw = _wait_for_new_trace_turn(
            client, proxy_url, session_id, known_turn_ids, started_at,
            poll_interval_s=poll_interval_s,
        )
    except RuntimeError as exc:
        if failure_reason is None:
            raise
        raw = {
            "turn_id": "",
            "trace_correlation_error": str(exc),
            "helper_telemetry_available": False,
        }
    trace = _normalize_proxy_trace_turn(
        raw,
        session_id=session_id,
        turn=turn,
        output_tokens=output_tokens,
        usage=usage,
    )
    for audit_line in format_cache_drift_attempts(turn, trace):
        print(audit_line)
    if not trace.get("trace_correlation_error"):
        enforce_append_admission_guard(
            turn=turn,
            scenario=scenario.name,
            arm=arm,
            trace=trace,
            output_dir=output_dir,
            expected_exact_repeats=expected_exact_repeats,
        )
        enforce_cache_drift_guard(
            turn=turn,
            scenario=scenario.name,
            arm=arm,
            trace=trace,
            output_dir=output_dir,
            previous_prompt_tokens=previous_prompt_tokens,
        )
    return text, latency, usage, input_tokens, output_tokens, has_tool_calls, trace


def _build_gate_inputs(trace_turn: dict) -> dict:
    """3-axis gate decision inputs (cache-respecting strategy Phase 0).

    Emitted per turn so the cost x quality x recall compress/curate gate can
    be tuned from real traces instead of assumed constants.
    """
    return {
        "tokens_removed": trace_turn.get("savings_tokens", 0),
        "tokens_rewritten": trace_turn.get("rewritten_tokens", 0),
        "cache_hit_tokens": trace_turn.get("cache_hit_tokens", 0),
        "cache_miss_tokens": trace_turn.get("cache_miss_tokens", 0),
        "savings_ratio": trace_turn.get("savings_ratio", 0.0),
        "assembly_mode": trace_turn.get("assembly_mode", "passthrough"),
    }


def _build_run_summary(
    results: list[dict],
    *,
    total_savings: int,
    pricing: PricingModel | None,
    background_passes: list[dict] | None = None,
    background_settled: bool = False,
) -> dict:
    """Aggregate run-level token, collapse, and optional cost fields."""
    total_direct_input = sum(
        r["direct"]["input_tokens"]
        + sum(a.get("input_tokens", 0) for a in r["direct"].get("rejected_attempts", []))
        for r in results
    )
    total_arm_input = sum(
        r["arm"]["input_tokens"]
        + sum(a.get("input_tokens", 0) for a in r["arm"].get("rejected_attempts", []))
        for r in results
    )
    collapsed_turns = [
        r["turn"] for r in results
        if r["arm"].get(
            "collapsed",
            r["arm"]["output_tokens"] < COLLAPSE_TOKEN_THRESHOLD,
        )
    ]
    summary: dict = {
        "total_direct_input_tokens": total_direct_input,
        "total_proxy_input_tokens": total_arm_input,
        "total_savings_tokens": total_savings,
        "overall_savings_ratio": round(total_savings / total_direct_input, 4) if total_direct_input else 0,
        # overall_savings_ratio measures internal curation leverage. This ratio
        # measures what would hit the upstream billing meter after the arm's
        # final prompt construction.
        "upstream_input_reduction_ratio": _compute_upstream_input_reduction_ratio(total_direct_input, total_arm_input),
        "collapsed_turns": collapsed_turns,
        "collapse_rate": round(len(collapsed_turns) / len(results), 3) if results else 0,
    }
    # Cache-hit-rate promoted to a first-class summary field (cache-respecting
    # strategy Phase 0). Cache tokens are recorded per turn on the trace; the
    # arm-side split decides whether compression preserved the upstream prefix
    # cache or busted it.
    arm_traces = [
        trace
        for result in results
        for trace in [
            *(attempt.get("trace", {}) for attempt in result["arm"].get("rejected_attempts", [])),
            result["trace"],
        ]
        if trace
    ]
    total_cache_hit = sum(t.get("cache_hit_tokens", 0) for t in arm_traces)
    total_cache_miss = sum(t.get("cache_miss_tokens", 0) for t in arm_traces)
    total_cache = total_cache_hit + total_cache_miss
    summary["cache_hit_rate"] = round(total_cache_hit / total_cache, 4) if total_cache > 0 else 0.0
    summary["total_cache_hit_tokens"] = total_cache_hit
    summary["total_cache_miss_tokens"] = total_cache_miss
    # Passthrough-baseline split from PAIRED telemetry: every turn records the
    # direct request's own upstream cache split on result["direct"], so this
    # field is meaningful for every arm. Stable key per the plan contract --
    # always present, 0.0 when the provider reports no cache data.
    direct_attempts = [
        attempt
        for result in results
        for attempt in [
            *result["direct"].get("rejected_attempts", []),
            result["direct"],
        ]
    ]
    direct_cache_hit = sum(a.get("cache_hit_tokens", 0) for a in direct_attempts)
    direct_cache_miss = sum(a.get("cache_miss_tokens", 0) for a in direct_attempts)
    direct_cache = direct_cache_hit + direct_cache_miss
    summary["direct_cache_hit_rate"] = round(direct_cache_hit / direct_cache, 4) if direct_cache > 0 else 0.0
    summary["warm_start_turns"] = sum(
        1 for r in results if r["trace"].get("warm_start") is True
    )
    summary["prefix_frozen_turns"] = sum(
        1 for r in results if r["trace"].get("prefix_frozen") is True
    )
    if pricing is not None and results:
        summary.update(_compute_cost_summary(
            results,
            pricing,
            background_passes,
            background_settled=background_settled,
        ))
    return summary


def _run_is_complete(run: dict) -> bool:
    """Return whether a run is eligible for a pooled acceptance verdict."""
    if run.get("aborted") is True:
        return False
    turns_run = run.get("turns_run")
    turns_total = run.get("turns_total")
    if isinstance(turns_run, int) and isinstance(turns_total, int):
        return turns_run == turns_total
    # Historical artifacts predate explicit completion fields. Preserve their
    # prior grading unless they affirmatively identify themselves as aborted.
    return True


def _paired_proxy_probes(runs: list[dict]) -> tuple[list[dict], int, int]:
    """Return evaluable probes, skipped probes, and incomplete treatment runs."""
    treatment_runs = [run for run in runs if run.get("arm") in PROXY_FAMILY_ARMS]
    incomplete_runs = sum(1 for run in treatment_runs if not _run_is_complete(run))
    candidate_probes = [
        p for run in treatment_runs
        if _run_is_complete(run)
        for p in run.get("fact_probes", [])
    ]
    probes = [
        p for p in candidate_probes
        if "direct_recall" in p and "arm_recall" in p
    ]
    return probes, len(candidate_probes) - len(probes), incomplete_runs


def evaluate_recall_gate(runs: list[dict], noninferiority_margin: float = 0.05) -> dict:
    """Evaluate Gate 0 v2 as pooled recall non-inferiority.

    The treatment passes when its pooled paired-probe recall is no more than
    ``noninferiority_margin`` below direct recall. This remains meaningful when
    the direct model is near the 1.0 ceiling, unlike the legacy relative-uplift
    rule. A 0.05 margin means "within five percentage points of direct."

    Historical Gate 0 evidence is reproduced by ``evaluate_kill_criterion``;
    existing results must not be silently regraded with this evaluator.
    """
    if not 0 <= noninferiority_margin <= 1:
        raise ValueError("noninferiority_margin must be between 0 and 1")

    probes, skipped_probes, incomplete_runs = _paired_proxy_probes(runs)
    if not probes:
        return {
            "evaluated": False,
            "verdict": "INCONCLUSIVE",
            "reason": (
                "no evaluable fact-probe recall data from proxy-family arms "
                "(run without --no-probes and include a proxy arm)"
            ),
            "gate_version": 2,
            "gate_type": "recall_noninferiority",
            "noninferiority_margin": noninferiority_margin,
            "total_probes": 0,
            "skipped_probes": skipped_probes,
            "excluded_incomplete_runs": incomplete_runs,
        }

    avg_direct = sum(p["direct_recall"] for p in probes) / len(probes)
    avg_arm = sum(p["arm_recall"] for p in probes) / len(probes)
    recall_delta = avg_arm - avg_direct
    required_arm_recall = max(0.0, avg_direct - noninferiority_margin)
    passed = avg_arm >= required_arm_recall
    preservation = avg_arm / avg_direct if avg_direct > 0 else None
    return {
        "evaluated": True,
        "verdict": "PASS" if passed else "FAIL",
        "gate_version": 2,
        "gate_type": "recall_noninferiority",
        "noninferiority_margin": noninferiority_margin,
        "avg_direct_recall": round(avg_direct, 4),
        "avg_arm_recall": round(avg_arm, 4),
        "recall_delta": round(recall_delta, 4),
        "required_arm_recall": round(required_arm_recall, 4),
        "recall_preservation": round(preservation, 4) if preservation is not None else None,
        "total_probes": len(probes),
        "skipped_probes": skipped_probes,
        "excluded_incomplete_runs": incomplete_runs,
    }


def evaluate_kill_criterion(runs: list[dict], kill_criterion: float) -> dict:
    """Evaluate the Phase-0 hard gate across completed runs.

    The front-load/gate strategy is only worth building if lean context beats
    bloated context by at least ``kill_criterion`` (ratio terms; 0.1 = arm
    recall must be >= 110% of direct recall).

    Only proxy-family (treatment) runs are pooled. Direct-arm runs compare the
    baseline against itself — arm_history IS direct_history there, so their
    probes report preservation ~= 1.0 and pooling them would bias the gate
    toward FAIL. Probes missing either recall side are skipped so both
    averages come from the same probe set.
    """
    probes, skipped_probes, incomplete_runs = _paired_proxy_probes(runs)
    if not probes:
        return {
            "evaluated": False,
            "verdict": "INCONCLUSIVE",
            "reason": (
                "no evaluable fact-probe recall data from proxy-family arms "
                "(run without --no-probes and include a proxy arm)"
            ),
            "gate_version": 1,
            "gate_type": "legacy_relative_uplift",
            "kill_criterion": kill_criterion,
            "total_probes": 0,
            "skipped_probes": skipped_probes,
            "excluded_incomplete_runs": incomplete_runs,
        }
    avg_direct = sum(p["direct_recall"] for p in probes) / len(probes)
    avg_arm = sum(p["arm_recall"] for p in probes) / len(probes)
    if avg_direct <= 0:
        return {
            "evaluated": False,
            "verdict": "INCONCLUSIVE",
            "reason": "baseline (direct) recall is 0; preservation ratio is undefined",
            "gate_version": 1,
            "gate_type": "legacy_relative_uplift",
            "kill_criterion": kill_criterion,
            "avg_direct_recall": round(avg_direct, 4),
            "avg_arm_recall": round(avg_arm, 4),
            "total_probes": len(probes),
            "skipped_probes": skipped_probes,
            "excluded_incomplete_runs": incomplete_runs,
        }
    preservation = avg_arm / avg_direct
    passed = preservation >= 1.0 + kill_criterion
    return {
        "evaluated": True,
        "verdict": "PASS" if passed else "FAIL",
        "gate_version": 1,
        "gate_type": "legacy_relative_uplift",
        "kill_criterion": kill_criterion,
        "avg_direct_recall": round(avg_direct, 4),
        "avg_arm_recall": round(avg_arm, 4),
        "recall_preservation": round(preservation, 4),
        "required_preservation": round(1.0 + kill_criterion, 4),
        "total_probes": len(probes),
        "skipped_probes": skipped_probes,
        "excluded_incomplete_runs": incomplete_runs,
    }


# ---------------------------------------------------------------------------
# Main benchmark runner (arm-aware)
# ---------------------------------------------------------------------------

def run_benchmark(
    scenario: Scenario,
    arm: str,
    proxy_url: str,
    direct_url: str,
    model: str,
    budget: int | None = None,
    output_dir: Path = Path("results"),
    resume: bool = False,
    api_key: str = "",
    max_turns: int | None = None,
    run_probes: bool = True,
    run_restart: bool = True,
    pricing: PricingModel | None = None,
    collapse_abort: bool = True,
    quality_retry: bool = True,
    poll_interval_s: float = 3.0,
) -> dict:
    """Run the benchmark for a single scenario/arm/budget combination.

    poll_interval_s: wait between proxy turn completion and trace fetch.
        Default is conservative for trace-write settle; reduce only when the
        proxy reports trace writes synchronously.
    """
    arm_def = ARMS.get(arm, ARMS["direct"])
    arm_config = arm_def["config_overrides"]
    is_direct_arm = not arm_def["proxy_enabled"] and arm != "filter_only"
    _key = api_key or API_KEY

    results: list[dict] = []
    probe_results: list[dict] = []
    task_success_results: list[dict] = []
    direct_history: list[dict] = []
    arm_history: list[dict] = []
    # Pin a known session id for this run and send it as X-Session-ID on every proxy
    # call. The proxy honors X-Session-ID as the primary key, so the trace query reads
    # exactly this session instead of guessing sessions[0] (which read stale runs).
    proxy_session_id: str | None = arm_session_id(
        arm, f"{scenario.name}-{uuid.uuid4().hex[:12]}"
    )
    start_turn = 0
    consecutive_collapses = 0
    quality_abort_reason = ""
    tracker = ContinuityTracker()

    ckpt_path = checkpoint_path(output_dir, scenario.name, arm, budget)

    if resume:
        ckpt = load_checkpoint(ckpt_path)
        if ckpt and ckpt["scenario"] == scenario.name and ckpt.get("arm") == arm and ckpt.get("budget") == budget:
            results = ckpt["results"]
            probe_results = ckpt["probe_results"]
            task_success_results = ckpt.get("task_success_results", [])
            direct_history = ckpt["direct_history"]
            arm_history = ckpt["arm_history"]
            proxy_session_id = ckpt.get("proxy_session_id")
            start_turn = len(results)
            print(f"  Resuming from turn {start_turn + 1}")

    if not direct_history:
        direct_system, arm_system = arm_initial_system_messages(
            arm, scenario.system_prompt, model,
        )
        direct_history.append(direct_system)
        arm_history.append(arm_system)

    # Checkpoints persist accepted results and histories, but the tracker and
    # collapse streak are process-local. Rebuild both so a resumed run has the
    # same outcome and metrics as one uninterrupted process.
    if results:
        for saved in results:
            tracker.observe_turn(
                int(saved.get("turn", 0)),
                str(saved.get("arm", {}).get("response", "")),
            )
        for saved_probe in probe_results:
            if "direct_recall" in saved_probe and "arm_recall" in saved_probe:
                tracker.record_probe_result(
                    direct_recall=float(saved_probe["direct_recall"]),
                    arm_recall=float(saved_probe["arm_recall"]),
                )
        for saved in reversed(results):
            saved_arm = saved.get("arm", {})
            saved_turn = int(saved.get("turn", 0))
            scenario_turn = (
                scenario.turns[saved_turn - 1]
                if 0 < saved_turn <= len(scenario.turns)
                else ""
            )
            if is_tool_turn(scenario_turn) or saved_arm.get("has_tool_calls"):
                continue
            if saved_arm.get(
                "collapsed",
                int(saved_arm.get("output_tokens", 0) or 0) < COLLAPSE_TOKEN_THRESHOLD,
            ) is True:
                consecutive_collapses += 1
                continue
            break

    previous_arm_prompt_tokens = (
        int(results[-1].get("arm", {}).get("input_tokens") or 0)
        if results else None
    )

    turns = scenario.turns[:max_turns] if max_turns else scenario.turns

    with httpx.Client() as client:
        if budget:
            if set_proxy_budget(client, proxy_url, budget):
                print(f"  Budget set to {budget} tokens")
            else:
                print("  WARNING: Could not set budget via admin API")

        # Arm config is applied per-session via the X-Session-Config header on each
        # proxy chat call (see send_chat session_config=arm_config below), NOT via a
        # global PATCH /admin/config. This scopes the arm's overrides to this run's
        # session only, so concurrent arms/runs cannot clobber each other's config
        # and global config_overrides.json is never touched.
        if arm_config:
            print(f"  Arm config (per-session): {arm_config}")

        # Effective-config snapshot first: it feeds both the experiment record
        # and the treatment preflight (single request, no duplicate fetch).
        config_snapshot = snapshot_proxy_config(client, proxy_url)

        # Preflight BEFORE any paid calls: verify the ambient treatment this arm
        # requires but cannot set through session config (SESSION_CONFIG_DENYLIST
        # blocks e.g. filter_enabled). Raises ArmPreflightError on mismatch so a
        # run never pays for the wrong treatment.
        verify_arm_treatment(client, proxy_url, arm, arm_def, effective_config=config_snapshot)

        if resume and results and not is_direct_arm and arm != "filter_only":
            resumed_trace = get_proxy_trace(
                client, proxy_url, session_id=proxy_session_id,
            )
            if resumed_trace.get("error"):
                raise ArmPreflightError(
                    "Cannot safely resume: the checkpoint's proxy session is no longer "
                    "available. Start this scenario fresh; no paid calls were made."
                )

        for i, turn in enumerate(turns, 1):
            if i <= start_turn:
                continue
            user_display = turn["user"] if isinstance(turn, dict) else turn
            turn_messages = build_turn_messages(turn)
            # Every proxy answer is provisional until generic response validity
            # and any scenario-specific quality check have passed. This keeps a
            # transport error or malformed answer on an otherwise unchecked turn
            # out of both replay history and durable extracted context.
            quality_candidate = not is_direct_arm and arm != "filter_only"
            print(f"\n{'='*60}")
            print(f"  TURN {i}/{len(turns)}: {scenario.name} [{arm}]")
            print(f"  User: {user_display[:80]}...")
            print(f"{'='*60}")

            direct_history.extend(turn_messages)
            arm_history.extend(turn_messages)

            direct_est = estimate_messages_tokens(direct_history)
            arm_est = estimate_messages_tokens(arm_history)

            is_filter_only = arm == "filter_only"

            if is_filter_only:
                from .filter import apply_filter_to_history
                arm_chat_history = apply_filter_to_history(arm_history)
                arm_est = estimate_messages_tokens(arm_chat_history)
            else:
                arm_chat_history = arm_history

            # The append-epoch arm runs its guarded proxy request first. If its
            # provider-bound prefix drifted, the proxy returns 409 before the
            # paid arm call and the guard below aborts before this turn's paid
            # direct comparison too.
            defer_direct = arm == "proxy_plus_filter_append_epoch"
            if not defer_direct:
                print(f"  [direct] Sending {len(direct_history)} messages (~{direct_est} tokens)...")
                direct_text, direct_latency, direct_usage = send_chat(
                    client, direct_url, _key, direct_history, model
                )
                direct_input = direct_usage.get("prompt_tokens", direct_est)
                direct_output = direct_usage.get("completion_tokens", estimate_tokens(direct_text))
                direct_has_tool_calls = response_has_tool_calls(direct_text, direct_usage)
                # Paired baseline cache telemetry: every arm turn sends the same
                # direct request, so its cache split is always available.
                direct_hit, direct_miss = _upstream_cache_split(direct_usage, direct_input)
                print(f"  [direct] {direct_input} in / {direct_output} out in {direct_latency:.0f}ms")

            if is_filter_only:
                print(f"  [arm={arm}] Sending {len(arm_chat_history)} messages (~{arm_est} tokens, filter-preprocessed)...")
                arm_text, arm_latency, arm_usage = send_chat(
                    client, direct_url, _key, arm_chat_history, model
                )
                arm_input = arm_usage.get("prompt_tokens", arm_est)
                arm_output = arm_usage.get("completion_tokens", estimate_tokens(arm_text))
                arm_has_tool_calls = response_has_tool_calls(arm_text, arm_usage)
                arm_hit, arm_miss = _upstream_cache_split(arm_usage, arm_input)
                print(f"  [arm={arm}] {arm_input} in / {arm_output} out in {arm_latency:.0f}ms (filter-only)")
                trace_turn = {
                    "assembly_mode": "filter_only",
                    "input_tokens": arm_input,
                    "rewritten_tokens": arm_est,
                    "savings_tokens": direct_input - arm_input if direct_input > arm_input else 0,
                    "savings_ratio": round((direct_input - arm_input) / direct_input, 4) if direct_input > 0 else 0.0,
                    "facts_stored": 0,
                    "assembly_latency_ms": 0.0,
                    "extraction_latency_ms": 0.0,
                    "session_id": "",
                    "cache_hit_tokens": arm_hit,
                    "cache_miss_tokens": arm_miss,
                    "prompt_tokens_actual": arm_input,
                    "output_tokens": arm_output,
                    "turn": i,
                    "warm_start": None,
                    "prefix_frozen": False,
                    "phase2_enabled": False,
                    "phase2_appended": False,
                    "prefix_intact": None,
                    "prefix_invalidated": False,
                }
            elif is_direct_arm:
                arm_text, arm_latency, arm_usage = direct_text, direct_latency, direct_usage
                arm_input, arm_output = direct_input, direct_output
                arm_has_tool_calls = direct_has_tool_calls
                print(f"  [arm={arm}] Using direct baseline (no proxy)")
                trace_turn = {
                    "assembly_mode": "direct",
                    "input_tokens": direct_input,
                    "rewritten_tokens": direct_input,
                    "savings_tokens": 0,
                    "savings_ratio": 0.0,
                    "facts_stored": 0,
                    "assembly_latency_ms": 0.0,
                    "extraction_latency_ms": 0.0,
                    "session_id": "",
                    # Record the REAL upstream cache split (DeepSeek reports
                    # prompt_cache_hit_tokens). Without this the passthrough
                    # baseline has no cache telemetry and the verdict is always
                    # INCONCLUSIVE.
                    "cache_hit_tokens": direct_hit,
                    "cache_miss_tokens": direct_miss,
                    "prompt_tokens_actual": direct_input,
                    "output_tokens": direct_output,
                    "turn": i,
                    "warm_start": None,
                    "prefix_frozen": False,
                    "phase2_enabled": False,
                    "phase2_appended": False,
                    "prefix_intact": None,
                    "prefix_invalidated": False,
                }
            else:
                trace_before = get_proxy_trace(
                    client, proxy_url, session_id=proxy_session_id,
                )
                known_turn_ids = {
                    str(item.get("turn_id"))
                    for item in trace_before.get("turns", [])
                    if item.get("turn_id")
                }
                print(f"  [arm={arm}] Sending {len(arm_history)} messages (~{arm_est} tokens)...")
                arm_request_started_at = time.time()
                arm_text, arm_latency, arm_usage = send_chat(
                    client, proxy_url, _key, arm_history, model,
                    session_id=proxy_session_id, session_config=arm_config,
                    cache_drift_guard=True,
                    quality_candidate=quality_candidate,
                )
                arm_input = arm_usage.get("prompt_tokens", arm_est)
                arm_output = arm_usage.get("completion_tokens", estimate_tokens(arm_text))
                arm_has_tool_calls = response_has_tool_calls(arm_text, arm_usage)
                print(f"  [arm={arm}] {arm_input} in / {arm_output} out in {arm_latency:.0f}ms")

                initial_arm_failure = response_failure_reason(arm_text, arm_usage)
                try:
                    raw_trace_turn = _wait_for_new_trace_turn(
                        client,
                        proxy_url,
                        proxy_session_id or "",
                        known_turn_ids,
                        arm_request_started_at,
                        poll_interval_s=poll_interval_s,
                    )
                except RuntimeError as exc:
                    if initial_arm_failure is None:
                        raise
                    raw_trace_turn = {
                        "turn_id": "",
                        "trace_correlation_error": str(exc),
                        "helper_telemetry_available": False,
                    }

                trace_turn = _normalize_proxy_trace_turn(
                    raw_trace_turn,
                    session_id=proxy_session_id or "",
                    turn=i,
                    output_tokens=arm_output,
                    usage=arm_usage,
                )
                for audit_line in format_cache_drift_attempts(i, trace_turn):
                    print(audit_line)
                expected_exact_repeats = (
                    int(turn["expected_exact_tool_repeats"])
                    if isinstance(turn, dict)
                    and "expected_exact_tool_repeats" in turn
                    else None
                )
                if not trace_turn.get("trace_correlation_error"):
                    enforce_append_admission_guard(
                        turn=i,
                        scenario=scenario.name,
                        arm=arm,
                        trace=trace_turn,
                        output_dir=output_dir,
                        expected_exact_repeats=expected_exact_repeats,
                    )
                    enforce_cache_drift_guard(
                        turn=i,
                        scenario=scenario.name,
                        arm=arm,
                        trace=trace_turn,
                        output_dir=output_dir,
                        previous_prompt_tokens=previous_arm_prompt_tokens,
                    )
                if defer_direct:
                    print(f"  [direct] Sending {len(direct_history)} messages (~{direct_est} tokens)...")
                    direct_text, direct_latency, direct_usage = send_chat(
                        client, direct_url, _key, direct_history, model
                    )
                    direct_input = direct_usage.get("prompt_tokens", direct_est)
                    direct_output = direct_usage.get(
                        "completion_tokens", estimate_tokens(direct_text),
                    )
                    direct_has_tool_calls = response_has_tool_calls(direct_text, direct_usage)
                    direct_hit, direct_miss = _upstream_cache_split(direct_usage, direct_input)
                    print(
                        f"  [direct] {direct_input} in / {direct_output} out "
                        f"in {direct_latency:.0f}ms"
                    )

            # Main-line task-success checks (cache-respecting Phase 0): the
            # quality instrument for agent-solo scenarios -- asserts the
            # agent's actual response still carries expected signals after
            # history compression, where fact probes never fire.
            turn_task_results = run_task_success_checks(
                scenario.task_success_checks, i, arm_text, direct_text,
                arm_has_tool_calls=arm_has_tool_calls,
                direct_has_tool_calls=direct_has_tool_calls,
                attempt=1,
            )
            task_success_results.extend(turn_task_results)
            rejected_arm_attempts: list[dict] = []
            rejected_direct_attempts: list[dict] = []
            arm_failure = response_failure_reason(arm_text, arm_usage)
            direct_failure = response_failure_reason(direct_text, direct_usage)
            arm_needs_retry = bool(arm_failure) or any(
                r.get("arm_pass") is False for r in turn_task_results
            )
            direct_needs_retry = bool(direct_failure) or any(
                r.get("direct_pass") is False for r in turn_task_results
            )

            if arm_failure:
                print(f"  [quality] Arm response rejected: {arm_failure}")
            if direct_failure:
                print(f"  [quality] Direct response rejected: {direct_failure}")

            if quality_retry and (arm_needs_retry or direct_needs_retry):
                print("  [quality] First attempt failed validation; discarding it and retrying once")
                first_arm_input = arm_input

                if direct_needs_retry:
                    rejected_direct_attempts.append({
                        "attempt": 1,
                        "input_tokens": direct_input,
                        "output_tokens": direct_output,
                        "latency_ms": round(direct_latency, 1),
                        "response": render_response(direct_text, direct_usage),
                        "cache_hit_tokens": direct_hit,
                        "cache_miss_tokens": direct_miss,
                        "failure_reason": direct_failure,
                    })
                    print(f"  [direct] Quality retry with unchanged {len(direct_history)}-message prompt...")
                    direct_text, direct_latency, direct_usage = send_chat(
                        client, direct_url, _key, direct_history, model
                    )
                    direct_input = direct_usage.get("prompt_tokens", direct_est)
                    direct_output = direct_usage.get(
                        "completion_tokens", estimate_tokens(direct_text),
                    )
                    direct_has_tool_calls = response_has_tool_calls(direct_text, direct_usage)
                    direct_hit, direct_miss = _upstream_cache_split(direct_usage, direct_input)

                if arm_needs_retry:
                    rejected_arm_attempts.append({
                        "attempt": 1,
                        "input_tokens": arm_input,
                        "output_tokens": arm_output,
                        "latency_ms": round(arm_latency, 1),
                        "response": render_response(arm_text, arm_usage),
                        "trace": trace_turn,
                        "failure_reason": arm_failure,
                    })
                    print(f"  [arm={arm}] Quality retry with unchanged prompt...")
                    if is_direct_arm:
                        # Direct arms have one physical response for both sides.
                        # Reuse the direct retry when it already ran.
                        if not direct_needs_retry:
                            direct_text, direct_latency, direct_usage = send_chat(
                                client, direct_url, _key, direct_history, model
                            )
                            direct_input = direct_usage.get("prompt_tokens", direct_est)
                            direct_output = direct_usage.get(
                                "completion_tokens", estimate_tokens(direct_text),
                            )
                            direct_has_tool_calls = response_has_tool_calls(direct_text, direct_usage)
                            direct_hit, direct_miss = _upstream_cache_split(direct_usage, direct_input)
                        arm_text, arm_latency, arm_usage = direct_text, direct_latency, direct_usage
                        arm_input, arm_output = direct_input, direct_output
                        arm_has_tool_calls = direct_has_tool_calls
                        trace_turn.update({
                            "input_tokens": arm_input,
                            "rewritten_tokens": arm_input,
                            "prompt_tokens_actual": arm_input,
                            "output_tokens": arm_output,
                            "cache_hit_tokens": direct_hit,
                            "cache_miss_tokens": direct_miss,
                        })
                    elif is_filter_only:
                        arm_text, arm_latency, arm_usage = send_chat(
                            client, direct_url, _key, arm_chat_history, model
                        )
                        arm_input = arm_usage.get("prompt_tokens", arm_est)
                        arm_output = arm_usage.get(
                            "completion_tokens", estimate_tokens(arm_text),
                        )
                        arm_has_tool_calls = response_has_tool_calls(arm_text, arm_usage)
                        arm_hit, arm_miss = _upstream_cache_split(arm_usage, arm_input)
                        trace_turn.update({
                            "input_tokens": arm_input,
                            "prompt_tokens_actual": arm_input,
                            "output_tokens": arm_output,
                            "cache_hit_tokens": arm_hit,
                            "cache_miss_tokens": arm_miss,
                        })
                    else:
                        (
                            arm_text, arm_latency, arm_usage, arm_input,
                            arm_output, arm_has_tool_calls, trace_turn,
                        ) = _retry_proxy_call(
                            client=client,
                            proxy_url=proxy_url,
                            api_key=_key,
                            history=arm_history,
                            model=model,
                            session_id=proxy_session_id or "",
                            arm_config=arm_config,
                            scenario=scenario,
                            arm=arm,
                            turn=i,
                            output_dir=output_dir,
                            previous_prompt_tokens=first_arm_input,
                            poll_interval_s=poll_interval_s,
                            expected_exact_repeats=expected_exact_repeats,
                        )

                retry_results = run_task_success_checks(
                    scenario.task_success_checks, i, arm_text, direct_text,
                    arm_has_tool_calls=arm_has_tool_calls,
                    direct_has_tool_calls=direct_has_tool_calls,
                    attempt=2,
                )
                task_success_results.extend(retry_results)
                arm_failure = response_failure_reason(arm_text, arm_usage)
                direct_failure = response_failure_reason(direct_text, direct_usage)
                if arm_failure or direct_failure:
                    quality_abort_reason = f"invalid_response_after_retry_turn_{i}"
                    print(
                        "  [ABORT] Retry also returned an invalid response; "
                        "it will not enter history"
                    )
                elif any(
                    r.get("arm_pass") is False or r.get("direct_pass") is False
                    for r in retry_results
                ):
                    quality_abort_reason = f"quality_check_failed_after_retry_turn_{i}"
                    print("  [ABORT] Quality retry also failed; rejected response will not enter history")
            elif arm_failure or direct_failure:
                quality_abort_reason = f"invalid_response_turn_{i}"
                print("  [ABORT] Invalid response will not enter history")

            if (
                quality_candidate
                and not quality_abort_reason
                and not is_direct_arm
                and not is_filter_only
            ):
                try:
                    acceptance = accept_quality_candidate(
                        client,
                        proxy_url,
                        _key,
                        session_id=proxy_session_id or "",
                        turn_id=str(trace_turn.get("turn_id") or ""),
                        messages=arm_history,
                        response_text=arm_text,
                        finish_reason=response_finish_reason(arm_usage),
                    )
                    additive_updates = {
                        "facts_stored",
                        "duplicates_skipped",
                        "invalidations_attempted",
                        "invalidations_matched",
                        "extraction_latency_ms",
                        "extractor_prompt_tokens",
                        "extractor_completion_tokens",
                        "extractor_llm_calls",
                        "extractor_cached_tokens",
                        "embedding_tokens",
                    }
                    for key, value in acceptance.get("trace_updates", {}).items():
                        if key in additive_updates:
                            trace_turn[key] = (trace_turn.get(key, 0) or 0) + (value or 0)
                    trace_turn["quality_candidate_promoted"] = True
                    print("  [quality] Accepted response promoted into durable context")
                except Exception as exc:
                    quality_abort_reason = f"quality_promotion_failed_turn_{i}"
                    trace_turn["quality_candidate_promoted"] = False
                    trace_turn["quality_promotion_error"] = str(exc)
                    print(
                        "  [ABORT] Accepted response could not be promoted; "
                        "it will not enter history"
                    )

            continuity_turn = tracker.observe_turn(i, arm_text)

            # Agent-solo tool-continuation turns naturally produce short
            # responses (the model just acknowledges the tool result before the
            # next step). That is normal agent behavior, NOT output collapse /
            # degeneration, so the collapse guard must not count them. Leave the
            # streak unchanged on tool-loop turns (neither increment nor reset).
            arm_collapsed = (
                not is_tool_turn(turn)
                and not arm_has_tool_calls
                and arm_output < COLLAPSE_TOKEN_THRESHOLD
            )
            if is_tool_turn(turn) or arm_has_tool_calls:
                pass
            elif arm_collapsed:
                consecutive_collapses += 1
                print(f"  [WARN]   Output collapse: {arm_output} tokens "
                      f"(consecutive: {consecutive_collapses}/{COLLAPSE_CONSECUTIVE_LIMIT})")
            else:
                consecutive_collapses = 0

            direct_rendered = render_response(direct_text, direct_usage)
            arm_rendered = render_response(arm_text, arm_usage)
            if not quality_abort_reason:
                direct_history.append({"role": "assistant", "content": direct_rendered})
                arm_history.append({"role": "assistant", "content": arm_rendered})

            result = {
                "turn": i,
                "user_msg_preview": user_display[:80],
                "user_msg": user_display,
                "direct": {
                    "input_tokens": direct_input,
                    "output_tokens": direct_output,
                    "latency_ms": round(direct_latency, 1),
                    "response_preview": direct_rendered[:150],
                    "response": direct_rendered,
                    "has_tool_calls": direct_has_tool_calls,
                    "tool_calls": response_tool_calls(direct_usage),
                    "finish_reason": response_finish_reason(direct_usage),
                    "provider": response_provider_metadata(direct_usage),
                    # Paired baseline cache split (see capture above).
                    "cache_hit_tokens": direct_hit,
                    "cache_miss_tokens": direct_miss,
                    "rejected_attempts": rejected_direct_attempts,
                },
                "arm": {
                    "input_tokens": arm_input,
                    "output_tokens": arm_output,
                    "latency_ms": round(arm_latency, 1),
                    "response_preview": arm_rendered[:150],
                    "response": arm_rendered,
                    "has_tool_calls": arm_has_tool_calls,
                    "tool_calls": response_tool_calls(arm_usage),
                    "finish_reason": response_finish_reason(arm_usage),
                    "provider": response_provider_metadata(arm_usage),
                    "collapsed": arm_collapsed,
                    "rejected_attempts": rejected_arm_attempts,
                },
                "trace": trace_turn,
                "continuity": continuity_turn,
                "quality_accepted": not bool(quality_abort_reason),
            }
            if (
                isinstance(turn, dict)
                and "expected_exact_tool_repeats" in turn
            ):
                result["expected"] = {
                    "exact_tool_repeats": int(
                        turn["expected_exact_tool_repeats"]
                    ),
                    "label": "scenario-declared repeated tool payload",
                }

            # 3-axis gate decision inputs (cache-respecting strategy Phase 0):
            # emitted per turn so the cost x quality x recall gate can be tuned
            # from real traces instead of assumed constants.
            result["gate_inputs"] = _build_gate_inputs(trace_turn)

            if pricing is not None:
                turn_cost = compute_turn_cost(trace_turn, pricing)
                result["effective_cost_usd"] = turn_cost.effective_cost_usd
                result["cache_data_available"] = turn_cost.cache_data_available

            results.append(result)
            previous_arm_prompt_tokens = int(arm_input or 0)

            if run_probes and not quality_abort_reason:
                probes = run_fact_probes(
                    client, scenario, direct_history, arm_history,
                    proxy_url, direct_url, model, i, api_key=_key,
                    proxy_session_id=proxy_session_id, arm_config=arm_config,
                )
                probe_results.extend(probes)
                for p in probes:
                    if "direct_recall" in p and "arm_recall" in p:
                        tracker.record_probe_result(
                            direct_recall=p["direct_recall"],
                            arm_recall=p["arm_recall"],
                        )

            save_checkpoint(
                ckpt_path, scenario.name, arm, budget,
                results, probe_results,
                direct_history, arm_history, proxy_session_id,
                task_success_results=task_success_results,
            )

            if quality_abort_reason:
                break

            if collapse_abort and consecutive_collapses >= COLLAPSE_CONSECUTIVE_LIMIT:
                print(f"\n  [ABORT]  Output collapsed for {COLLAPSE_CONSECUTIVE_LIMIT} "
                      f"consecutive turns. Stopping.")
                break

    if ckpt_path.exists():
        ckpt_path.unlink()

    if results:
        known_files = set(tracker._seen_files.keys())
        known_commands = set(tracker._seen_commands.keys())
        final_response = results[-1].get("arm", {}).get("response", "")
        final_continuity = tracker.compute(
            final_response=final_response,
            known_files=known_files,
            known_commands=known_commands,
        )
    else:
        final_continuity = tracker.compute()

    total_savings = sum(r["trace"].get("savings_tokens", 0) for r in results)

    probe_summary = {}
    if probe_results:
        evaluated_probes = [
            p for p in probe_results
            if "direct_recall" in p and "arm_recall" in p
        ]
        probe_summary = {
            "total_probes": len(probe_results),
            "evaluated_probes": len(evaluated_probes),
        }
        if evaluated_probes:
            avg_direct_recall = sum(p["direct_recall"] for p in evaluated_probes) / len(evaluated_probes)
            avg_arm_recall = sum(p["arm_recall"] for p in evaluated_probes) / len(evaluated_probes)
            probe_summary.update({
                "avg_direct_recall": round(avg_direct_recall, 3),
                "avg_arm_recall": round(avg_arm_recall, 3),
                "recall_preservation": (
                    round(avg_arm_recall / avg_direct_recall, 3)
                    if avg_direct_recall > 0 else 0
                ),
            })

    quality = {**probe_summary}
    task_success_summary = summarize_task_success(task_success_results)
    if task_success_summary:
        quality["task_success"] = task_success_summary

    aborted = bool(quality_abort_reason) or consecutive_collapses >= COLLAPSE_CONSECUTIVE_LIMIT

    if not results:
        final_continuity = tracker.compute()

    bootstrap_result = None
    if run_restart and not is_direct_arm and not aborted:
        try:
            with httpx.Client() as restart_client:
                bootstrap_result = run_restart_bootstrap(
                    restart_client, scenario, proxy_url, direct_url,
                    model, _key, arm_config=arm_config,
                    restart_oracle=getattr(scenario, "restart_oracle", None),
                    arm_name=arm,
                )
            final_continuity.turn_one_orientation_score = bootstrap_result.get("orientation_score", 0.0)
        except Exception as e:
            print(f"  [WARN] Restart/bootstrap failed: {e}")
            bootstrap_result = {"error": str(e)}

    background_passes: list[dict] | None = None
    background_settled = False
    if proxy_session_id and not is_direct_arm and not is_filter_only:
        with httpx.Client() as trace_client:
            final_proxy_trace, background_settled = _wait_for_background_settle(
                trace_client,
                proxy_url,
                proxy_session_id,
                poll_interval_s=poll_interval_s,
            )
        if not final_proxy_trace.get("error"):
            background_passes = final_proxy_trace.get("background_passes", [])
        if not background_settled:
            print("  [WARN] Background helper work did not prove settled; cost is partial")

    summary = _build_run_summary(
        results,
        total_savings=total_savings,
        pricing=pricing,
        background_passes=background_passes,
        background_settled=background_settled,
    )

    data = {
        "scenario": scenario.name,
        "description": scenario.description,
        "model": model,
        "budget": budget,
        "arm": arm,
        "turns_run": len(results),
        "turns_total": len(turns),
        "aborted": aborted,
        "abort_reason": (
            quality_abort_reason
            if quality_abort_reason
            else f"output_collapse_{COLLAPSE_CONSECUTIVE_LIMIT}_consecutive"
            if aborted else ""
        ),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summary,
        "quality": quality,
        "continuity": asdict(final_continuity),
        "bootstrap": bootstrap_result,
        "config_snapshot": config_snapshot,
        "arm_config_overrides": arm_config,
        "turns": results,
        "fact_probes": probe_results,
        "task_success_checks": task_success_results,
        "cache_drift_audit": summarize_cache_drift(results),
    }

    if arm == "proxy_plus_filter_dual_lane":
        data["dual_lane_summary"] = summarize_dual_lane(data)
        data["dual_lane_acceptance"] = evaluate_dual_lane_acceptance(data)

    return data


def run_experiment(
    experiment_name: str,
    scenarios: list[Scenario],
    arms: list[str],
    budgets: list[int | None],
    proxy_url: str,
    direct_url: str,
    model: str,
    output_dir: Path,
    resume: bool,
    api_key: str,
    max_turns: int | None = None,
    pricing: PricingModel | None = None,
    poll_interval_s: float = 3.0,
    kill_criterion: float | None = None,
    recall_margin: float = 0.05,
    run_probes: bool = True,
    run_restart: bool = True,
    collapse_abort: bool = True,
    quality_retry: bool = True,
) -> dict:
    """Run a named experiment across scenarios x arms x budgets.

    Returns {"experiment_dir": Path, "runs": [run data dicts],
    "metadata": experiment.json contents incl. the versioned recall-gate verdict} so
    callers can publish complete evidence artifacts.
    """
    experiment_started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    experiment_dir = output_dir / "experiments" / experiment_name
    experiment_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    for arm_name in arms:
        arm_def = ARMS.get(arm_name)
        if not arm_def:
            print(f"  WARNING: Unknown arm '{arm_name}', skipping")
            continue

        for scenario in scenarios:
            for budget in budgets:
                print(f"\n{'#'*70}")
                print(f"  [{experiment_name}] Running: {scenario.name} / {arm_name} @ budget={budget or 'default'}")
                print(f"{'#'*70}")

                data = run_benchmark(
                    scenario, arm_name, proxy_url, direct_url, model,
                    budget, experiment_dir, resume, api_key=api_key,
                    max_turns=max_turns, pricing=pricing,
                    poll_interval_s=poll_interval_s,
                    run_probes=run_probes,
                    run_restart=run_restart,
                    collapse_abort=collapse_abort,
                    quality_retry=quality_retry,
                )
                data["experiment"] = experiment_name
                # Persist completed evidence before rendering. A display-only
                # failure must not discard an otherwise valid paid run.
                save_results(data, experiment_dir)
                print_summary(data)
                all_results.append(data)

    metadata = {
        "experiment": experiment_name,
        "started_at": experiment_started_at,
        "model": model,
        "arms": arms,
        "budgets": [b for b in budgets],
        "scenarios": [s.name for s in scenarios],
        "results_summary": [
            {
                "scenario": d["scenario"],
                "arm": d.get("arm", "unknown"),
                "budget": d["budget"],
                "turns": d["turns_run"],
                "turns_total": d.get("turns_total", d["turns_run"]),
                "aborted": d.get("aborted", False),
                "abort_reason": d.get("abort_reason", ""),
                "savings_ratio": d["summary"]["overall_savings_ratio"],
                "direct_tokens": d["summary"]["total_direct_input_tokens"],
                "arm_tokens": d["summary"]["total_proxy_input_tokens"],
                "savings_tokens": d["summary"]["total_savings_tokens"],
                "avg_arm_recall": d.get("quality", {}).get("avg_arm_recall"),
                "avg_direct_recall": d.get("quality", {}).get("avg_direct_recall"),
                "recall_preservation": d.get("quality", {}).get("recall_preservation"),
                "dual_lane_verdict": d.get("dual_lane_acceptance", {}).get("verdict"),
            }
            for d in all_results
        ],
    }
    metadata["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metadata["dual_lane_acceptance"] = [
        {
            "scenario": d["scenario"],
            "arm": d.get("arm", "unknown"),
            **d["dual_lane_acceptance"],
        }
        for d in all_results if "dual_lane_acceptance" in d
    ]
    if kill_criterion is None:
        gate_verdict = evaluate_recall_gate(all_results, recall_margin)
    else:
        gate_verdict = evaluate_kill_criterion(all_results, kill_criterion)
    metadata["recall_gate"] = gate_verdict
    if kill_criterion is not None:
        metadata["kill_criterion"] = gate_verdict
    if gate_verdict.get("gate_type") == "legacy_relative_uplift":
        print(f"\n  Gate 0 v1 (legacy relative uplift, threshold {kill_criterion}):")
    else:
        print(f"\n  Gate 0 v2 (recall non-inferiority, margin {recall_margin}):")
    if gate_verdict.get("evaluated"):
        print(f"    verdict:               {gate_verdict['verdict']}")
        print(f"    avg direct recall:     {gate_verdict['avg_direct_recall']}")
        print(f"    avg arm recall:        {gate_verdict['avg_arm_recall']}")
        if gate_verdict.get("gate_type") == "legacy_relative_uplift":
            print(f"    recall preservation:   {gate_verdict['recall_preservation']} "
                  f"(required >= {gate_verdict['required_preservation']})")
        else:
            print(f"    recall delta:          {gate_verdict['recall_delta']} "
                  f"(arm required >= {gate_verdict['required_arm_recall']})")
        print(f"    probes pooled:         {gate_verdict['total_probes']}")
        if gate_verdict.get("skipped_probes"):
            print(f"    probes deferred:       {gate_verdict['skipped_probes']}")
    else:
        print(f"    INCONCLUSIVE: {gate_verdict['reason']}")
    if gate_verdict.get("excluded_incomplete_runs"):
        print(f"    incomplete runs excluded: {gate_verdict['excluded_incomplete_runs']}")
    with open(experiment_dir / "experiment.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    if len(all_results) > 1:
        print_cross_scenario_summary(all_results)

    print(f"\n  Experiment '{experiment_name}' complete -- {len(all_results)} runs saved to {experiment_dir}")
    return {
        "experiment_dir": experiment_dir,
        "runs": all_results,
        "metadata": metadata,
    }
