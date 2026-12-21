"""Pure measurement and acceptance verdicts for the dual-lane proxy arm."""

from __future__ import annotations

from collections import Counter

PASS = "PASS"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"


def _check(status: str, *, value=None, threshold=None, reason: str = "") -> dict:
    return {
        "status": status,
        "value": value,
        "threshold": threshold,
        "reason": reason,
    }


def summarize_dual_lane(run: dict) -> dict:
    """Aggregate truthful delivery evidence already captured per proxy turn."""
    traces = [turn.get("trace", {}) for turn in run.get("turns", [])]
    normal = [trace for trace in traces if not trace.get("bench_probe")]
    shape_reasons = Counter(
        str(trace.get("history_shape_reason") or "") for trace in normal
    )
    sources = Counter(
        str(trace.get("relevant_context_source") or "") for trace in normal
        if trace.get("relevant_context_source")
    )
    return {
        "normal_turns": len(normal),
        "context_block_delivered_turns": sum(
            bool(trace.get("context_block_delivered")) for trace in normal
        ),
        "relevant_context_delivered_turns": sum(
            bool(trace.get("relevant_context_delivered")) for trace in normal
        ),
        "relevant_context_chars": sum(
            int(trace.get("relevant_context_chars") or 0) for trace in normal
        ),
        "context_freshness_items": sum(
            int(trace.get("context_freshness_items") or 0) for trace in normal
        ),
        "context_freshness_files": sum(
            int(trace.get("context_freshness_files") or 0) for trace in normal
        ),
        "history_shaped_turns": sum(
            bool(trace.get("history_shaped")) for trace in normal
        ),
        "history_shape_reasons": dict(sorted(shape_reasons.items())),
        "relevant_context_sources": dict(sorted(sources.items())),
        "composer_fallback_turns": sum(
            str(trace.get("fallback_reason") or "").startswith("dual_lane_compose:")
            for trace in normal
        ),
    }


def _paired_probes(run: dict) -> tuple[list[dict], int]:
    probes = list(run.get("fact_probes", []))
    evaluated = [
        probe for probe in probes
        if "direct_recall" in probe and "arm_recall" in probe
    ]
    return evaluated, len(probes) - len(evaluated)


def evaluate_dual_lane_acceptance(run: dict) -> dict:
    """Evaluate the eight pre-registered Phase 4 checks without network I/O."""
    checks: dict[str, dict] = {}

    bootstrap = run.get("bootstrap")
    orientation = bootstrap.get("orientation_score") if isinstance(bootstrap, dict) else None
    if orientation is None or (isinstance(bootstrap, dict) and bootstrap.get("error")):
        checks["restart_orientation"] = _check(
            INCONCLUSIVE, threshold=0.80, reason="restart orientation was not measured",
        )
    else:
        checks["restart_orientation"] = _check(
            PASS if float(orientation) >= 0.80 else FAIL,
            value=round(float(orientation), 4), threshold=0.80,
        )

    probes, deferred = _paired_probes(run)
    if not probes:
        checks["recall_noninferiority"] = _check(
            INCONCLUSIVE, threshold=-0.05, reason="no evaluable paired fact probes",
        )
        checks["probes_evaluable"] = _check(
            INCONCLUSIVE, value={"evaluated": 0, "deferred": deferred},
            threshold="at least one evaluable probe",
            reason="all probes were missing or deferred",
        )
    else:
        direct = sum(float(probe["direct_recall"]) for probe in probes) / len(probes)
        arm = sum(float(probe["arm_recall"]) for probe in probes) / len(probes)
        delta = arm - direct
        checks["recall_noninferiority"] = _check(
            PASS if delta >= -0.05 else FAIL,
            value=round(delta, 4), threshold=-0.05,
        )
        checks["probes_evaluable"] = _check(
            PASS,
            value={"evaluated": len(probes), "deferred": deferred},
            threshold="at least one evaluable probe; not all deferred",
        )

    summary = run.get("summary", {})
    direct_input = int(summary.get("total_direct_input_tokens") or 0)
    arm_input = int(summary.get("total_proxy_input_tokens") or 0)
    if direct_input <= 0:
        checks["input_tokens"] = _check(
            INCONCLUSIVE, threshold=1.10, reason="direct input tokens unavailable",
        )
    else:
        ratio = arm_input / direct_input
        checks["input_tokens"] = _check(
            PASS if ratio <= 1.10 else FAIL,
            value=round(ratio, 4), threshold=1.10,
        )

    arm_hit = int(summary.get("total_cache_hit_tokens") or 0)
    arm_miss = int(summary.get("total_cache_miss_tokens") or 0)
    direct_hit = sum(
        int(turn.get("direct", {}).get("cache_hit_tokens") or 0)
        for turn in run.get("turns", [])
    )
    direct_miss = sum(
        int(turn.get("direct", {}).get("cache_miss_tokens") or 0)
        for turn in run.get("turns", [])
    )
    if arm_hit + arm_miss <= 0 or direct_hit + direct_miss <= 0:
        checks["cache_hit_rate"] = _check(
            INCONCLUSIVE, threshold=-0.05,
            reason="paired cache telemetry unavailable",
        )
    else:
        arm_rate = arm_hit / (arm_hit + arm_miss)
        direct_rate = direct_hit / (direct_hit + direct_miss)
        delta = arm_rate - direct_rate
        checks["cache_hit_rate"] = _check(
            PASS if delta >= -0.05 else FAIL,
            value=round(delta, 4), threshold=-0.05,
        )

    normal_traces = [
        turn.get("trace", {}) for turn in run.get("turns", [])
        if not turn.get("trace", {}).get("bench_probe")
    ]
    reasons = [
        " ".join(str(trace.get(key) or "") for key in (
            "assembly_reason", "fallback_reason", "prefix_invalidated_reason",
            "curator_skip_reason",
        )).lower()
        for trace in normal_traces
    ]
    transitions = sum("curator_transition" in reason for reason in reasons)
    checks["curator_transition"] = _check(
        PASS if transitions == 0 else FAIL, value=transitions, threshold=0,
    )

    omissions = 0
    for trace, reason in zip(normal_traces, reasons):
        missing_enabled_block = (
            str(trace.get("context_block_mode") or "off") != "off"
            and not trace.get("context_block_delivered")
        )
        no_context_delivered = not (
            trace.get("context_block_delivered")
            or trace.get("relevant_context_delivered")
        )
        if (missing_enabled_block or no_context_delivered) and (
            "savings" in reason or "cost" in reason
        ):
            omissions += 1
    checks["savings_cost_omissions"] = _check(
        PASS if omissions == 0 else FAIL, value=omissions, threshold=0,
    )

    direct_output = sum(
        int(turn.get("direct", {}).get("output_tokens") or 0)
        for turn in run.get("turns", [])
    )
    arm_output = sum(
        int(turn.get("arm", {}).get("output_tokens") or 0)
        for turn in run.get("turns", [])
    )
    if direct_output <= 0:
        checks["output_tokens"] = _check(
            INCONCLUSIVE, threshold=1.10, reason="direct output tokens unavailable",
        )
    else:
        ratio = arm_output / direct_output
        reason = ""
        if ratio > 1.10:
            reason = "documented quality improvement requires human review; not auto-passed"
        checks["output_tokens"] = _check(
            PASS if ratio <= 1.10 else FAIL,
            value=round(ratio, 4), threshold=1.10, reason=reason,
        )

    statuses = [check["status"] for check in checks.values()]
    verdict = FAIL if FAIL in statuses else (PASS if all(s == PASS for s in statuses) else INCONCLUSIVE)
    return {
        "verdict": verdict,
        "checks": checks,
        "summary": summarize_dual_lane(run),
    }


__all__ = ["evaluate_dual_lane_acceptance", "summarize_dual_lane"]
