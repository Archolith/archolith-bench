"""Formatting and run-level verdicts for provider-bound cache drift audits."""

from __future__ import annotations

import json
import time
from pathlib import Path

CACHE_DRIFT_TRACE_FIELDS = (
    "cache_drift_status",
    "cache_drift_attempt",
    "cache_drift_stable_prefix_messages",
    "cache_drift_appended_messages",
    "cache_drift_first_index",
    "cache_drift_first_path",
    "cache_drift_envelope_match",
    "cache_drift_attempts",
)

_BAD_STATUSES = {"drift", "truncated", "envelope_drift", "late_system_append", "malformed"}
_CACHE_BLOCK_TOKENS = 64
_MIN_REUSE_REALIZATION = 0.90
_MIN_EXPECTED_CACHE_PREFIX_TOKENS = 2048


class CacheDriftDetected(RuntimeError):
    """Raised after a traceable cache-drift failure artifact is written."""

    def __init__(self, message: str, artifact_path: Path):
        super().__init__(message)
        self.artifact_path = artifact_path


def _attempt_detail(audit: dict) -> str:
    """One-line description of a single audit attempt."""
    status = audit.get("status", "unknown")
    if status == "malformed":
        return f"request could not be parsed ({audit.get('detail', 'unknown')})"
    stable = audit.get("stable_prefix_messages", 0)
    appended = audit.get("appended_messages", 0)
    if status == "cold_start":
        return f"baseline captured ({audit.get('message_count', 0)} messages)"
    if status == "append_only":
        return f"{stable} prior messages unchanged; {appended} appended"
    if status == "identical":
        return f"all {stable} messages unchanged"
    if status == "envelope_drift":
        return f"request field changed at {audit.get('envelope_drift_path', '?')}"
    if status == "late_system_append":
        return f"system message appended at {audit.get('first_drift_path', '?')}"
    return (
        f"first change at {audit.get('first_drift_path', '?')} "
        f"({audit.get('change_kind', 'changed')}, "
        f"size {audit.get('previous_size')} -> {audit.get('current_size')})"
    )


def format_cache_drift_attempts(turn: int, trace: dict) -> list[str]:
    """Human-readable, one-line diagnostics for one benchmark turn."""
    lines: list[str] = []
    for audit in trace.get("cache_drift_attempts") or []:
        status = audit.get("status", "unknown")
        attempt = audit.get("attempt", "initial")
        marker = "DRIFT" if status in _BAD_STATUSES else "OK"
        lines.append(f"  [cache-audit] turn {turn} {attempt}: {marker} -- {_attempt_detail(audit)}")
    return lines


def summarize_cache_drift(results: list[dict]) -> dict:
    """Build a conservative run verdict from initial provider dispatches."""
    initial: list[tuple[int, dict, dict]] = []
    retry_count = 0
    for result in results:
        trace = result.get("trace") or {}
        attempts = trace.get("cache_drift_attempts") or []
        retry_count += sum(1 for item in attempts if item.get("attempt") != "initial")
        first = next((item for item in attempts if item.get("attempt") == "initial"), None)
        if first is not None:
            initial.append((result.get("turn", 0), first, trace))

    if not initial:
        return {
            "verdict": "NOT_AUDITED",
            "audited_turns": 0,
            "drift_turns": [],
            "zero_cache_despite_clean_append_turns": [],
            "semantic_retries": retry_count,
        }

    drift_turns = [turn for turn, audit, _ in initial if audit.get("status") in _BAD_STATUSES]
    clean_appends = [turn for turn, audit, _ in initial if audit.get("status") == "append_only"]
    zero_cache = [
        turn for turn, audit, trace in initial
        if audit.get("status") == "append_only"
        and audit.get("stable_prefix_messages", 0) > 0
        and int(trace.get("cache_hit_tokens") or 0) == 0
    ]
    reuse_observations = [
        {"turn": turn, **trace["cache_reuse_audit"]}
        for turn, _, trace in initial
        if trace.get("cache_reuse_audit")
    ]
    return {
        "verdict": "DRIFT" if drift_turns else "CLEAN",
        "audited_turns": len(initial),
        "clean_append_turns": clean_appends,
        "drift_turns": drift_turns,
        "zero_cache_despite_clean_append_turns": zero_cache,
        "cache_reuse_observations": reuse_observations,
        "cache_reuse_enforced_turns": [
            item["turn"] for item in reuse_observations if item.get("enforced")
        ],
        "cache_reuse_observe_only_turns": [
            item["turn"] for item in reuse_observations
            if item.get("status") == "observe_only_below_2048"
        ],
        "semantic_retries": retry_count,
    }


def _cache_reuse_observation(trace: dict, previous_prompt_tokens: int | None) -> dict | None:
    """Record provider reuse; enforce it only after a conservative prefix."""
    if not previous_prompt_tokens:
        return None

    previous = int(previous_prompt_tokens)
    expected = (previous // _CACHE_BLOCK_TOKENS) * _CACHE_BLOCK_TOKENS
    cache_hit = int(trace.get("cache_hit_tokens") or 0)
    cache_miss = int(trace.get("cache_miss_tokens") or 0)
    telemetry_available = cache_hit + cache_miss > 0
    realization = cache_hit / expected if expected else 1.0
    enforce = previous >= _MIN_EXPECTED_CACHE_PREFIX_TOKENS

    if not telemetry_available:
        status = "telemetry_unavailable"
    elif not enforce:
        status = "observe_only_below_2048"
    elif realization >= _MIN_REUSE_REALIZATION:
        status = "pass"
    else:
        status = "provider_cache_under_reuse"

    return {
        "status": status,
        "previous_prompt_tokens": previous,
        "expected_cacheable_tokens": expected,
        "cache_hit_tokens": cache_hit,
        "cache_miss_tokens": cache_miss,
        "reuse_realization": round(realization, 4),
        "minimum_reuse_realization": _MIN_REUSE_REALIZATION,
        "minimum_expected_prefix_tokens": _MIN_EXPECTED_CACHE_PREFIX_TOKENS,
        "telemetry_available": telemetry_available,
        "enforced": enforce and telemetry_available,
    }


def _failure_location(failure: dict) -> str:
    """Where a failed audit attempt went wrong, for the abort message."""
    if failure.get("status") == "malformed":
        return f"request could not be parsed ({failure.get('detail', 'unknown')})"
    return (
        failure.get("first_drift_path")
        or failure.get("envelope_drift_path")
        or "provider cache telemetry"
    )


def enforce_cache_drift_guard(
    *,
    turn: int,
    scenario: str,
    arm: str,
    trace: dict,
    output_dir: Path,
    previous_prompt_tokens: int | None = None,
) -> None:
    """Persist a compact diagnostic and abort on structural or realized drift."""
    attempts = trace.get("cache_drift_attempts") or []
    failure = next((item for item in attempts if item.get("status") in _BAD_STATUSES), None)
    provider_failure = None
    initial = next((item for item in attempts if item.get("attempt") == "initial"), None)
    if (
        failure is None
        and initial is not None
        and initial.get("status") in {"append_only", "identical"}
    ):
        observation = _cache_reuse_observation(trace, previous_prompt_tokens)
        if observation is not None:
            trace["cache_reuse_audit"] = observation
            if observation["status"] == "provider_cache_under_reuse":
                provider_failure = {"attempt": "initial", **observation}

    failure = failure or provider_failure
    if failure is None:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / f"cache_drift_failure_{scenario}_{arm}_turn{turn}.json"
    artifact = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scenario": scenario,
        "arm": arm,
        "turn": turn,
        "session_id": trace.get("session_id", ""),
        "turn_id": trace.get("turn_id", ""),
        "provider_dispatch_blocked": trace.get("upstream_status") == 409,
        "failure": failure,
        "attempts": attempts,
        "context_epoch_id": trace.get("context_epoch_id", ""),
        "context_epoch_version": trace.get("context_epoch_version", 0),
        "provider": {
            "response_id": trace.get("response_id", ""),
            "response_model": trace.get("response_model", ""),
            "system_fingerprint": trace.get("system_fingerprint", ""),
        },
    }
    artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    raise CacheDriftDetected(
        f"cache audit failed at turn {turn}: {failure.get('status')} at "
        f"{_failure_location(failure)}; diagnostic: {artifact_path}",
        artifact_path,
    )
