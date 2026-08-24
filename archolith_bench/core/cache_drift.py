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

_BAD_STATUSES = {"drift", "truncated", "envelope_drift", "malformed"}
_CACHE_BLOCK_TOKENS = 64
_MIN_REUSE_REALIZATION = 0.90
_MIN_EXPECTED_CACHE_PREFIX_TOKENS = 2048


class CacheDriftDetected(RuntimeError):
    """Raised after a traceable cache-drift failure artifact is written."""

    def __init__(self, message: str, artifact_path: Path):
        super().__init__(message)
        self.artifact_path = artifact_path


def format_cache_drift_attempts(turn: int, trace: dict) -> list[str]:
    """Human-readable, one-line diagnostics for one benchmark turn."""
    lines: list[str] = []
    for audit in trace.get("cache_drift_attempts") or []:
        status = audit.get("status", "unknown")
        attempt = audit.get("attempt", "initial")
        stable = audit.get("stable_prefix_messages", 0)
        appended = audit.get("appended_messages", 0)
        if status == "cold_start":
            detail = f"baseline captured ({audit.get('message_count', 0)} messages)"
        elif status == "append_only":
            detail = f"{stable} prior messages unchanged; {appended} appended"
        elif status == "identical":
            detail = f"all {stable} messages unchanged"
        elif status == "envelope_drift":
            detail = f"request field changed at {audit.get('envelope_drift_path', '?')}"
        else:
            detail = (
                f"first change at {audit.get('first_drift_path', '?')} "
                f"({audit.get('change_kind', 'changed')}, "
                f"size {audit.get('previous_size')} -> {audit.get('current_size')})"
            )
        marker = "DRIFT" if status in _BAD_STATUSES else "OK"
        lines.append(f"  [cache-audit] turn {turn} {attempt}: {marker} -- {detail}")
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
    location = (
        failure.get("first_drift_path")
        or failure.get("envelope_drift_path")
        or "provider cache telemetry"
    )
    raise CacheDriftDetected(
        f"cache audit failed at turn {turn}: {failure.get('status')} at {location}; "
        f"diagnostic: {artifact_path}",
        artifact_path,
    )


def enforce_append_admission_guard(
    *,
    turn: int,
    scenario: str,
    arm: str,
    trace: dict,
    output_dir: Path,
    expected_exact_repeats: int | None,
) -> None:
    """Abort when a scenario-declared exact reread was not replaced."""
    if expected_exact_repeats is None:
        return
    actual = int(trace.get("context_exact_repeat_count") or 0)
    if actual == expected_exact_repeats:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / (
        f"append_admission_failure_{scenario}_{arm}_turn{turn}.json"
    )
    artifact = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scenario": scenario,
        "arm": arm,
        "turn": turn,
        "session_id": trace.get("session_id", ""),
        "turn_id": trace.get("turn_id", ""),
        "failure": {
            "status": "exact_tool_repeat_not_deduplicated",
            "expected_exact_repeats": expected_exact_repeats,
            "actual_exact_repeats": actual,
            "reported_chars_saved": int(
                trace.get("context_exact_repeat_chars_saved") or 0
            ),
        },
        "context_epoch_id": trace.get("context_epoch_id", ""),
        "context_epoch_version": trace.get("context_epoch_version", 0),
    }
    artifact_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    raise CacheDriftDetected(
        f"append admission failed at turn {turn}: expected "
        f"{expected_exact_repeats} exact tool-result replacement(s), got {actual}; "
        f"diagnostic: {artifact_path}",
        artifact_path,
    )
