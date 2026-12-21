"""Offline tests for cache-drift benchmark diagnostics."""

import json

import pytest

from archolith_bench.core.cache_drift import (
    CacheDriftDetected,
    enforce_cache_drift_guard,
    format_cache_drift_attempts,
    summarize_cache_drift,
)


def test_formats_exact_drift_location() -> None:
    lines = format_cache_drift_attempts(3, {"cache_drift_attempts": [{
        "attempt": "initial",
        "status": "drift",
        "first_drift_path": "messages[4].content",
        "change_kind": "changed",
        "previous_size": 100,
        "current_size": 96,
    }]})
    assert lines == [
        "  [cache-audit] turn 3 initial: DRIFT -- first change at "
        "messages[4].content (changed, size 100 -> 96)"
    ]


def test_summary_separates_drift_from_provider_cache_miss() -> None:
    results = [
        {"turn": 1, "trace": {"cache_drift_attempts": [{
            "attempt": "initial", "status": "cold_start",
        }], "cache_hit_tokens": 0}},
        {"turn": 2, "trace": {"cache_drift_attempts": [{
            "attempt": "initial", "status": "append_only",
            "stable_prefix_messages": 6,
        }], "cache_hit_tokens": 0}},
        {"turn": 3, "trace": {"cache_drift_attempts": [{
            "attempt": "initial", "status": "drift",
        }, {"attempt": "dsml_retry", "status": "append_only"}], "cache_hit_tokens": 0}},
    ]

    summary = summarize_cache_drift(results)
    assert summary["verdict"] == "DRIFT"
    assert summary["drift_turns"] == [3]
    assert summary["zero_cache_despite_clean_append_turns"] == [2]
    assert summary["semantic_retries"] == 1


def test_guard_writes_traceable_artifact_then_raises(tmp_path) -> None:
    trace = {
        "session_id": "bench-session",
        "turn_id": "turn-id",
        "upstream_status": 409,
        "context_epoch_id": "epoch-id",
        "context_epoch_version": 2,
        "cache_drift_attempts": [{
            "attempt": "initial",
            "status": "drift",
            "first_drift_path": "messages[3].content",
            "previous_digest": "aaa",
            "current_digest": "bbb",
            "previous_size": 10,
            "current_size": 11,
        }],
    }

    with pytest.raises(CacheDriftDetected) as caught:
        enforce_cache_drift_guard(
            turn=2, scenario="tool_heavy", arm="append", trace=trace,
            output_dir=tmp_path,
        )

    artifact = json.loads(caught.value.artifact_path.read_text(encoding="utf-8"))
    assert artifact["provider_dispatch_blocked"] is True
    assert artifact["failure"]["first_drift_path"] == "messages[3].content"
    assert artifact["session_id"] == "bench-session"


def test_guard_aborts_when_clean_append_does_not_realize_provider_cache(tmp_path) -> None:
    trace = {
        "session_id": "bench-session",
        "turn_id": "turn-id",
        "upstream_status": 200,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 22488,
        "response_id": "response-3",
        "response_model": "deepseek-v4-flash",
        "system_fingerprint": "fp-3",
        "cache_drift_attempts": [{
            "attempt": "initial",
            "status": "append_only",
            "stable_prefix_messages": 9,
            "appended_messages": 5,
        }],
    }

    with pytest.raises(CacheDriftDetected) as caught:
        enforce_cache_drift_guard(
            turn=3,
            scenario="tool_heavy",
            arm="append",
            trace=trace,
            output_dir=tmp_path,
            previous_prompt_tokens=19615,
        )

    artifact = json.loads(caught.value.artifact_path.read_text(encoding="utf-8"))
    assert artifact["provider_dispatch_blocked"] is False
    assert artifact["failure"]["status"] == "provider_cache_under_reuse"
    assert artifact["failure"]["expected_cacheable_tokens"] == 19584
    assert artifact["failure"]["reuse_realization"] == 0.0
    assert artifact["provider"] == {
        "response_id": "response-3",
        "response_model": "deepseek-v4-flash",
        "system_fingerprint": "fp-3",
    }


def test_guard_accepts_clean_append_with_realized_provider_cache(tmp_path) -> None:
    trace = {
        "cache_hit_tokens": 19456,
        "cache_miss_tokens": 159,
        "cache_drift_attempts": [{
            "attempt": "initial",
            "status": "append_only",
            "stable_prefix_messages": 7,
            "appended_messages": 2,
        }],
    }
    enforce_cache_drift_guard(
        turn=2,
        scenario="tool_heavy",
        arm="append",
        trace=trace,
        output_dir=tmp_path,
        previous_prompt_tokens=18656,
    )

    assert list(tmp_path.iterdir()) == []
    assert trace["cache_reuse_audit"]["status"] == "pass"
    assert trace["cache_reuse_audit"]["enforced"] is True


def test_guard_records_but_does_not_enforce_cache_below_2048(tmp_path) -> None:
    trace = {
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 1339,
        "cache_drift_attempts": [{
            "attempt": "initial",
            "status": "append_only",
            "stable_prefix_messages": 6,
            "appended_messages": 2,
        }],
    }

    enforce_cache_drift_guard(
        turn=4,
        scenario="lifecycle",
        arm="append",
        trace=trace,
        output_dir=tmp_path,
        previous_prompt_tokens=1094,
    )

    assert list(tmp_path.iterdir()) == []
    assert trace["cache_reuse_audit"] == {
        "status": "observe_only_below_2048",
        "previous_prompt_tokens": 1094,
        "expected_cacheable_tokens": 1088,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 1339,
        "reuse_realization": 0.0,
        "minimum_reuse_realization": 0.90,
        "minimum_expected_prefix_tokens": 2048,
        "telemetry_available": True,
        "enforced": False,
    }

    summary = summarize_cache_drift([{"turn": 4, "trace": trace}])
    assert summary["zero_cache_despite_clean_append_turns"] == [4]
    assert summary["cache_reuse_enforced_turns"] == []
    assert summary["cache_reuse_observe_only_turns"] == [4]
    assert summary["cache_reuse_observations"][0]["cache_hit_tokens"] == 0


@pytest.mark.parametrize(
    "status",
    ["drift", "truncated", "envelope_drift", "late_system_append", "malformed"],
)
def test_guard_aborts_on_every_bad_status(tmp_path, status: str) -> None:
    audit = {"attempt": "initial", "status": status}
    if status == "malformed":
        audit["detail"] = "invalid JSON body"
    trace = {"upstream_status": 409, "cache_drift_attempts": [audit]}

    with pytest.raises(CacheDriftDetected):
        enforce_cache_drift_guard(
            turn=2, scenario="tool_heavy", arm="append", trace=trace,
            output_dir=tmp_path,
        )

    lines = format_cache_drift_attempts(2, trace)
    assert len(lines) == 1
    assert "DRIFT" in lines[0]
    assert summarize_cache_drift([{"turn": 2, "trace": trace}])["verdict"] == "DRIFT"


def test_malformed_audit_reports_unparsable_request(tmp_path) -> None:
    trace = {
        "upstream_status": 409,
        "cache_drift_attempts": [{
            "attempt": "initial",
            "status": "malformed",
            "detail": "invalid JSON body",
        }],
    }

    with pytest.raises(CacheDriftDetected) as caught:
        enforce_cache_drift_guard(
            turn=2, scenario="tool_heavy", arm="append", trace=trace,
            output_dir=tmp_path,
        )

    message = str(caught.value)
    line = format_cache_drift_attempts(2, trace)[0]
    for text in (message, line):
        assert "request could not be parsed" in text
        assert "invalid JSON body" in text
        assert "provider cache telemetry" not in text
        assert "size None" not in text
