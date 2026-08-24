"""Offline coverage for the proxy suite's main run loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from archolith_bench.core.scenario import Scenario, TaskSuccessCheck
from archolith_bench.suites.checkpoints import checkpoint_path, save_checkpoint
from archolith_bench.suites import proxy


def _scenario(turns: list[str]) -> Scenario:
    return Scenario(
        name="unit",
        description="unit test scenario",
        system_prompt="You are testing.",
        turns=turns,
    )


def _patch_offline_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    completion_tokens: int = 80,
    text: str = "Finished the planned implementation and verification.",
) -> list[list[dict]]:
    calls: list[list[dict]] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        calls.append(list(messages))
        return text, 12.0, {
            "prompt_tokens": len(messages) * 10,
            "completion_tokens": completion_tokens,
        }

    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(
        proxy,
        "accept_quality_candidate",
        lambda *args, **kwargs: {"accepted": True, "trace_updates": {}},
    )
    # Proxy-backed arms preflight filter_enabled against the effective config;
    # offline tests pretend the proxy runs with the filter enabled.
    monkeypatch.setattr(proxy, "snapshot_proxy_config", lambda *args, **kwargs: {"mode": "test", "filter_enabled": True})
    return calls


def test_run_benchmark_direct_arm_runs_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _patch_offline_dependencies(monkeypatch)

    data = proxy.run_benchmark(
        _scenario(["first turn", "second turn"]),
        "direct",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["turns_run"] == 2
    assert data["aborted"] is False
    assert data["summary"]["total_direct_input_tokens"] == 60
    assert data["summary"]["upstream_input_reduction_ratio"] == 0.0
    assert len(calls) == 2
    assert not checkpoint_path(tmp_path, "unit", "direct", None).exists()


def test_run_benchmark_resume_preserves_checkpointed_results(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_offline_dependencies(monkeypatch, text="Rechecked app/models.py")
    ckpt = checkpoint_path(tmp_path, "unit", "direct", None)
    saved_result = {
        "turn": 1,
        "user_msg_preview": "first turn",
        "user_msg": "first turn",
        "direct": {"input_tokens": 10, "output_tokens": 80, "latency_ms": 12.0, "response": "Updated app/models.py"},
        "arm": {"input_tokens": 10, "output_tokens": 80, "latency_ms": 12.0, "response": "Updated app/models.py"},
        "trace": {
            "assembly_mode": "direct",
            "input_tokens": 10,
            "rewritten_tokens": 10,
            "savings_tokens": 0,
            "savings_ratio": 0.0,
            "facts_stored": 0,
            "assembly_latency_ms": 0.0,
            "extraction_latency_ms": 0.0,
            "session_id": "",
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 0,
            "prompt_tokens_actual": 10,
            "output_tokens": 80,
            "turn": 1,
        },
        "continuity": {},
    }
    save_checkpoint(
        ckpt,
        "unit",
        "direct",
        None,
        [saved_result],
        [],
        [
            {"role": "system", "content": "You are testing."},
            {"role": "user", "content": "first turn"},
            {"role": "assistant", "content": "Updated app/models.py"},
        ],
        [
            {"role": "system", "content": "You are testing."},
            {"role": "user", "content": "first turn"},
            {"role": "assistant", "content": "Updated app/models.py"},
        ],
        "session-1",
    )

    data = proxy.run_benchmark(
        _scenario(["first turn", "second turn"]),
        "direct",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        resume=True,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["turns_run"] == 2
    assert data["turns"][0]["turn"] == 1
    assert data["turns"][1]["turn"] == 2
    assert data["summary"]["total_direct_input_tokens"] == 50
    assert data["continuity"]["repeat_file_reads"] == 1
    assert not ckpt.exists()


def test_resume_restores_consecutive_collapse_streak(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_offline_dependencies(monkeypatch, completion_tokens=1, text="ok")
    ckpt = checkpoint_path(tmp_path, "unit", "direct", None)
    saved_result = {
        "turn": 1,
        "direct": {"input_tokens": 10, "output_tokens": 1, "response": "ok"},
        "arm": {
            "input_tokens": 10,
            "output_tokens": 1,
            "response": "ok",
            "collapsed": True,
        },
        "trace": {"savings_tokens": 0},
        "continuity": {},
    }
    history = [
        {"role": "system", "content": "You are testing."},
        {"role": "user", "content": "first turn"},
        {"role": "assistant", "content": "ok"},
    ]
    save_checkpoint(
        ckpt,
        "unit",
        "direct",
        None,
        [saved_result],
        [],
        history,
        history,
        "session-1",
    )

    data = proxy.run_benchmark(
        _scenario(["first turn", "second turn", "third turn"]),
        "direct",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        resume=True,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["turns_run"] == 2
    assert data["aborted"] is True
    assert data["abort_reason"] == "output_collapse_2_consecutive"


def test_proxy_resume_refuses_missing_original_session_before_paid_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from archolith_bench.core.api import ArmPreflightError

    calls = _patch_offline_dependencies(monkeypatch)
    ckpt = checkpoint_path(tmp_path, "unit", "proxy_plus_filter_phase1", None)
    history = [
        {"role": "system", "content": "You are testing."},
        {"role": "user", "content": "first turn"},
        {"role": "assistant", "content": "done"},
    ]
    save_checkpoint(
        ckpt,
        "unit",
        "proxy_plus_filter_phase1",
        None,
        [{
            "turn": 1,
            "arm": {"response": "done", "output_tokens": 80},
            "direct": {"response": "done", "output_tokens": 80},
            "trace": {"savings_tokens": 0},
        }],
        [],
        history,
        history,
        "lost-session",
    )
    monkeypatch.setattr(
        proxy,
        "get_proxy_trace",
        lambda *args, **kwargs: {"error": "trace session detail 404"},
    )

    with pytest.raises(ArmPreflightError, match="Cannot safely resume"):
        proxy.run_benchmark(
            _scenario(["first turn", "second turn"]),
            "proxy_plus_filter_phase1",
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="unit-model",
            output_dir=tmp_path,
            resume=True,
            api_key="test-key",
            run_probes=False,
            run_restart=False,
        )

    assert calls == []


def test_run_benchmark_aborts_after_consecutive_collapses(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_offline_dependencies(monkeypatch, completion_tokens=1, text="ok")

    data = proxy.run_benchmark(
        _scenario(["first turn", "second turn", "third turn"]),
        "direct",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["turns_run"] == 2
    assert data["aborted"] is True
    assert data["abort_reason"] == "output_collapse_2_consecutive"
    assert data["summary"]["collapsed_turns"] == [1, 2]


def test_run_benchmark_checkpoint_json_is_removed_after_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_offline_dependencies(monkeypatch)

    proxy.run_benchmark(
        _scenario(["first turn"]),
        "direct",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert list(tmp_path.glob(".checkpoint_*.json")) == []


def test_background_cost_waits_for_worker_settlement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    traces = iter([
        {"background_worker": {"busy": True, "queued_events": 0, "settled": False}},
        {
            "background_worker": {"busy": False, "queued_events": 0, "settled": True},
            "background_passes": [{"outcome": "success"}],
        },
    ])
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: next(traces))
    monkeypatch.setattr(proxy.time, "sleep", lambda *_: None)

    trace, settled = proxy._wait_for_background_settle(
        object(), "http://proxy.test/v1", "session-1", poll_interval_s=0.01,
    )

    assert settled is True
    assert trace["background_passes"][0]["outcome"] == "success"


def test_failed_quality_attempt_is_discarded_then_retried_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    responses = iter(["non-transactional queue", "atomic queue operation"])
    calls: list[list[dict]] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        calls.append(list(messages))
        return next(responses), 12.0, {
            "prompt_tokens": len(messages) * 10,
            "completion_tokens": 20,
        }

    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(proxy, "snapshot_proxy_config", lambda *args, **kwargs: {"mode": "test"})
    scenario = _scenario(["implement safe queue"])
    scenario.task_success_checks = [
        TaskSuccessCheck(after_turn=1, keywords=["atomic"], description="safe queue")
    ]

    data = proxy.run_benchmark(
        scenario,
        "direct",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert len(calls) == 2
    assert calls[0] == calls[1]
    assert data["aborted"] is False
    assert data["turns"][0]["quality_accepted"] is True
    assert data["turns"][0]["arm"]["response"] == "atomic queue operation"
    assert data["turns"][0]["arm"]["rejected_attempts"][0]["response"] == "non-transactional queue"
    assert data["summary"]["total_proxy_input_tokens"] == 40
    assert data["quality"]["task_success"]["arm_first_pass_rate"] == 0.0
    assert data["quality"]["task_success"]["arm_recovered"] == 1


def test_second_quality_failure_aborts_without_accepting_response(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_offline_dependencies(monkeypatch, text="unsafe queue")
    scenario = _scenario(["implement safe queue", "depend on queue"])
    scenario.task_success_checks = [
        TaskSuccessCheck(after_turn=1, keywords=["atomic"], description="safe queue")
    ]

    data = proxy.run_benchmark(
        scenario,
        "direct",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["turns_run"] == 1
    assert data["aborted"] is True
    assert data["abort_reason"] == "quality_check_failed_after_retry_turn_1"
    assert data["turns"][0]["quality_accepted"] is False


def test_unchecked_transport_failure_is_discarded_and_retried(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    responses = iter([
        ("[ERROR 503]: unavailable", 1.0, {"_response_error": "http_status_503"}),
        ("Recovered response", 1.0, {"prompt_tokens": 20, "completion_tokens": 10}),
    ])
    calls: list[list[dict]] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        calls.append(list(messages))
        return next(responses)

    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(proxy, "snapshot_proxy_config", lambda *args, **kwargs: {})

    data = proxy.run_benchmark(
        _scenario(["unchecked turn"]),
        "direct",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["aborted"] is False
    assert calls[0] == calls[1]
    assert data["turns"][0]["arm"]["response"] == "Recovered response"
    assert data["turns"][0]["arm"]["rejected_attempts"][0]["failure_reason"] == (
        "http_status_503"
    )


def test_unexpected_tool_calls_are_retried_then_rejected_without_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    tool_calls = [{
        "id": "call-1",
        "type": "function",
        "function": {"name": "exec_command", "arguments": '{"cmd":"pytest -q"}'},
    }]
    observed_histories: list[list[dict]] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        observed_histories.append(list(messages))
        return "", 12.0, {
            "prompt_tokens": len(messages) * 10,
            "completion_tokens": 1,
            "_response_tool_calls": tool_calls,
            "_response_finish_reason": "tool_calls",
        }

    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(proxy, "snapshot_proxy_config", lambda *args, **kwargs: {"mode": "test"})

    data = proxy.run_benchmark(
        _scenario(["first turn", "second turn", "third turn"]),
        "direct",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["turns_run"] == 1
    assert data["aborted"] is True
    assert data["abort_reason"] == "invalid_response_after_retry_turn_1"
    assert data["summary"]["collapsed_turns"] == []
    assert data["turns"][0]["arm"]["has_tool_calls"] is True
    assert data["turns"][0]["arm"]["collapsed"] is False
    assert data["turns"][0]["arm"]["tool_calls"] == tool_calls
    assert observed_histories[0] == observed_histories[1]
    assert not any(
        "exec_command" in message.get("content", "")
        for history in observed_histories for message in history
    )


def test_phase1_arm_records_activation_overrides_and_trace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls = _patch_offline_dependencies(monkeypatch)
    monkeypatch.setattr(proxy.time, "sleep", lambda *_: None)
    trace_calls = 0

    def fake_get_proxy_trace(*args, **kwargs):
        nonlocal trace_calls
        trace_calls += 1
        if trace_calls == 1:
            return {"error": "trace session detail 404"}
        return {
            "turns": [{
                "turn_id": "phase1-turn-1",
                "request_timestamp": proxy.time.time(),
                "turn_number": 1,
                "assembly_mode": "curator",
                "warm_start": True,
                "prefix_frozen": True,
            }],
        }

    monkeypatch.setattr(proxy, "get_proxy_trace", fake_get_proxy_trace)

    data = proxy.run_benchmark(
        _scenario(["first turn"]),
        "proxy_plus_filter_phase1",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert len(calls) == 2
    assert data["arm_config_overrides"]["assembler_freeze_prefix"] is True
    assert data["turns"][0]["trace"]["warm_start"] is True
    assert data["turns"][0]["trace"]["prefix_frozen"] is True
    assert data["summary"]["warm_start_turns"] == 1
    assert data["summary"]["prefix_frozen_turns"] == 1


def test_phase2_arm_overrides_and_trace_passthrough(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The Phase 2 arm applies all four overrides and passes trace evidence."""
    _patch_offline_dependencies(monkeypatch)
    monkeypatch.setattr(proxy.time, "sleep", lambda *_: None)
    trace_calls = 0

    def fake_get_proxy_trace(*args, **kwargs):
        nonlocal trace_calls
        trace_calls += 1
        if trace_calls == 1:
            # Baseline prefetch sees no prior turns for this session.
            return {"error": "trace session detail 404"}
        return {
            "turns": [{
                "turn_id": "phase2-turn-1",
                "request_timestamp": proxy.time.time(),
                "turn_number": 1,
                "assembly_mode": "curator",
                "warm_start": True,
                "prefix_frozen": True,
                "phase2_enabled": True,
                "phase2_appended": True,
                "prefix_intact": True,
                "prefix_invalidated": False,
            }],
        }

    monkeypatch.setattr(proxy, "get_proxy_trace", fake_get_proxy_trace)

    data = proxy.run_benchmark(
        _scenario(["first turn"]),
        "proxy_plus_filter_phase2",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    overrides = data["arm_config_overrides"]
    # filter_enabled is denied via X-Session-Config (SESSION_CONFIG_DENYLIST);
    # the arm must not carry it as a dead override — filtering comes from the
    # proxy process environment instead.
    assert "filter_enabled" not in overrides
    assert overrides["assembler_freeze_prefix"] is True
    assert overrides["assembler_freeze_turn"] == 1
    assert overrides["assembler_append_only"] is True

    turn_trace = data["turns"][0]["trace"]
    assert turn_trace["phase2_enabled"] is True
    assert turn_trace["phase2_appended"] is True
    assert turn_trace["prefix_intact"] is True
    assert turn_trace["prefix_invalidated"] is False


def test_phase2_arm_registered_as_proxy_family_and_phase1_untouched() -> None:
    from archolith_bench.arms import ARMS, PROXY_FAMILY_ARMS

    assert ARMS["proxy_plus_filter_phase2"]["proxy_enabled"] is True
    assert "proxy_plus_filter_phase2" in PROXY_FAMILY_ARMS
    p1 = ARMS["proxy_plus_filter_phase1"]
    assert "assembler_append_only" not in p1["config_overrides"]
    assert p1["config_overrides"]["assembler_freeze_prefix"] is True


# ---------------------------------------------------------------------------
# Treatment preflight (aborts before paid calls on wrong ambient config)
# ---------------------------------------------------------------------------


def _arm(name: str) -> dict:
    from archolith_bench.arms import ARMS

    return ARMS[name]


def test_preflight_passes_when_effective_config_matches() -> None:
    from archolith_bench.core.api import verify_arm_treatment

    # No HTTP client is touched: the snapshot is supplied directly.
    verify_arm_treatment(
        object(), "http://proxy.test/v1",
        "proxy_plus_filter_phase2", _arm("proxy_plus_filter_phase2"),
        effective_config={"filter_enabled": True},
    )


def test_preflight_aborts_on_treatment_mismatch() -> None:
    from archolith_bench.core.api import ArmPreflightError, verify_arm_treatment

    with pytest.raises(ArmPreflightError) as excinfo:
        verify_arm_treatment(
            object(), "http://proxy.test/v1",
            "proxy_plus_filter_phase2", _arm("proxy_plus_filter_phase2"),
            effective_config={"filter_enabled": False},
        )
    message = str(excinfo.value)
    assert "proxy_plus_filter_phase2" in message
    assert "FILTER_ENABLED=true" in message
    assert "No paid calls were made" in message


def test_preflight_detects_inverse_hazard_for_no_filter_arm() -> None:
    """Ambient filter ON must abort a proxy_only run, not just the reverse."""
    from archolith_bench.core.api import ArmPreflightError, verify_arm_treatment

    with pytest.raises(ArmPreflightError) as excinfo:
        verify_arm_treatment(
            object(), "http://proxy.test/v1",
            "proxy_only", _arm("proxy_only"),
            effective_config={"filter_enabled": True},
        )
    assert "FILTER_ENABLED=false" in str(excinfo.value)


def test_preflight_aborts_when_config_unreadable() -> None:
    from archolith_bench.core.api import ArmPreflightError, verify_arm_treatment

    with pytest.raises(ArmPreflightError) as excinfo:
        verify_arm_treatment(
            object(), "http://proxy.test/v1",
            "proxy_plus_filter_phase2", _arm("proxy_plus_filter_phase2"),
            effective_config={},
        )
    assert "/admin/config" in str(excinfo.value)


def test_preflight_skips_arms_without_proxy_backed_requirement() -> None:
    from archolith_bench.core.api import verify_arm_treatment

    # direct has no requirement; filter_only bypasses the proxy entirely.
    # Neither may attempt any config read — an unreachable client proves it.
    class _ExplodingClient:
        def get(self, *args, **kwargs):  # pragma: no cover - must not be called
            raise AssertionError("preflight must not fetch config for skipped arms")

    verify_arm_treatment(_ExplodingClient(), "http://proxy.test/v1", "direct", _arm("direct"))
    verify_arm_treatment(_ExplodingClient(), "http://proxy.test/v1", "filter_only", _arm("filter_only"))


def test_run_benchmark_aborts_before_paid_calls_on_wrong_treatment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from archolith_bench.core.api import ArmPreflightError

    calls = _patch_offline_dependencies(monkeypatch)
    monkeypatch.setattr(proxy.time, "sleep", lambda *_: None)
    monkeypatch.setattr(proxy, "snapshot_proxy_config", lambda *args, **kwargs: {"filter_enabled": False})

    with pytest.raises(ArmPreflightError):
        proxy.run_benchmark(
            _scenario(["first turn"]),
            "proxy_plus_filter_phase2",
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="unit-model",
            output_dir=tmp_path,
            api_key="test-key",
            run_probes=False,
            run_restart=False,
        )

    assert calls == []  # zero upstream requests before the abort


def test_append_epoch_drift_aborts_before_any_paid_turn_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from archolith_bench.core.cache_drift import CacheDriftDetected

    calls: list[tuple[str, bool]] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        calls.append((base_url, kwargs.get("cache_drift_guard", False)))
        return "[ERROR 409] cache prefix drift", 1.0, {}

    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(
        proxy,
        "snapshot_proxy_config",
        lambda *args, **kwargs: {"filter_enabled": True},
    )
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: {"turns": []})
    monkeypatch.setattr(proxy, "_wait_for_new_trace_turn", lambda *args, **kwargs: {
        "turn_id": "drift-turn",
        "request_timestamp": proxy.time.time(),
        "upstream_status": 409,
        "assembly_mode": "passthrough",
        "context_epoch_id": "epoch-id",
        "context_epoch_version": 2,
        "cache_drift_attempts": [{
            "attempt": "initial",
            "status": "drift",
            "first_drift_path": "messages[1].content",
            "change_kind": "changed",
            "previous_size": 10,
            "current_size": 11,
        }],
    })

    with pytest.raises(CacheDriftDetected) as caught:
        proxy.run_benchmark(
            _scenario(["first turn"]),
            "proxy_plus_filter_append_epoch",
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="deepseek-chat",
            output_dir=tmp_path,
            api_key="test-key",
            run_probes=False,
            run_restart=False,
        )

    # Only the guarded proxy request was attempted. The proxy's 409 means it
    # stopped before provider dispatch, and the direct comparison was deferred.
    assert calls == [("http://proxy.test/v1", True)]
    artifact = json.loads(caught.value.artifact_path.read_text(encoding="utf-8"))
    assert artifact["provider_dispatch_blocked"] is True
    assert artifact["turn_id"] == "drift-turn"
    assert artifact["failure"]["first_drift_path"] == "messages[1].content"


def test_append_epoch_provider_cache_failure_stops_before_direct_comparison(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from archolith_bench.core.cache_drift import CacheDriftDetected

    calls: list[tuple[str, bool]] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        calls.append((base_url, kwargs.get("cache_drift_guard", False)))
        return "A complete benchmark response.", 1.0, {
            "prompt_tokens": 2112,
            "completion_tokens": 80,
        }

    traces = iter([
        {
            "turn_id": "turn-1",
            "upstream_status": 200,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 128,
            "cache_drift_attempts": [{
                "attempt": "initial",
                "status": "cold_start",
                "message_count": 3,
            }],
        },
        {
            "turn_id": "turn-2",
            "upstream_status": 200,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 192,
            "cache_drift_attempts": [{
                "attempt": "initial",
                "status": "append_only",
                "stable_prefix_messages": 3,
                "appended_messages": 2,
            }],
        },
    ])
    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(
        proxy,
        "snapshot_proxy_config",
        lambda *args, **kwargs: {"filter_enabled": True},
    )
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: {"turns": []})
    monkeypatch.setattr(
        proxy,
        "accept_quality_candidate",
        lambda *args, **kwargs: {"accepted": True, "trace_updates": {}},
    )
    monkeypatch.setattr(
        proxy,
        "_wait_for_new_trace_turn",
        lambda *args, **kwargs: next(traces),
    )

    with pytest.raises(CacheDriftDetected) as caught:
        proxy.run_benchmark(
            _scenario(["first turn", "second turn"]),
            "proxy_plus_filter_append_epoch",
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="deepseek-chat",
            output_dir=tmp_path,
            api_key="test-key",
            run_probes=False,
            run_restart=False,
        )

    # Turn 1 completes its pair. Turn 2 stops immediately after its arm result;
    # no direct comparison is made once zero realized reuse is known.
    assert calls == [
        ("http://proxy.test/v1", True),
        ("http://direct.test/v1", False),
        ("http://proxy.test/v1", True),
    ]
    artifact = json.loads(caught.value.artifact_path.read_text(encoding="utf-8"))
    assert artifact["turn"] == 2
    assert artifact["failure"]["status"] == "provider_cache_under_reuse"
    assert artifact["failure"]["reuse_realization"] == 0.0


def test_accepted_proxy_quality_candidate_is_promoted_before_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    promoted: list[dict] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        return "Use an atomic retrieve and delete operation.", 1.0, {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "_response_finish_reason": "stop",
        }

    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(
        proxy,
        "snapshot_proxy_config",
        lambda *args, **kwargs: {"filter_enabled": True},
    )
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: {"turns": []})
    monkeypatch.setattr(proxy, "_wait_for_new_trace_turn", lambda *args, **kwargs: {
        "turn_id": "candidate-turn-1",
        "turn_number": 0,
        "is_user_turn": True,
        "bench_quality_candidate": True,
        "upstream_status": 200,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 100,
        "cache_drift_attempts": [{"attempt": "initial", "status": "cold_start"}],
    })

    def fake_accept(*args, **kwargs):
        promoted.append({
            **kwargs,
            "messages": [dict(message) for message in kwargs["messages"]],
        })
        return {
            "accepted": True,
            "trace_updates": {
                "facts_stored": 2,
                "extractor_prompt_tokens": 50,
                "extractor_completion_tokens": 10,
                "embedding_tokens": 5,
            },
        }

    monkeypatch.setattr(proxy, "accept_quality_candidate", fake_accept)
    scenario = _scenario(["implement safe queue"])
    scenario.task_success_checks = [TaskSuccessCheck(
        after_turn=1,
        keywords=["atomic", "retrieve", "delete"],
        description="safe queue",
    )]

    data = proxy.run_benchmark(
        scenario,
        "proxy_plus_filter_append_epoch",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="deepseek-chat",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["aborted"] is False
    assert len(promoted) == 1
    assert promoted[0]["turn_id"] == "candidate-turn-1"
    assert promoted[0]["messages"][-1]["content"] == "implement safe queue"
    trace = data["turns"][0]["trace"]
    assert trace["quality_candidate_promoted"] is True
    assert trace["facts_stored"] == 2
    assert trace["extractor_prompt_tokens"] == 50
    assert data["turns"][0]["quality_accepted"] is True


def test_unchecked_proxy_turn_is_provisional_then_promoted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request_flags: list[tuple[str, bool]] = []
    promoted: list[str] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        request_flags.append((base_url, kwargs.get("quality_candidate", False)))
        return "Valid response", 1.0, {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "_response_finish_reason": "stop",
        }

    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(
        proxy,
        "snapshot_proxy_config",
        lambda *args, **kwargs: {"filter_enabled": True},
    )
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: {"turns": []})
    monkeypatch.setattr(proxy, "_wait_for_new_trace_turn", lambda *args, **kwargs: {
        "turn_id": "unchecked-candidate",
        "request_timestamp": proxy.time.time(),
        "bench_quality_candidate": True,
        "upstream_status": 200,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 100,
    })

    def fake_accept(*args, **kwargs):
        promoted.append(kwargs["turn_id"])
        return {"accepted": True, "trace_updates": {}}

    monkeypatch.setattr(proxy, "accept_quality_candidate", fake_accept)

    data = proxy.run_benchmark(
        _scenario(["ordinary unchecked turn"]),
        "proxy_plus_filter_phase1",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["aborted"] is False
    assert request_flags == [
        ("http://direct.test/v1", False),
        ("http://proxy.test/v1", True),
    ]
    assert promoted == ["unchecked-candidate"]


def test_send_chat_probe_flag_sets_read_only_header() -> None:
    """Fact probes must be READ-ONLY: X-Bench-Probe marks them for the proxy."""

    import httpx

    from archolith_bench.core.api import send_chat

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        send_chat(client, "http://proxy.test/v1", "k", [{"role": "user", "content": "probe?"}], "m", probe=True)
        assert captured["headers"].get("x-bench-probe") == "1"

        send_chat(client, "http://proxy.test/v1", "k", [{"role": "user", "content": "normal"}], "m")
        assert "x-bench-probe" not in captured["headers"]

        send_chat(
            client, "http://proxy.test/v1", "k",
            [{"role": "user", "content": "candidate"}], "m",
            quality_candidate=True,
        )
        assert captured["headers"].get("x-bench-quality-candidate") == "1"
