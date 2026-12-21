"""Offline coverage for the proxy suite's main run loop."""

from __future__ import annotations

from pathlib import Path

import pytest

from archolith_bench.core.scenario import Scenario
from archolith_bench.context_proxy.checkpoints import checkpoint_path, save_checkpoint
from archolith_bench.context_proxy import proxy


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
    _patch_offline_dependencies(monkeypatch)
    ckpt = checkpoint_path(tmp_path, "unit", "direct", None)
    saved_result = {
        "turn": 1,
        "user_msg_preview": "first turn",
        "user_msg": "first turn",
        "direct": {"input_tokens": 10, "output_tokens": 80, "latency_ms": 12.0, "response": "done"},
        "arm": {"input_tokens": 10, "output_tokens": 80, "latency_ms": 12.0, "response": "done"},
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
        [{"role": "system", "content": "You are testing."}, {"role": "user", "content": "first turn"}],
        [{"role": "system", "content": "You are testing."}, {"role": "user", "content": "first turn"}],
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
    assert data["summary"]["total_direct_input_tokens"] == 40
    assert not ckpt.exists()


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


def test_tool_call_responses_are_retained_and_do_not_trigger_collapse(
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

    assert data["turns_run"] == 3
    assert data["aborted"] is False
    assert data["summary"]["collapsed_turns"] == []
    assert all(turn["arm"]["has_tool_calls"] for turn in data["turns"])
    assert all(turn["arm"]["collapsed"] is False for turn in data["turns"])
    assert data["turns"][0]["arm"]["tool_calls"] == tool_calls
    assert any("exec_command" in message.get("content", "") for message in observed_histories[1])


def test_proxy_arm_records_the_trace_of_its_own_request(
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
                "turn_id": "new-turn-1",
                "request_timestamp": proxy.time.time(),
                "turn_number": 1,
                "assembly_mode": "curator",
            }],
        }

    monkeypatch.setattr(proxy, "get_proxy_trace", fake_get_proxy_trace)

    data = proxy.run_benchmark(
        _scenario(["first turn"]),
        "proxy_plus_filter",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert len(calls) == 2
    assert data["turns"][0]["trace"]["assembly_mode"] == "curator"


# ---------------------------------------------------------------------------
# Treatment preflight (aborts before paid calls on wrong ambient config)
# ---------------------------------------------------------------------------


def _arm(name: str) -> dict:
    from archolith_bench.core.arms import ARMS

    return ARMS[name]


def test_preflight_passes_when_effective_config_matches() -> None:
    from archolith_bench.core.api import verify_arm_treatment

    # No HTTP client is touched: the snapshot is supplied directly.
    verify_arm_treatment(
        object(), "http://proxy.test/v1",
        "proxy_plus_filter", _arm("proxy_plus_filter"),
        effective_config={"filter_enabled": True},
    )


def test_preflight_aborts_on_treatment_mismatch() -> None:
    from archolith_bench.core.api import ArmPreflightError, verify_arm_treatment

    with pytest.raises(ArmPreflightError) as excinfo:
        verify_arm_treatment(
            object(), "http://proxy.test/v1",
            "proxy_plus_filter", _arm("proxy_plus_filter"),
            effective_config={"filter_enabled": False},
        )
    message = str(excinfo.value)
    assert "proxy_plus_filter" in message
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
            "proxy_plus_filter", _arm("proxy_plus_filter"),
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
            "proxy_plus_filter",
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="unit-model",
            output_dir=tmp_path,
            api_key="test-key",
            run_probes=False,
            run_restart=False,
        )

    assert calls == []  # zero upstream requests before the abort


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


# ---------------------------------------------------------------------------
# Helper cost: background passes are read once no more can arrive
# ---------------------------------------------------------------------------


def _settle(monkeypatch: pytest.MonkeyPatch, traces: list[dict], *, curator_off: bool = False, timeout_s=300.0):
    remaining = iter(traces)
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: next(remaining))
    monkeypatch.setattr(proxy.time, "sleep", lambda *_: None)
    return proxy._wait_for_background_settle(
        object(), "http://proxy.test/v1", "session-1",
        curator_off=curator_off, poll_interval_s=0.01, timeout_s=timeout_s,
    )


def test_settle_waits_for_a_busy_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    passes, settled = _settle(monkeypatch, [
        {"background_worker": {"present": True, "settled": False}, "background_passes": []},
        {"background_worker": {"present": True, "settled": True}, "background_passes": [{"outcome": "success"}]},
    ])

    assert (passes, settled) == ([{"outcome": "success"}], True)


def test_settle_notices_passes_the_proxy_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = {"present": True, "settled": True, "passes_run": 2}
    one, two = [{"outcome": "success"}], [{"outcome": "success"}] * 2

    assert _settle(monkeypatch, [{"background_worker": worker, "background_passes": one}]) == (one, False)
    assert _settle(monkeypatch, [{"background_worker": worker, "background_passes": two}]) == (two, True)


def test_settle_gives_up_at_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    busy = {"background_worker": {"present": True, "settled": False}, "background_passes": []}

    assert _settle(monkeypatch, [busy], timeout_s=0.0) == ([], False)


def test_absent_worker_is_not_proof_that_background_work_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    # The proxy says settled whenever it has no worker, even while its request-coupled pass runs.
    trace = {"background_worker": {"present": False, "settled": True}, "background_passes": []}

    assert _settle(monkeypatch, [trace]) == ([], False)
    assert _settle(monkeypatch, [trace], curator_off=True) == ([], True)


def test_settle_reports_an_unreadable_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _settle(monkeypatch, [{"error": "trace session detail 404"}]) == (None, False)


@pytest.mark.parametrize("resumed", [False, True])
def test_proxy_arm_cost_includes_helper_and_background_spend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    resumed: bool,
) -> None:
    from archolith_bench.core.metrics import PRICING_DEFAULTS

    _patch_offline_dependencies(monkeypatch)
    monkeypatch.setattr(proxy.time, "sleep", lambda *_: None)
    trace_calls = 0

    def fake_get_proxy_trace(*args, **kwargs):
        nonlocal trace_calls
        trace_calls += 1
        if trace_calls == 1:
            return {"error": "trace session detail 404"}
        return {
            "turns": [{
                "turn_id": "new-turn-1",
                "request_timestamp": proxy.time.time(),
                "extractor_prompt_tokens": 1_000_000,
                "embedding_tokens": 1_000_000,
            }],
            "background_worker": {"present": True, "settled": True},
            "background_passes": [{"helper_telemetry_available": True, "prompt_tokens_used": 1_000_000}],
        }

    monkeypatch.setattr(proxy, "get_proxy_trace", fake_get_proxy_trace)
    scenario = _scenario(["first turn", "second turn"] if resumed else ["first turn"])
    if resumed:
        monkeypatch.setattr(proxy, "load_checkpoint", lambda *_: {
            "scenario": scenario.name, "arm": "proxy_plus_filter", "budget": None,
            "proxy_session_id": "session-1", "probe_results": [],
            "direct_history": [{"role": "system", "content": "s"}],
            "arm_history": [{"role": "system", "content": "s"}],
            "results": [{
                "turn": 1,
                "direct": {"input_tokens": 0, "output_tokens": 50},
                "arm": {"input_tokens": 0, "output_tokens": 50},
                "trace": {"turn": 1, "helper_telemetry_available": True},
            }],
        })

    summary = proxy.run_benchmark(
        scenario,
        "proxy_plus_filter",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
        pricing=PRICING_DEFAULTS["deepseek-flash"],
        resume=resumed,
    )["summary"]

    # extractor 1M*0.40 + embedding 1M*0.02 + background 1M*0.40
    assert summary["helper_cost"] == pytest.approx(0.82, abs=1e-6)
    # a proxy restarted before the resume has lost the earlier background passes
    assert summary["helper_cost_complete"] is not resumed


# ---------------------------------------------------------------------------
# Append-epoch arm: the guarded proxy request runs before the direct baseline
# ---------------------------------------------------------------------------


def test_append_epoch_drift_aborts_before_any_paid_turn_call(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json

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
    import json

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
            "cache_miss_tokens": 2112,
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
            "cache_miss_tokens": 2112,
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


def test_append_epoch_happy_path_guards_only_the_proxy_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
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
            "cache_miss_tokens": 2112,
            "cache_drift_attempts": [{
                "attempt": "initial",
                "status": "cold_start",
                "message_count": 3,
            }],
        },
        {
            "turn_id": "turn-2",
            "upstream_status": 200,
            "cache_hit_tokens": 2048,
            "cache_miss_tokens": 64,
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
        "_wait_for_new_trace_turn",
        lambda *args, **kwargs: next(traces),
    )

    data = proxy.run_benchmark(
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

    # Each turn sends the guarded proxy request first, then the direct baseline.
    assert calls == [
        ("http://proxy.test/v1", True),
        ("http://direct.test/v1", False),
        ("http://proxy.test/v1", True),
        ("http://direct.test/v1", False),
    ]
    assert data["turns_run"] == 2
    assert data["aborted"] is False
    assert data["cache_drift_audit"]["verdict"] == "CLEAN"
    assert data["cache_drift_audit"]["audited_turns"] == 2
    assert data["cache_drift_audit"]["drift_turns"] == []
    assert data["cache_drift_audit"]["cache_reuse_enforced_turns"] == [2]


def test_append_epoch_guard_header_is_sent_only_on_proxy_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from archolith_bench.core.api import send_chat

    captured: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), dict(request.headers)))
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": "answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        })

    messages = [{"role": "user", "content": "turn"}]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        send_chat(
            client, "http://proxy.test/v1", "k", messages, "m",
            cache_drift_guard=True,
        )
        send_chat(client, "http://direct.test/v1", "k", messages, "m")

    assert captured[0][0].startswith("http://proxy.test/v1")
    assert captured[0][1].get("x-bench-cache-drift-guard") == "1"
    assert captured[1][0].startswith("http://direct.test/v1")
    assert "x-bench-cache-drift-guard" not in captured[1][1]


def test_proxy_plus_filter_arm_still_sends_direct_first_without_the_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, bool]] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        calls.append((base_url, kwargs.get("cache_drift_guard", False)))
        return "A complete benchmark response.", 1.0, {
            "prompt_tokens": 2112,
            "completion_tokens": 80,
        }

    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(
        proxy,
        "snapshot_proxy_config",
        lambda *args, **kwargs: {"filter_enabled": True},
    )
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: {"turns": []})
    monkeypatch.setattr(proxy, "_wait_for_new_trace_turn", lambda *args, **kwargs: {
        "turn_id": "turn-1",
        "upstream_status": 200,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 2112,
        "cache_drift_attempts": [{
            "attempt": "initial",
            "status": "cold_start",
            "message_count": 3,
        }],
    })

    data = proxy.run_benchmark(
        _scenario(["first turn"]),
        "proxy_plus_filter",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="deepseek-chat",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    # The unguarded arm keeps the direct baseline first and never asks the
    # proxy to reject a drifted prefix.
    assert calls == [
        ("http://direct.test/v1", False),
        ("http://proxy.test/v1", False),
    ]
    assert data["turns_run"] == 1
    assert data["cache_drift_audit"]["verdict"] == "CLEAN"


# ---------------------------------------------------------------------------
# Dual-lane wiring: checkpointed aborts, per-turn trace lists, helper fields
# ---------------------------------------------------------------------------


def _patch_append_epoch_run(
    monkeypatch: pytest.MonkeyPatch,
    traces: list[dict],
    *,
    prompt_tokens: int = 3000,
) -> list[tuple[str, bool]]:
    """Offline append-epoch run: guarded proxy call first, then the direct baseline."""
    calls: list[tuple[str, bool]] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        calls.append((base_url, kwargs.get("cache_drift_guard", False)))
        return "A complete benchmark response.", 1.0, {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 80,
        }

    remaining = iter(traces)
    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(
        proxy,
        "snapshot_proxy_config",
        lambda *args, **kwargs: {"filter_enabled": True},
    )
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: {"turns": []})
    monkeypatch.setattr(
        proxy,
        "_wait_for_new_trace_turn",
        lambda *args, **kwargs: next(remaining),
    )
    return calls


def _append_epoch_trace(turn_id: str, *, cache_hit: int, cache_miss: int, status: str) -> dict:
    return {
        "turn_id": turn_id,
        "upstream_status": 200,
        "cache_hit_tokens": cache_hit,
        "cache_miss_tokens": cache_miss,
        "cache_drift_attempts": [{
            "attempt": "initial",
            "status": status,
            "stable_prefix_messages": 3,
            "appended_messages": 2,
        }],
    }


def test_append_epoch_abort_on_turn_two_checkpoints_exactly_turn_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json

    from archolith_bench.context_proxy.checkpoints import load_checkpoint
    from archolith_bench.core.cache_drift import CacheDriftDetected

    calls = _patch_append_epoch_run(monkeypatch, [
        _append_epoch_trace("turn-1", cache_hit=0, cache_miss=3000, status="cold_start"),
        _append_epoch_trace("turn-2", cache_hit=0, cache_miss=3000, status="append_only"),
    ])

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

    # Turn 1 completes its pair; turn 2 aborts after its guarded proxy call and
    # before its direct comparison.
    assert calls == [
        ("http://proxy.test/v1", True),
        ("http://direct.test/v1", False),
        ("http://proxy.test/v1", True),
    ]
    ckpt = checkpoint_path(tmp_path, "unit", "proxy_plus_filter_append_epoch", None)
    assert ckpt.exists()
    saved = load_checkpoint(ckpt)
    assert saved is not None
    assert [result["turn"] for result in saved["results"]] == [1]
    assert saved["results"][0]["arm"]["input_tokens"] == 3000
    assert saved["results"][0]["trace"]["turn_id"] == "turn-1"
    artifact = json.loads(caught.value.artifact_path.read_text(encoding="utf-8"))
    assert artifact["turn"] == 2
    assert artifact["failure"]["status"] == "provider_cache_under_reuse"


def test_append_epoch_resume_enforces_reuse_against_turn_one_prompt_tokens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import json

    from archolith_bench.core.cache_drift import CacheDriftDetected

    calls = _patch_append_epoch_run(monkeypatch, [
        _append_epoch_trace("turn-2", cache_hit=64, cache_miss=2936, status="append_only"),
    ])
    ckpt = checkpoint_path(tmp_path, "unit", "proxy_plus_filter_append_epoch", None)
    save_checkpoint(
        ckpt,
        "unit",
        "proxy_plus_filter_append_epoch",
        None,
        [{
            "turn": 1,
            "user_msg_preview": "first turn",
            "user_msg": "first turn",
            "direct": {"input_tokens": 3000, "output_tokens": 80},
            "arm": {"input_tokens": 3000, "output_tokens": 80},
            "trace": {"turn": 1, "turn_id": "turn-1", "cache_drift_attempts": []},
            "continuity": {},
        }],
        [],
        [{"role": "system", "content": "You are testing."}, {"role": "user", "content": "first turn"}],
        [{"role": "system", "content": "You are testing."}, {"role": "user", "content": "first turn"}],
        "session-1",
    )

    with pytest.raises(CacheDriftDetected) as caught:
        proxy.run_benchmark(
            _scenario(["first turn", "second turn"]),
            "proxy_plus_filter_append_epoch",
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="deepseek-chat",
            output_dir=tmp_path,
            resume=True,
            api_key="test-key",
            run_probes=False,
            run_restart=False,
        )

    # The resumed run starts at turn 2 and compares its provider cache reuse
    # against the checkpointed turn 1 prompt size (3000 tokens).
    assert calls == [("http://proxy.test/v1", True)]
    artifact = json.loads(caught.value.artifact_path.read_text(encoding="utf-8"))
    assert artifact["turn"] == 2
    assert artifact["failure"]["status"] == "provider_cache_under_reuse"
    assert artifact["failure"]["previous_prompt_tokens"] == 3000
    assert artifact["failure"]["reuse_realization"] == pytest.approx(64 / 2944, abs=1e-4)
    assert "provider cache telemetry" in str(caught.value)


def test_cache_drift_attempts_lists_are_not_shared_between_turns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Raw traces without the key: each narrowed trace must get its own list.
    _patch_append_epoch_run(monkeypatch, [
        {"turn_id": "turn-1", "upstream_status": 200},
        {"turn_id": "turn-2", "upstream_status": 200},
    ])

    data = proxy.run_benchmark(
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

    first = data["turns"][0]["trace"]["cache_drift_attempts"]
    second = data["turns"][1]["trace"]["cache_drift_attempts"]
    assert first == []
    assert second == []
    assert first is not second
    first.append({"attempt": "initial", "status": "drift"})
    assert second == []


def test_dual_lane_turn_keeps_helper_cost_trace_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_offline_dependencies(monkeypatch)
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: {"turns": []})
    monkeypatch.setattr(proxy, "_wait_for_new_trace_turn", lambda *args, **kwargs: {
        "turn_id": "turn-1",
        "upstream_status": 200,
        "assembly_mode": "curator",
        "extractor_prompt_tokens": 1200,
        "extractor_llm_calls": 3,
        "embedding_tokens": 400,
        "context_block_mode": "auto",
        "context_block_delivered": True,
        "relevant_context_delivered": True,
        "relevant_context_chars": 512,
        "history_shaped": True,
        "history_shape_reason": "append_only",
        "cache_drift_attempts": [{
            "attempt": "initial",
            "status": "cold_start",
            "message_count": 3,
        }],
    })

    data = proxy.run_benchmark(
        _scenario(["first turn"]),
        "proxy_plus_filter_dual_lane",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="deepseek-chat",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    trace = data["turns"][0]["trace"]
    # Helper-cost fields from _helper_trace_fields survive the dual-lane narrowing.
    assert trace["helper_telemetry_available"] is True
    assert trace["extractor_llm_calls"] == 3
    assert trace["extractor_prompt_tokens"] == 1200
    assert trace["embedding_tokens"] == 400
    assert trace["extractor_cache_calls"] == []
    # ...alongside the dual-lane evidence keys.
    assert trace["context_block_mode"] == "auto"
    assert trace["context_block_delivered"] is True
    assert trace["relevant_context_delivered"] is True
    assert trace["relevant_context_chars"] == 512
    assert trace["history_shaped"] is True
    assert trace["history_shape_reason"] == "append_only"
    assert trace["cache_drift_attempts"] == [{
        "attempt": "initial",
        "status": "cold_start",
        "message_count": 3,
    }]
    assert data["dual_lane_summary"]["context_block_delivered_turns"] == 1
    assert data["dual_lane_acceptance"]["verdict"] in {"PASS", "FAIL", "INCONCLUSIVE"}
