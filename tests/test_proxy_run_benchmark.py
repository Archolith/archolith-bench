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
