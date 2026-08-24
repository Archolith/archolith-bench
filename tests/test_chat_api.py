"""Offline tests for chat response metadata used by the proxy benchmark."""

from __future__ import annotations

import json

import httpx

from archolith_bench.core.api import (
    accept_quality_candidate,
    benchmark_max_output_tokens,
    render_response,
    response_finish_reason,
    response_failure_reason,
    response_has_tool_calls,
    response_provider_metadata,
    response_tool_calls,
    send_chat,
)


def test_benchmark_output_cap_can_be_disabled(monkeypatch) -> None:
    import archolith_bench.core.api as api

    monkeypatch.setattr(api, "_MAX_OUTPUT_TOKENS_RAW", "off")
    assert benchmark_max_output_tokens() is None

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        send_chat(client, "http://provider.test/v1", "key", [], "unit-model")

    assert "max_tokens" not in captured


def test_accept_quality_candidate_posts_without_upstream_completion() -> None:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        captured["session"] = request.headers.get("X-Session-ID")
        return httpx.Response(200, json={
            "accepted": True,
            "trace_updates": {"extractor_prompt_tokens": 10},
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = accept_quality_candidate(
            client,
            "http://proxy.test/v1",
            "key",
            session_id="session-1",
            turn_id="turn-1",
            messages=[{"role": "user", "content": "question"}],
            response_text="answer",
            finish_reason="stop",
        )

    assert captured["path"] == "/v1/bench/quality/accept"
    assert captured["session"] == "session-1"
    assert captured["body"]["response_text"] == "answer"
    assert result["trace_updates"]["extractor_prompt_tokens"] == 10


def test_send_chat_preserves_structured_tool_calls() -> None:
    tool_calls = [{
        "id": "call-1",
        "type": "function",
        "function": {"name": "exec_command", "arguments": '{"cmd":"pytest -q"}'},
    }]

    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["tools"] == []
        assert request.headers.get("X-Bench-Cache-Drift-Guard") == "1"
        return httpx.Response(200, json={
            "id": "response-1",
            "model": "deepseek-v4-flash",
            "system_fingerprint": "fp-1",
            "choices": [{
                "message": {"role": "assistant", "content": None, "tool_calls": tool_calls},
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, _, usage = send_chat(
            client,
            "http://provider.test/v1",
            "test-key",
            [{"role": "user", "content": "run tests"}],
            "unit-model",
            cache_drift_guard=True,
        )

    assert text == ""
    assert response_tool_calls(usage) == tool_calls
    assert response_finish_reason(usage) == "tool_calls"
    assert response_has_tool_calls(text, usage) is True
    assert response_provider_metadata(usage) == {
        "response_id": "response-1",
        "response_model": "deepseek-v4-flash",
        "system_fingerprint": "fp-1",
    }
    assert "exec_command" in render_response(text, usage)


def test_textual_tool_call_marker_is_detected() -> None:
    text = "Let me inspect it.\n<｜｜DSML｜｜tool_calls>"
    assert response_has_tool_calls(text, {}) is True


def test_malformed_success_payload_is_reported_as_invalid_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, _, usage = send_chat(
            client, "http://provider.test/v1", "key", [], "unit-model",
        )

    assert response_failure_reason(text, usage) == "missing_response_choice"


def test_no_tools_benchmark_rejects_truncation_and_tool_calls() -> None:
    assert response_failure_reason("partial answer", {"_response_finish_reason": "length"}) == (
        "truncated_response"
    )
    assert response_failure_reason("<｜｜DSML｜｜tool_calls>", {}) == (
        "unexpected_tool_call_with_empty_tool_set"
    )
