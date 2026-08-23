"""Offline tests for chat response metadata used by the proxy benchmark."""

from __future__ import annotations

import json

import httpx

from archolith_bench.core.api import (
    render_response,
    response_finish_reason,
    response_has_tool_calls,
    response_provider_metadata,
    response_tool_calls,
    send_chat,
)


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
