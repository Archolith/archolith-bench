"""Offline tests for chat response metadata used by the proxy benchmark."""

from __future__ import annotations

from collections.abc import Callable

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
        return httpx.Response(200, json={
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
        )

    assert text == ""
    assert response_tool_calls(usage) == tool_calls
    assert response_finish_reason(usage) == "tool_calls"
    assert response_has_tool_calls(text, usage) is True
    assert "exec_command" in render_response(text, usage)


def test_textual_tool_call_marker_is_detected() -> None:
    text = "Let me inspect it.\n<｜｜DSML｜｜tool_calls>"
    assert response_has_tool_calls(text, {}) is True


def _metadata_handler(seen: list[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={
            "id": "chatcmpl-123",
            "model": "unit-model-2024",
            "system_fingerprint": "fp_unit",
            "choices": [{
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })

    return handler


def test_send_chat_sends_cache_drift_guard_header_only_when_requested() -> None:
    seen: list[httpx.Request] = []
    with httpx.Client(transport=httpx.MockTransport(_metadata_handler(seen))) as client:
        send_chat(
            client,
            "http://provider.test/v1",
            "test-key",
            [{"role": "user", "content": "guarded"}],
            "unit-model",
            cache_drift_guard=True,
        )
        send_chat(
            client,
            "http://provider.test/v1",
            "test-key",
            [{"role": "user", "content": "default"}],
            "unit-model",
        )

    assert seen[0].headers.get("X-Bench-Cache-Drift-Guard") == "1"
    assert "X-Bench-Cache-Drift-Guard" not in seen[1].headers


def test_send_chat_records_provider_metadata_in_usage() -> None:
    seen: list[httpx.Request] = []
    with httpx.Client(transport=httpx.MockTransport(_metadata_handler(seen))) as client:
        _, _, usage = send_chat(
            client,
            "http://provider.test/v1",
            "test-key",
            [{"role": "user", "content": "metadata"}],
            "unit-model",
        )

    assert response_provider_metadata(usage) == {
        "response_id": "chatcmpl-123",
        "response_model": "unit-model-2024",
        "system_fingerprint": "fp_unit",
    }
    assert response_provider_metadata({}) == {
        "response_id": "",
        "response_model": "",
        "system_fingerprint": "",
    }
