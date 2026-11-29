"""BudgetProxy counts streamed responses and refuses streams that carry no usage (#88)."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from archolith_bench.memory_qa.longmemeval.ci.budget_proxy import BudgetProxy, _usage_document
from archolith_bench.core.pricing import RATES_PER_1M

_USAGE = {"prompt_tokens": 1000, "completion_tokens": 200, "prompt_tokens_details": {"cached_tokens": 400}}


def _sse(*chunks: dict) -> bytes:
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


_STREAM = _sse(
    {"choices": [{"delta": {"content": "hi"}}], "usage": None},
    {"choices": [], "usage": _USAGE, "service_tier": "default"},
)


class _SseUpstream:
    def __init__(self, payload: bytes) -> None:
        self.received: list[bytes] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # noqa: ANN002
                pass

            def do_POST(self) -> None:  # noqa: N802
                outer.received.append(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def proxy(tmp_path: Path):
    upstream = _SseUpstream(_STREAM)
    p = BudgetProxy(api_key="test-key", upstream=upstream.url, port=_free_port(),
                    trace_file=tmp_path / "trace.jsonl", budget_file=tmp_path / "budget.json",
                    max_calls=10, max_usd=5.0, max_seconds=60.0)
    p.start()
    yield p, upstream
    p.stop()
    upstream.close()


def _post(p: BudgetProxy, body: dict) -> httpx.Response:
    return httpx.post(f"{p.base_url}/v1/chat/completions", json=body, timeout=10.0)


def test_stream_with_usage_is_priced_from_its_final_chunk(proxy) -> None:
    p, upstream = proxy
    resp = _post(p, {"model": "gpt-4o-mini", "stream": True, "stream_options": {"include_usage": True},
                     "messages": []})
    assert resp.status_code == 200
    assert resp.content == _STREAM  # forwarded unchanged
    r = RATES_PER_1M["gpt-4o-mini"]
    expected = (600 * r.input + 400 * r.cached_input + 200 * r.output) / 1e6
    assert p.state.usd == pytest.approx(expected)
    assert p.state.calls == 1 and len(upstream.received) == 1


@pytest.mark.parametrize("extra", [{}, {"stream_options": {"include_usage": False}}, {"stream_options": "x"}])
def test_stream_without_usage_is_refused_before_forwarding(proxy, extra: dict) -> None:
    p, upstream = proxy
    resp = _post(p, {"model": "gpt-4o-mini", "stream": True, "messages": [], **extra})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "stream_usage_required"
    assert upstream.received == [] and p.state.calls == 0 and not p.is_killed()


def test_usage_document_reads_plain_json_and_sse() -> None:
    assert _usage_document(json.dumps({"usage": _USAGE}).encode())["usage"] == _USAGE
    assert _usage_document(_STREAM)["service_tier"] == "default"
    assert _usage_document(_sse({"choices": [], "usage": None})) == {}
    assert _usage_document(b"not json, not sse") == {}
