"""BudgetProxy prices by the request model, refuses unpriced models, caps with HTTP 402."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from archolith_bench.memory_qa.longmemeval.ci.budget_proxy import BudgetProxy
from archolith_bench.core.pricing import FLEX_RATES_PER_1M, RATES_PER_1M
from archolith_bench.core.ratelimit import Kind, classify


class _Upstream:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.received: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # noqa: ANN002
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                outer.received.append(self.rfile.read(length))
                data = json.dumps(outer.response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def make_proxy(tmp_path: Path):
    started: list = []

    def make(response: dict, **kwargs):
        upstream = _Upstream(response)
        proxy = BudgetProxy(
            api_key="test-key", upstream=upstream.url, port=_free_port(),
            trace_file=tmp_path / "trace.jsonl", budget_file=tmp_path / "budget.json", **kwargs,
        )
        proxy.start()
        started.append((proxy, upstream))
        return proxy, upstream

    yield make
    for proxy, upstream in started:
        proxy.stop()
        upstream.close()


def _post(proxy: BudgetProxy, body: dict) -> httpx.Response:
    return httpx.post(f"{proxy.base_url}/v1/chat/completions", json=body, timeout=10.0)


def test_priced_by_request_model_with_cached_and_flex(make_proxy) -> None:
    response = {
        "choices": [],
        "service_tier": "flex",
        "usage": {"prompt_tokens": 1000, "completion_tokens": 500,
                  "prompt_tokens_details": {"cached_tokens": 400}},
    }
    proxy, _ = make_proxy(response)
    assert _post(proxy, {"model": "gpt-6-luna", "messages": []}).status_code == 200
    f = FLEX_RATES_PER_1M["gpt-6-luna"]
    assert proxy.state.usd == pytest.approx((600 * f.input + 400 * f.cached_input + 500 * f.output) / 1e6)
    trace = [json.loads(line) for line in (proxy.state.trace_file).read_text().splitlines()]
    entry = trace[-1]
    assert entry["model"] == "gpt-6-luna"
    assert entry["cached_tokens"] == 400
    assert entry["service_tier"] == "flex"


def test_standard_when_no_flex_tier_reported_and_responses_api_usage(make_proxy) -> None:
    response = {"usage": {"input_tokens": 100, "output_tokens": 10,
                          "input_tokens_details": {"cached_tokens": 5000}}}
    proxy, _ = make_proxy(response)
    _post(proxy, {"model": "gpt-4o-mini-2024-07-18"})
    r = RATES_PER_1M["gpt-4o-mini"]
    # cached clamped to input (100)
    assert proxy.state.usd == pytest.approx((100 * r.cached_input + 10 * r.output) / 1e6)


def test_unknown_model_refused_without_forwarding_or_killing(make_proxy) -> None:
    proxy, upstream = make_proxy({"usage": {"prompt_tokens": 1, "completion_tokens": 1}}, max_calls=1)
    resp = _post(proxy, {"model": "mystery-model"})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "unpriced_model"
    assert upstream.received == []
    assert proxy.state.calls == 0
    assert not proxy.is_killed()
    # The single reserved call is still available.
    assert _post(proxy, {"model": "gpt-4o-mini"}).status_code == 200


def test_cap_hit_returns_402_budget_cap_exceeded(make_proxy) -> None:
    proxy, _ = make_proxy({"usage": {"prompt_tokens": 1, "completion_tokens": 1}}, max_calls=1)
    assert _post(proxy, {"model": "gpt-4o-mini"}).status_code == 200
    capped = _post(proxy, {"model": "gpt-4o-mini"})
    assert capped.status_code == 402
    assert capped.json()["error"]["code"] == "budget_cap_exceeded"
    assert capped.json()["error"]["message"].startswith("budget cap exceeded: ")
    assert proxy.is_killed()
    # Killed path answers 402 too.
    again = _post(proxy, {"model": "gpt-4o-mini"})
    assert again.status_code == 402
    assert again.json()["error"]["code"] == "budget_cap_exceeded"
    assert classify(402, capped.text) is Kind.BILLING


def test_non_json_body_is_forwarded_zero_cost(make_proxy) -> None:
    proxy, upstream = make_proxy({"usage": {"prompt_tokens": 1000, "completion_tokens": 1000}})
    resp = httpx.post(f"{proxy.base_url}/v1/embeddings", content=b"not json", timeout=10.0)
    assert resp.status_code == 200
    assert proxy.state.usd == 0.0
    assert proxy.state.calls == 1
