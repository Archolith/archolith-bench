"""Budget-capped reverse proxy for OpenAI-compatible APIs.

Sits between a PR's menhir subprocess and the real OpenAI API. The PR code
talks to ``http://127.0.0.1:<port>/v1/...`` and never sees the real
``OPENAI_API_KEY``. The proxy:

1. Holds the real key in its own process.
2. Forwards only ``/v1/chat/completions`` and ``/v1/embeddings`` — rejects
   everything else with 403.
3. Counts every call and every token spent.
4. Enforces three hard caps: max calls, max USD, max wall-clock seconds.
5. On any cap exceeded, returns 402 (``budget_cap_exceeded``) and signals the parent to kill the
   subprocess.
6. Logs every call to a trace file for audit.

Uses only stdlib + httpx (already a dependency). No FastAPI/uvicorn needed.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from archolith_bench.core.pricing import UnknownModelError, cost_usd, rates_for

ALLOWED_PATHS = frozenset({"/v1/chat/completions", "/v1/embeddings"})


def _usage_document(content: bytes) -> dict:
    """The response JSON, or for an SSE stream the last ``data:`` chunk that carries usage.

    A stream sent with ``stream_options.include_usage`` ends with a chunk whose ``usage`` is
    set (earlier chunks have ``usage: null``). Its ``service_tier`` is taken from the same chunk.
    """
    try:
        doc = json.loads(content)
    except ValueError:
        doc = None
    if isinstance(doc, dict):
        return doc
    found: dict = {}
    for line in content.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except ValueError:
            continue
        if isinstance(chunk, dict) and chunk.get("usage"):
            found = chunk
    return found


class BudgetState:
    """Shared mutable state for the budget proxy. Thread-safe via a lock."""

    def __init__(
        self,
        *,
        api_key: str,
        upstream: str,
        trace_file: Path,
        budget_file: Path,
        max_calls: int,
        max_usd: float,
        max_seconds: float,
        on_killed: Callable[[], None] | None = None,
    ) -> None:
        self.api_key = api_key
        self.upstream = upstream.rstrip("/")
        self.trace_file = trace_file
        self.budget_file = budget_file
        self.max_calls = max_calls
        self.max_usd = max_usd
        self.max_seconds = max_seconds
        self.calls = 0
        self.usd = 0.0
        self.started_at = time.time()
        self.killed = False
        self.kill_reason: str | None = None
        self._on_killed = on_killed
        self._lock = threading.Lock()
        self._trace_fp = trace_file.open("a", encoding="utf-8")

    def check_caps(self) -> str | None:
        """Return a kill reason if any cap is exceeded, else None."""
        with self._lock:
            return self._check_caps_unlocked()

    def _check_caps_unlocked(self) -> str | None:
        if self.calls >= self.max_calls:
            return f"LLM call cap exceeded ({self.calls} / {self.max_calls})"
        return self._check_runtime_caps_unlocked()

    def check_runtime_caps(self) -> str | None:
        """Check guards that may safely be polled while a request is in flight."""
        with self._lock:
            return self._check_runtime_caps_unlocked()

    def _check_runtime_caps_unlocked(self) -> str | None:
        if self.usd >= self.max_usd:
            return f"USD cap exceeded (${self.usd:.4f} / ${self.max_usd:.2f})"
        elapsed = time.time() - self.started_at
        if elapsed >= self.max_seconds:
            return f"Wall-clock cap exceeded ({elapsed:.0f}s / {self.max_seconds:.0f}s)"
        return None

    def try_begin_call(self) -> str | None:
        """Reserve one call before forwarding it, preventing concurrent overruns."""
        with self._lock:
            reason = self._check_caps_unlocked()
            if reason:
                return reason
            self.calls += 1
            return None

    def record_usage(
        self,
        model: str,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        service_tier: str | None,
    ) -> None:
        tier = "flex" if service_tier == "flex" else "standard"
        try:
            cost = cost_usd(
                model, input=input_tokens, cached_input=cached_tokens, output=output_tokens, tier=tier
            )
        except UnknownModelError:
            if tier != "flex":
                raise
            # No flex rate for this model: price at standard. That overstates the cost,
            # which is the safe direction for a spend cap.
            cost = cost_usd(
                model, input=input_tokens, cached_input=cached_tokens, output=output_tokens
            )
        with self._lock:
            self.usd += cost

    def write_trace(self, entry: dict) -> None:
        entry["ts"] = time.time()
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self._lock:
            self._trace_fp.write(line)
            self._trace_fp.flush()

    def write_budget(self) -> None:
        with self._lock:
            payload = {
                "calls": self.calls,
                "usd": round(self.usd, 6),
                "max_calls": self.max_calls,
                "max_usd": self.max_usd,
                "max_seconds": self.max_seconds,
                "elapsed_seconds": round(time.time() - self.started_at, 1),
                "killed": self.killed,
                "kill_reason": self.kill_reason,
            }
        self.budget_file.parent.mkdir(parents=True, exist_ok=True)
        self.budget_file.write_text(json.dumps(payload, indent=2))

    def mark_killed(self, reason: str) -> None:
        callback: Callable[[], None] | None = None
        with self._lock:
            if self.killed:
                return
            self.killed = True
            self.kill_reason = reason
            callback = self._on_killed
        self.write_budget()
        if callback is not None:
            callback()

    def is_killed(self) -> bool:
        with self._lock:
            return self.killed

    def close(self) -> None:
        self._trace_fp.close()


class _ProxyHandler(BaseHTTPRequestHandler):
    """Per-request handler. Reads state from server instance."""

    state: BudgetState  # set by BudgetProxy before serve_forever
    client: httpx.Client  # set by BudgetProxy

    def log_message(self, format: str, *args) -> None:  # noqa: A002 — silence default logging
        pass

    def _send_json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802 — stdlib expects this name
        self._handle()

    def do_GET(self) -> None:  # noqa: N802
        self.state.write_trace({"blocked": self.path, "method": "GET", "reason": "method not allowed"})
        self._send_json(403, {"error": f"only POST to {sorted(ALLOWED_PATHS)} allowed by bench proxy"})

    def _handle(self) -> None:
        path = self.path.split("?")[0]
        # Read the body before any refusal: answering with it unread lets the OS reset the
        # connection while the client is still sending (WinError 10053 on Windows).
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        if path not in ALLOWED_PATHS:
            self.state.write_trace({"blocked": path, "method": "POST", "reason": "path not allowed"})
            self._send_json(403, {"error": f"only {sorted(ALLOWED_PATHS)} allowed by bench proxy"})
            return

        if self.state.is_killed():
            self._send_cap_exceeded(str(self.state.kill_reason))
            return

        model: str | None = None
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("model"), str) and parsed["model"]:
            model = parsed["model"]
            try:
                rates_for(model)
            except UnknownModelError:
                self.state.write_trace({"blocked": path, "method": "POST", "model": model,
                                        "reason": "unpriced model"})
                self._send_json(400, {"error": {
                    "code": "unpriced_model",
                    "message": f"no rate recorded for model {model!r}; refusing so the cap can be kept",
                }})
                return
        if isinstance(parsed, dict) and parsed.get("stream") is True and not (
            isinstance(parsed.get("stream_options"), dict) and parsed["stream_options"].get("include_usage") is True
        ):
            # Without include_usage a stream carries no usage, so the USD cap could not see it.
            self.state.write_trace({"blocked": path, "method": "POST", "model": model,
                                    "reason": "stream without usage"})
            self._send_json(400, {"error": {
                "code": "stream_usage_required",
                "message": 'streamed requests must set stream_options={"include_usage": true} '
                           "so the budget cap can count them",
            }})
            return

        cap_reason = self.state.try_begin_call()
        if cap_reason:
            self.state.mark_killed(cap_reason)
            self._send_cap_exceeded(cap_reason)
            return

        self._forward("POST", body, path=path, model=model)

    def _send_cap_exceeded(self, reason: str) -> None:
        self._send_json(402, {"error": {
            "code": "budget_cap_exceeded",
            "message": f"budget cap exceeded: {reason}",
        }})

    def _forward(
        self, method: str, body: bytes, *, path: str | None = None, model: str | None = None
    ) -> None:
        upstream_path = path or self.path.split("?")[0]
        url = f"{self.state.upstream}{upstream_path}"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.state.api_key}",
        }
        try:
            resp = self.client.request(method, url, content=body, headers=headers, timeout=120.0)
        except httpx.HTTPError as e:
            self.state.write_trace({"error": str(e), "path": upstream_path, "method": method})
            self._send_json(502, {"error": f"upstream failed: {e}"})
            return

        # Try to extract usage for cost accounting
        in_tok = cached_tok = out_tok = 0
        service_tier: str | None = None
        try:
            resp_json = _usage_document(resp.content)
            usage = resp_json.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            cached_tok = int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or (usage.get("input_tokens_details") or {}).get("cached_tokens")
                or 0
            )
            out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            service_tier = resp_json.get("service_tier")
            in_tok = max(in_tok, 0)
            out_tok = max(out_tok, 0)
            cached_tok = min(max(cached_tok, 0), in_tok)
            if model is not None:
                self.state.record_usage(model, in_tok, cached_tok, out_tok, service_tier)
        except (ValueError, TypeError, AttributeError, UnknownModelError):
            # The call was already reserved before forwarding it. Unknown usage
            # remains a zero-cost observation, but still consumes a call slot.
            pass

        self.state.write_trace({
            "path": upstream_path,
            "method": method,
            "status": resp.status_code,
            "model": model,
            "cached_tokens": cached_tok,
            "service_tier": service_tier,
            "calls": self.state.calls,
            "usd": round(self.state.usd, 6),
        })
        self.state.write_budget()

        # Re-check caps after the call
        cap_reason = self.state.check_caps()
        if cap_reason:
            self.state.mark_killed(cap_reason)

        # Forward the response back
        self.send_response(resp.status_code)
        for k, v in resp.headers.items():
            if k.lower() not in {"transfer-encoding", "content-encoding", "content-length"}:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(resp.content)))
        self.end_headers()
        self.wfile.write(resp.content)


class BudgetProxy:
    """Runs the budget-capped proxy in a background thread."""

    def __init__(
        self,
        *,
        api_key: str,
        upstream: str = "https://api.openai.com",
        port: int = 8765,
        trace_file: str | Path,
        budget_file: str | Path,
        max_calls: int = 200,
        max_usd: float = 5.0,
        max_seconds: float = 900.0,
        on_killed: Callable[[], None] | None = None,
    ) -> None:
        self.state = BudgetState(
            api_key=api_key,
            upstream=upstream,
            trace_file=Path(trace_file),
            budget_file=Path(budget_file),
            max_calls=max_calls,
            max_usd=max_usd,
            max_seconds=max_seconds,
            on_killed=on_killed,
        )
        self.port = port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._client = httpx.Client(timeout=120.0)

    def start(self) -> None:
        # BaseHTTPRequestHandler handles the request inside __init__, so state and client
        # must already be class attributes when the handler is constructed.
        handler_cls = type(
            "_BoundProxyHandler", (_ProxyHandler,), {"state": self.state, "client": self._client}
        )

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), handler_cls)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name=f"budget-proxy-{self.port}",
            daemon=True,
        )
        self._thread.start()
        self.state.write_budget()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._client.close()
        self.state.close()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def is_killed(self) -> bool:
        return self.state.is_killed()

    def enforce_caps(self) -> str | None:
        """Trip the proxy for elapsed-time or post-response spend exhaustion."""
        reason = self.state.check_runtime_caps()
        if reason:
            self.state.mark_killed(reason)
        return reason

    def kill_reason(self) -> str | None:
        return self.state.kill_reason
