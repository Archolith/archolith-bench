"""Loopback-only OpenAI gateway for the selective-forgetting pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cth_flex import FlexClient, Kind, Rates, RetryPolicy, SpendLedger, TierMismatch
from cth_flex import classify, cost_usd, flex_request, usage_from_response
from cth_flex.adapters import openai_chat_sender
from cth_flex.errors import FlexHTTPError
from cth_flex.exceptions import Cancelled
from cth_flex.ledger import AlreadyBilled, BudgetExceeded

CHAT = "gpt-6-luna"
EMBEDDING = "text-embedding-3-small"
CHAT_PATH = "/v1/chat/completions"
EMBEDDING_PATH = "/v1/embeddings"
FLEX = Rates(0.05, 0.005, 0.25, cache_write_30m=0.0625, cache_write_12h=0.125)
STANDARD = Rates(0.10, 0.01, 0.50, cache_write_30m=0.125, cache_write_12h=0.25)
EMBED = Rates(0.02, 0.02, 0)
MAX_BODY = 128_000
MAX_OUTPUT = 16_384
_RUN = "pilot"
_STOP = "gateway-stop"
_CHAT_FIELDS = {
    "model", "messages", "max_completion_tokens", "max_tokens", "n", "stream",
    "temperature", "top_p", "response_format", "reasoning_effort", "service_tier",
    "logprobs", "top_logprobs", "stop", "seed",
}
_EMBED_FIELDS = {"model", "input", "encoding_format", "dimensions"}
_PREVIOUS = re.compile(r"<PREVIOUS MESSAGES>(.*?)</PREVIOUS MESSAGES>", re.S)
_CURRENT = re.compile(r"<CURRENT MESSAGES?>(.*?)</CURRENT MESSAGES?>", re.S)
_MARKERS = re.compile(r"\b[A-Z]{2}-\d{3}\b")


class PilotLedger(SpendLedger):
    """Use one durable budget bucket for the entire run, including process restarts."""

    def day(self):
        # cth.flex's ordinary daily buckets reset at midnight and run_spent is in memory.
        return _RUN

    def summary(self):
        with self._locked() as data:
            rows = data.get(_RUN, {})
            return {
                "spent_usd": sum(row.get("cost", 0) for row in rows.values() if row.get("state") != "interrupted_at_ceiling"),
                "prior_unconfirmed_ceiling_usd": sum(row.get("cost", 0) for row in rows.values() if row.get("state") == "interrupted_at_ceiling"),
                "reserved_usd": sum(row.get("reserved", 0) for row in rows.values()),
                "limit_usd": self.daily_limit_usd,
                "halted": rows.get(_STOP, {}).get("reason"),
            }

    def halt(self, reason):
        with self._locked() as data:
            data.setdefault(_RUN, {}).setdefault(_STOP, {"state": "halted", "reason": reason})
            self._save(data)

    def _settle(self, day, key, response, rates, unconfirmed=0, ceiling=0.0):
        # Reserve chat at standard prices and settle only confirmed Flex at Flex prices.
        actual_rates = EMBED if rates == EMBED else STANDARD
        if rates != EMBED and response.get("service_tier") == "flex":
            actual_rates = FLEX
        cost = cost_usd(usage_from_response(response), actual_rates)
        if unconfirmed or cost > ceiling:
            raise RuntimeError("Charge could not be reconciled with the reservation")
        return super()._settle(day, key, response, actual_rates, unconfirmed, ceiling)


def _shape(path, body):
    if not isinstance(body, dict):
        raise ValueError
    if path == CHAT_PATH:
        if body.keys() - _CHAT_FIELDS or body.get("model") != CHAT:
            raise ValueError
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or len(messages) > 64:
            raise ValueError
        if any(
            not isinstance(message, dict) or message.keys() - {"role", "content", "name"}
            or message.get("role") not in ("system", "developer", "user", "assistant")
            or not isinstance(message.get("content"), str)
            or ("name" in message and not isinstance(message["name"], str))
            for message in messages
        ):
            raise ValueError
        if body.get("stream", False) is not False or type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
            raise ValueError
        if body.get("service_tier", "flex") != "flex":
            raise ValueError
        limits = [body[field] for field in ("max_completion_tokens", "max_tokens") if field in body]
        if len(limits) > 1 or (limits and (type(limits[0]) is not int or not 0 < limits[0] <= MAX_OUTPUT)):
            raise ValueError
        request = flex_request(body)
        request.pop("max_tokens", None)
        request.setdefault("reasoning_effort", "low")
        request["max_completion_tokens"] = limits[0] if limits else 4096
        return request, request.copy(), STANDARD
    if path != EMBEDDING_PATH or body.keys() - _EMBED_FIELDS or body.get("model") != EMBEDDING:
        raise ValueError
    values = body.get("input")
    values = [values] if isinstance(values, str) else values
    if not isinstance(values, list) or not values or len(values) > 64:
        raise ValueError
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError
    # Ledger input validation expects conversational lists. Give it every literal byte of
    # the embedding text via message rows, with zero output tokens.
    accounting = {
        "model": EMBEDDING, "max_completion_tokens": 0,
        "messages": [{"role": "user", "content": value} for value in values],
    }
    return body, accounting, EMBED


class Gateway:
    def __init__(self, ledger_path, chat, embedding, *, limit_usd=1.0, telemetry=None):
        self.ledger = PilotLedger(
            ledger_path, daily_limit_usd=limit_usd, run_limit_usd=limit_usd,
            max_request_bytes=MAX_BODY * 2, extra_input_tokens=512,
        )
        self.telemetry = telemetry
        self.active = threading.local()
        self.cancel = threading.Event()

        def send_chat(request):
            try:
                response = chat(request)
            except Exception as exc:
                info = classify(exc)
                if telemetry:
                    telemetry({"route": "chat_error", "request_id": self.active.nonce,
                               "requested_model": request["model"], "requested_tier": request["service_tier"],
                               "status": info.status, "kind": info.kind.value, "code": info.code})
                if info.status == 402:
                    raise FlexHTTPError(402, body={"error": {"code": "billing_hard_limit_reached"}}) from exc
                raise
            model = response.get("model")
            if telemetry:
                message_text = "\n".join(message["content"] for message in request["messages"])
                previous, current = _PREVIOUS.findall(message_text), _CURRENT.findall(message_text)
                telemetry({"route": "chat", "request_id": self.active.nonce,
                           "requested_model": request["model"], "requested_tier": request["service_tier"],
                           "model": model, "service_tier": response.get("service_tier"),
                           "usage": response.get("usage"), "extraction_sections": bool(current),
                           "previous_markers": sorted(set(_MARKERS.findall("\n".join(previous)))),
                           "current_markers": sorted(set(_MARKERS.findall("\n".join(current))))})
                self.active.wrong_model = model != CHAT
            return response

        self.chat = FlexClient(
            send_chat, require_tier="flex",
            policy=RetryPolicy(), cancel=self.cancel,
            on_event=lambda event: print(json.dumps({"event": event.kind, "attempt": event.attempt,
                                "wait_s": event.wait_s, "elapsed_s": round(event.elapsed_s, 2),
                                "label": event.label}), flush=True),
        )
        self.embedding = embedding
        self.lock = threading.Lock()

    def _halt(self, reason):
        self.cancel.set()
        self.ledger.halt(reason)

    def send(self, path, body, idempotency_key=None):
        try:
            request, accounting, rates = _shape(path, body)
        except ValueError:
            return error(400, "unsupported_request")
        if idempotency_key and len(idempotency_key) > 128:
            return error(400, "unsupported_request")
        # An explicit key refuses replay even after restart. Unkeyed calls are independent
        # observations, all separately budgeted. Uncertain outcomes halt the shared run.
        nonce = hashlib.sha256(idempotency_key.encode()).hexdigest() if idempotency_key else uuid.uuid4().hex
        accounting["gateway_nonce"] = nonce

        def upstream(_accounting):
            if path == CHAT_PATH:
                self.active.nonce = nonce
                self.active.wrong_model = False
                return self.chat.call(request)
            response = self.embedding(request)
            if self.telemetry:
                self.telemetry({"route": "embedding", "request_id": nonce, "requested_model": request["model"],
                                "model": response.get("model"), "usage": response.get("usage")})
            return response

        try:
            with self.lock:
                halted = self.ledger.summary()["halted"]
                if halted:
                    return error(429 if halted == "pilot_budget_exhausted" else 503, halted)
                if idempotency_key:
                    with self.ledger._locked() as data:
                        prior = data.get(_RUN, {}).get("idem:" + nonce)
                        if prior is not None:
                            return error(409, "duplicate_request")
                        data.setdefault(_RUN, {})["idem:" + nonce] = {"state": "idempotency"}
                        self.ledger._save(data)
            while True:
                halted = self.ledger.summary()["halted"]
                if halted:
                    return error(429 if halted == "pilot_budget_exhausted" else 503, halted)
                try:
                    response = self.ledger.send(accounting, upstream, rates)
                    break
                except Exception as exc:
                    info = classify(exc)
                    if self.telemetry and info.status == 429 and info.kind in (Kind.RATE_LIMIT, Kind.CAPACITY):
                        self.cancel.wait(15)
                        continue
                    raise
            if path == CHAT_PATH and self.active.wrong_model:
                self._halt("unexpected_chat_model")
                return error(502, "unexpected_chat_model")
            return 200, response
        except BudgetExceeded:
            self._halt("pilot_budget_exhausted")
            return error(429, "pilot_budget_exhausted")
        except Cancelled:
            return error(503, self.ledger.summary()["halted"] or "campaign_stopping")
        except AlreadyBilled:
            return error(409, "duplicate_request")
        except Exception as exc:
            return self._failure(exc)

    def _failure(self, exc):
        info = classify(exc)
        kind = info.kind
        if isinstance(exc, TierMismatch):
            status, code = 502, "unexpected_service_tier"
        elif kind in (Kind.AUTH, Kind.QUOTA) or info.status == 402:
            status, code = 503, "upstream_auth" if kind == Kind.AUTH else "upstream_quota"
        elif kind in (Kind.RATE_LIMIT, Kind.CAPACITY):
            return error(429, "flex_capacity" if kind == Kind.CAPACITY else "upstream_rate_limit")
        elif kind == Kind.BAD_REQUEST:
            return error(400, "upstream_rejected_request")
        else:
            status, code = 502, "upstream_outcome_unconfirmed"
        try:
            self._halt(code)
        except Exception:
            # An unreconciled in-flight reservation also prevents a later dispatch.
            return error(503, "ledger_unavailable")
        return error(status, code)


def error(status, code):
    return status, {"error": {"message": code, "type": code, "code": code}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, status, value):
        body = json.dumps(value, ensure_ascii=True, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path == "/stats":
            try:
                self._reply(200, self.server.gateway.ledger.summary())
            except Exception:
                self._reply(*error(503, "ledger_unavailable"))
        elif self.path == "/v1/models":
            self._reply(200, {"object": "list", "data": [
                {"id": model, "object": "model", "created": 0, "owned_by": "openai"}
                for model in (CHAT, EMBEDDING)
            ]})
        else:
            self._reply(*error(404, "unknown_route"))

    def do_POST(self):
        if self.path not in (CHAT_PATH, EMBEDDING_PATH):
            self._reply(*error(404, "unknown_route"))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                self._reply(*error(413, "request_size_limit"))
                return
            body = json.loads(self.rfile.read(length), parse_constant=_invalid_constant)
        except (ValueError, UnicodeError, RecursionError):
            self._reply(*error(400, "invalid_json"))
            return
        done = threading.Event()
        # Keep the local SDK connection readable while Flex owns its retry timer.
        # The provider sees exactly one Flex workflow irrespective of this heartbeat.
        def heartbeat():
            while not done.wait(10):
                try:
                    self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                    self.wfile.flush()
                except OSError:
                    return
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            result = self.server.gateway.send(self.path, body, self.headers.get("Idempotency-Key"))
        finally:
            done.set()
            thread.join()
        self._reply(*result)


def _invalid_constant(_value):
    raise ValueError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--limit-usd", type=float, default=1.0)
    parser.add_argument("--telemetry", type=argparse.FileType("a", encoding="utf-8"))
    args = parser.parse_args()
    if not 0 < args.limit_usd <= 1.75:
        parser.error("Invalid campaign limit")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        parser.exit(2, "OPENAI_API_KEY is required\n")

    import httpx
    from openai import OpenAI

    telemetry_lock = threading.Lock()

    def telemetry(row):
        with telemetry_lock:
            print(json.dumps(row), file=args.telemetry, flush=True)

    with OpenAI(
        api_key=key, base_url="https://api.openai.com/v1", max_retries=0, timeout=180,
        http_client=httpx.Client(trust_env=False, follow_redirects=False),
    ) as client, ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.gateway = Gateway(
            args.ledger, openai_chat_sender(client),
            lambda request: client.embeddings.create(**request).model_dump(mode="json"),
            limit_usd=args.limit_usd, telemetry=telemetry if args.telemetry else None,
        )
        print(f"Luna Flex gateway listening on {server.server_address[1]}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
