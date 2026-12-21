"""HTTP API helpers for communicating with the archolith proxy and upstream."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time

import httpx
from dotenv import load_dotenv

from archolith_bench.core.ratelimit import Kind, classify

load_dotenv()

_proxy_port = os.getenv("PROXY_PORT", "9800")
PROXY_URL = os.getenv("PROXY_URL", f"http://localhost:{_proxy_port}/v1")
DIRECT_URL = os.getenv("UPSTREAM_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.getenv("UPSTREAM_API_KEY", "")
MODEL = os.getenv("BENCHMARK_MODEL", "gpt-6-luna")

# OpenAI reasoning models reject max_tokens and any non-default temperature, and count their
# reasoning tokens inside max_completion_tokens -- so they get a far larger ceiling (billing is
# on actual tokens). Menhir measured a Luna sample truncating at 2048 with 1969 reasoning tokens.
_REASONING_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")
REASONING_MAX_COMPLETION_TOKENS = 16384
# Opt-in service tier (e.g. "flex"), sent only to reasoning models on the OpenAI endpoint.
SERVICE_TIER_ENV = "BENCHMARK_SERVICE_TIER"
FLEX_TIMEOUT_S = 900
FLEX_CAPACITY_RETRIES = 8


class ChatCallFailed(RuntimeError):
    """A chat call produced no usable completion (raised only when ``strict``)."""


def is_reasoning_model(model: str | None) -> bool:
    return (model or "").strip().lower().startswith(_REASONING_PREFIXES)


def build_chat_body(model: str, messages: list[dict], base_url: str) -> tuple[dict, float]:
    """Request body and per-request timeout for ``model`` at ``base_url``."""
    body: dict = {"model": model, "messages": messages}
    timeout = 300.0
    if is_reasoning_model(model):
        body["max_completion_tokens"] = REASONING_MAX_COMPLETION_TOKENS
        tier = os.getenv(SERVICE_TIER_ENV, "").strip().lower()
        if tier and "api.openai.com" in (base_url or "").lower():
            body["service_tier"] = tier
            if tier == "flex":
                timeout = float(FLEX_TIMEOUT_S)
    else:
        body["max_tokens"] = 2048
        body["temperature"] = 0.3
    return body, timeout


def openai_chat_kwargs(
    model: str,
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    base_url: str | None = None,
    default_tier: str = "flex",
) -> dict:
    """Model-dependent kwargs for an OpenAI SDK ``chat.completions.create`` call.

    For analysis tools (not latency measurements), so the tier defaults to ``flex``;
    ``BENCHMARK_SERVICE_TIER`` overrides it, and an empty value sends none. A reasoning model
    gets no temperature (it rejects one) and ``max_completion_tokens`` of at least
    ``REASONING_MAX_COMPLETION_TOKENS``, since reasoning is counted inside that ceiling.
    ``base_url=None`` means the SDK default, api.openai.com.
    """
    kwargs: dict = {}
    if is_reasoning_model(model):
        if max_tokens is not None:
            kwargs["max_completion_tokens"] = max(int(max_tokens), REASONING_MAX_COMPLETION_TOKENS)
        tier = os.getenv(SERVICE_TIER_ENV, default_tier).strip().lower()
        if tier and (base_url is None or "api.openai.com" in str(base_url).lower()):
            kwargs["service_tier"] = tier
            if tier == "flex":
                kwargs["timeout"] = float(FLEX_TIMEOUT_S)
    else:
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature
    return kwargs


def is_flex_capacity_error(exc: BaseException) -> bool:
    """True for a 429 meaning Flex has no capacity right now (retry later), not a rate limit.

    Accepts an OpenAI SDK error (``status_code``/``body``) or an ``httpx.HTTPStatusError``
    (``response``), whose message omits the body.
    """
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    if status != 429:
        return False
    try:
        response_text = getattr(response, "text", "") or ""
    except Exception:  # noqa: BLE001 - an unread streamed body has no text
        response_text = ""
    text = f"{exc} {getattr(exc, 'body', '')} {getattr(exc, 'code', '')} {response_text}"
    return classify(status, text) is Kind.CAPACITY


def call_with_flex_retry(fn, *, retries: int = FLEX_CAPACITY_RETRIES, sleep=None):  # noqa: ANN001, ANN201
    """Call ``fn()``, waiting out Flex capacity 429s; every other error is raised unchanged."""
    sleep = sleep or time.sleep
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if not is_flex_capacity_error(exc) or attempt >= retries:
                raise
            wait = min(300, 15 * 2 ** attempt)
            attempt += 1
            print(f"  [429] Flex capacity unavailable, waiting {wait}s ({attempt}/{retries})...")
            sleep(wait)


async def acall_with_flex_retry(fn, *, retries: int = FLEX_CAPACITY_RETRIES, sleep=None):  # noqa: ANN001, ANN201
    """Async ``call_with_flex_retry``: ``fn()`` returns an awaitable."""
    import asyncio

    sleep = sleep or asyncio.sleep
    attempt = 0
    while True:
        try:
            return await fn()
        except Exception as exc:
            if not is_flex_capacity_error(exc) or attempt >= retries:
                raise
            wait = min(300, 15 * 2 ** attempt)
            attempt += 1
            print(f"  [429] Flex capacity unavailable, waiting {wait}s ({attempt}/{retries})...")
            await sleep(wait)

_RESPONSE_TOOL_CALLS_KEY = "_response_tool_calls"
_RESPONSE_FINISH_REASON_KEY = "_response_finish_reason"
_RESPONSE_ID_KEY = "_response_id"
_RESPONSE_MODEL_KEY = "_response_model"
_RESPONSE_SYSTEM_FINGERPRINT_KEY = "_response_system_fingerprint"
_TEXT_TOOL_CALL_RE = re.compile(r"<(?:｜｜DSML｜｜)?tool_calls?>", re.IGNORECASE)


def response_tool_calls(usage: dict) -> list[dict]:
    """Return structured tool calls captured from a chat completion."""
    calls = usage.get(_RESPONSE_TOOL_CALLS_KEY, []) if usage else []
    return calls if isinstance(calls, list) else []


def response_finish_reason(usage: dict) -> str | None:
    """Return the provider finish reason captured alongside usage telemetry."""
    value = usage.get(_RESPONSE_FINISH_REASON_KEY) if usage else None
    return str(value) if value is not None else None


def response_provider_metadata(usage: dict) -> dict:
    """Return non-content provider identifiers useful for cache diagnostics."""
    return {
        "response_id": usage.get(_RESPONSE_ID_KEY, ""),
        "response_model": usage.get(_RESPONSE_MODEL_KEY, ""),
        "system_fingerprint": usage.get(_RESPONSE_SYSTEM_FINGERPRINT_KEY, ""),
    }


def response_has_tool_calls(text: str, usage: dict) -> bool:
    """Detect structured or provider-rendered tool-call responses."""
    return bool(response_tool_calls(usage) or _TEXT_TOOL_CALL_RE.search(text or ""))


def render_response(text: str, usage: dict) -> str:
    """Render content plus structured tool calls for evidence and safe history replay."""
    calls = response_tool_calls(usage)
    if not calls:
        return text
    rendered_calls = json.dumps(calls, ensure_ascii=False, sort_keys=True)
    if text.strip():
        return f"{text.rstrip()}\n\n[tool_calls]\n{rendered_calls}"
    return f"[tool_calls]\n{rendered_calls}"


def send_chat(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    messages: list[dict],
    model: str,
    max_retries: int = 5,
    session_id: str | None = None,
    session_config: dict | None = None,
    strict: bool = False,
    probe: bool = False,
    cache_drift_guard: bool = False,
) -> tuple[str, float, dict]:
    """Send a chat completion request. Returns (response_text, latency_ms, usage_dict).

    Retries on 429 (rate limit) with exponential backoff. A Flex capacity 429
    (``resource_unavailable``) gets its own longer budget; ``insufficient_quota`` is never
    retried.

    By default a failure comes back as a bracketed error string in place of the text. With
    ``strict=True`` it raises ``ChatCallFailed`` instead, so a caller that scores the text
    cannot grade an error message (or an empty, length-truncated reasoning reply) as an answer.

    When session_id is provided it is sent as the X-Session-ID header so the proxy
    pins this conversation to a known session id (which the trace query then reads
    directly, instead of guessing sessions[0]).

    When session_config is provided it is sent as the X-Session-Config header (JSON
    object) so the proxy scopes those config overrides to this session only, without
    mutating global config. The proxy merges + persists it on the session, so it is
    safe (idempotent) to send on every turn.

    When ``probe`` is True the request carries X-Bench-Probe: 1 — a READ-ONLY
    probe. The proxy serves it from existing context but skips fact extraction
    and ride-invalidation marking for that response, so probing cannot
    contaminate the recall it is measuring.

    When ``cache_drift_guard`` is True the append-epoch proxy must reject a
    drifted provider-bound prefix before making the upstream call.
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if session_id:
        headers["X-Session-ID"] = session_id
    if session_config:
        headers["X-Session-Config"] = json.dumps(session_config)
    if probe:
        headers["X-Bench-Probe"] = "1"
    if cache_drift_guard:
        headers["X-Bench-Cache-Drift-Guard"] = "1"
    body, timeout = build_chat_body(model, messages, base_url)
    # deepseek-v4-flash "thinks" by default (~2.3x latency, ~3x output tokens). The
    # benchmark answers do not need chain-of-thought, so disable it for deepseek
    # targets. This is the ONLY accepted disable form for the DeepSeek API
    # (boolean / enable_thinking / reasoning_effort are rejected or ignored).
    if "deepseek" in (base_url or "").lower() or "deepseek" in (model or "").lower():
        body["thinking"] = {"type": "disabled"}

    def _fail(message: str) -> tuple[str, float, dict]:
        latency_ms = (time.monotonic() - total_start) * 1000
        if strict:
            raise ChatCallFailed(f"{model}: {message}")
        return message, latency_ms, {}

    total_start = time.monotonic()
    resp, error = _post_chat_with_retries(client, url, body, headers, timeout, total_start, max_retries)
    if resp is None:
        return _fail(error)

    latency_ms = (time.monotonic() - total_start) * 1000

    if resp.status_code != 200:
        return _fail(f"[ERROR {resp.status_code}]: {resp.text[:300]}")

    data = resp.json()
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = message.get("content", "") or ""
    usage = dict(data.get("usage") or {})
    usage[_RESPONSE_TOOL_CALLS_KEY] = message.get("tool_calls") or []
    usage[_RESPONSE_FINISH_REASON_KEY] = choice.get("finish_reason")
    usage[_RESPONSE_ID_KEY] = data.get("id") or ""
    usage[_RESPONSE_MODEL_KEY] = data.get("model") or ""
    usage[_RESPONSE_SYSTEM_FINGERPRINT_KEY] = data.get("system_fingerprint") or ""
    if strict and not text.strip():
        # A reasoning model that spends its whole budget thinking returns empty content with
        # finish_reason "length"; scoring that as an answer is a silent wrong grade.
        raise ChatCallFailed(f"{model}: empty completion (finish_reason={choice.get('finish_reason')!r})")
    return text, latency_ms, usage


def _post_chat_with_retries(
    client: httpx.Client,
    url: str,
    body: dict,
    headers: dict,
    timeout: float,
    total_start: float,
    max_retries: int = 5,
) -> tuple[httpx.Response | None, str]:
    """POST one chat request with send_chat's retry policy.

    Returns ``(response, "")`` -- possibly a non-200 that the caller reports -- or
    ``(None, message)`` on a timeout or transport error. ``insufficient_quota`` is never retried.
    """
    attempt = 0
    capacity_attempt = 0
    while True:
        try:
            resp = client.post(url, json=body, headers=headers, timeout=timeout)
        except httpx.TimeoutException:
            return None, f"[TIMEOUT after {(time.monotonic() - total_start):.0f}s]"
        except httpx.HTTPError as e:
            return None, f"[HTTP ERROR]: {e}"

        if resp.status_code == 429:
            kind = classify(429, resp.text or "")
            if kind in (Kind.QUOTA, Kind.BILLING):
                break
            if kind is Kind.CAPACITY:
                if capacity_attempt >= FLEX_CAPACITY_RETRIES:
                    break
                wait = min(300, 15 * 2 ** capacity_attempt)
                capacity_attempt += 1
                print(f"  [429] Flex capacity unavailable, waiting {wait}s "
                      f"({capacity_attempt}/{FLEX_CAPACITY_RETRIES})...")
                time.sleep(wait)
                continue
            if attempt < max_retries:
                retry_after = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
                if retry_after:
                    try:
                        wait = int(retry_after)
                    except ValueError:
                        wait = 2 ** attempt * 10
                else:
                    wait = 2 ** attempt * 10
                wait = min(wait, 300)
                print(f"  [429] Rate limited, waiting {wait}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait)
                attempt += 1
                continue

        break

    return resp, ""


def send_chat_with_tools(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    messages: list[dict],
    model: str,
    *,
    tools: list[dict],
    run_tool,  # noqa: ANN001 - (name: str, arguments: dict) -> str
    max_rounds: int = 4,
    strict: bool = True,
    max_retries: int = 5,
) -> tuple[str, float, dict, list[dict]]:
    """Chat with function tools: run each tool call through ``run_tool`` and ask again.

    Makes at most ``max_rounds`` model calls. The last one is sent with ``tool_choice="none"``,
    so the model has to answer. Each call uses send_chat's retry policy.

    Returns (text, latency_ms, usage summed over rounds, tool-call log). On failure it raises
    ``ChatCallFailed`` when ``strict``; otherwise the error string comes back as the text.
    Errors from ``run_tool`` propagate, so a broken memory backend is never graded.
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    convo = list(messages)
    body_base, timeout = build_chat_body(model, convo, base_url)
    if "deepseek" in (base_url or "").lower() or "deepseek" in (model or "").lower():
        body_base["thinking"] = {"type": "disabled"}
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "tool_rounds": 0}
    calls: list[dict] = []
    total_start = time.monotonic()

    def _fail(message: str) -> tuple[str, float, dict, list[dict]]:
        if strict:
            raise ChatCallFailed(f"{model}: {message}")
        return message, (time.monotonic() - total_start) * 1000, usage, calls

    for round_idx in range(max_rounds):
        body = dict(body_base, messages=convo, tools=tools)
        if round_idx == max_rounds - 1:
            body["tool_choice"] = "none"
        resp, error = _post_chat_with_retries(client, url, body, headers, timeout, total_start, max_retries)
        if resp is None:
            return _fail(error)
        if resp.status_code != 200:
            return _fail(f"[ERROR {resp.status_code}]: {resp.text[:300]}")
        data = resp.json()
        round_usage = data.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[key] += int(round_usage.get(key) or 0)
        usage["tool_rounds"] = round_idx + 1
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            text = message.get("content") or ""
            if strict and not text.strip():
                raise ChatCallFailed(
                    f"{model}: empty completion (finish_reason={choice.get('finish_reason')!r})"
                )
            return text, (time.monotonic() - total_start) * 1000, usage, calls
        convo.append({"role": "assistant", "content": message.get("content"), "tool_calls": tool_calls})
        for call in tool_calls:
            function = call.get("function") or {}
            result = _run_tool_call(function.get("name"), function.get("arguments"), run_tool, calls)
            convo.append({"role": "tool", "tool_call_id": str(call.get("id") or ""), "content": result})
    return _fail(f"still calling tools after {max_rounds} rounds")


def _run_tool_call(name, raw_args, run_tool, calls: list[dict]) -> str:  # noqa: ANN001
    """Parse one tool call's JSON arguments, run it, log it, and return the result string.

    Arguments that are not a JSON object go back to the model as an error without running the tool.
    """
    name = str(name or "")
    raw_args = raw_args or "{}"
    try:
        arguments = json.loads(raw_args)
    except (TypeError, ValueError):
        arguments = None
    if isinstance(arguments, dict):
        result = run_tool(name, arguments)
    else:
        result = json.dumps({"error": "arguments must be a JSON object"})
    calls.append({"name": name, "arguments": arguments if isinstance(arguments, dict) else raw_args,
                  "result": result})
    return result


def _responses_tool(tool: dict) -> dict:
    """A chat-completions function tool in the Responses API's flat shape.

    ``strict`` is pinned False unless the tool sets it: chat completions default to non-strict,
    and a strict schema must list every property as required, which optional tool args do not.
    """
    function = tool.get("function")
    if tool.get("type") == "function" and isinstance(function, dict):
        return {"type": "function", "strict": False, **function}
    return tool


def send_responses_with_tools(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    messages: list[dict],
    model: str,
    *,
    tools: list[dict],
    run_tool,  # noqa: ANN001 - (name: str, arguments: dict) -> str
    max_rounds: int = 4,
    strict: bool = True,
    max_retries: int = 5,
) -> tuple[str, float, dict, list[dict]]:
    """send_chat_with_tools over /v1/responses.

    OpenAI reasoning models (gpt-6-luna) reject function tools on /v1/chat/completions unless
    reasoning is turned off; /v1/responses keeps their default reasoning, so a tool arm stays
    comparable with arms answered by send_chat. Same contract and return value as
    send_chat_with_tools. Every output item, reasoning included, is passed back with the tool
    results, as the API requires.
    """
    url = f"{base_url.rstrip('/')}/responses"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    chat_body, timeout = build_chat_body(model, messages, base_url)
    body_base: dict = {"model": model, "tools": [_responses_tool(tool) for tool in tools]}
    if "max_completion_tokens" in chat_body:
        body_base["max_output_tokens"] = chat_body["max_completion_tokens"]
    elif "max_tokens" in chat_body:
        body_base["max_output_tokens"] = chat_body["max_tokens"]
    for key in ("service_tier", "temperature"):
        if key in chat_body:
            body_base[key] = chat_body[key]
    input_items: list[dict] = list(messages)
    usage: dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "tool_rounds": 0}
    calls: list[dict] = []
    total_start = time.monotonic()

    def _fail(message: str) -> tuple[str, float, dict, list[dict]]:
        if strict:
            raise ChatCallFailed(f"{model}: {message}")
        return message, (time.monotonic() - total_start) * 1000, usage, calls

    for round_idx in range(max_rounds):
        body = dict(body_base, input=input_items)
        if round_idx == max_rounds - 1:
            body["tool_choice"] = "none"
        resp, error = _post_chat_with_retries(client, url, body, headers, timeout, total_start, max_retries)
        if resp is None:
            return _fail(error)
        if resp.status_code != 200:
            return _fail(f"[ERROR {resp.status_code}]: {resp.text[:300]}")
        data = resp.json()
        round_usage = data.get("usage") or {}
        usage["prompt_tokens"] += int(round_usage.get("input_tokens") or 0)
        usage["completion_tokens"] += int(round_usage.get("output_tokens") or 0)
        usage["total_tokens"] += int(round_usage.get("total_tokens") or 0)
        usage["tool_rounds"] = round_idx + 1
        output = [item for item in data.get("output") or [] if isinstance(item, dict)]
        status_detail = (
            f"status={data.get('status')!r}, incomplete={data.get('incomplete_details')!r}, "
            f"error={data.get('error')!r}"
        )
        # Checked before the tool branch: a truncated reply or function call is not graded or run.
        if strict and data.get("status") not in (None, "completed"):
            raise ChatCallFailed(f"{model}: response not completed ({status_detail})")
        function_calls = [item for item in output if item.get("type") == "function_call"]
        if not function_calls:
            text = "".join(
                str(part.get("text") or "")
                for item in output if item.get("type") == "message"
                for part in item.get("content") or []
                if isinstance(part, dict) and part.get("type") == "output_text"
            )
            if strict and not text.strip():
                raise ChatCallFailed(f"{model}: empty response ({status_detail})")
            return text, (time.monotonic() - total_start) * 1000, usage, calls
        input_items = input_items + output
        for call in function_calls:
            result = _run_tool_call(call.get("name"), call.get("arguments"), run_tool, calls)
            input_items.append(
                {"type": "function_call_output", "call_id": str(call.get("call_id") or ""), "output": result}
            )
    return _fail(f"still calling tools after {max_rounds} rounds")


def send_with_tools(client, base_url, api_key, messages, model, **kwargs):  # noqa: ANN001, ANN003, ANN201
    """The tool loop for ``model``: Responses for OpenAI reasoning models, chat completions otherwise."""
    if is_reasoning_model(model) and "api.openai.com" in (base_url or "").lower():
        return send_responses_with_tools(client, base_url, api_key, messages, model, **kwargs)
    return send_chat_with_tools(client, base_url, api_key, messages, model, **kwargs)


def _proxy_base(proxy_url: str) -> str:
    return proxy_url.rstrip("/").removesuffix("/v1")


def _admin_headers() -> dict[str, str]:
    """Credentials for the proxy's admin and trace routes (PROXY_ADMIN_TOKEN = the proxy's ADMIN_TOKEN)."""
    token = os.getenv("PROXY_ADMIN_TOKEN", "").strip()
    return {"X-Admin-Token": token} if token else {}


def get_proxy_trace(client: httpx.Client, proxy_url: str, session_id: str | None = None) -> dict:
    base = _proxy_base(proxy_url)
    # A session_id is REQUIRED. The old sessions[0] fallback read whatever session
    # happened to be first in the proxy's store (often a stale/unrelated run), which
    # silently reported the wrong session's assembly_mode/savings. Fail loudly instead.
    if not session_id:
        return {"error": "get_proxy_trace requires an explicit session_id (no sessions[0] fallback)"}
    try:
        resp2 = client.get(f"{base}/trace/sessions/{session_id}", headers=_admin_headers(), timeout=10)
        if resp2.status_code != 200:
            return {"error": f"trace session detail {resp2.status_code}"}
        return resp2.json()
    except Exception as e:
        return {"error": str(e)}


def set_proxy_budget(
    client: httpx.Client, proxy_url: str, budget: int, persist: bool = False
) -> bool:
    """Set the proxy context token budget. Returns True if successful.

    Applies ephemerally by default so a benchmark run does not mutate the proxy's
    persisted config_overrides.json.
    """
    base = _proxy_base(proxy_url)
    try:
        resp = client.post(
            f"{base}/admin/config",
            params={"persist": str(persist).lower()},
            json={"context_token_budget": budget},
            headers=_admin_headers(),
            timeout=5,
        )
        return resp.status_code == 200
    except Exception:
        return False


def apply_arm_config(
    client: httpx.Client, proxy_url: str, config_overrides: dict, persist: bool = False
) -> bool:
    """Apply experiment-arm config overrides to the proxy. Returns True if successful.

    Applies ephemerally by default (persist=False): the proxy holds the override
    in memory for its current process but does NOT write config_overrides.json, so a
    benchmark run never mutates the proxy's persisted config. (Older proxies that do
    not support ?persist ignore the query param and persist as before.)
    """
    base = _proxy_base(proxy_url)
    try:
        resp = client.post(
            f"{base}/admin/config",
            params={"persist": str(persist).lower()},
            json=config_overrides,
            headers=_admin_headers(),
            timeout=5,
        )
        if resp.status_code == 200:
            result = resp.json()
            if result.get("rejected"):
                print(f"  WARNING: rejected overrides: {result['rejected']}")
            else:
                _mode = "persisted" if result.get("persisted", True) else "ephemeral"
                print(f"  Config overrides applied ({_mode}): {result.get('updated', {})}")
            return True
        print(f"  WARNING: Failed to apply config overrides: {resp.status_code}")
        return False
    except Exception as e:
        print(f"  WARNING: Failed to apply config overrides: {e}")
        return False


def snapshot_proxy_config(client: httpx.Client, proxy_url: str) -> dict:
    """Capture the proxy runtime config for experiment recording."""
    base = _proxy_base(proxy_url)
    try:
        resp = client.get(f"{base}/admin/config", headers=_admin_headers(), timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {}


class ArmPreflightError(RuntimeError):
    """Raised when an arm's required ambient treatment is not active on the proxy."""


def verify_arm_treatment(
    client: httpx.Client,
    proxy_url: str,
    arm_name: str,
    arm_def: dict,
    effective_config: dict | None = None,
) -> None:
    """Preflight: abort BEFORE any paid calls if the arm's treatment is not active.

    Session-config denylisted settings (e.g. ``filter_enabled``) cannot be enabled
    via X-Session-Config, so proxy-backed arms that require them depend on the
    proxy process environment. Reads the EFFECTIVE config via GET /admin/config
    and raises :class:`ArmPreflightError` on mismatch so a run never pays for the
    wrong treatment.

    ``effective_config`` may carry an already-fetched config snapshot (avoids a
    duplicate request); when omitted the config is fetched here.

    Arms without a proxy-backed ``filter_enabled`` requirement (direct,
    filter_only — which bypasses the proxy entirely) are skipped.
    """
    if arm_def.get("unsupported"):
        raise ArmPreflightError(f"[{arm_name}] cannot run: {arm_def['unsupported']}. No paid calls were made.")
    required = arm_def.get("filter_enabled")
    if required is None or not arm_def.get("proxy_enabled"):
        return
    effective = effective_config if effective_config is not None else snapshot_proxy_config(client, proxy_url)
    if not effective:
        raise ArmPreflightError(
            f"[{arm_name}] preflight failed: could not read {proxy_url}/admin/config; "
            "cannot verify the arm's treatment. If the proxy sets ADMIN_TOKEN, set "
            "PROXY_ADMIN_TOKEN to the same value. Aborting before any paid calls."
        )
    actual = effective.get("filter_enabled")
    if actual != required:
        raise ArmPreflightError(
            f"[{arm_name}] preflight failed: treatment requires filter_enabled="
            f"{required} but the proxy reports filter_enabled={actual!r}. "
            f"Set FILTER_ENABLED={'true' if required else 'false'} in the proxy "
            "environment, restart the proxy, and re-run. No paid calls were made."
        )


def verify_arms_runnable(proxy_url: str, arms: dict[str, dict]) -> None:
    """Check every arm of a run against the proxy before the first paid call.

    A filter-off arm passes on a filter-on proxy because ``filter_setting_for_arm`` switches the
    filter off for it. The reverse aborts: only a proxy *started* with FILTER_ENABLED=true has
    proved the filter package is installed, so switching it on later could silently do nothing.
    """
    proxied = {name: arm for name, arm in arms.items() if arm.get("proxy_enabled")}
    if not proxied:
        return
    with httpx.Client() as client:
        effective = snapshot_proxy_config(client, proxy_url)
        for name, arm in proxied.items():
            if effective and arm.get("filter_enabled") is False:
                effective_for_arm = {**effective, "filter_enabled": False}
            else:
                effective_for_arm = effective
            verify_arm_treatment(client, proxy_url, name, arm, effective_config=effective_for_arm)


@contextlib.contextmanager
def filter_setting_for_arm(proxy_url: str, arm_def: dict):
    """Switch the proxy's filter off while a filter-off proxy arm runs, then back on.

    ``filter_enabled`` is refused in X-Session-Config, so this changes the whole proxy (in memory
    only): do not run another benchmark against the same proxy at the same time.
    """
    if not arm_def.get("proxy_enabled") or arm_def.get("filter_enabled") is not False:
        yield
        return
    with httpx.Client() as client:
        switched = snapshot_proxy_config(client, proxy_url).get("filter_enabled") is True
        if switched:
            print("  Proxy filter switched off for this arm (in memory, for the whole proxy)")
            apply_arm_config(client, proxy_url, {"filter_enabled": False})
        try:
            yield
        finally:
            if switched and not apply_arm_config(client, proxy_url, {"filter_enabled": True}):
                print("  WARNING: could not switch the proxy filter back on; restart the proxy before the next run")


def check_proxy_health(proxy_url: str) -> dict | None:
    """Check proxy health. Returns health dict on success, None on failure."""
    base = _proxy_base(proxy_url)
    try:
        with httpx.Client() as client:
            resp = client.get(f"{base}/health", timeout=5)
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        pass
    return None
