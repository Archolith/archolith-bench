"""HTTP API helpers for communicating with the archolith proxy and upstream."""

from __future__ import annotations

import json
import os
import re
import time

import httpx
from dotenv import load_dotenv

load_dotenv()

_proxy_port = os.getenv("PROXY_PORT", "9800")
PROXY_URL = os.getenv("PROXY_URL", f"http://localhost:{_proxy_port}/v1")
DIRECT_URL = os.getenv("UPSTREAM_BASE_URL", "https://api.openai.com/v1")
API_KEY = os.getenv("UPSTREAM_API_KEY", "")
MODEL = os.getenv("BENCHMARK_MODEL", "gpt-4o-mini")
_MAX_OUTPUT_TOKENS_RAW = os.getenv("BENCHMARK_MAX_OUTPUT_TOKENS", "2048").strip().lower()

_RESPONSE_TOOL_CALLS_KEY = "_response_tool_calls"
_RESPONSE_FINISH_REASON_KEY = "_response_finish_reason"
_RESPONSE_ID_KEY = "_response_id"
_RESPONSE_MODEL_KEY = "_response_model"
_RESPONSE_SYSTEM_FINGERPRINT_KEY = "_response_system_fingerprint"
_RESPONSE_ERROR_KEY = "_response_error"
_TEXT_TOOL_CALL_RE = re.compile(r"<(?:｜｜DSML｜｜)?tool_calls?>", re.IGNORECASE)


def benchmark_max_output_tokens() -> int | None:
    """Return the configured response cap, or None when explicitly disabled."""
    if _MAX_OUTPUT_TOKENS_RAW in {"", "0", "none", "off", "unlimited"}:
        return None
    try:
        value = int(_MAX_OUTPUT_TOKENS_RAW)
    except ValueError as exc:
        raise ValueError(
            "BENCHMARK_MAX_OUTPUT_TOKENS must be a positive integer or off"
        ) from exc
    if value <= 0:
        raise ValueError(
            "BENCHMARK_MAX_OUTPUT_TOKENS must be a positive integer or off"
        )
    return value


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


def response_failure_reason(text: str, usage: dict) -> str | None:
    """Return why a no-tools benchmark completion is not safe to retain.

    Benchmark calls explicitly send ``tools: []``. Transport/provider errors,
    empty answers, unexpected tool calls, and truncated completions must not be
    replayed into later turns as if they were valid assistant history.
    """
    recorded_error = usage.get(_RESPONSE_ERROR_KEY) if usage else None
    if recorded_error:
        return str(recorded_error)
    if (text or "").startswith(("[TIMEOUT", "[HTTP ERROR]", "[ERROR ", "[INVALID RESPONSE]")):
        return "provider_or_transport_error"
    if response_has_tool_calls(text, usage):
        return "unexpected_tool_call_with_empty_tool_set"
    if not (text or "").strip():
        return "empty_response"
    finish_reason = response_finish_reason(usage)
    if finish_reason == "length":
        return "truncated_response"
    if finish_reason and finish_reason != "stop":
        return f"unexpected_finish_reason:{finish_reason}"
    return None


def _error_usage(reason: str) -> dict:
    return {_RESPONSE_ERROR_KEY: reason}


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
    probe: bool = False,
    cache_drift_guard: bool = False,
    quality_candidate: bool = False,
) -> tuple[str, float, dict]:
    """Send a chat completion request. Returns (response_text, latency_ms, usage_dict).

    Retries on 429 (rate limit) with exponential backoff.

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

    When ``quality_candidate`` is True the proxy exercises its normal prompt
    and epoch path but does not promote this response into durable extraction
    state. The benchmark decides whether to retain it after local checks.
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
    if quality_candidate:
        headers["X-Bench-Quality-Candidate"] = "1"
    body = {
        "model": model,
        "messages": messages,
        # Benchmark turns never expose callable tools. Keep that contract
        # explicit on the wire instead of relying on an omitted field.
        "tools": [],
        "temperature": 0.3,
    }
    max_output_tokens = benchmark_max_output_tokens()
    if max_output_tokens is not None:
        body["max_tokens"] = max_output_tokens
    # deepseek-v4-flash "thinks" by default (~2.3x latency, ~3x output tokens). The
    # benchmark answers do not need chain-of-thought, so disable it for deepseek
    # targets. This is the ONLY accepted disable form for the DeepSeek API
    # (boolean / enable_thinking / reasoning_effort are rejected or ignored).
    if "deepseek" in (base_url or "").lower() or "deepseek" in (model or "").lower():
        body["thinking"] = {"type": "disabled"}

    total_start = time.monotonic()
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, json=body, headers=headers, timeout=300)
        except httpx.TimeoutException:
            latency_ms = (time.monotonic() - total_start) * 1000
            reason = f"timeout_after_{latency_ms/1000:.0f}s"
            return f"[TIMEOUT after {latency_ms/1000:.0f}s]", latency_ms, _error_usage(reason)
        except httpx.HTTPError as e:
            latency_ms = (time.monotonic() - total_start) * 1000
            reason = f"http_transport_error:{type(e).__name__}"
            return f"[HTTP ERROR]: {e}", latency_ms, _error_usage(reason)

        if resp.status_code == 429 and attempt < max_retries:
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
            continue

        break

    latency_ms = (time.monotonic() - total_start) * 1000

    if resp.status_code != 200:
        reason = f"http_status_{resp.status_code}"
        return (
            f"[ERROR {resp.status_code}]: {resp.text[:300]}",
            latency_ms,
            _error_usage(reason),
        )

    try:
        data = resp.json()
    except ValueError:
        return "[INVALID RESPONSE]: non-JSON body", latency_ms, _error_usage("invalid_json_response")
    if not isinstance(data, dict):
        return "[INVALID RESPONSE]: invalid payload", latency_ms, _error_usage("invalid_response_payload")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return "[INVALID RESPONSE]: missing choice", latency_ms, _error_usage("missing_response_choice")
    choice = choices[0]
    message = choice.get("message", {})
    if not isinstance(message, dict):
        return "[INVALID RESPONSE]: missing message", latency_ms, _error_usage("missing_response_message")
    text = message.get("content", "") or ""
    usage = dict(data.get("usage") or {})
    usage[_RESPONSE_TOOL_CALLS_KEY] = message.get("tool_calls") or []
    usage[_RESPONSE_FINISH_REASON_KEY] = choice.get("finish_reason")
    usage[_RESPONSE_ID_KEY] = data.get("id") or ""
    usage[_RESPONSE_MODEL_KEY] = data.get("model") or ""
    usage[_RESPONSE_SYSTEM_FINGERPRINT_KEY] = data.get("system_fingerprint") or ""
    return text, latency_ms, usage


def _proxy_base(proxy_url: str) -> str:
    return proxy_url.rstrip("/").removesuffix("/v1")


def get_proxy_trace(client: httpx.Client, proxy_url: str, session_id: str | None = None) -> dict:
    base = _proxy_base(proxy_url)
    # A session_id is REQUIRED. The old sessions[0] fallback read whatever session
    # happened to be first in the proxy's store (often a stale/unrelated run), which
    # silently reported the wrong session's assembly_mode/savings. Fail loudly instead.
    if not session_id:
        return {"error": "get_proxy_trace requires an explicit session_id (no sessions[0] fallback)"}
    try:
        resp2 = client.get(f"{base}/trace/sessions/{session_id}", timeout=10)
        if resp2.status_code != 200:
            return {"error": f"trace session detail {resp2.status_code}"}
        return resp2.json()
    except Exception as e:
        return {"error": str(e)}


def accept_quality_candidate(
    client: httpx.Client,
    proxy_url: str,
    api_key: str,
    *,
    session_id: str,
    turn_id: str,
    messages: list[dict],
    response_text: str,
    finish_reason: str | None,
) -> dict:
    """Promote an accepted provisional response without another upstream call."""
    base = _proxy_base(proxy_url)
    response = client.post(
        f"{base}/v1/bench/quality/accept",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Session-ID": session_id,
        },
        json={
            "session_id": session_id,
            "turn_id": turn_id,
            "messages": messages,
            "response_text": response_text,
            "response_finish_reason": finish_reason,
        },
        timeout=300,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"quality candidate promotion failed ({response.status_code}): "
            f"{response.text[:300]}"
        )
    data = response.json()
    if data.get("accepted") is not True:
        raise RuntimeError("quality candidate promotion returned no acceptance")
    return data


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
        resp = client.get(f"{base}/admin/config", timeout=5)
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
    required = arm_def.get("filter_enabled")
    if required is None or not arm_def.get("proxy_enabled"):
        return
    effective = effective_config if effective_config is not None else snapshot_proxy_config(client, proxy_url)
    if not effective:
        raise ArmPreflightError(
            f"[{arm_name}] preflight failed: could not read {proxy_url}/admin/config; "
            "cannot verify the arm's treatment. Aborting before any paid calls."
        )
    actual = effective.get("filter_enabled")
    if actual != required:
        raise ArmPreflightError(
            f"[{arm_name}] preflight failed: treatment requires filter_enabled="
            f"{required} but the proxy reports filter_enabled={actual!r}. "
            f"Set FILTER_ENABLED={'true' if required else 'false'} in the proxy "
            "environment, restart the proxy, and re-run. No paid calls were made."
        )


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
