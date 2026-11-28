"""run_flex priced from the model (rates=None): cached tokens, flex rates, standard fallback."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from archolith_bench.core.openai_flex import FlexResult, _load_checkpoint, run_flex
from archolith_bench.core.pricing import FLEX_RATES_PER_1M, RATES_PER_1M, UnknownModelError

_REQ = [{"custom_id": "r1", "body": {"messages": [{"role": "user", "content": "hello"}]}}]


def _resp(status: int = 200, *, tier: str = "flex", cached: int = 400, body: dict | None = None):
    payload = body if body is not None else {
        "choices": [{"message": {"content": "hi"}}],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
        "service_tier": tier,
    }
    return httpx.Response(
        status, json=payload, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    )


def _run(handler, tmp_path: Path, model: str = "gpt-6-luna", **kwargs):
    calls: list = []

    def counting(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.read().decode()))
        return handler(request)

    client = httpx.Client(transport=httpx.MockTransport(counting))
    results, summary = run_flex(
        _REQ, model=model, checkpoint=tmp_path / "cp.jsonl", api_key="sk-secret", max_usd=10.0,
        client=client, sleep=lambda _s: None, log=lambda _m: None, **kwargs,
    )
    return results, summary, calls


def test_model_priced_with_cached_tokens_at_flex_rates(tmp_path: Path) -> None:
    results, summary, _ = _run(lambda _r: _resp(), tmp_path)
    f = FLEX_RATES_PER_1M["gpt-6-luna"]
    expected = (600 * f.input + 400 * f.cached_input + 500 * f.output) / 1e6
    assert results["r1"].cost_usd == pytest.approx(expected)
    assert results["r1"].cached_prompt_tokens == 400
    assert summary["cost_usd"] == pytest.approx(expected)


def test_unknown_model_raises_before_any_request(tmp_path: Path) -> None:
    calls: list = []

    def handler(_r: httpx.Request) -> httpx.Response:
        calls.append(1)
        return _resp()

    with pytest.raises(UnknownModelError):
        _run(handler, tmp_path, model="gpt-4o-mini")  # no flex rate
    assert calls == []


def test_fallback_priced_at_standard(tmp_path: Path) -> None:
    state = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["n"] += 1
        if json.loads(request.read().decode())["service_tier"] == "flex":
            return httpx.Response(
                429, text="flex_unavailable", request=httpx.Request("POST", "https://x/chat/completions")
            )
        return _resp(tier="default")

    results, summary, _ = _run(
        handler, tmp_path, fallback_tier="default", fallback_after_s=0.0, workers=1,
    )
    s = RATES_PER_1M["gpt-6-luna"]
    assert summary["fallbacks"] == 1
    assert results["r1"].cost_usd == pytest.approx((600 * s.input + 400 * s.cached_input + 500 * s.output) / 1e6)


def test_old_checkpoint_row_loads_with_default_zero(tmp_path: Path) -> None:
    path = tmp_path / "cp.jsonl"
    path.write_text(
        json.dumps({"custom_id": "old", "content": "x", "prompt_tokens": 5, "completion_tokens": 1,
                    "cost_usd": 0.1, "error": None, "service_tier": "flex",
                    "response_model": "gpt-6-luna", "fell_back": False}) + "\n",
        encoding="utf-8",
    )
    loaded = _load_checkpoint(path)
    assert isinstance(loaded["old"], FlexResult)
    assert loaded["old"].cached_prompt_tokens == 0


def test_unpriced_fallback_tier_refused_before_any_request(tmp_path: Path) -> None:
    calls: list = []

    def handler(_r: httpx.Request) -> httpx.Response:
        calls.append(1)
        return _resp()

    with pytest.raises(ValueError, match="priority"):
        _run(handler, tmp_path, fallback_tier="priority", workers=1)
    assert calls == []
