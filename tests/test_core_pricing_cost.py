"""cost_usd / rates_for: cached, flex, snapshot and fail-closed behaviour."""

from __future__ import annotations

import pytest

from archolith_bench.core.pricing import (
    FLEX_RATES_PER_1M,
    RATES_PER_1M,
    UnknownModelError,
    cost_usd,
    rates_for,
)


def test_cached_tokens_billed_at_cached_rate() -> None:
    r = RATES_PER_1M["gpt-6-luna"]
    got = cost_usd("gpt-6-luna", input=1000, cached_input=400, output=100)
    assert got == pytest.approx((600 * r.input + 400 * r.cached_input + 100 * r.output) / 1e6)


def test_flex_uses_flex_table() -> None:
    r = FLEX_RATES_PER_1M["gpt-6-luna"]
    got = cost_usd("gpt-6-luna", input=1000, cached_input=400, output=100, tier="flex")
    assert got == pytest.approx((600 * r.input + 400 * r.cached_input + 100 * r.output) / 1e6)
    assert got < cost_usd("gpt-6-luna", input=1000, cached_input=400, output=100)


def test_flex_without_flex_rate_raises() -> None:
    with pytest.raises(UnknownModelError, match="flex"):
        rates_for("gpt-4o-mini", tier="flex")


def test_dated_snapshot_resolves_to_base() -> None:
    assert rates_for("gpt-4o-mini-2024-07-18") == RATES_PER_1M["gpt-4o-mini"]
    assert rates_for("gpt-6-luna-2026-10-15", tier="flex") == FLEX_RATES_PER_1M["gpt-6-luna"]


def test_unknown_model_raises_and_is_never_zero() -> None:
    with pytest.raises(UnknownModelError, match="no-such-model"):
        cost_usd("no-such-model", input=10, output=10)
    with pytest.raises(UnknownModelError):
        rates_for("no-such-model-2024-07-18")


def test_unknown_model_error_is_keyerror() -> None:
    assert issubclass(UnknownModelError, KeyError)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input": -1, "output": 0},
        {"input": 1, "output": -1},
        {"input": 1, "cached_input": -1, "output": 0},
        {"input": 5, "cached_input": 6, "output": 0},
    ],
)
def test_bad_counts_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        cost_usd("gpt-6-luna", **kwargs)


def test_bad_tier_raises() -> None:
    with pytest.raises(ValueError):
        rates_for("gpt-6-luna", tier="batch")
    with pytest.raises(ValueError):
        cost_usd("gpt-6-luna", input=1, output=1, tier="priority")
