"""Judge call_cost bills cached prompt tokens at the cached rate."""

from __future__ import annotations

import pytest

from archolith_bench.agent_tasks.agent_repo_qa.judge import call_cost
from archolith_bench.core.pricing import RATES_PER_1M


def test_call_cost_with_cached_tokens() -> None:
    r = RATES_PER_1M["gpt-6-luna"]
    usage = {"prompt_tokens": 2000, "completion_tokens": 300, "cached_tokens": 1500}
    assert call_cost("gpt-6-luna", usage) == pytest.approx(
        (500 * r.input + 1500 * r.cached_input + 300 * r.output) / 1e6
    )


def test_call_cost_without_cached_key_is_uncached() -> None:
    r = RATES_PER_1M["gpt-6-luna"]
    usage = {"prompt_tokens": 1000, "completion_tokens": 100}
    assert call_cost("gpt-6-luna", usage) == pytest.approx((1000 * r.input + 100 * r.output) / 1e6)


def test_call_cost_clamps_cached_to_prompt() -> None:
    r = RATES_PER_1M["gpt-6-luna"]
    usage = {"prompt_tokens": 100, "completion_tokens": 0, "cached_tokens": 999}
    assert call_cost("gpt-6-luna", usage) == pytest.approx(100 * r.cached_input / 1e6)
