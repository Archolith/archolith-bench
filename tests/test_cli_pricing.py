"""Which pricing the benchmark CLI uses."""

from __future__ import annotations

from argparse import Namespace

from archolith_bench.cli import _load_pricing
from archolith_bench.core.metrics import PRICING_DEFAULTS


def _args(**overrides) -> Namespace:
    return Namespace(**{"model": "deepseek-v4-flash", "provider": None, "pricing_file": None, **overrides})


def test_known_model_is_priced_without_a_flag() -> None:
    assert _load_pricing(_args()) is PRICING_DEFAULTS["deepseek-v4-flash"]


def test_explicit_provider_overrides_the_model() -> None:
    assert _load_pricing(_args(provider="openai")) is PRICING_DEFAULTS["openai"]


def test_unknown_model_gets_no_assumed_price() -> None:
    assert _load_pricing(_args(model="custom-model")) is None
