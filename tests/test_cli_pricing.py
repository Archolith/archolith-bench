"""Pricing selection at the benchmark CLI boundary."""

from __future__ import annotations

from argparse import Namespace

from archolith_bench.cli import _load_pricing
from archolith_bench.core.metrics import PRICING_DEFAULTS


def _args(**overrides) -> Namespace:
    values = {
        "model": "deepseek-v4-flash",
        "provider": None,
        "pricing_file": None,
    }
    values.update(overrides)
    return Namespace(**values)


def test_known_model_automatically_enables_cost_tracking() -> None:
    assert _load_pricing(_args()) is PRICING_DEFAULTS["deepseek-v4-flash"]


def test_explicit_provider_overrides_model_pricing() -> None:
    assert _load_pricing(_args(provider="openai")) is PRICING_DEFAULTS["openai"]


def test_unknown_model_without_override_has_no_assumed_pricing() -> None:
    assert _load_pricing(_args(model="custom-model")) is None
