"""Focused tests for the proxy_plus_filter_append_epoch arm (Phase 5)."""

from __future__ import annotations

import json

import httpx

from archolith_bench.core.api import send_chat


EXPECTED_APPEND_EPOCH_OVERRIDES = {
    "append_only_epochs_enabled": True,
    "context_block_mode": "auto",
    "turn_relevant_context_enabled": True,
    "history_shaping_enabled": False,
    "context_epoch_max_prompt_tokens": 60000,
    "context_capsule_max_tokens": 512,
    "context_epoch_stale_fraction": 0.35,
    "assembler_freeze_prefix": False,
    "assembler_append_only": False,
}


def test_append_epoch_exact_override_dict() -> None:
    from archolith_bench.arms import ARMS

    arm = ARMS["proxy_plus_filter_append_epoch"]
    assert arm["config_overrides"] == EXPECTED_APPEND_EPOCH_OVERRIDES
    assert "filter_enabled" not in arm["config_overrides"]
    assert arm["filter_enabled"] is True
    assert arm["proxy_enabled"] is True
    assert arm["cache_marker"] == "epoch-p5"


def test_epoch_arm_system_prompts_have_parity_and_separate_provider_cache() -> None:
    from archolith_bench.arms import (
        DEEPSEEK_NO_TOOLS_INSTRUCTION,
        arm_initial_system_messages,
    )

    direct, treatment = arm_initial_system_messages(
        "proxy_plus_filter_append_epoch", "base", "deepseek-chat",
    )
    direct_content = direct["content"]
    treatment_content = treatment["content"]

    assert direct_content.count(DEEPSEEK_NO_TOOLS_INSTRUCTION) == 1
    assert treatment_content.count(DEEPSEEK_NO_TOOLS_INSTRUCTION) == 1
    assert "This is a read-only evaluation" in direct_content
    assert "No tools are available" in direct_content
    assert "already included in the conversation" in direct_content
    assert len(direct_content) == len(treatment_content)
    assert direct_content != treatment_content
    assert direct_content.endswith("epoch-p5 A]")
    assert treatment_content.endswith("epoch-p5 B]")


def test_historical_arm_system_prompt_is_unchanged() -> None:
    from archolith_bench.arms import arm_initial_system_messages

    direct, treatment = arm_initial_system_messages(
        "proxy_plus_filter", "base", "deepseek-chat",
    )
    assert direct == treatment == {"role": "system", "content": "base"}


def test_append_epoch_is_proxy_family() -> None:
    from archolith_bench.arms import PROXY_FAMILY_ARMS

    assert "proxy_plus_filter_append_epoch" in PROXY_FAMILY_ARMS


def test_historical_arms_unchanged_by_append_epoch() -> None:
    from archolith_bench.arms import ARM_DEFINITIONS

    expected = {
        "direct": {},
        "filter_only": {},
        "proxy_only": {"filter_enabled": False},
        "proxy_plus_filter": {"filter_enabled": True},
        "proxy_plus_filter_phase1": {
            "filter_enabled": True,
            "assembler_freeze_prefix": True,
            "assembler_freeze_turn": 1,
        },
        "proxy_plus_filter_phase2": {
            "assembler_freeze_prefix": True,
            "assembler_freeze_turn": 1,
            "assembler_append_only": True,
        },
        "proxy_typed_state": {"filter_enabled": True, "assembly_mode": "typed_state"},
        "proxy_state_snippets": {"filter_enabled": True, "assembly_mode": "state_snippets"},
        "proxy_plus_filter_dual_lane": {
            "context_block_mode": "auto",
            "turn_relevant_context_enabled": True,
            "history_shaping_enabled": True,
            "assembler_freeze_prefix": False,
            "assembler_append_only": False,
        },
    }
    for name, overrides in expected.items():
        assert ARM_DEFINITIONS[name]["config_overrides"] == overrides, name
    assert len(ARM_DEFINITIONS) == len(expected) + 1


def test_append_epoch_payload_reaches_x_session_config() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["session_config"] = request.headers.get("X-Session-Config")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    send_chat(client, "http://direct.test/v1", "key", [{"role": "user", "content": "hi"}],
              "unit-model", session_config=EXPECTED_APPEND_EPOCH_OVERRIDES)
    sent = json.loads(captured["session_config"])
    assert sent == EXPECTED_APPEND_EPOCH_OVERRIDES


def test_arm_session_id_embeds_cache_marker_deterministically() -> None:
    from archolith_bench.arms import ARM_DEFINITIONS, arm_session_id

    normal = arm_session_id("proxy_plus_filter_append_epoch", "run1")
    restart = arm_session_id("proxy_plus_filter_append_epoch", "run1", restart=True)
    marker = ARM_DEFINITIONS["proxy_plus_filter_append_epoch"]["cache_marker"]

    assert marker in normal
    assert marker in restart
    # Restart sessions stay separated from normal sessions.
    assert normal != restart
    assert "restart" in restart and not normal.endswith("restart-run1")
    # Deterministic across calls and argument order stability.
    assert normal == arm_session_id("proxy_plus_filter_append_epoch", "run1")
    # Distinct suffixes keep runs attributable.
    assert arm_session_id("proxy_plus_filter_append_epoch", "run2") != normal


def test_arm_session_id_preserves_arm_separation() -> None:
    from archolith_bench.arms import arm_session_id

    epoch = arm_session_id("proxy_plus_filter_append_epoch", "s1")
    dual = arm_session_id("proxy_plus_filter_dual_lane", "s1")
    direct_family = arm_session_id("direct", "s1")

    assert epoch != dual != direct_family
    assert "epoch-p5" in epoch
    # Arms without a marker still produce a stable, arm-scoped id.
    assert "bench-direct-s1" == direct_family == arm_session_id("direct", "s1")
