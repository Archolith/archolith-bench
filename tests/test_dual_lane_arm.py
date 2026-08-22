"""Focused tests for the proxy_plus_filter_dual_lane arm (Phase 4)."""

from __future__ import annotations

import json

import httpx

from archolith_bench.core.api import send_chat, verify_arm_treatment


EXPECTED_DUAL_LANE_OVERRIDES = {
    "context_block_mode": "auto",
    "turn_relevant_context_enabled": True,
    "history_shaping_enabled": True,
    "assembler_freeze_prefix": False,
    "assembler_append_only": False,
}


def test_dual_lane_exact_override_dict() -> None:
    from archolith_bench.arms import ARMS

    arm = ARMS["proxy_plus_filter_dual_lane"]
    assert arm["config_overrides"] == EXPECTED_DUAL_LANE_OVERRIDES
    # filter_enabled is denylisted in X-Session-Config; it must only appear as
    # an ambient-treatment requirement checked by preflight.
    assert "filter_enabled" not in arm["config_overrides"]
    assert arm["filter_enabled"] is True
    assert arm["proxy_enabled"] is True


def test_dual_lane_is_proxy_family() -> None:
    from archolith_bench.arms import PROXY_FAMILY_ARMS

    assert "proxy_plus_filter_dual_lane" in PROXY_FAMILY_ARMS


def test_existing_arms_unchanged_by_dual_lane() -> None:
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
    }
    for name, overrides in expected.items():
        assert ARM_DEFINITIONS[name]["config_overrides"] == overrides, name
    assert set(ARM_DEFINITIONS["proxy_plus_filter_dual_lane"]["config_overrides"]) == set(
        EXPECTED_DUAL_LANE_OVERRIDES
    )


def test_dual_lane_payload_reaches_x_session_config() -> None:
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
    overrides = EXPECTED_DUAL_LANE_OVERRIDES
    send_chat(client, "http://direct.test/v1", "key", [{"role": "user", "content": "hi"}],
              "unit-model", session_config=overrides)
    assert captured["session_config"] is not None
    sent = json.loads(captured["session_config"])
    assert sent == overrides
    assert "filter_enabled" not in sent


def test_dual_lane_preflight_passes_on_matching_treatment() -> None:
    verify_arm_treatment(
        object(), "http://proxy.test/v1",
        "proxy_plus_filter_dual_lane",
        {"filter_enabled": True, "proxy_enabled": True},
        effective_config={"filter_enabled": True},
    )


_DUAL_LANE_ARM_DEF = {"filter_enabled": True, "proxy_enabled": True}


def _counting_proxy_client(admin_config: dict | None) -> tuple[httpx.Client, dict]:
    """Mock proxy: GET /admin/config returns admin_config; any chat request fails the test."""
    calls = {"admin_gets": 0, "chat_posts": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/admin/config") and request.method == "GET":
            calls["admin_gets"] += 1
            return httpx.Response(200, json=admin_config or {})
        calls["chat_posts"] += 1
        raise AssertionError("preflight must never send a chat request")

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_dual_lane_preflight_aborts_on_mismatch_before_any_chat() -> None:
    import pytest

    from archolith_bench.core.api import ArmPreflightError, verify_arm_treatment

    client, calls = _counting_proxy_client({"filter_enabled": False})
    with pytest.raises(ArmPreflightError):
        verify_arm_treatment(
            client, "http://proxy.test/v1",
            "proxy_plus_filter_dual_lane", _DUAL_LANE_ARM_DEF,
        )
    assert calls["admin_gets"] == 1
    assert calls["chat_posts"] == 0


def test_dual_lane_preflight_aborts_on_unreadable_config_before_any_chat() -> None:
    import pytest

    from archolith_bench.core.api import ArmPreflightError, verify_arm_treatment

    client, calls = _counting_proxy_client(None)  # /admin/config returns empty body
    with pytest.raises(ArmPreflightError):
        verify_arm_treatment(
            client, "http://proxy.test/v1",
            "proxy_plus_filter_dual_lane", _DUAL_LANE_ARM_DEF,
        )
    assert calls["admin_gets"] == 1
    assert calls["chat_posts"] == 0
