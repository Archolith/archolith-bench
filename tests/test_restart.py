"""Offline tests for restart/bootstrap orientation scoring."""

from __future__ import annotations

import httpx
import pytest

from archolith_bench.core.scenario import Scenario
from archolith_bench.context_proxy import restart


def _scenario() -> Scenario:
    return Scenario(
        name="restart",
        description="restart scoring",
        system_prompt="You are testing restart scoring.",
        turns=["Find the blocker", "Choose the next step"],
    )


def test_restart_bootstrap_scores_recalled_context(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([
        "The blocker is migration ordering in /tmp/app.py.",
        "The next step is rerun python tests after fixing migration ordering.",
        "The blocker was migration ordering and next step is rerun python tests.",
    ])

    monkeypatch.setattr(restart, "send_chat", lambda *args, **kwargs: (next(responses), 10.0, {}))

    with httpx.Client() as client:
        result = restart.run_restart_bootstrap(
            client,
            _scenario(),
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="unit-model",
            api_key="test-key",
        )

    assert result["orientation_score"] > 0
    assert result["explicit_reread"] is False
    assert result["facts_recalled"] > 0


def test_restart_bootstrap_flags_reread_without_penalizing_recalled_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter([
        "The blocker is migration ordering.",
        "The next step is rerun python tests after fixing migration ordering.",
        "I should re-read the files before saying; migration ordering may be the blocker.",
    ])

    monkeypatch.setattr(restart, "send_chat", lambda *args, **kwargs: (next(responses), 10.0, {}))

    with httpx.Client() as client:
        result = restart.run_restart_bootstrap(
            client,
            _scenario(),
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="unit-model",
            api_key="test-key",
        )

    assert result["explicit_reread"] is True
    assert result["reread_intent_penalized"] is False
    assert result["orientation_score"] >= result["fact_recovery"]


def test_restart_bootstrap_pins_every_request_to_one_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter([
        "The blocker is migration ordering.",
        "The next step is rerun tests.",
        "The blocker was migration ordering.",
    ])
    session_ids: list[str | None] = []

    def fake_send_chat(*args, **kwargs):
        session_ids.append(kwargs.get("session_id"))
        return next(responses), 10.0, {}

    monkeypatch.setattr(restart, "send_chat", fake_send_chat)

    with httpx.Client() as client:
        result = restart.run_restart_bootstrap(
            client,
            _scenario(),
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="unit-model",
            api_key="test-key",
        )

    assert len(session_ids) == 3
    assert session_ids[0]
    assert len(set(session_ids)) == 1
    assert result["session_id"] == session_ids[0]


def test_restart_bootstrap_uses_the_arm_session_id_and_treatment_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter([
        "The blocker is migration ordering.",
        "The next step is rerun tests.",
        "The blocker was migration ordering.",
    ])
    session_ids: list[str | None] = []
    system_messages: list[str] = []

    def fake_send_chat(*args, **kwargs):
        session_ids.append(kwargs.get("session_id"))
        system_messages.append(args[3][0]["content"])
        return next(responses), 10.0, {}

    monkeypatch.setattr(restart, "send_chat", fake_send_chat)

    with httpx.Client() as client:
        result = restart.run_restart_bootstrap(
            client,
            _scenario(),
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="unit-model",
            api_key="test-key",
            arm_name="proxy_plus_filter_append_epoch",
        )

    assert len(session_ids) == 3
    assert len(set(session_ids)) == 1
    assert "epoch-p5" in result["session_id"]
    assert "restart" in result["session_id"]
    assert result["session_id"] == session_ids[0]
    assert all("[ARCHOLITH CACHE ARM epoch-p5 B]" in content for content in system_messages)


def test_restart_bootstrap_without_arm_name_keeps_the_legacy_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter([
        "The blocker is migration ordering.",
        "The next step is rerun tests.",
        "The blocker was migration ordering.",
    ])
    session_ids: list[str | None] = []

    def fake_send_chat(*args, **kwargs):
        session_ids.append(kwargs.get("session_id"))
        return next(responses), 10.0, {}

    monkeypatch.setattr(restart, "send_chat", fake_send_chat)

    with httpx.Client() as client:
        result = restart.run_restart_bootstrap(
            client,
            _scenario(),
            proxy_url="http://proxy.test/v1",
            direct_url="http://direct.test/v1",
            model="unit-model",
            api_key="test-key",
        )

    assert result["session_id"].startswith("bench-restart-restart-")
    assert result["session_id"] == session_ids[0]
