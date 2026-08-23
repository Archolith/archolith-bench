"""Offline tests for restart/bootstrap orientation scoring."""

from __future__ import annotations

import httpx
import pytest

from archolith_bench.core.scenario import RestartOracle, Scenario
from archolith_bench.suites import restart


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


def test_score_declared_oracle_scores_fields_independently() -> None:
    from archolith_bench.suites.restart import score_declared_oracle

    scores = score_declared_oracle(
        "The current task is migrating the auth module.",
        current_task="migrating the auth module",
        next_action="write integration tests for auth",
    )
    assert scores["current_task_score"] == 1.0
    assert 0.0 < scores["next_action_score"] < 1.0


def test_score_declared_oracle_ignores_prior_response_vocabulary() -> None:
    from archolith_bench.suites.restart import score_declared_oracle

    # Response parrots prior-response keywords but never the declared
    # next_action; the declared field must score independently low.
    scores = score_declared_oracle(
        "migration ordering blocker rerun python tests",
        current_task="deploy the staging cluster",
        next_action="notify the on-call rotation",
    )
    assert scores["next_action_score"] < 0.5


def test_restart_bootstrap_uses_declared_oracle(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([
        "Working on the migration.",
        "Next we run tests.",
        "Continuing the migration and then tests.",
    ])
    monkeypatch.setattr(restart, "send_chat",
                        lambda *a, **k: (next(responses), 10.0, {}))

    scenario = _scenario()
    scenario.restart_oracle = RestartOracle(
        current_task="migrate the ordering module",
        next_action="rerun the full test suite",
    )
    with httpx.Client() as client:
        result = restart.run_restart_bootstrap(
            client, scenario,
            proxy_url="http://proxy.test/v1", direct_url="http://direct.test/v1",
            model="unit-model", api_key="test-key",
        )
    assert result["oracle_source"] == "declared"
    assert set(result["current_task"].split()) >= {"ordering"}
    assert 0.0 <= result["current_task_score"] <= 1.0
    assert 0.0 <= result["next_action_score"] <= 1.0
    # Independent scoring: the two fields need not move together.
    assert isinstance(result["current_task_score"], float)
    assert isinstance(result["next_action_score"], float)


def test_restart_bootstrap_falls_back_without_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        restart, "send_chat", lambda *a, **k: ("blocker is ordering.", 10.0, {}))
    with httpx.Client() as client:
        result = restart.run_restart_bootstrap(
            client, _scenario(),
            proxy_url="http://proxy.test/v1", direct_url="http://direct.test/v1",
            model="unit-model", api_key="test-key",
        )
    assert result["oracle_source"] == "keyword_overlap_fallback"
    assert "current_task_score" not in result
