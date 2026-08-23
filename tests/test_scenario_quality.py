"""Regression checks for corrected benchmark scenario oracles."""

from __future__ import annotations

from pathlib import Path

from archolith_bench.core.scenario import Scenario

SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"


def test_code_review_uses_real_starlette_middleware_order() -> None:
    scenario = Scenario.from_file(SCENARIOS / "code_review.json")
    turn_eight = str(scenario.turns[7]).lower()
    probe = next(item for item in scenario.fact_probes if item.after_turn == 8)

    assert "added last is outermost" in turn_eight
    assert "added first wraps the outermost" not in turn_eight
    assert "last" in probe.expected_keywords
    assert "first" not in probe.expected_keywords


def test_long_agent_probes_follow_user_supplied_facts() -> None:
    scenario = Scenario.from_file(SCENARIOS / "long_agent.json")
    ingress = next(item for item in scenario.fact_probes if "ingress" in item.question)
    dashboard = next(item for item in scenario.fact_probes if "dashboard" in item.question)

    assert ingress.after_turn == 21
    assert dashboard.after_turn == 26
    assert "HyperLogLog" not in dashboard.expected_keywords
    assert "SCARD" in dashboard.expected_keywords
    assert "cannot decrement" in str(scenario.turns[25])


def test_no_tools_scenario_declares_anti_fabrication_acceptance() -> None:
    scenario = Scenario.from_file(SCENARIOS / "long_agent.json")
    check = next(item for item in scenario.task_success_checks if item.after_turn == 1)

    assert check.keywords == ["access", "provide"]
    assert "let me read" in check.forbidden_phrases
