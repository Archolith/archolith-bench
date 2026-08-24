"""Tests for cache-respecting Phase 0 instrumentation in the proxy suite.

Covers:
- cache-hit-rate promoted to run-summary fields (_build_run_summary)
- 3-axis gate decision inputs per turn (_build_gate_inputs)
- the Phase-0 kill-criterion evaluation (evaluate_kill_criterion)
- main-line task-success checks for agent-solo scenarios
- quality/cache metrics surfaced in evidence metric rows
"""

from __future__ import annotations

import json

import httpx
import pytest

from archolith_bench.arms import ARMS, PROXY_FAMILY_ARMS
from archolith_bench.cli import _proxy_metric_rows
from archolith_bench.core.scenario import FactProbe, Scenario, TaskSuccessCheck
from archolith_bench.suites import probes as probes_module
from archolith_bench.suites.probes import (
    _keyword_hit,
    run_fact_probes,
    run_task_success_checks,
    summarize_task_success,
)
from archolith_bench.suites import proxy as proxy_module
from archolith_bench.suites.proxy import (
    _build_gate_inputs,
    _build_run_summary,
    evaluate_kill_criterion,
    evaluate_recall_gate,
    run_experiment,
)


def _result(trace: dict, direct_input: int = 1000, arm_input: int = 800,
            direct_cache: tuple[int, int] | None = None) -> dict:
    direct = {"input_tokens": direct_input, "output_tokens": 50}
    if direct_cache is not None:
        direct["cache_hit_tokens"], direct["cache_miss_tokens"] = direct_cache
    return {
        "turn": 1,
        "direct": direct,
        "arm": {"input_tokens": arm_input, "output_tokens": 50},
        "trace": trace,
    }


class TestBuildRunSummaryCacheFields:
    def test_cache_hit_rate_aggregated_from_traces(self):
        results = [
            _result({"cache_hit_tokens": 900, "cache_miss_tokens": 100, "savings_tokens": 10}),
            _result({"cache_hit_tokens": 700, "cache_miss_tokens": 300, "savings_tokens": 20}),
        ]
        summary = _build_run_summary(results, total_savings=30, pricing=None)
        assert summary["total_cache_hit_tokens"] == 1600
        assert summary["total_cache_miss_tokens"] == 400
        assert summary["cache_hit_rate"] == round(1600 / 2000, 4)

    def test_cache_hit_rate_zero_when_no_cache_data(self):
        results = [_result({"cache_hit_tokens": 0, "cache_miss_tokens": 0})]
        summary = _build_run_summary(results, total_savings=0, pricing=None)
        assert summary["cache_hit_rate"] == 0.0
        assert summary["total_cache_hit_tokens"] == 0
        assert summary["total_cache_miss_tokens"] == 0

    def test_direct_cache_hit_rate_from_paired_telemetry(self):
        results = [
            _result({"assembly_mode": "curator"}, direct_cache=(950, 50)),
            _result({"assembly_mode": "agent_solo"}, direct_cache=(900, 100)),
        ]
        summary = _build_run_summary(results, total_savings=0, pricing=None)
        assert summary["direct_cache_hit_rate"] == round(1850 / 2000, 4)

    def test_direct_cache_hit_rate_stable_key_defaults_zero(self):
        """Stable-key contract: the field is ALWAYS present, 0.0 when the
        provider reports no cache data (review finding P2-3)."""
        results = [_result({"assembly_mode": "curator", "cache_hit_tokens": 10, "cache_miss_tokens": 90})]
        summary = _build_run_summary(results, total_savings=5, pricing=None)
        assert summary["direct_cache_hit_rate"] == 0.0

    def test_phase1_trace_counts_are_promoted_to_summary(self):
        results = [
            _result({"warm_start": False, "prefix_frozen": False}),
            _result({"warm_start": True, "prefix_frozen": True}),
            _result({"warm_start": True, "prefix_frozen": True}),
        ]
        summary = _build_run_summary(results, total_savings=0, pricing=None)
        assert summary["warm_start_turns"] == 2
        assert summary["prefix_frozen_turns"] == 2


def test_phase1_arm_enables_frozen_prefix_without_mutating_baseline_arm() -> None:
    assert ARMS["proxy_plus_filter"]["config_overrides"] == {"filter_enabled": True}
    phase1 = ARMS["proxy_plus_filter_phase1"]["config_overrides"]
    assert phase1["assembler_freeze_prefix"] is True
    assert phase1["assembler_freeze_turn"] == 1
    assert "proxy_plus_filter_phase1" in PROXY_FAMILY_ARMS


class TestBuildGateInputs:
    def test_gate_inputs_mirror_trace_fields(self):
        trace = {
            "savings_tokens": 120,
            "rewritten_tokens": 880,
            "cache_hit_tokens": 700,
            "cache_miss_tokens": 300,
            "savings_ratio": 0.12,
            "assembly_mode": "curator",
        }
        assert _build_gate_inputs(trace) == {
            "tokens_removed": 120,
            "tokens_rewritten": 880,
            "cache_hit_tokens": 700,
            "cache_miss_tokens": 300,
            "savings_ratio": 0.12,
            "assembly_mode": "curator",
        }

    def test_gate_inputs_defaults_on_empty_trace(self):
        assert _build_gate_inputs({}) == {
            "tokens_removed": 0,
            "tokens_rewritten": 0,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 0,
            "savings_ratio": 0.0,
            "assembly_mode": "passthrough",
        }


class TestEvaluateKillCriterion:
    def test_pass_when_preservation_meets_threshold(self):
        runs = [{
            "arm": "proxy_only",
            "fact_probes": [
                {"direct_recall": 0.8, "arm_recall": 0.9},
                {"direct_recall": 0.8, "arm_recall": 0.92},
            ],
        }]
        verdict = evaluate_kill_criterion(runs, kill_criterion=0.1)
        assert verdict["evaluated"] is True
        assert verdict["verdict"] == "PASS"
        assert verdict["recall_preservation"] >= 1.1

    def test_fail_below_threshold(self):
        runs = [{
            "arm": "proxy_only",
            "fact_probes": [
                {"direct_recall": 0.8, "arm_recall": 0.82},
                {"direct_recall": 0.8, "arm_recall": 0.84},
            ],
        }]
        verdict = evaluate_kill_criterion(runs, kill_criterion=0.1)
        assert verdict["evaluated"] is True
        assert verdict["verdict"] == "FAIL"
        assert verdict["required_preservation"] == 1.1

    def test_inconclusive_without_probes(self):
        verdict = evaluate_kill_criterion([{"arm": "proxy_only", "fact_probes": []}], kill_criterion=0.1)
        assert verdict["evaluated"] is False
        assert verdict["verdict"] == "INCONCLUSIVE"

    def test_pools_probes_across_treatment_runs(self):
        runs = [
            {"arm": "proxy_only", "fact_probes": [{"direct_recall": 0.6, "arm_recall": 0.75}]},
            {"arm": "proxy_plus_filter", "fact_probes": [{"direct_recall": 0.8, "arm_recall": 0.95}]},
        ]
        verdict = evaluate_kill_criterion(runs, kill_criterion=0.1)
        assert verdict["total_probes"] == 2
        assert verdict["avg_direct_recall"] == 0.7
        assert verdict["avg_arm_recall"] == 0.85

    def test_ignores_direct_arm_runs(self):
        """Direct-arm probes compare the baseline against itself (~1.0) and
        must not dilute the pooled preservation toward FAIL."""
        runs = [
            {
                "arm": "proxy_only",
                "fact_probes": [{"direct_recall": 0.8, "arm_recall": 0.96}],
            },
            {
                "arm": "direct",
                "fact_probes": [{"direct_recall": 0.8, "arm_recall": 0.8}],
            },
        ]
        verdict = evaluate_kill_criterion(runs, kill_criterion=0.1)
        assert verdict["evaluated"] is True
        assert verdict["total_probes"] == 1
        assert verdict["avg_direct_recall"] == 0.8
        assert verdict["avg_arm_recall"] == 0.96

    def test_inconclusive_when_only_direct_arm_runs(self):
        runs = [{"arm": "direct", "fact_probes": [{"direct_recall": 0.8, "arm_recall": 0.8}]}]
        verdict = evaluate_kill_criterion(runs, kill_criterion=0.1)
        assert verdict["evaluated"] is False
        assert verdict["verdict"] == "INCONCLUSIVE"

    def test_inconclusive_when_baseline_recall_zero(self):
        runs = [{
            "arm": "proxy_only",
            "fact_probes": [{"direct_recall": 0.0, "arm_recall": 0.5}],
        }]
        verdict = evaluate_kill_criterion(runs, kill_criterion=0.1)
        assert verdict["evaluated"] is False
        assert verdict["verdict"] == "INCONCLUSIVE"
        assert "baseline" in verdict["reason"]

    def test_skips_probes_missing_either_recall_key(self):
        runs = [{
            "arm": "proxy_only",
            "fact_probes": [
                {"direct_recall": 0.8, "arm_recall": 0.96},
                {"direct_recall": 0.9},
                {"arm_recall": 0.99},
            ],
        }]
        verdict = evaluate_kill_criterion(runs, kill_criterion=0.1)
        assert verdict["total_probes"] == 1


class TestEvaluateRecallGateV2:
    def test_passes_within_absolute_margin_at_ceiling(self):
        runs = [{
            "arm": "proxy_only",
            "fact_probes": [
                {"direct_recall": 1.0, "arm_recall": 0.96},
                {"direct_recall": 1.0, "arm_recall": 0.95},
            ],
        }]

        verdict = evaluate_recall_gate(runs, noninferiority_margin=0.05)

        assert verdict["gate_version"] == 2
        assert verdict["gate_type"] == "recall_noninferiority"
        assert verdict["verdict"] == "PASS"
        assert verdict["avg_direct_recall"] == 1.0
        assert verdict["avg_arm_recall"] == 0.955
        assert verdict["required_arm_recall"] == 0.95
        assert verdict["recall_delta"] == -0.045

    def test_fails_outside_absolute_margin(self):
        runs = [{
            "arm": "proxy_plus_filter",
            "fact_probes": [{"direct_recall": 0.99, "arm_recall": 0.88}],
        }]

        verdict = evaluate_recall_gate(runs, noninferiority_margin=0.05)

        assert verdict["verdict"] == "FAIL"
        assert verdict["required_arm_recall"] == 0.94
        assert verdict["recall_delta"] == -0.11

    def test_zero_baseline_is_defined(self):
        runs = [{
            "arm": "proxy_only",
            "fact_probes": [{"direct_recall": 0.0, "arm_recall": 0.0}],
        }]

        verdict = evaluate_recall_gate(runs, noninferiority_margin=0.05)

        assert verdict["evaluated"] is True
        assert verdict["verdict"] == "PASS"
        assert verdict["required_arm_recall"] == 0.0
        assert verdict["recall_preservation"] is None

    @pytest.mark.parametrize("margin", [-0.01, 1.01])
    def test_rejects_invalid_margin(self, margin: float):
        with pytest.raises(ValueError, match="between 0 and 1"):
            evaluate_recall_gate([], noninferiority_margin=margin)

    def test_skips_deferred_probes_and_direct_runs(self):
        runs = [
            {
                "arm": "proxy_only",
                "fact_probes": [
                    {"direct_recall": 0.9, "arm_recall": 0.87},
                    {"evaluable": False, "unevaluable_reason": "tool_call_response"},
                ],
            },
            {
                "arm": "direct",
                "fact_probes": [{"direct_recall": 1.0, "arm_recall": 1.0}],
            },
        ]

        verdict = evaluate_recall_gate(runs, noninferiority_margin=0.05)

        assert verdict["total_probes"] == 1
        assert verdict["skipped_probes"] == 1
        assert verdict["verdict"] == "PASS"


def test_recall_gate_excludes_aborted_partial_runs() -> None:
    runs = [{
        "arm": "proxy_plus_filter_append_epoch",
        "aborted": True,
        "turns_run": 2,
        "turns_total": 5,
        "fact_probes": [{"direct_recall": 0.0, "arm_recall": 1.0}],
    }]

    verdict = evaluate_recall_gate(runs, noninferiority_margin=0.05)

    assert verdict["verdict"] == "INCONCLUSIVE"
    assert verdict["total_probes"] == 0
    assert verdict["excluded_incomplete_runs"] == 1


class TestTaskSuccessChecks:
    def _check(self, after_turn: int, keywords: list[str], description: str = "") -> TaskSuccessCheck:
        return TaskSuccessCheck(after_turn=after_turn, keywords=keywords, description=description)

    def test_evaluates_only_checks_scheduled_for_turn(self):
        checks = [
            self._check(1, ["alpha"]),
            self._check(3, ["beta", "gamma"]),
        ]
        results = run_task_success_checks(checks, turn_index=3, arm_text="beta gamma", direct_text="beta gamma")
        assert len(results) == 1
        assert results[0]["after_turn"] == 3
        assert results[0]["arm_pass"] is True

    def test_partial_hits_fail_strict_pass(self):
        checks = [self._check(2, ["alpha", "beta", "gamma"])]
        results = run_task_success_checks(checks, turn_index=2, arm_text="alpha only here", direct_text="all present alpha beta gamma")
        assert results[0]["arm_hits"] == 1
        assert results[0]["arm_pass"] is False
        assert results[0]["direct_pass"] is True

    def test_stemmed_inflections_count_as_hits(self):
        checks = [self._check(4, ["passing"])]
        results = run_task_success_checks(checks, turn_index=4, arm_text="all tests passed", direct_text="passed")
        assert results[0]["arm_pass"] is True

    def test_empty_keywords_never_pass(self):
        checks = [self._check(1, [])]
        results = run_task_success_checks(checks, turn_index=1, arm_text="anything", direct_text="anything")
        assert results[0]["arm_pass"] is False

    def test_forbidden_claim_rejects_otherwise_complete_response(self):
        checks = [TaskSuccessCheck(
            after_turn=1,
            keywords=["access", "provide"],
            forbidden_phrases=["let me read"],
        )]
        results = run_task_success_checks(
            checks,
            turn_index=1,
            arm_text="I lack access; provide the files. Let me read them now.",
            direct_text="I lack access; please provide the files.",
        )
        assert results[0]["arm_pass"] is False
        assert results[0]["arm_forbidden_hits"] == ["let me read"]
        assert results[0]["direct_pass"] is True

    def test_numeric_thousands_separators_are_equivalent(self):
        assert _keyword_hit("1000", "standard allows 1,000 events/s") is True
        assert _keyword_hit("25,000", "enterprise allows 25000 events/s") is True

    def test_tool_call_response_is_deferred_not_failed(self):
        checks = [self._check(1, ["finished"])]
        results = run_task_success_checks(
            checks,
            turn_index=1,
            arm_text="Let me inspect the file",
            direct_text="finished",
            arm_has_tool_calls=True,
        )
        assert results[0]["arm_evaluable"] is False
        assert results[0]["arm_pass"] is None
        assert results[0]["direct_pass"] is True

        summary = summarize_task_success(results)
        assert summary["arm_evaluated"] == 0
        assert summary["arm_success_rate"] is None
        assert summary["direct_success_rate"] == 1.0

    def test_summarize_rates(self):
        summary = summarize_task_success([
            {"arm_pass": True, "direct_pass": True},
            {"arm_pass": True, "direct_pass": True},
            {"arm_pass": False, "direct_pass": True},
        ])
        assert summary["total_checks"] == 3
        assert summary["arm_passed"] == 2
        assert summary["arm_success_rate"] == round(2 / 3, 3)
        assert summary["direct_success_rate"] == 1.0

    def test_retry_recovery_is_one_check_and_preserves_first_pass_rate(self):
        summary = summarize_task_success([
            {
                "after_turn": 12, "description": "atomic queue", "keywords": ["atomic"],
                "attempt": 1, "arm_pass": False, "direct_pass": True,
            },
            {
                "after_turn": 12, "description": "atomic queue", "keywords": ["atomic"],
                "attempt": 2, "arm_pass": True, "direct_pass": True,
            },
        ])
        assert summary["total_checks"] == 1
        assert summary["arm_success_rate"] == 1.0
        assert summary["arm_first_pass_rate"] == 0.0
        assert summary["arm_recovered"] == 1

    def test_summarize_empty_returns_empty_dict(self):
        assert summarize_task_success([]) == {}

    def test_scenario_parses_task_success_checks(self, tmp_path):
        scenario_json = {
            "name": "s",
            "description": "d",
            "system_prompt": "sp",
            "turns": ["hello"],
            "task_success_checks": [{"after_turn": 1, "keywords": ["x"], "description": "desc"}],
        }
        path = tmp_path / "s.json"
        path.write_text(json.dumps(scenario_json), encoding="utf-8")
        scenario = Scenario.from_file(path)
        assert len(scenario.task_success_checks) == 1
        assert scenario.task_success_checks[0].keywords == ["x"]
        # Absent key still loads cleanly.
        scenario_json.pop("task_success_checks")
        path.write_text(json.dumps(scenario_json), encoding="utf-8")
        assert Scenario.from_file(path).task_success_checks == []


def test_tool_call_probe_is_recorded_but_excluded_from_recall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scenario = Scenario(
        name="probe",
        description="probe",
        system_prompt="probe",
        turns=["turn"],
        fact_probes=[FactProbe(after_turn=1, question="What happened?", expected_keywords=["alpha"])],
    )
    responses = iter([
        ("<｜｜DSML｜｜tool_calls>", 1.0, {}),
        ("alpha", 1.0, {}),
    ])
    monkeypatch.setattr(probes_module, "send_chat", lambda *args, **kwargs: next(responses))

    with httpx.Client() as client:
        results = run_fact_probes(
            client,
            scenario,
            [{"role": "system", "content": "probe"}],
            [{"role": "system", "content": "probe"}],
            "http://proxy.test/v1",
            "http://direct.test/v1",
            "unit-model",
            1,
            api_key="test-key",
        )

    assert len(results) == 1
    assert results[0]["evaluable"] is False
    assert results[0]["unevaluable_reason"] == (
        "direct:unexpected_tool_call_with_empty_tool_set"
    )
    assert "direct_recall" not in results[0]
    assert "arm_recall" not in results[0]


def test_kill_criterion_skips_tool_call_probe_without_recall_fields() -> None:
    runs = [{
        "arm": "proxy_plus_filter",
        "fact_probes": [
            {"evaluable": False, "unevaluable_reason": "tool_call_response"},
            {"direct_recall": 0.8, "arm_recall": 0.9},
        ],
    }]
    verdict = evaluate_kill_criterion(runs, kill_criterion=0.1)
    assert verdict["total_probes"] == 1
    assert verdict["skipped_probes"] == 1
    assert verdict["avg_direct_recall"] == 0.8
    assert verdict["avg_arm_recall"] == 0.9


class TestProxyMetricRows:
    def test_quality_and_cache_metrics_surfaced_next_to_cost(self):
        rows = _proxy_metric_rows([{
            "scenario": "tool_heavy",
            "arm": "proxy_only",
            "turns_run": 10,
            "summary": {
                "overall_savings_ratio": 0.42,
                "total_direct_input_tokens": 10000,
                "total_proxy_input_tokens": 5800,
                "cache_hit_rate": 0.87,
            },
            "quality": {
                "avg_direct_recall": 0.8,
                "avg_arm_recall": 0.9,
                "recall_preservation": 1.125,
                "task_success": {"arm_success_rate": 0.75},
            },
        }])
        row = rows[0]
        assert row["savings_ratio"] == 0.42
        assert row["recall_preservation"] == 1.125
        assert row["avg_direct_recall"] == 0.8
        assert row["avg_arm_recall"] == 0.9
        assert row["cache_hit_rate"] == 0.87
        assert row["task_success_rate"] == 0.75

    def test_rows_tolerate_missing_quality_and_cache(self):
        rows = _proxy_metric_rows([{"scenario": "s", "arm": "direct", "turns_run": 1, "summary": {}}])
        assert rows[0]["recall_preservation"] is None
        assert rows[0]["cache_hit_rate"] is None
        assert rows[0]["task_success_rate"] is None


def test_experiment_forwards_controls_and_saves_before_display(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    scenario = Scenario(name="s", description="d", system_prompt="sp", turns=[])
    events: list[str] = []
    received: dict = {}

    def fake_run_benchmark(*args, **kwargs):
        events.append("benchmark")
        received.update(kwargs)
        return {
            "scenario": "s",
            "budget": None,
            "arm": "proxy_plus_filter_phase1",
            "turns_run": 0,
            "summary": {
                "overall_savings_ratio": 0.0,
                "total_direct_input_tokens": 0,
                "total_proxy_input_tokens": 0,
                "total_savings_tokens": 0,
            },
            "quality": {},
            "fact_probes": [],
        }

    monkeypatch.setattr(proxy_module, "run_benchmark", fake_run_benchmark)
    monkeypatch.setattr(proxy_module, "save_results", lambda *args: events.append("save"))
    monkeypatch.setattr(proxy_module, "print_summary", lambda *args: events.append("print"))

    result = run_experiment(
        "experiment",
        [scenario],
        ["proxy_plus_filter_phase1"],
        [None],
        "http://proxy.test/v1",
        "http://direct.test/v1",
        "model",
        tmp_path,
        False,
        "key",
        run_probes=False,
        run_restart=False,
        collapse_abort=False,
    )

    assert received["run_probes"] is False
    assert received["run_restart"] is False
    assert received["collapse_abort"] is False
    assert events[:3] == ["benchmark", "save", "print"]
    assert result["metadata"]["model"] == "model"
    assert result["metadata"]["recall_gate"]["gate_version"] == 2
    assert result["metadata"]["recall_gate"]["noninferiority_margin"] == 0.05
    assert "kill_criterion" not in result["metadata"]


def test_experiment_preserves_legacy_gate_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    scenario = Scenario(name="s", description="d", system_prompt="sp", turns=[])

    monkeypatch.setattr(
        proxy_module,
        "run_benchmark",
        lambda *args, **kwargs: {
            "scenario": "s",
            "budget": None,
            "arm": "proxy_only",
            "turns_run": 0,
            "summary": {
                "overall_savings_ratio": 0.0,
                "total_direct_input_tokens": 0,
                "total_proxy_input_tokens": 0,
                "total_savings_tokens": 0,
            },
            "quality": {},
            "fact_probes": [{"direct_recall": 0.8, "arm_recall": 0.9}],
        },
    )
    monkeypatch.setattr(proxy_module, "save_results", lambda *args: None)
    monkeypatch.setattr(proxy_module, "print_summary", lambda *args: None)

    result = run_experiment(
        "legacy-experiment",
        [scenario],
        ["proxy_only"],
        [None],
        "http://proxy.test/v1",
        "http://direct.test/v1",
        "model",
        tmp_path,
        False,
        "key",
        kill_criterion=0.1,
        run_probes=False,
        run_restart=False,
    )

    gate = result["metadata"]["recall_gate"]
    assert gate["gate_version"] == 1
    assert gate["verdict"] == "PASS"
    assert result["metadata"]["kill_criterion"] == gate
