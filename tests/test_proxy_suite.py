"""Tests for cache-respecting Phase 0 instrumentation in the proxy suite.

Covers:
- cache-hit-rate promoted to run-summary fields (_build_run_summary)
- 3-axis gate decision inputs per turn (_build_gate_inputs)
- the Phase-0 kill-criterion evaluation (evaluate_kill_criterion)
"""

from __future__ import annotations

from archolith_bench.suites.proxy import _build_gate_inputs, _build_run_summary, evaluate_kill_criterion


def _result(trace: dict, direct_input: int = 1000, arm_input: int = 800) -> dict:
    return {
        "turn": 1,
        "direct": {"input_tokens": direct_input, "output_tokens": 50},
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

    def test_direct_cache_hit_rate_present_on_direct_arm(self):
        results = [
            _result({"assembly_mode": "direct", "cache_hit_tokens": 950, "cache_miss_tokens": 50}),
            _result({"assembly_mode": "direct", "cache_hit_tokens": 900, "cache_miss_tokens": 100}),
        ]
        summary = _build_run_summary(results, total_savings=0, pricing=None)
        assert summary["direct_cache_hit_rate"] == round(1850 / 2000, 4)

    def test_direct_cache_hit_rate_absent_without_direct_turns(self):
        results = [_result({"assembly_mode": "curator", "cache_hit_tokens": 10, "cache_miss_tokens": 90})]
        summary = _build_run_summary(results, total_savings=5, pricing=None)
        assert "direct_cache_hit_rate" not in summary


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
