"""Regression tests for cost summary and report surfaces."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from archolith_bench.core.display import print_summary
from archolith_bench.core.metrics import PricingModel
from archolith_bench.core.report import write_benchmarks_md
from archolith_bench.suites.proxy import _compute_cost_summary, _normalize_proxy_trace_turn


def test_cost_summary_persists_passthrough_delta_fields() -> None:
    """The run summary stores both arm cost and passthrough delta fields."""
    pricing = PricingModel(
        provider="test",
        input_full=1.0,
        input_cache_hit=0.1,
        input_cache_miss=1.0,
        output=2.0,
    )
    results = [
        {
            "turn": 1,
            "direct": {"input_tokens": 1_000_000, "output_tokens": 0},
            "trace": {
                "turn": 1,
                "cache_hit_tokens": 500_000,
                "cache_miss_tokens": 0,
                "prompt_tokens_actual": 500_000,
                "output_tokens": 0,
            },
        }
    ]

    summary = _compute_cost_summary(results, pricing)

    assert summary["total_effective_cost_usd"] == pytest.approx(0.05, abs=1e-6)
    assert summary["passthrough_effective_cost_usd"] == pytest.approx(1.0, abs=1e-6)
    assert summary["cost_delta_usd"] == pytest.approx(-0.95, abs=1e-6)
    assert summary["cost_delta_vs_passthrough"] == pytest.approx(-0.95, abs=1e-6)
    assert summary["cost_delta_ratio"] == pytest.approx(-0.95, abs=1e-6)
    assert summary["cache_data_available"] is True
    assert summary["passthrough_cache_data_available"] is False
    assert summary["pricing"]["provider"] == "test"
    assert summary["pricing"]["input_cache_hit"] == 0.1


def test_normalized_proxy_trace_preserves_helper_usage() -> None:
    """Helper telemetry must survive the narrowed benchmark trace."""
    trace = _normalize_proxy_trace_turn(
        {
            "turn_id": "turn-1",
            "extractor_prompt_tokens": 100,
            "extractor_completion_tokens": 25,
            "extractor_llm_calls": 1,
            "extractor_cached_tokens": 40,
            "extractor_cache_calls": [{
                "model": "gpt-4.1-nano",
                "prompt_tokens": 100,
                "cached_tokens": 40,
                "completion_tokens": 25,
            }],
            "curator_prompt_tokens": 50,
            "curator_completion_tokens": 10,
            "curator_cached_tokens": 20,
            "embedding_tokens": 30,
        },
        session_id="session-1",
        turn=1,
        output_tokens=5,
        usage={},
    )

    assert trace["extractor_prompt_tokens"] == 100
    assert trace["extractor_completion_tokens"] == 25
    assert trace["extractor_cached_tokens"] == 40
    assert trace["extractor_cache_calls"][0]["model"] == "gpt-4.1-nano"
    assert trace["curator_prompt_tokens"] == 50
    assert trace["curator_completion_tokens"] == 10
    assert trace["curator_cached_tokens"] == 20
    assert trace["embedding_tokens"] == 30
    assert trace["helper_telemetry_available"] is True


def test_cost_summary_counts_turn_and_background_helper_usage() -> None:
    """Effective cost includes every metered proxy helper stage."""
    pricing = PricingModel(
        provider="test",
        input_full=1.0,
        input_cache_hit=0.1,
        input_cache_miss=1.0,
        output=2.0,
        helper_input=0.4,
        helper_output=1.6,
        helper_cache_hit=0.1,
    )
    results = [
        {
            "turn": 1,
            "direct": {"input_tokens": 0, "output_tokens": 0},
            "trace": {
                "turn": 1,
                "extractor_prompt_tokens": 100_000,
                "extractor_completion_tokens": 10_000,
                "embedding_tokens": 20_000,
            },
        }
    ]
    background = [{
        "helper_telemetry_available": True,
        "prompt_tokens_used": 30_000,
        "completion_tokens_used": 5_000,
        "cached_tokens_used": 20_000,
    }]

    results[0]["trace"]["helper_telemetry_available"] = True
    summary = _compute_cost_summary(
        results, pricing, background, background_settled=True,
    )

    # Inputs: 130K * $0.40/M + 20K cached * $0.10/M;
    # outputs: 15K * $1.60/M.
    assert summary["helper_cost"] == pytest.approx(0.078, abs=1e-6)
    assert summary["total_effective_cost_usd"] == pytest.approx(0.078, abs=1e-6)
    assert summary["helper_prompt_tokens"] == 150_000
    assert summary["helper_completion_tokens"] == 15_000
    assert summary["helper_total_tokens"] == 165_000
    assert summary["helper_usage"]["background_prompt_tokens"] == 30_000
    assert summary["helper_usage"]["background_cached_tokens"] == 20_000
    assert summary["helper_cost_complete"] is True
    assert summary["background_helper_telemetry_complete"] is True
    assert summary["background_helper_settled"] is True


def test_cost_summary_reports_extractor_usage_by_model() -> None:
    pricing = PricingModel(
        provider="test",
        input_full=1.0,
        input_cache_hit=0.1,
        input_cache_miss=1.0,
        output=2.0,
        helper_input=0.4,
        helper_output=1.6,
        helper_cache_hit=0.1,
    )
    call = {
        "model": "gpt-4.1-nano",
        "prompt_tokens": 100,
        "cached_tokens": 40,
        "completion_tokens": 25,
    }
    results = [{
        "turn": 1,
        "direct": {"input_tokens": 0, "output_tokens": 0},
        "trace": {
            "turn": 1,
            "helper_telemetry_available": True,
            "extractor_prompt_tokens": 100,
            "extractor_cached_tokens": 40,
            "extractor_completion_tokens": 25,
            "extractor_cache_calls": [call],
        },
    }]

    summary = _compute_cost_summary(results, pricing)

    assert summary["extractor_model_usage"] == {
        "gpt-4.1-nano": {
            "calls": 1,
            "prompt_tokens": 100,
            "cached_tokens": 40,
            "completion_tokens": 25,
        }
    }


def test_background_helper_cost_fails_closed_without_telemetry_marker() -> None:
    """A settled worker is not complete when its pass dropped token usage."""
    pricing = PricingModel(
        provider="test",
        input_full=1.0,
        input_cache_hit=0.1,
        input_cache_miss=1.0,
        output=2.0,
        helper_input=0.4,
        helper_output=1.6,
    )
    results = [{
        "turn": 1,
        "direct": {"input_tokens": 0, "output_tokens": 0},
        "trace": {"turn": 1, "helper_telemetry_available": True},
    }]

    summary = _compute_cost_summary(
        results,
        pricing,
        [{"prompt_tokens_used": 0, "completion_tokens_used": 0}],
        background_settled=True,
    )

    assert summary["background_helper_telemetry_complete"] is False
    assert summary["helper_cost_complete"] is False


def test_benchmarks_report_includes_direct_baseline_and_cache_caveat(tmp_path: Path) -> None:
    """The markdown report can compare against direct-arm files but caveats missing cache data."""
    direct = {
        "scenario": "long_agent",
        "arm": "direct",
        "budget": None,
        "summary": {
            "total_direct_input_tokens": 1_000,
            "total_proxy_input_tokens": 1_000,
            "overall_savings_ratio": 0.0,
            "total_effective_cost_usd": 1.0,
            "cache_data_available": False,
        },
    }
    proxy = {
        "scenario": "long_agent",
        "arm": "proxy_plus_filter",
        "budget": None,
        "summary": {
            "total_direct_input_tokens": 1_000,
            "total_proxy_input_tokens": 500,
            "overall_savings_ratio": 0.5,
            "total_effective_cost_usd": 0.5,
            "cache_data_available": True,
        },
    }

    (tmp_path / "benchmark_long_agent_direct.json").write_text(json.dumps(direct), encoding="utf-8")
    (tmp_path / "benchmark_long_agent_proxy_plus_filter.json").write_text(json.dumps(proxy), encoding="utf-8")

    out_path = tmp_path / "BENCHMARKS.md"
    write_benchmarks_md(tmp_path, out_path)

    report = out_path.read_text(encoding="utf-8")
    assert "| long_agent | direct | default |" in report
    assert "| long_agent | proxy_plus_filter | default |" in report
    assert "INCONCLUSIVE (no cache data)" in report
    assert "PROXY CHEAPER" not in report


def test_print_summary_keeps_header_without_cost(capsys: pytest.CaptureFixture[str]) -> None:
    """Pricing remains optional; no-cost summaries still render their table header."""
    data = {
        "scenario": "long_agent",
        "budget": None,
        "arm": "direct",
        "turns_run": 1,
        "turns_total": 1,
        "aborted": False,
        "summary": {
            "total_direct_input_tokens": 100,
            "total_proxy_input_tokens": 100,
            "total_savings_tokens": 0,
            "overall_savings_ratio": 0.0,
            "collapsed_turns": [],
            "collapse_rate": 0.0,
        },
        "turns": [
            {
                "turn": 1,
                "direct": {"input_tokens": 100, "output_tokens": 20, "latency_ms": 10},
                "arm": {"input_tokens": 100, "output_tokens": 20, "latency_ms": 10},
                "trace": {
                    "input_tokens": 100,
                    "rewritten_tokens": 100,
                    "savings_tokens": 0,
                    "savings_ratio": 0.0,
                    "assembly_mode": "direct",
                    "facts_stored": 0,
                },
            }
        ],
    }

    print_summary(data)

    output = capsys.readouterr().out
    assert "Direct In" in output
    assert "Arm In" in output


def test_print_summary_handles_all_deferred_probes(capsys: pytest.CaptureFixture[str]) -> None:
    """A run whose probes were all tool calls still has a printable summary."""
    data = {
        "scenario": "tool_heavy",
        "budget": None,
        "arm": "proxy_plus_filter_phase1",
        "turns_run": 0,
        "turns_total": 0,
        "aborted": False,
        "summary": {
            "total_direct_input_tokens": 0,
            "total_proxy_input_tokens": 0,
            "total_savings_tokens": 0,
            "overall_savings_ratio": 0.0,
        },
        "quality": {"total_probes": 2, "evaluated_probes": 0},
        "turns": [],
    }

    print_summary(data)

    output = capsys.readouterr().out
    assert "Evaluated probes:        0" in output
    assert "Recall:                  n/a (all probes deferred)" in output
