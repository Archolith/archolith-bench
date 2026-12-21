"""Focused regressions for proxy-suite remediation fixes."""

from __future__ import annotations

import argparse
import inspect

from archolith_bench.cli import _add_common_proxy_args
from archolith_bench.context_proxy.proxy import (
    _build_run_summary,
    _compute_upstream_input_reduction_ratio,
    _select_new_trace_turn,
    run_benchmark,
    run_experiment,
)
from archolith_bench.context_proxy.stack import run_stack_suite


def test_trace_turn_selection_uses_request_identity_not_loop_index():
    turns = [
        {"turn_id": "old", "turn_number": 8, "request_timestamp": 100.0},
        {"turn_id": "new", "turn_number": 1, "request_timestamp": 201.0},
    ]

    selected = _select_new_trace_turn(turns, {"old"}, request_started_at=200.0)
    assert selected is not None
    assert selected["turn_id"] == "new"


def test_trace_turn_selection_never_falls_back_to_stale_turn():
    turns = [{"turn_id": "old", "turn_number": 2, "request_timestamp": 100.0}]

    assert _select_new_trace_turn(turns, {"old"}, request_started_at=200.0) is None


def test_upstream_input_reduction_ratio_uses_direct_baseline():
    assert _compute_upstream_input_reduction_ratio(10_000, 6_000) == 0.4
    assert _compute_upstream_input_reduction_ratio(0, 6_000) == 0.0


def test_common_proxy_args_expose_gate_v2_and_poll_defaults():
    parser = argparse.ArgumentParser()
    _add_common_proxy_args(parser)

    args = parser.parse_args([])

    assert args.poll_interval == 3.0
    assert args.recall_margin == 0.05
    assert args.kill_criterion is None


def test_common_proxy_args_preserve_legacy_gate_opt_in():
    parser = argparse.ArgumentParser()
    _add_common_proxy_args(parser)

    args = parser.parse_args(["--kill-criterion", "0.1"])

    assert args.recall_margin == 0.05
    assert args.kill_criterion == 0.1


def test_proxy_entrypoints_accept_poll_interval():
    assert inspect.signature(run_benchmark).parameters["poll_interval_s"].default == 3.0
    assert inspect.signature(run_experiment).parameters["poll_interval_s"].default == 3.0
    assert inspect.signature(run_stack_suite).parameters["poll_interval_s"].default == 3.0


def test_experiment_keeps_legacy_kill_criterion_positional_slot():
    parameters = list(inspect.signature(run_experiment).parameters)

    assert parameters.index("kill_criterion") < parameters.index("recall_margin")


def test_build_run_summary_separates_internal_and_upstream_savings():
    results = [
        {
            "turn": 1,
            "direct": {"input_tokens": 100},
            "arm": {"input_tokens": 60, "output_tokens": 10},
            "trace": {"savings_tokens": 70},
        }
    ]

    summary = _build_run_summary(results, total_savings=70, pricing=None)

    assert summary["overall_savings_ratio"] == 0.7
    assert summary["upstream_input_reduction_ratio"] == 0.4
    assert summary["collapsed_turns"] == [1]
