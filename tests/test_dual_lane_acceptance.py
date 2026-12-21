"""Offline tests for the pure dual-lane acceptance module."""

from __future__ import annotations

import copy
import socket
from pathlib import Path

import pytest

from archolith_bench.context_proxy import proxy
from archolith_bench.context_proxy.dual_lane_acceptance import (
    evaluate_dual_lane_acceptance,
    summarize_dual_lane,
)
from archolith_bench.core.arms import ARMS
from archolith_bench.core.scenario import Scenario


def _passing_run() -> dict:
    return {
        "arm": "proxy_plus_filter_dual_lane",
        "bootstrap": {"orientation_score": 0.9},
        "fact_probes": [
            {"direct_recall": 0.90, "arm_recall": 0.88},
        ],
        "summary": {
            "total_direct_input_tokens": 1000,
            "total_proxy_input_tokens": 1050,
            "total_cache_hit_tokens": 900,
            "total_cache_miss_tokens": 100,
        },
        "turns": [{
            "direct": {
                "input_tokens": 1000,
                "output_tokens": 100,
                "cache_hit_tokens": 800,
                "cache_miss_tokens": 200,
            },
            "arm": {"input_tokens": 1050, "output_tokens": 105},
            "trace": {
                "context_block_mode": "auto",
                "context_block_source": "deterministic",
                "context_block_digest": "abc",
                "context_block_delivered": True,
                "relevant_context_delivered": True,
                "relevant_context_chars": 80,
                "relevant_context_source": "freshness_delta+deterministic",
                "history_shaped": False,
                "history_shape_reason": "unchanged",
                "assembly_reason": "",
                "fallback_reason": "",
                "prefix_invalidated_reason": "",
                "curator_skip_reason": "",
                "bench_probe": False,
                "context_freshness_items": 2,
                "context_freshness_files": 1,
            },
        }],
    }


def test_passing_run_scores_every_check() -> None:
    result = evaluate_dual_lane_acceptance(_passing_run())
    assert result["verdict"] == "PASS"
    assert all(check["status"] == "PASS" for check in result["checks"].values())
    assert result["summary"]["context_freshness_items"] == 2
    assert result["summary"]["context_freshness_files"] == 1


def test_critical_failures_produce_fail() -> None:
    run = _passing_run()
    run["bootstrap"]["orientation_score"] = 0.2
    run["fact_probes"][0]["arm_recall"] = 0.2
    run["summary"]["total_proxy_input_tokens"] = 1500
    run["summary"]["total_cache_hit_tokens"] = 100
    run["summary"]["total_cache_miss_tokens"] = 900
    run["turns"][0]["arm"]["output_tokens"] = 150
    run["turns"][0]["trace"]["fallback_reason"] = "curator_transition cost rejection"
    run["turns"][0]["trace"]["context_block_delivered"] = False
    run["turns"][0]["trace"]["relevant_context_delivered"] = False
    result = evaluate_dual_lane_acceptance(run)
    assert result["verdict"] == "FAIL"
    assert result["checks"]["restart_orientation"]["status"] == "FAIL"
    assert result["checks"]["recall_noninferiority"]["status"] == "FAIL"
    assert result["checks"]["input_tokens"]["status"] == "FAIL"
    assert result["checks"]["cache_hit_rate"]["status"] == "FAIL"
    assert result["checks"]["curator_transition"]["status"] == "FAIL"
    assert result["checks"]["savings_cost_omissions"]["status"] == "FAIL"
    assert result["checks"]["output_tokens"]["status"] == "FAIL"


def test_missing_probes_and_cache_are_inconclusive() -> None:
    run = _passing_run()
    run["fact_probes"] = [{"deferred": True}]
    run["summary"]["total_cache_hit_tokens"] = 0
    run["summary"]["total_cache_miss_tokens"] = 0
    run["turns"][0]["direct"]["cache_hit_tokens"] = 0
    run["turns"][0]["direct"]["cache_miss_tokens"] = 0
    result = evaluate_dual_lane_acceptance(run)
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["checks"]["recall_noninferiority"]["status"] == "INCONCLUSIVE"
    assert result["checks"]["probes_evaluable"]["status"] == "INCONCLUSIVE"
    assert result["checks"]["cache_hit_rate"]["status"] == "INCONCLUSIVE"


def test_trace_preservation_uses_exact_proxy_names() -> None:
    raw = _passing_run()["turns"][0]["trace"]
    narrowed = proxy._preserve_dual_lane_trace(raw, {"assembly_mode": "curator"})
    for key, value in raw.items():
        assert narrowed[key] == value
    assert "block_source" not in narrowed
    assert "relevant_delivered" not in narrowed


def test_summary_counts_delivery_and_reasons() -> None:
    summary = summarize_dual_lane(_passing_run())
    assert summary["context_block_delivered_turns"] == 1
    assert summary["relevant_context_delivered_turns"] == 1
    assert summary["history_shape_reasons"] == {"unchanged": 1}
    assert summary["relevant_context_sources"] == {
        "freshness_delta+deterministic": 1,
    }


def test_evaluator_never_uses_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args, **kwargs):
        raise AssertionError("pure evaluator attempted network access")

    monkeypatch.setattr(socket.socket, "connect", deny)
    run = copy.deepcopy(_passing_run())
    assert evaluate_dual_lane_acceptance(run)["verdict"] == "PASS"


# ---------------------------------------------------------------------------
# Run-level wiring: run_benchmark / run_experiment
# ---------------------------------------------------------------------------


def _scenario(turns: list[str]) -> Scenario:
    return Scenario(
        name="unit",
        description="unit test scenario",
        system_prompt="You are testing.",
        turns=turns,
    )


def _patch_offline_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    *,
    completion_tokens: int = 80,
    text: str = "Finished the planned implementation and verification.",
) -> list[list[dict]]:
    calls: list[list[dict]] = []

    def fake_send_chat(client, base_url, api_key, messages, model, **kwargs):
        calls.append(list(messages))
        return text, 12.0, {
            "prompt_tokens": len(messages) * 10,
            "completion_tokens": completion_tokens,
        }

    monkeypatch.setattr(proxy, "send_chat", fake_send_chat)
    monkeypatch.setattr(
        proxy,
        "snapshot_proxy_config",
        lambda *args, **kwargs: {"mode": "test", "filter_enabled": True},
    )
    return calls


def _arm(name: str) -> dict:
    return ARMS[name]


def _dual_lane_trace(turn_id: str) -> dict:
    return {
        "turn_id": turn_id,
        "request_timestamp": proxy.time.time(),
        "assembly_mode": "curator",
        "context_block_mode": "auto",
        "context_block_source": "deterministic",
        "context_block_digest": "abc",
        "context_block_delivered": True,
        "relevant_context_delivered": True,
        "relevant_context_chars": 80,
        "relevant_context_source": "freshness_delta+deterministic",
        "history_shaped": False,
        "history_shape_reason": "unchanged",
        "assembly_reason": "",
        "fallback_reason": "",
        "prefix_invalidated_reason": "",
        "curator_skip_reason": "",
        "bench_probe": False,
        "context_freshness_items": 2,
        "context_freshness_files": 1,
    }


def _patch_dual_lane_traces(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = iter(range(1, 1000))
    monkeypatch.setattr(proxy, "get_proxy_trace", lambda *args, **kwargs: {"turns": []})
    monkeypatch.setattr(
        proxy,
        "_wait_for_new_trace_turn",
        lambda *args, **kwargs: _dual_lane_trace(f"turn-{next(counter)}"),
    )


def test_run_benchmark_dual_lane_arm_records_summary_and_acceptance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_offline_dependencies(monkeypatch)
    _patch_dual_lane_traces(monkeypatch)

    data = proxy.run_benchmark(
        _scenario(["first turn", "second turn"]),
        "proxy_plus_filter_dual_lane",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert data["turns_run"] == 2
    summary = data["dual_lane_summary"]
    assert summary["normal_turns"] == 2
    assert summary["context_block_delivered_turns"] == 2
    assert summary["relevant_context_delivered_turns"] == 2
    assert summary["context_freshness_items"] == 4
    assert summary["context_freshness_files"] == 2
    assert summary["history_shape_reasons"] == {"unchanged": 2}
    assert summary["relevant_context_sources"] == {
        "freshness_delta+deterministic": 2,
    }
    acceptance = data["dual_lane_acceptance"]
    assert acceptance["verdict"] == "INCONCLUSIVE"
    assert acceptance["checks"]["restart_orientation"]["status"] == "INCONCLUSIVE"
    assert acceptance["checks"]["recall_noninferiority"]["status"] == "INCONCLUSIVE"
    assert acceptance["checks"]["probes_evaluable"]["status"] == "INCONCLUSIVE"
    assert acceptance["checks"]["cache_hit_rate"]["status"] == "INCONCLUSIVE"
    assert acceptance["checks"]["curator_transition"]["status"] == "PASS"
    assert acceptance["checks"]["savings_cost_omissions"]["status"] == "PASS"
    assert acceptance["summary"] == summary


def test_run_benchmark_other_arms_have_no_dual_lane_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_offline_dependencies(monkeypatch)
    _patch_dual_lane_traces(monkeypatch)

    data = proxy.run_benchmark(
        _scenario(["first turn"]),
        "proxy_plus_filter",
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    assert "dual_lane_summary" not in data
    assert "dual_lane_acceptance" not in data
    assert data["turns"][0]["trace"]["context_block_delivered"] is True


def test_run_experiment_records_dual_lane_verdict_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _patch_offline_dependencies(monkeypatch)
    _patch_dual_lane_traces(monkeypatch)

    result = proxy.run_experiment(
        "dual-lane-unit",
        [_scenario(["first turn", "second turn"])],
        ["proxy_plus_filter_dual_lane", "proxy_plus_filter"],
        [None],
        proxy_url="http://proxy.test/v1",
        direct_url="http://direct.test/v1",
        model="unit-model",
        output_dir=tmp_path,
        resume=False,
        api_key="test-key",
        run_probes=False,
        run_restart=False,
    )

    metadata = result["metadata"]
    rows = {row["arm"]: row for row in metadata["results_summary"]}
    assert rows["proxy_plus_filter_dual_lane"]["dual_lane_verdict"] == "INCONCLUSIVE"
    assert rows["proxy_plus_filter"]["dual_lane_verdict"] is None
    recorded = metadata["dual_lane_acceptance"]
    assert len(recorded) == 1
    assert recorded[0]["scenario"] == "unit"
    assert recorded[0]["arm"] == "proxy_plus_filter_dual_lane"
    assert recorded[0]["verdict"] == "INCONCLUSIVE"
    assert recorded[0]["checks"]["curator_transition"]["status"] == "PASS"
    assert recorded[0]["summary"]["context_block_delivered_turns"] == 2
