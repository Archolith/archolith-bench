import copy
import socket

from archolith_bench.suites.dual_lane_acceptance import (
    evaluate_dual_lane_acceptance,
    summarize_dual_lane,
)
from archolith_bench.suites.proxy import _preserve_dual_lane_trace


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
    narrowed = _preserve_dual_lane_trace(raw, {"assembly_mode": "curator"})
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


def test_evaluator_never_uses_network(monkeypatch) -> None:
    def deny(*args, **kwargs):
        raise AssertionError("pure evaluator attempted network access")

    monkeypatch.setattr(socket.socket, "connect", deny)
    run = copy.deepcopy(_passing_run())
    assert evaluate_dual_lane_acceptance(run)["verdict"] == "PASS"
