"""Tests for the R1 shared scorer (aggregate_metrics)."""

from __future__ import annotations

from pathlib import Path

from archolith_bench.retrieval.r1.models import R1Fixture, R1Memory, R1Query
from archolith_bench.retrieval.r1.runner import ConditionResult, aggregate_metrics

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO = REPO_ROOT / "archolith_bench" / "retrieval" / "r1" / "fixtures" / "r1_demo.json"


def _tiny_fixture() -> R1Fixture:
    return R1Fixture(
        name="tiny",
        description="t",
        memories=[
            R1Memory(id="hit", text="alpha beta gamma symbol Foo.bar", symbols={"Foo.bar"}),
            R1Memory(id="noise", text="delta epsilon zeta"),
        ],
        queries=[
            R1Query(id="q1", text="alpha beta", family="symbol_name_query", support_ids=["hit"]),
        ],
    )


def test_aggregate_metrics_scores_hit_and_miss() -> None:
    fixture = _tiny_fixture()
    good = aggregate_metrics(fixture, {"q1": ["hit", "noise"]}, [1.0], k=5)
    bad = aggregate_metrics(fixture, {"q1": ["noise"]}, [1.0], k=5)
    assert good["recall_at_5"] == 1.0
    assert bad["recall_at_5"] == 0.0
    assert good["recall_at_5__symbol_name_query"] == 1.0
    assert good["latency_ms"] == 1.0


def test_condition_result_defaults() -> None:
    res = ConditionResult(condition="A_current", metrics={})
    assert res.per_query == {}


def test_demo_fixture_loads_and_scores_all_headline_metrics() -> None:
    fixture = R1Fixture.from_file(DEMO)
    assert len(fixture.memories) > 0 and len(fixture.queries) > 0
    ranked = {q.id: list(q.support_ids) for q in fixture.queries}
    metrics = aggregate_metrics(fixture, ranked, [0.0])
    for key in (
        "recall_at_5",
        "exact_string_recall",
        "symbol_recall",
        "stale_hit_rate",
        "wrong_scope_injection_rate",
        "latency_ms",
    ):
        assert key in metrics
    assert metrics["recall_at_5"] == 1.0
