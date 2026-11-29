"""Bench-side scoring of recorded Menhir rows (canned dicts: plumbing, not a result)."""

from __future__ import annotations

from archolith_bench.artifacts.l4.brief import build_brief
from archolith_bench.artifacts.l4.runner import L4Task, _corpus_for, _strip, score_brief
from archolith_bench.artifacts.l4.models import ArtifactFixture
from archolith_bench.artifacts.l4.runner import DEFAULT_FIXTURE

_EV = [{"kind": "git", "ref": "e8da67d"}]


def _row(aid, typ, status, superseded_by=None, evidence=_EV):
    return {"artifact_id": aid, "type": typ, "summary": f"{aid} summary", "body": "", "status": status,
            "source": "human", "anchors": ["scoring_service.py"], "superseded_by": superseded_by,
            "evidence": list(evidence)}


_TASK = L4Task.from_dict({"id": "t", "text": "tighten the floor", "anchors": ["scoring_service.py"],
                          "gold_failure": "floor_fail", "gold_decision": "floor_fix",
                          "gold_historical": "old_floor"})
_FULL = [_row("floor_fail", "failure", "trusted"), _row("floor_fix", "decision", "trusted"),
         _row("old_floor", "decision", "historical", superseded_by="floor_fix")]


def test_full_corpus_rows_score_one_on_the_flip_metrics() -> None:
    m = score_brief(build_brief(task=_TASK.text, rows=_FULL), _TASK)
    assert m["failed_approach_surfaced"] == 1.0 and m["first_action_quality"] == 1.0
    assert m["evidence_present"] == 1.0 and m["stale_or_conflict_flagged"] == 1.0
    assert m["decision_accuracy_per_token"] > 0.0


def test_empty_rows_score_zero_on_the_flip_metrics() -> None:
    m = score_brief(build_brief(task=_TASK.text, rows=[]), _TASK)
    assert m["failed_approach_surfaced"] == 0.0 and m["first_action_quality"] == 0.0
    assert m["decision_accuracy_per_token"] == 0.0


def test_fact_without_evidence_fails_the_evidence_invariant() -> None:
    rows = [_row("floor_fail", "failure", "trusted", evidence=[])]
    assert score_brief(build_brief(task=_TASK.text, rows=rows), _TASK)["evidence_present"] == 0.0


def test_superseded_gold_surfaced_as_current_fact_is_not_flagged() -> None:
    rows = [_row("old_floor", "decision", "trusted")]
    assert score_brief(build_brief(task=_TASK.text, rows=rows), _TASK)["stale_or_conflict_flagged"] == 0.0


def test_strip_drops_foreign_rows_and_maps_ids_back() -> None:
    rows = [_row("p_a", "failure", "trusted"), _row("other_b", "failure", "trusted"),
            _row("p_c", "decision", "historical", superseded_by="p_a")]
    out = _strip(rows, "p_")
    assert [r["artifact_id"] for r in out] == ["a", "c"]
    assert out[1]["superseded_by"] == "a"


def test_baseline_ids_define_the_without_l4_corpus() -> None:
    fixture = ArtifactFixture.from_file(DEFAULT_FIXTURE)
    task = L4Task.from_dict({"id": "t", "text": "x", "baseline_ids": ["floor_fail"]})
    assert [a.id for a in _corpus_for("without_l4", fixture.artifacts, task)] == ["floor_fail"]
    assert len(_corpus_for("with_l4", fixture.artifacts, task)) == len(fixture.artifacts)
