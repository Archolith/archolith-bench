"""Bench-side bucketing of recorded Menhir artifact rows (canned dicts: plumbing, not a result)."""

from __future__ import annotations

from archolith_bench.artifacts.l4.brief import Epistemic, build_brief

_EV = [{"kind": "git", "ref": "e8da67d"}]


def _row(aid, typ, summary, status, anchors=("scoring_service.py",), superseded_by=None, evidence=_EV):
    return {"artifact_id": aid, "type": typ, "summary": summary, "body": "", "status": status,
            "source": "human", "anchors": list(anchors), "superseded_by": superseded_by,
            "evidence": list(evidence)}


def _rows() -> list[dict]:
    return [
        _row("floor_fail", "failure", "fixed cosine similarity floor dropped facet candidates", "trusted"),
        _row("floor_fix", "decision", "rank facet candidates instead of applying a fixed floor", "trusted"),
        _row("floor_guess", "failure", "maybe the floor interacts with recency", "candidate"),
        _row("old_floor", "decision", "use a fixed cosine floor", "historical", superseded_by="floor_fix"),
    ]


def _brief():
    return build_brief(task="tighten the cosine similarity floor", rows=_rows())


def test_trusted_failure_is_a_fact_with_evidence() -> None:
    brief = _brief()
    item = next(i for i in brief.failed_approaches if i.artifact_id == "floor_fail")
    assert item.epistemic is Epistemic.FACT
    assert item.evidence_refs == ("git:e8da67d",)


def test_candidate_is_a_hypothesis_never_a_fact() -> None:
    brief = _brief()
    assert "floor_guess" in [i.artifact_id for i in brief.hypotheses]
    assert all(i.epistemic is Epistemic.HYPOTHESIS for i in brief.hypotheses)
    assert "floor_guess" not in [i.artifact_id for i in brief.facts()]


def test_historical_is_flagged_stale_not_current() -> None:
    brief = _brief()
    assert "old_floor" in [i.artifact_id for i in brief.stale_or_contradicted]
    assert "old_floor" not in [i.artifact_id for i in brief.facts()]


def test_superseded_by_alone_marks_historical() -> None:
    rows = [_row("x", "decision", "s", "trusted", superseded_by="y")]
    assert [i.artifact_id for i in build_brief(task="t", rows=rows).stale_or_contradicted] == ["x"]


def test_recommended_first_action_avoids_failure_prefers_corrective() -> None:
    rec = _brief().recommended_first_action
    assert rec is not None and "floor_fail" in rec and "Avoid" in rec and "floor_fix" in rec


def test_no_recommendation_without_a_trusted_failure() -> None:
    assert build_brief(task="t", rows=[_row("g", "failure", "s", "candidate")]).recommended_first_action is None


def test_row_order_is_preserved() -> None:
    rows = [_row("b", "failure", "s", "trusted"), _row("a", "failure", "s", "trusted")]
    assert [i.artifact_id for i in build_brief(task="t", rows=rows).failed_approaches] == ["b", "a"]


def test_render_is_token_countable() -> None:
    brief = _brief()
    assert brief.token_count() > 0 and "TASK:" in brief.render()
