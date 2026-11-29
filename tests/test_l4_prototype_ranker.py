"""BENCH PROTOTYPE ranking (not Menhir): pure-Python behavior of the labelled prototype."""

from __future__ import annotations

from archolith_bench.artifacts.l4.prototype_ranker import rank_rows


def _row(aid, summary, body="", anchors=()):
    return {"artifact_id": aid, "summary": summary, "body": body, "anchors": list(anchors)}


def test_anchor_outranks_topic_only() -> None:
    rows = [_row("b", "floor recall", anchors=["x.py"]), _row("a", "floor recall dropping")]
    assert [r["artifact_id"] for r in rank_rows(rows, text="floor recall", anchors=["x.py"])] == ["b", "a"]


def test_body_tokens_count() -> None:
    rows = [_row("a", "unrelated", body="the similarity floor")]
    assert [r["artifact_id"] for r in rank_rows(rows, text="similarity floor")] == ["a"]


def test_no_signal_is_dropped_and_limit_applies() -> None:
    rows = [_row("a", "zzz"), _row("b", "floor"), _row("c", "floor")]
    assert [r["artifact_id"] for r in rank_rows(rows, text="floor", limit=1)] == ["b"]
