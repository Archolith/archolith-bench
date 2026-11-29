"""BENCH PROTOTYPE, NOT MENHIR — under investigation (2026-11-29).

Menhir has no artifact ranker: ``MemoryOracleService`` was deleted in Menhir #953, and
``MemoryGraphAdapter.find_artifacts`` returns candidates ordered by ``artifact_id`` after a Cypher
filter that matches the artifact ``summary`` only. The bench's earlier oracle ranked artifacts
and scored ``summary + body``, and it measured better on the L4 fixture, so it is kept here as a
labelled prototype instead of being deleted.

Nothing in this module is Menhir code, and nothing here may feed the Menhir arms or any gate.
The runner reports it under ``bench_prototypes`` with ``"menhir": false, "status": "investigate"``.

Two prototype arms use it:

- ``bench_rank_over_menhir_rows``: this ranking applied to the rows ``find_artifacts`` returns
  (so the candidate set is still Menhir's summary-only match).
- ``bench_rank_over_summary_body_scan``: this ranking over a bench-side read-only Cypher scan
  that matches summary OR body (one extra read of the throwaway graph).

``tokens`` is also the bench's query construction for the Menhir arm, which takes a token list.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def tokens(text: str) -> set[str]:
    return {t for t in "".join(c.lower() if c.isalnum() else " " for c in text or "").split() if len(t) > 1}


def _overlap_coefficient(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def rank_rows(
    rows: Sequence[Mapping[str, Any]], *, text: str, anchors: Sequence[str] | None = None, limit: int = 10
) -> list[dict[str, Any]]:
    """Rank artifact rows: anchor overlap +1.0, plus topic-token overlap on summary+body. Rows with
    neither signal are dropped. Ties break on ``artifact_id``."""
    q_tokens = tokens(text)
    q_anchors = set(anchors or [])
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for row in rows:
        score = 0.0
        if q_anchors & set(row.get("anchors") or []):
            score += 1.0
        score += _overlap_coefficient(q_tokens, tokens(f"{row.get('summary', '')} {row.get('body', '')}"))
        if score > 0:
            scored.append((round(score, 4), str(row.get("artifact_id", "")), dict(row)))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [row for _, _, row in scored[:limit]]


_SCAN_CYPHER = """
MATCH (a:Entity)
WHERE a.is_artifact = true
  AND a.artifact_id STARTS WITH $prefix
  AND (
    any(x IN $anchors WHERE x IN a.artifact_anchors)
    OR any(tok IN $tokens WHERE toLower(a.summary) CONTAINS tok OR toLower(coalesce(a.content, '')) CONTAINS tok)
  )
OPTIONAL MATCH (a)-[:SUPPORTED_BY]->(e:Evidence)
WITH a, collect(CASE WHEN e IS NULL THEN NULL
                     ELSE {kind: e.kind, ref: e.ref, directness: e.directness,
                           is_structural: e.is_structural} END) AS evidence
RETURN
    a.artifact_id AS artifact_id,
    a.artifact_type AS type,
    a.summary AS summary,
    a.content AS body,
    a.artifact_status AS status,
    a.artifact_source AS source,
    a.artifact_anchors AS anchors,
    a.superseded_by AS superseded_by,
    [ev IN evidence WHERE ev IS NOT NULL] AS evidence
ORDER BY a.artifact_id
LIMIT $limit
"""


def scan_summary_body(
    neo4j: Any, *, prefix: str, query_tokens: Sequence[str], anchors: Sequence[str], limit: int = 200
) -> list[dict[str, Any]]:
    """Read-only bench-side candidate scan matching summary OR body, restricted to one run's ids."""
    rows = neo4j.execute(
        _SCAN_CYPHER,
        {"prefix": prefix, "tokens": list(query_tokens), "anchors": list(anchors), "limit": int(limit)},
    )
    return [dict(r) for r in rows]
