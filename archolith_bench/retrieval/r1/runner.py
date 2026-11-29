"""R1 scoring: per-condition result container and the shared metric aggregation.

The BM25-hybrid ladder (``E_hybrid_a{alpha}``), its stub retriever and the win gate
were retired on 2026-11-29: Menhir removed the hybrid recall path on 2026-10-27, so
the ladder no longer tested anything real. What remains is the scorer the live
scripts (``scripts/run_r1_live.py``, ``scripts/run_r1_dummy.py``) share.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import metrics as M
from .models import R1Fixture

DEFAULT_K = 5


@dataclass
class ConditionResult:
    condition: str
    metrics: dict[str, float]
    per_query: dict[str, list[str]] = field(default_factory=dict)


def aggregate_metrics(
    fixture: R1Fixture,
    ranked_by_query: dict[str, list[str]],
    latencies: list[float],
    k: int = DEFAULT_K,
) -> dict[str, float]:
    """Compute the six headline R1 metrics (+ per-family recall) for one condition.

    Shared by the live and dummy drivers so both score identically.
    exact_string_recall / symbol_recall average only over the queries that target
    an exact string / symbol.
    """
    queries_by_id = {q.id: q for q in fixture.queries}
    memories_by_id = fixture.memories_by_id
    n = len(fixture.queries) or 1

    recall = stale = wrong = 0.0
    exact_hits: list[float] = []
    symbol_hits: list[float] = []
    family_recall: dict[str, list[float]] = {}

    for qid, ranked in ranked_by_query.items():
        q = queries_by_id[qid]
        recall += M.recall_at_k(ranked, q.support_ids, k)
        stale += M.stale_hit_rate(ranked, memories_by_id, q, k)
        wrong += M.wrong_scope_injection_rate(ranked, memories_by_id, q, k)

        es = M.exact_string_hit(ranked, memories_by_id, q, k)
        if es is not None:
            exact_hits.append(es)
        sy = M.symbol_hit(ranked, memories_by_id, q, k)
        if sy is not None:
            symbol_hits.append(sy)

        family_recall.setdefault(q.family, []).append(M.recall_at_k(ranked, q.support_ids, k))

    agg = {
        "recall_at_5": round(recall / n, 4),
        "exact_string_recall": round(_mean(exact_hits), 4),
        "symbol_recall": round(_mean(symbol_hits), 4),
        "stale_hit_rate": round(stale / n, 4),
        "wrong_scope_injection_rate": round(wrong / n, 4),
        "latency_ms": round(_mean(latencies), 4),
    }
    for family, vals in family_recall.items():
        agg[f"recall_at_5__{family}"] = round(_mean(vals), 4)
    return agg


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
