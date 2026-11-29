"""Retrievers for the R1 ladder.

A retriever maps one query to a ranked list of memory ids (plus latency and an
optional R0 trace). The only implementation is ``MenhirLiveRetriever``, the real
seam: it wraps a seeded menhir ``RecallService`` and runs ``recall(trace=True)``
under a ``RetrievalTuningConfig``, returning the ranked node uuids and the R0
trace. Needs a throwaway Neo4j + an embedder (see ``scripts/run_r1_live.py``).
The offline ``StubRetriever`` was retired on 2026-11-29 with the hybrid ladder.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from .models import R1Query

if TYPE_CHECKING:  # pragma: no cover - typing only
    from menhir.services.recall_service import RecallService


@dataclass
class RankResult:
    ranked_ids: list[str]
    latency_ms: float
    trace: dict[str, Any] | None = None


class Retriever(Protocol):
    name: str

    def rank(self, query: R1Query, k: int) -> RankResult: ...


@dataclass
class MenhirLiveRetriever:
    """Live seam: rank via menhir ``recall(trace=True)`` under a tuning config.

    ``recall_service`` must already be wired to a seeded (throwaway) graph. Each
    instance pins one ``RetrievalTuningConfig`` (a ladder condition). The returned
    ``ranked_ids`` are graph node uuids; ``trace`` is the serialized R0
    ``RetrievalTrace``. Map uuids back to fixture support ids upstream.
    """

    recall_service: "RecallService"
    tuning: Any  # menhir RetrievalTuningConfig (imported lazily by the caller)
    group_ids: list[str] | None = None
    candidate_k: int = 50
    uuid_to_id: dict[str, str] | None = None  # graph node uuid -> fixture memory id
    name: str = "menhir_live"

    def rank(self, query: R1Query, k: int) -> RankResult:
        import asyncio

        namespace = self.group_ids[0] if self.group_ids else None
        start = time.perf_counter()
        result = asyncio.run(
            self.recall_service.recall(
                query.text,
                limit=self.candidate_k,  # full ranking; metrics slice top-k after id-mapping
                candidate_k=self.candidate_k,
                namespace=namespace,
                tuning=self.tuning,
                trace=True,
                # A benchmark must not mutate the graph it measures. recall() defaults to
                # update_access=True, which touches last_accessed, reinforces edge weights,
                # and schedules rehydration -- so a later condition would run against a graph
                # that earlier conditions modified, making multi-condition results depend on
                # execution order. update_access=False makes recall a pure read.
                update_access=False,
            )
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        ranked = self._to_fixture_ids([r.uuid for r in result.results])
        return RankResult(ranked_ids=ranked, latency_ms=latency_ms, trace=_trace_to_dict(result.trace))

    def _to_fixture_ids(self, uuids: list[str]) -> list[str]:
        """Map graph node uuids -> fixture memory ids (dedup, preserve order).

        When no grounding map is set, return the raw uuids unchanged. Unmapped
        uuids are dropped (a retrieved node with no fixture provenance is not a
        gold support candidate).
        """
        if self.uuid_to_id is None:
            return uuids
        out: list[str] = []
        seen: set[str] = set()
        for u in uuids:
            mid = self.uuid_to_id.get(u)
            if mid is not None and mid not in seen:
                seen.add(mid)
                out.append(mid)
        return out


def _trace_to_dict(trace: Any) -> dict[str, Any] | None:
    """Serialize a menhir RetrievalTrace to JSON-able dict (enum -> value)."""
    if trace is None:
        return None
    return {
        "query": trace.query,
        "preset": trace.preset,
        "total_ms": trace.total_ms,
        "phases": dict(trace.phases),
        "candidates": [
            {
                "uuid": c.uuid,
                "source": getattr(c.source, "value", c.source),
                "similarity": c.similarity,
                "survived_floor": c.survived_floor,
                "final_score": c.final_score,
                "rank": c.rank,
                "bm25_rank": c.bm25_rank,
                "cosine_rank": c.cosine_rank,
                "content_rank": getattr(c, "content_rank", None),
                "content_cosine": getattr(c, "content_cosine", None),
                "contributing_sources": sorted(
                    getattr(source, "value", source)
                    for source in getattr(c, "contributing_sources", ())
                ),
            }
            for c in trace.candidates
        ],
    }
