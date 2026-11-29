"""Fixture models for the R2 facet ladder (Menhir `MemoryFacetSet` + bench fixture wrappers).

The facet set mirrors menhir's R2 plan exactly:
`actor, object, operation, file, symbol, test, valid_time, learned_time,
evidence_type, source_id, repo, project, namespace, belief_bucket`.

Facets split three ways by how they are matched:
- SET facets are multi-valued (a memory can touch several files/symbols).
- SCALAR facets are single-valued scope/provenance labels.
- TEMPORAL facets are ISO-8601 strings compared lexically (same format ⇒ same
  ordering as chronological order).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# The facet vocabulary and `MemoryFacetSet` are Menhir's own (menhir.domain.facets): the
# bench measures the real product mechanism, so it does not keep a copy.
from menhir.domain.facets import (
    SCALAR_FACETS,
    SCOPE_FACETS,  # noqa: F401 - re-exported for metrics and the package API
    SET_FACETS,
    STALE_BUCKETS,
    TEMPORAL_FACETS,
    FacetedMemory,
    FacetedQuery,
    MemoryFacetSet,
)

DEFAULT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "facet_demo.json"
R2_DRAFT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "facet_r2_draft.json"
ALL_FACETS: tuple[str, ...] = SET_FACETS + SCALAR_FACETS + TEMPORAL_FACETS


def facets_from_dict(data: dict) -> MemoryFacetSet:
    """Build Menhir's `MemoryFacetSet` from fixture JSON (set facets accept a list or a scalar)."""
    kwargs: dict = {}
    for facet in SET_FACETS:
        raw = data.get(facet, [])
        if isinstance(raw, str):
            raw = [raw]
        kwargs[facet] = {str(v) for v in (raw or [])}
    for facet in (*SCALAR_FACETS, *TEMPORAL_FACETS):
        value = data.get(facet)
        kwargs[facet] = str(value) if value is not None else None
    return MemoryFacetSet(**kwargs)


def facets_to_dict(facets: MemoryFacetSet) -> dict:
    """Serialize to JSON-friendly form (sorted sets for determinism)."""
    out: dict = {}
    for facet in SET_FACETS:
        values = getattr(facets, facet)
        if values:
            out[facet] = sorted(values)
    for facet in (*SCALAR_FACETS, *TEMPORAL_FACETS):
        value = getattr(facets, facet)
        if value is not None:
            out[facet] = value
    return out


@dataclass
class Memory:
    """One hand-authored benchmark memory: raw text + gold facet labels."""

    id: str
    text: str
    facets: MemoryFacetSet = field(default_factory=MemoryFacetSet)
    superseded: bool = False

    @property
    def is_stale(self) -> bool:
        """True if explicitly superseded or parked in a non-current belief bucket."""
        return self.superseded or (self.facets.belief_bucket in STALE_BUCKETS)

    def to_faceted(self) -> FacetedMemory:
        """View as Menhir's `FacetedMemory` (the input of its index/reranker)."""
        return FacetedMemory(id=self.id, facets=self.facets, superseded=self.superseded)

    @classmethod
    def from_dict(cls, data: dict) -> "Memory":
        return cls(
            id=str(data["id"]),
            text=data.get("text", ""),
            facets=facets_from_dict(data.get("facets", {})),
            superseded=bool(data.get("superseded", False)),
        )


@dataclass
class Query:
    """One benchmark query with gold support IDs and facet constraints."""

    id: str
    text: str
    facets: MemoryFacetSet = field(default_factory=MemoryFacetSet)
    support_ids: list[str] = field(default_factory=list)
    intent: str = "current"  # current | historical | any
    required_facets: list[str] = field(default_factory=list)
    paraphrase_group: str | None = None
    note: str = ""

    def to_faceted(self) -> FacetedQuery:
        """View as Menhir's `FacetedQuery` (intent strings match `TemporalLens`)."""
        return FacetedQuery(facets=self.facets, required_facets=list(self.required_facets), intent=self.intent)

    @classmethod
    def from_dict(cls, data: dict) -> "Query":
        return cls(
            id=str(data["id"]),
            text=data.get("text", ""),
            facets=facets_from_dict(data.get("facets", {})),
            support_ids=[str(s) for s in data.get("support_ids", [])],
            intent=data.get("intent", "current"),
            required_facets=list(data.get("required_facets", [])),
            paraphrase_group=data.get("paraphrase_group"),
            note=data.get("note", ""),
        )


@dataclass
class FacetFixture:
    """A loadable benchmark fixture: a corpus of memories + a set of queries."""

    name: str
    description: str
    memories: list[Memory] = field(default_factory=list)
    queries: list[Query] = field(default_factory=list)

    @property
    def memories_by_id(self) -> dict[str, Memory]:
        return {m.id: m for m in self.memories}

    @classmethod
    def from_dict(cls, data: dict) -> "FacetFixture":
        return cls(
            name=data.get("name", "unnamed"),
            description=data.get("description", ""),
            memories=[Memory.from_dict(m) for m in data.get("memories", [])],
            queries=[Query.from_dict(q) for q in data.get("queries", [])],
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "FacetFixture":
        with open(path) as handle:
            return cls.from_dict(json.load(handle))
