"""Fixture models for the oracle benchmark (menhir R4-R7, bench-first).

The hand-authored benchmark corpus and queries with known support ids
(`OracleMemory`, `OracleQuery`, `OracleFixture`). The interface objects they project
are Menhir's own (`menhir.domain.oracles`): the bench runs the product oracle code, not a copy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from menhir.domain.oracles import CandidateMemory, QueryContext

# Fixture-labelling data (gold "is this memory stale" for the stale-hit metrics). Not a
# ranking rule: Menhir's TemporalOracle derives staleness from timestamps / `superseded`.
STALE_BUCKETS: frozenset[str] = frozenset({"historical", "anergic", "blocked"})

DEFAULT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "oracle_demo.json"


@dataclass
class OracleMemory:
    """One hand-authored benchmark memory: text + the metadata oracles read."""

    id: str
    text: str = ""
    repo: str | None = None
    branch: str | None = None
    project: str | None = None
    namespace: str | None = None
    files: set[str] = field(default_factory=set)
    symbols: set[str] = field(default_factory=set)
    tests: set[str] = field(default_factory=set)
    valid_at: str | None = None
    invalid_at: str | None = None
    created_at: str | None = None
    superseded: bool = False
    belief_bucket: str | None = None
    evidence_kinds: set[str] = field(default_factory=set)
    conflict_group: str | None = None
    similarity: float | None = None  # precomputed real cosine; SemanticOracle prefers it

    @property
    def is_stale(self) -> bool:
        """True if superseded or parked in a non-current belief bucket."""
        return self.superseded or (self.belief_bucket in STALE_BUCKETS)

    def to_candidate(self) -> CandidateMemory:
        """Project to the immutable CandidateMemory an oracle sees."""
        return CandidateMemory(
            id=self.id,
            content=self.text,
            metadata={
                "repo": self.repo,
                "branch": self.branch,
                "project": self.project,
                "namespace": self.namespace,
                "files": tuple(sorted(self.files)),
                "symbols": tuple(sorted(self.symbols)),
                "tests": tuple(sorted(self.tests)),
                "valid_at": self.valid_at,
                "invalid_at": self.invalid_at,
                "created_at": self.created_at,
                "superseded": self.superseded,
                "belief_bucket": self.belief_bucket,
                "evidence_kinds": tuple(sorted(self.evidence_kinds)),
                "conflict_group": self.conflict_group,
                "similarity": self.similarity,
            },
        )

    @classmethod
    def from_dict(cls, data: dict) -> "OracleMemory":
        return cls(
            id=str(data["id"]),
            text=data.get("text", ""),
            repo=data.get("repo"),
            branch=data.get("branch"),
            project=data.get("project"),
            namespace=data.get("namespace"),
            files={str(v) for v in data.get("files", [])},
            symbols={str(v) for v in data.get("symbols", [])},
            tests={str(v) for v in data.get("tests", [])},
            valid_at=data.get("valid_at"),
            invalid_at=data.get("invalid_at"),
            created_at=data.get("created_at"),
            superseded=bool(data.get("superseded", False)),
            belief_bucket=data.get("belief_bucket"),
            evidence_kinds={str(v) for v in data.get("evidence_kinds", [])},
            conflict_group=data.get("conflict_group"),
            similarity=data.get("similarity"),
        )


@dataclass
class OracleQuery:
    """One benchmark query with gold support ids and scope/structure constraints."""

    id: str
    text: str = ""
    intent: str = "current"  # current | historical | any
    as_of_time: str | None = None
    repo: str | None = None
    branch: str | None = None
    project: str | None = None
    namespace: str | None = None
    files: set[str] = field(default_factory=set)
    symbols: set[str] = field(default_factory=set)
    tests: set[str] = field(default_factory=set)
    support_ids: list[str] = field(default_factory=list)
    note: str = ""

    def to_context(self) -> QueryContext:
        return QueryContext(
            text=self.text,
            intent=self.intent,
            as_of_time=self.as_of_time,
            repo=self.repo,
            branch=self.branch,
            project=self.project,
            namespace=self.namespace,
            files=tuple(sorted(self.files)),
            symbols=tuple(sorted(self.symbols)),
            tests=tuple(sorted(self.tests)),
        )

    @classmethod
    def from_dict(cls, data: dict) -> "OracleQuery":
        return cls(
            id=str(data["id"]),
            text=data.get("text", ""),
            intent=data.get("intent", "current"),
            as_of_time=data.get("as_of_time"),
            repo=data.get("repo"),
            branch=data.get("branch"),
            project=data.get("project"),
            namespace=data.get("namespace"),
            files={str(v) for v in data.get("files", [])},
            symbols={str(v) for v in data.get("symbols", [])},
            tests={str(v) for v in data.get("tests", [])},
            support_ids=[str(s) for s in data.get("support_ids", [])],
            note=data.get("note", ""),
        )


@dataclass
class OracleFixture:
    """A loadable benchmark fixture: a corpus of memories + a set of queries."""

    name: str
    description: str
    memories: list[OracleMemory] = field(default_factory=list)
    queries: list[OracleQuery] = field(default_factory=list)

    @property
    def memories_by_id(self) -> dict[str, OracleMemory]:
        return {m.id: m for m in self.memories}

    @classmethod
    def from_dict(cls, data: dict) -> "OracleFixture":
        return cls(
            name=data.get("name", "unnamed"),
            description=data.get("description", ""),
            memories=[OracleMemory.from_dict(m) for m in data.get("memories", [])],
            queries=[OracleQuery.from_dict(q) for q in data.get("queries", [])],
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "OracleFixture":
        with open(path) as handle:
            return cls.from_dict(json.load(handle))
