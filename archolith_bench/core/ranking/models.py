"""Shared ranking interface objects (menhir R4-R7 retrieval altitude).

This mirrors the interface in menhir's `docs/research/oracle-amplified-retrieval.md`
(per-candidate evidence scoring) and the runtime contract in
`oracle-runtime-interfaces.md`: `QueryContext`, `CandidateMemory`, `OracleResult` and
`OraclePacket` are immutable value objects, so oracle execution stays thread-safe and
deterministic by construction.

Shared by the oracle and intent benchmarks (`retrieval/oracle`, `retrieval/intent`),
which keep their own fixture models. Pure Python; nothing here is wired into menhir
production.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping

# Scope keys define *where* a memory lives. A disagreement on any of these between
# query and candidate is the wrong-scope signal.
SCOPE_KEYS: tuple[str, ...] = ("repo", "branch", "project", "namespace")

# Belief buckets that mark a memory as no-longer-current. Under a current-intent
# query these are stale and should be suppressed for current truth.
STALE_BUCKETS: frozenset[str] = frozenset({"historical", "anergic", "blocked"})

# Evidence kinds ordered weakest -> strongest for the EvidenceOracle.
INFERRED_EVIDENCE: frozenset[str] = frozenset({"agent_inference"})
STRONG_EVIDENCE: frozenset[str] = frozenset({"git", "test", "user"})


class OraclePolarity(str, Enum):
    """Whether an oracle's evidence supports, contradicts, or is absent."""

    SUPPORT = "support"
    CONTRADICT = "contradict"
    MISSING = "missing"
    NEUTRAL = "neutral"


class OracleTarget(str, Enum):
    """Which retrieval property the oracle is speaking to."""

    RELEVANCE = "relevance"
    CURRENTNESS = "currentness"
    HISTORICALITY = "historicality"
    CONFLICT = "conflict"
    SCOPE = "scope"
    SAFETY = "safety"


class Role(str, Enum):
    """Role-specific logits the combiner maintains (not a single hidden score)."""

    RELEVANT = "relevant"
    CURRENT = "current"
    HISTORICAL = "historical"
    CONFLICT = "conflict"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class QueryContext:
    """Immutable query snapshot handed to every oracle.

    Extends the `oracle-amplified-retrieval.md` shape: file/symbol/test are tuples
    here (a query can touch several) rather than a single string.
    """

    text: str
    intent: str = "current"  # current | historical | any
    as_of_time: str | None = None
    repo: str | None = None
    branch: str | None = None
    project: str | None = None
    namespace: str | None = None
    files: tuple[str, ...] = ()
    symbols: tuple[str, ...] = ()
    tests: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateMemory:
    """Immutable candidate handed to every oracle.

    Oracles read `metadata` (a prefetched snapshot) — they never fetch the world.
    Known metadata keys: repo, branch, project, namespace, files, symbols, tests,
    valid_at, invalid_at, created_at, superseded, belief_bucket, evidence_kinds,
    conflict_group, similarity (precomputed real cosine; SemanticOracle prefers it).
    """

    id: str
    content: str
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class OracleResult:
    """One oracle's evidence about one candidate. Evidence, never final truth."""

    oracle: str
    probability: float
    confidence: float = 1.0
    polarity: OraclePolarity = OraclePolarity.SUPPORT
    target: OracleTarget = OracleTarget.RELEVANCE
    directness: float = 1.0
    scope_match: float = 1.0
    source_family: str = "semantic"
    note: str = ""


@dataclass
class OraclePacket:
    """Per-candidate reduction of all oracle results (the R7 OraclePacket).

    This is the retrieval-shaped evidence packet — NOT the task-shaped
    ColdStartBrief (see oracle-runtime-interfaces.md).
    """

    candidate_id: str
    results: list[OracleResult]
    role_logits: dict[str, float]
    combined_probability: float
    uncertainty: float
    rationale: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "role_logits": {k: round(v, 4) for k, v in self.role_logits.items()},
            "combined_probability": round(self.combined_probability, 4),
            "uncertainty": round(self.uncertainty, 4),
            "rationale": self.rationale,
        }
