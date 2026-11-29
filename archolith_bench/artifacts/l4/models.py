"""Fixture dataclasses for the L4 institutional-artifact ladder.

Data only. The trust policy (TRUSTED needs promotable evidence, an LLM artifact is never born
TRUSTED, superseded means historical) lives in Menhir (``menhir.domain.artifacts``,
``ArtifactService``); the bench seeds a fixture through that code and does not reimplement it.
A fixture's ``status`` is the state the corpus is *expected* to reach once Menhir has captured,
promoted and superseded it; the runner checks the realised graph against it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FixtureArtifact:
    """One artifact as the fixture declares it (not a Menhir object)."""

    id: str
    type: str
    summary: str
    body: str = ""
    status: str = "candidate"          # expected end state: candidate | trusted | historical
    source: str = "human"              # human | llm
    evidence: list[dict] = field(default_factory=list)
    anchors: list[str] = field(default_factory=list)
    supersedes: str | None = None
    superseded_by: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "FixtureArtifact":
        return cls(
            id=str(data["id"]),
            type=str(data["type"]),
            summary=data.get("summary", ""),
            body=data.get("body", ""),
            status=str(data.get("status", "candidate")),
            source=str(data.get("source", "human")),
            evidence=[dict(e) for e in data.get("evidence", [])],
            anchors=[str(a) for a in data.get("anchors", [])],
            supersedes=data.get("supersedes"),
            superseded_by=data.get("superseded_by"),
        )


@dataclass
class ArtifactFixture:
    """A loadable corpus of artifacts + tasks for the L4 benchmark."""

    name: str
    description: str
    artifacts: list[FixtureArtifact] = field(default_factory=list)
    tasks: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "ArtifactFixture":
        return cls(
            name=data.get("name", "unnamed"),
            description=data.get("description", ""),
            artifacts=[FixtureArtifact.from_dict(a) for a in data.get("artifacts", [])],
            tasks=list(data.get("tasks", [])),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "ArtifactFixture":
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))
