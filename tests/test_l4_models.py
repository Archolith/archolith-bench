"""Fixture dataclasses only; trust logic lives in Menhir."""

from __future__ import annotations

from archolith_bench.artifacts.l4.models import ArtifactFixture, FixtureArtifact
from archolith_bench.artifacts.l4.runner import DEFAULT_FIXTURE


def test_fixture_loads() -> None:
    fx = ArtifactFixture.from_file(DEFAULT_FIXTURE)
    assert fx.name == "l4_failure_demo"
    assert len(fx.artifacts) == 6 and len(fx.tasks) == 1


def test_artifact_from_dict_defaults() -> None:
    a = FixtureArtifact.from_dict({"id": "x", "type": "failure", "summary": "s"})
    assert a.status == "candidate" and a.source == "human" and a.evidence == [] and a.superseded_by is None


def test_superseded_link_is_carried() -> None:
    fx = ArtifactFixture.from_file(DEFAULT_FIXTURE)
    old = next(a for a in fx.artifacts if a.id == "old_floor")
    assert old.superseded_by == "floor_fix"
