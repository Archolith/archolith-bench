"""Live L4 ladder against a throwaway Neo4j. Skipped unless BENCH_L4_NEO4J_URI is set.

Needs Menhir importable (CI pin on PYTHONPATH or MENHIR_ROOT), the neo4j driver, and
BENCH_L4_NEO4J_PASSWORD. Writes and deletes only ``l4b_`` prefixed artifact nodes.
"""

from __future__ import annotations

import os

import pytest

from archolith_bench.artifacts.l4.models import ArtifactFixture
from archolith_bench.artifacts.l4.runner import DEFAULT_FIXTURE, run_l4_benchmark
from archolith_bench.core.menhir_source import ensure_menhir_importable

URI = os.environ.get("BENCH_L4_NEO4J_URI")

pytestmark = pytest.mark.skipif(not URI, reason="BENCH_L4_NEO4J_URI not set (live throwaway Neo4j only)")


@pytest.fixture(scope="module")
def result() -> dict:
    from archolith_bench.core.targets import assert_not_prod

    assert_not_prod(URI)
    ensure_menhir_importable()
    return run_l4_benchmark(
        ArtifactFixture.from_file(DEFAULT_FIXTURE), neo4j_uri=URI,
        neo4j_user=os.environ.get("BENCH_L4_NEO4J_USER", "neo4j"),
        neo4j_password=os.environ["BENCH_L4_NEO4J_PASSWORD"],
    )


def test_menhir_seeding_realises_the_declared_states(result) -> None:
    assert all(not r["mismatches"] for r in result["seed_reports"])


def test_candidates_stay_hypotheses_and_superseded_reads_historical(result) -> None:
    brief = result["tasks"][0]["conditions"]["with_l4"]["brief"]
    fact_ids = {i["artifact_id"] for b in ("failed_approaches", "decisions", "risks") for i in brief[b]}
    assert not ({"floor_guess", "floor_hunch", "old_floor"} & fact_ids)
    assert "old_floor" in {i["artifact_id"] for i in brief["stale_or_contradicted"]}


def test_without_l4_has_no_artifacts(result) -> None:
    assert result["tasks"][0]["conditions"]["without_l4"]["returned_ids"] == []


def test_prototypes_are_labelled_and_outside_the_menhir_arms(result) -> None:
    assert result["bench_prototypes"]
    for entry in result["bench_prototypes"]:
        assert entry["menhir"] is False and entry["status"] == "investigate"
    assert set(result["tasks"][0]["conditions"]) == {"without_l4", "with_l4"}
