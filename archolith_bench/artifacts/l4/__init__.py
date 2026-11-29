"""Live L4 institutional-artifact ladder against Menhir's real ArtifactService.

Artifacts are seeded through Menhir's ``ArtifactService`` and read back through
``MemoryGraphAdapter.find_artifacts`` on a throwaway Neo4j. The brief bucketing and scoring in
this package are bench-side scoring of Menhir's rows. ``prototype_ranker`` is a labelled bench
prototype, not Menhir. Nothing here imports Menhir at package import time.
"""

from __future__ import annotations

from .brief import BriefItem, ColdStartBriefV0, Epistemic, build_brief
from .models import ArtifactFixture, FixtureArtifact
from .runner import CONDITIONS, METRIC_KEYS, L4Task, run_l4_benchmark, score_brief

__all__ = [
    "CONDITIONS",
    "METRIC_KEYS",
    "ArtifactFixture",
    "BriefItem",
    "ColdStartBriefV0",
    "Epistemic",
    "FixtureArtifact",
    "L4Task",
    "build_brief",
    "run_l4_benchmark",
    "score_brief",
]
