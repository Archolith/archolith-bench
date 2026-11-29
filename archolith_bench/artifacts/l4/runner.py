"""L4 benchmark runner: does surfacing institutional artifacts change the brief? (live Menhir)

Runs Menhir's real L4 code against a throwaway Neo4j; there is no offline mode. For each task
and condition the fixture is seeded through ``ArtifactService`` (capture, then the fixture's
promote and supersede steps) under a unique id prefix, candidates come back through
``MemoryGraphAdapter.find_artifacts`` in Menhir's returned order, and the brief is bucketed from
those rows. The prefix is then deleted.

    without_l4   only the task's ``baseline_ids`` seeded: the pre-L4 world
    with_l4      the full corpus seeded

Menhir has no artifact ranker (``MemoryOracleService`` was removed in Menhir #953), so the gated
Menhir arms use Menhir's order unranked. Two ranked variants are reported separately, under
``bench_prototypes``, as BENCH PROTOTYPE, NOT MENHIR (see ``prototype_ranker``).

Scoring (``score_brief``) is bench-side. No agent and no LLM.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .brief import ColdStartBriefV0, build_brief
from .models import ArtifactFixture, FixtureArtifact
from .prototype_ranker import rank_rows, scan_summary_body, tokens

DEFAULT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "l4_failure_demo.json"

CONDITIONS = ("without_l4", "with_l4")

METRIC_KEYS = (
    "failed_approach_surfaced",
    "evidence_present",
    "stale_or_conflict_flagged",
    "decision_accuracy_per_token",
    "first_action_quality",
)

PROTOTYPE_ARMS = {
    "bench_rank_over_menhir_rows": (
        "Bench anchor+topic(summary+body) ranking applied to the rows Menhir's find_artifacts "
        "returns (candidate set is still Menhir's summary-only match)."
    ),
    "bench_rank_over_summary_body_scan": (
        "Bench ranking over a bench-side read-only Cypher scan matching summary OR body of the "
        "throwaway graph's artifact rows."
    ),
}

LIMIT = 10


@dataclass
class L4Task:
    id: str
    text: str
    anchors: list[str] = field(default_factory=list)
    gold_failure: str | None = None
    gold_decision: str | None = None
    gold_historical: str | None = None
    baseline_ids: list[str] = field(default_factory=list)  # artifacts visible without the L4 loop

    @classmethod
    def from_dict(cls, data: dict) -> "L4Task":
        return cls(
            id=str(data["id"]),
            text=str(data.get("text", "")),
            anchors=[str(a) for a in data.get("anchors", [])],
            gold_failure=data.get("gold_failure"),
            gold_decision=data.get("gold_decision"),
            gold_historical=data.get("gold_historical"),
            baseline_ids=[str(i) for i in data.get("baseline_ids", [])],
        )

    @property
    def gold_relevant(self) -> set[str]:
        return {i for i in (self.gold_failure, self.gold_decision, self.gold_historical) if i}


def _ids(items) -> set[str]:
    return {i.artifact_id for i in items}


def score_brief(brief: ColdStartBriefV0, task: L4Task) -> dict:
    """Score a brief against a task's gold set. Every metric is in [0, 1] except the
    per-token ratio, which is non-negative and rises as relevant facts are surfaced cheaply."""
    failed = _ids(brief.failed_approaches)
    fact_ids = _ids(brief.facts())
    stale_ids = _ids(brief.stale_or_contradicted)

    failed_approach_surfaced = 1.0 if (task.gold_failure and task.gold_failure in failed) else 0.0

    # invariant audit: every FACT-bucket item must carry evidence.
    evidence_present = 1.0 if all(it.evidence_refs for it in brief.facts()) else 0.0

    # the superseded gold must be flagged historical and must NOT appear as a current fact.
    if task.gold_historical:
        flagged = task.gold_historical in stale_ids and task.gold_historical not in fact_ids
        stale_or_conflict_flagged = 1.0 if flagged else 0.0
    else:
        stale_or_conflict_flagged = 1.0  # nothing to flag: vacuously clean

    surfaced_relevant = len(task.gold_relevant & (fact_ids | stale_ids | _ids(brief.hypotheses)))
    tokens_n = brief.token_count()
    decision_accuracy_per_token = round(surfaced_relevant / tokens_n, 4) if tokens_n else 0.0

    rec = brief.recommended_first_action or ""
    first_action_quality = 1.0 if (task.gold_decision and task.gold_decision in rec) else 0.0

    return {
        "failed_approach_surfaced": failed_approach_surfaced,
        "evidence_present": evidence_present,
        "stale_or_conflict_flagged": stale_or_conflict_flagged,
        "decision_accuracy_per_token": decision_accuracy_per_token,
        "first_action_quality": first_action_quality,
    }


def _corpus_for(condition: str, artifacts: list[FixtureArtifact], task: L4Task) -> list[FixtureArtifact]:
    if condition == "with_l4":
        return artifacts
    baseline = set(task.baseline_ids)
    return [a for a in artifacts if a.id in baseline]


def _strip(rows: list[Mapping[str, Any]], prefix: str) -> list[dict[str, Any]]:
    """Drop rows outside this run's prefix and map Menhir ids back to fixture ids."""
    out: list[dict[str, Any]] = []
    for row in rows:
        aid = str(row.get("artifact_id", ""))
        if not aid.startswith(prefix):
            continue
        mapped = dict(row)
        mapped["artifact_id"] = aid[len(prefix):]
        by = mapped.get("superseded_by")
        if by and str(by).startswith(prefix):
            mapped["superseded_by"] = str(by)[len(prefix):]
        out.append(mapped)
    return out


async def seed_corpus(svc: Any, adapter: Any, prefix: str, artifacts: list[FixtureArtifact]) -> dict:
    """Seed ``artifacts`` through Menhir's ArtifactService: capture, promote, supersede.

    ``capture`` decides trust (no status parameter). A fixture artifact declared trusted or
    historical that Menhir captured as candidate goes through ``promote``. A declared supersession
    goes through ``supersede`` when both ends are in the seeded corpus. The realised status of
    every artifact is then read back and compared with the fixture's declared status.
    """
    seeded = {a.id for a in artifacts}
    steps: list[dict] = []
    captured: dict[str, str] = {}
    for a in artifacts:
        res = await svc.capture(
            artifact_id=prefix + a.id, artifact_type=a.type, summary=a.summary, source=a.source,
            body=a.body, evidence=a.evidence, anchors=a.anchors,
        )
        captured[a.id] = res["status"]
        steps.append({"step": "capture", "id": a.id, "status": res["status"]})
    for a in artifacts:
        if a.status in ("trusted", "historical") and captured[a.id] != "trusted":
            res = await svc.promote(prefix + a.id)
            steps.append({"step": "promote", "id": a.id, "status": res.get("status"), "reason": res.get("reason")})
    pairs: list[tuple[str, str]] = []
    for a in artifacts:
        if a.superseded_by and (a.id, a.superseded_by) not in pairs:
            pairs.append((a.id, a.superseded_by))
        if a.supersedes and (a.supersedes, a.id) not in pairs:
            pairs.append((a.supersedes, a.id))
    for old, new in pairs:
        if old not in seeded or new not in seeded:
            steps.append({"step": "supersede", "old": old, "new": new, "status": "skipped",
                          "reason": "an end is not in the seeded corpus"})
            continue
        res = await svc.supersede(prefix + old, prefix + new)
        steps.append({"step": "supersede", "old": old, "new": new, "status": res.get("status"),
                      "reason": res.get("reason")})
    mismatches: list[dict] = []
    for a in artifacts:
        got = await asyncio.to_thread(adapter.fetch_artifact, prefix + a.id)
        realised = (got or {}).get("status")
        expected = a.status
        if a.superseded_by and a.superseded_by not in seeded:
            expected = captured[a.id]  # replacement absent: Menhir cannot mark it historical
        if realised != expected:
            mismatches.append({"id": a.id, "declared": a.status, "realised": realised})
    return {"steps": steps, "mismatches": mismatches}


def _cleanup(neo4j: Any, prefix: str) -> None:
    params = {"prefix": prefix}
    neo4j.execute("MATCH (e:Evidence) WHERE e.artifact_id STARTS WITH $prefix DETACH DELETE e", params)
    neo4j.execute("MATCH (a:Entity) WHERE a.artifact_id STARTS WITH $prefix DETACH DELETE a", params)


def _arm_result(task: L4Task, rows: list[dict]) -> dict:
    brief = build_brief(task=task.text, rows=rows)
    return {
        "metrics": score_brief(brief, task),
        "token_count": brief.token_count(),
        "returned_ids": [str(r.get("artifact_id")) for r in rows],
        "brief": brief.to_dict(),
    }


async def _run_async(fixture: ArtifactFixture, *, neo4j_uri: str, user: str, password: str, database: str) -> dict:
    from menhir.infrastructure.memory_graph_adapter import MemoryGraphAdapter
    from menhir.infrastructure.neo4j import Neo4jRepository
    from menhir.services.artifact_service import ArtifactService

    neo4j = Neo4jRepository(uri=neo4j_uri, database=database, user=user, password=password)
    adapter = MemoryGraphAdapter(neo4j=neo4j)
    svc = ArtifactService(graph_adapter=adapter)
    run_id = uuid.uuid4().hex[:8]
    tasks = [L4Task.from_dict(t) for t in fixture.tasks]
    menhir_tasks: list[dict] = []
    proto_tasks: dict[str, list[dict]] = {name: [] for name in PROTOTYPE_ARMS}
    seed_reports: list[dict] = []
    try:
        await asyncio.to_thread(adapter.bootstrap_phase_one)
        for t_idx, task in enumerate(tasks):
            conds: dict[str, dict] = {}
            proto_conds: dict[str, dict[str, dict]] = {name: {} for name in PROTOTYPE_ARMS}
            for cond in CONDITIONS:
                prefix = f"l4b_{run_id}_{t_idx}_{cond}_"
                try:
                    report = await seed_corpus(svc, adapter, prefix, _corpus_for(cond, fixture.artifacts, task))
                    seed_reports.append({"task": task.id, "condition": cond, **report})
                    q_tokens = sorted(tokens(task.text))
                    raw = await asyncio.to_thread(
                        adapter.find_artifacts, tokens=q_tokens, anchors=list(task.anchors), limit=LIMIT * 3
                    )
                    menhir_rows = _strip(raw, prefix)
                    conds[cond] = _arm_result(task, menhir_rows[:LIMIT])
                    proto_conds["bench_rank_over_menhir_rows"][cond] = _arm_result(
                        task, rank_rows(menhir_rows, text=task.text, anchors=task.anchors, limit=LIMIT)
                    )
                    scan = await asyncio.to_thread(
                        scan_summary_body, neo4j, prefix=prefix, query_tokens=q_tokens, anchors=task.anchors
                    )
                    proto_conds["bench_rank_over_summary_body_scan"][cond] = _arm_result(
                        task, rank_rows(_strip(scan, prefix), text=task.text, anchors=task.anchors, limit=LIMIT)
                    )
                finally:
                    await asyncio.to_thread(_cleanup, neo4j, prefix)
            menhir_tasks.append({"task": task.id, "text": task.text, "conditions": conds})
            for name in PROTOTYPE_ARMS:
                proto_tasks[name].append({"task": task.id, "text": task.text, "conditions": proto_conds[name]})
    finally:
        await asyncio.to_thread(neo4j.close)
    return {
        "fixture": fixture.name,
        "run_id": run_id,
        "arms": {"menhir": list(CONDITIONS), "menhir_note": "Menhir's returned order, no bench ranking"},
        "tasks": menhir_tasks,
        "seed_reports": seed_reports,
        "bench_prototypes": [
            {"name": name, "menhir": False, "status": "investigate", "description": desc, "tasks": proto_tasks[name]}
            for name, desc in PROTOTYPE_ARMS.items()
        ],
    }


def run_l4_benchmark(
    fixture: ArtifactFixture, *, neo4j_uri: str, neo4j_user: str = "neo4j", neo4j_password: str,
    neo4j_database: str = "neo4j",
) -> dict:
    """Run the L4 ladder live against a throwaway Neo4j. The caller has already refused production."""
    return asyncio.run(_run_async(fixture, neo4j_uri=neo4j_uri, user=neo4j_user, password=neo4j_password,
                                  database=neo4j_database))
