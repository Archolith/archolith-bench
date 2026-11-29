# L4: institutional artifact loop

**Area:** artifacts. **Status:** research. **Live only.**

**What it measures.** Does surfacing institutional artifacts (Decision, Failure and Incident records backed by first-class Evidence) change the cold-start brief an agent gets? For each task it builds a `ColdStartBriefV0` under two conditions and scores it deterministically.
- `without_l4`: only the task's `baseline_ids` are seeded (ordinary memory, no institutional artifacts).
- `with_l4`: the full corpus is seeded.
- Metrics: `failed_approach_surfaced`, `evidence_present`, `stale_or_conflict_flagged`, `decision_accuracy_per_token` and `first_action_quality` (all higher is better).
- Expected result: the trusted Failure artifact flips `failed_approach_surfaced` and `first_action_quality` from 0 to 1. The other metrics guard the invariants: trusted brief items carry evidence, and a superseded artifact reads as historical, never as a current fact.

No agent and no LLM. The brief stands in for the agent's recall.

## What is Menhir and what is bench scoring

Menhir (real code, CI pin):
- **Writes.** The fixture is seeded through `ArtifactService.capture`, then the fixture's `promote` and `supersede` steps, under a unique id prefix per run, task and condition. Trust is decided by Menhir (`capture` has no status parameter). After seeding, the runner reads each artifact back and records any mismatch with the fixture's declared status (`seed_reports`).
- **Reads.** Candidates come from `MemoryGraphAdapter.find_artifacts`, in Menhir's returned order, with no bench ranking. These are the gated Menhir arms (`with_l4`, `without_l4`, under `tasks`).
- The prefix is deleted after each condition.

Bench-side scoring of Menhir's output: `brief.py` (bucketing rows into facts, hypotheses and stale items; Menhir has no cold-start brief builder) and `score_brief` in `runner.py`.

Menhir has no artifact ranker: `MemoryOracleService` was deleted in Menhir #953. `find_artifacts` filters on `summary` only and orders by `artifact_id`.

## Bench prototypes under investigation (NOT MENHIR)

`prototype_ranker.py` is headed "BENCH PROTOTYPE, NOT MENHIR, under investigation (2026-11-29)". It is the old bench oracle (anchor overlap +1.0 plus topic-token overlap on summary+body). It appears only in the artifact section `bench_prototypes`, each entry `"menhir": false, "status": "investigate"`, and never in the Menhir arms or any gate.
- `bench_rank_over_menhir_rows`: bench ranking applied to the rows `find_artifacts` returns.
- `bench_rank_over_summary_body_scan`: bench ranking over one extra read-only Cypher scan matching summary OR body.

**Numbers** (live, 2026-11-29, throwaway Neo4j 5 community, Menhir CI pin 7050cdd8, fixture `l4_failure_demo`, one task). `fa` = failed_approach_surfaced, `ev` = evidence_present, `st` = stale_or_conflict_flagged, `dpt` = decision_accuracy_per_token, `fq` = first_action_quality.

| Arm | Condition | fa | ev | st | dpt | fq | returned ids |
|---|---|---|---|---|---|---|---|
| Menhir (gated) | without_l4 | 0 | 1 | 0 | 0.0 | 0 | none |
| Menhir (gated) | with_l4 | 1 | 1 | 1 | 0.0222 | 1 | floor_fail, floor_fix, floor_guess, floor_hunch, lease_inc, old_floor |
| bench rank over Menhir rows | with_l4 | 1 | 1 | 1 | 0.0222 | 1 | floor_fail, old_floor, floor_fix, floor_guess, floor_hunch, lease_inc |
| bench rank over summary+body scan | with_l4 | 1 | 1 | 1 | 0.0222 | 1 | same order as the row above |

The two prototype arms' `without_l4` rows equal the Menhir arm's. The old offline bench gave identical metrics (with_l4 135 tokens, without_l4 13 tokens).

**Reading.** On this fixture all three arms tie on every metric: the candidate set is the same six artifacts and the anchor match dominates. The prototype changes only the order (it puts `lease_inc`, a different anchor that matched only by substring, last; Menhir's `artifact_id` order puts it fifth). Nothing here shows the bench ranking or a body-matching candidate query out-retrieving Menhir, because the fixture has no task whose gold artifact matches only in its body. The prototype is kept as an open question, not a demonstrated win.

**Open questions for Menhir.** Should Menhir ship an artifact ranker? Should its candidate query match `body` as well as `summary`? Answering needs a fixture with body-only and token-only golds and more than one task.

## How to run

```
archolith-bench menhir l4-artifacts --neo4j-uri bolt://127.0.0.1:<port> --neo4j-password <pw> --confirm-menhir-reset [fixture.json] [--out ...]
```
- `--neo4j-uri` / `--neo4j-password` (and `--neo4j-user`) fall back to `BENCH_L4_NEO4J_URI`, `BENCH_L4_NEO4J_PASSWORD` and `BENCH_L4_NEO4J_USER`. With no URI the command errors. There is no offline mode.
- The target must be a throwaway Neo4j (`core.targets`: loopback, not 7687; other ports need `ARCHOLITH_BENCH_ALLOW_PORTS`). `--confirm-menhir-reset` is required.
- Menhir must be importable: CI pin on `PYTHONPATH`, or `MENHIR_ROOT`. The provenance block says `unknown` for an archive (non-git) tree.
- Throwaway setup: `.agent/workflows/remote-testing.md` in the workspace root.

**Entry points.** `archolith-bench menhir l4-artifacts`; `run_l4_artifacts` in `archolith_bench/menhir_ladders.py`.

**Fixtures.** `fixtures/l4_failure_demo.json` (`DEFAULT_FIXTURE` in `runner.py`).

**Results.** A fresh `results/artifacts/l4/<run_id>/l4_run.json` by default; an explicit `--out` is used as given.

**Tests.**
- Offline, bench-side plumbing on canned Menhir rows: `tests/test_l4_brief.py`, `tests/test_l4_runner.py`, `tests/test_l4_models.py`, `tests/test_l4_prototype_ranker.py`.
- Live, skipped unless `BENCH_L4_NEO4J_URI` is set: `tests/test_l4_live.py`.
