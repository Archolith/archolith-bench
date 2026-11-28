# L4: institutional artifact loop

**Area:** artifacts. **Status:** research.

**What it measures.** Does surfacing institutional artifacts (Decision, Failure and Incident records backed by first-class Evidence) change the cold-start brief an agent gets? For each task it builds a `ColdStartBriefV0` under two conditions and scores it deterministically.
- `without_l4`: ordinary memory only, with no institutional artifacts.
- `with_l4`: the full corpus, artifacts included.
- Metrics: `failed_approach_surfaced`, `evidence_present`, `stale_or_conflict_flagged`, `decision_accuracy_per_token` and `first_action_quality` (all higher is better).
- Expected result: the trusted Failure artifact flips `failed_approach_surfaced` and `first_action_quality` from 0 to 1. The other metrics guard the invariants: trusted brief items carry evidence, and a superseded artifact reads as historical, never as a current fact.

There is no live agent and no LLM. The brief stands in for the agent's recall. Artifacts are written only through `ArtifactMutator` and read through `MemoryOracle`.

**Entry points.**
- `archolith-bench menhir l4-artifacts [fixture.json] [--out ...]`
- `python scripts/run_l4_bench.py [fixture.json] [--out ...]`. This is the old wrapper; step 5 of the reorg retires it.
- Pure Python and deterministic. No network, no LLM, and no `menhir` import.

**Fixtures.** `fixtures/l4_failure_demo.json` (`DEFAULT_FIXTURE` in `runner.py`).

**Results.** `results/l4_run.json` by default (`--out`). The `results/<area>/<benchmark>/<run_id>/` layout comes in a later reorg step.

**Tests.** `tests/test_l4_brief.py`, `tests/test_l4_memory_oracle.py`, `tests/test_l4_models.py`, `tests/test_l4_mutator.py`, `tests/test_l4_runner.py`.
