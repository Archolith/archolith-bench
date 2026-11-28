# R5: structure-temporal blast radius

**Area:** belief_time. **Status:** research.

**What it measures.** When an anchor fails, can Menhir's `StructureTemporalOracle` pick the dependency whose change inside the time window caused the break? It ranks the anchor's structural dependencies by in-window change (proximity, recency, density).
- `A_structure_only`: ranks the dependencies with no time signal, so every dependency is an equal suspect.
- `B_structure_temporal`: the oracle's ranking.
- Metrics: `culprit_at_1` and `culprit_recall_at_k` (higher is better), and `noise_at_1` (lower is better).
- Win gate: B ranks the culprit first where A cannot.

**Entry points.**
- `archolith-bench menhir r5-structure-temporal [--k 3]`
- `python scripts/run_r5_bench.py [fixture.json]`. This is the old wrapper; step 5 of the reorg retires it.
- Both import `menhir.domain.structure_temporal` from the sibling `../menhir` checkout. They make no network or LLM calls.

**Fixtures.** `fixtures/r5_seed_blast_radius.json` (`DEFAULT_FIXTURE` in `runner.py`).

**Results.** `results/r5_run.json` by default (`--out`). The `results/<area>/<benchmark>/<run_id>/` layout comes in a later reorg step.

**Tests.** `tests/test_r5_runner.py`.
