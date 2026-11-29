# R3: belief currentness ladder

**Area:** belief_time. **Status:** research. Every sub-ladder consumes the real Menhir domain policy (not a reimplementation) and makes no network or LLM calls. They import `menhir` from the sibling checkout.

## Sub-ladders

**Belief currentness (main, `runner.py`).** Does the intent-aware policy stop the agent asserting superseded beliefs as current truth without erasing them from history?
- Conditions: `A_assert_all` (baseline), `C_belief_buckets` (Rung-0 scorer, no intent), `D_currentness` (`menhir.domain.belief`).
- Metrics: `stale_current_assertion_rate` and `poisoned_context_injection_rate` (lower is better), `historical_context_preservation` (higher is better).
- Gate: D cuts stale assertion against A without losing historical preservation.

**Session / exhaustion (`session.py`, rung E).** Replays a session trace of retrievals and progress events against `menhir.domain.exhaustion`.
- Conditions: `A_no_penalty`, `E_exhaustion`.
- Metrics: `loop_injection_rate` (lower), `productive_retention` and `exempt_retention` (must stay 1.0).
- Gate: E cuts loop injection without dropping either retention below 1.0.

**Structural (`structural.py`, rung F).** Does bounded structural expansion of semantic seeds surface the bug-relevant neighbour the ranking misses (`menhir.domain.structural_expansion`)?
- Conditions: `A_semantic_only`, `F_structural_expansion`.
- Metrics: `structural_neighbor_recall` (higher), `hub_kept_out` (must stay 1.0), `pool_size`.
- Gate: F raises recall, keeps every hub out, and stays within the pool cap.

**Temporal (`temporal.py`, rung B).** Do the bitemporal lenses (current, as-of world time, what-we-knew-then) return the right facts (`menhir.domain.temporal`)?
- Conditions: `A_no_temporal`, `B_temporal`.
- Metrics: `temporal_recall` and `temporal_precision` (higher), `leak_rate` (lower).
- Gate: B beats A on precision without losing recall.

**Warden (archived).** The warden sub-ladder measured Menhir's `CurrentnessWarden`, which Menhir removed on 2026-10-29 (ed0846a5). Reorg step 5 archived it (#105); tag `archive/reorg-step5-2026-11-28` keeps it.
- Conditions: `currentness_only`, `exhaustion_only`, `scope_only`, `chain`.
- Metrics: `refuse_recall` (higher), `admit_retention` (must stay 1.0).

## Entry points

| Sub-ladder | Command | Default `--out` |
|---|---|---|
| Belief currentness | `archolith-bench menhir r3-belief [fixture]` | `results/belief_time/r3/<run_id>/r3_run.json` |
| Session / exhaustion | `python scripts/run_r3_exhaustion_bench.py [fixture.json]` | `results/belief_time/r3/<run_id>/r3_exhaustion_run.json` |
| Structural | `python scripts/run_r3_structural_bench.py [fixture.json]` | `results/belief_time/r3/<run_id>/r3_structural_run.json` |
| Temporal | `python scripts/run_r3_temporal_bench.py [fixture.json]` | `results/belief_time/r3/<run_id>/r3_temporal_run.json` |

The scripts are old wrappers; step 5 of the reorg retires them. The `results/<area>/<benchmark>/<run_id>/` layout comes in a later reorg step.

## Fixtures

All in `fixtures/`; `models.FIXTURES_DIR` is the directory and `models.DEFAULT_FIXTURE` is `r3_ce_willow.json`.
- `r3_ce_willow.json`: demo belief drift (RimWorld CE-willow), the harness sanity check for the main ladder.
- `r3_floor_retroactive.json`: retroactive correction (the recall floor was a cosine threshold, then a rank cut), current intent.
- `r3_floor_history.json`: the same story under historical intent, the intent-sensitivity control.
- `r3_rename_wrong_scope.json`: wrong-repo memory after the project rename. It marks where R3 stops (scope is not temporal staleness).
- `r3_seed_refactor.json`: a confidently held belief made stale by a refactor, which confidence bucketing cannot see.
- `r3_structural_neighbor_bug.json`: the structural-neighbour bug (the unflag wiring), as a belief fixture.
- `r3_agent_retrieval_loop.json`: the recency mechanism behind an agent retrieval loop, as a belief fixture.
- `r3_session_loop.json`: session trace for the exhaustion ladder.
- `r3_structural_graph.json`: seed hits plus structural graph for the expansion ladder.
- `r3_temporal_ce_willow.json`: bitemporally stamped CE-willow facts with lens queries.

## Tests

`tests/test_r3_runner.py` (also runs every belief fixture), `tests/test_r3_exhaustion.py`, `tests/test_r3_structural.py`, `tests/test_r3_temporal.py`. Findings from the first runs: `.agent/benchmark-notes/r3-belief-currentness-demo-run.md`.
