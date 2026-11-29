# Oracle combiner

**Area:** retrieval. **Status:** active. The ladder runs Menhir's real oracle code (the CI pin); only the E control is bench-side.

**What it measures.** Whether combining cheap, deterministic retrieval oracles (semantic, scope, currentness, evidence, structure) ranks better than one semantic signal, and whether a log-space role-logit combiner beats a naive weighted sum on the failures the oracle layer exists to stop: stale hits, wrong-scope hits and current-truth suppression. The semantic oracle is a lexical stand-in, so numbers show the harness works and are not headline results.

Conditions (the ladder):
- `A_semantic`: Menhir `SemanticOracle` only. Menhir (`"menhir": true`).
- `E_weighted`: one-pass weighted sum of Menhir's default oracles. BENCH CONTROL, NOT MENHIR (`"menhir": false`, `baseline.py`): Menhir ships no weighted-sum combiner.
- `F_logspace`: Menhir `OracleExecutor` + `LogSpaceOracleCombiner`. Menhir (`"menhir": true`).

The artifact carries `arm_provenance` and a `menhir` flag on each condition.

Promotion gate: `F_logspace` must improve on the best of A and E on the oracle-layer metrics without unacceptable recall loss. The artifact reports `promotion_gate` with `graduates`, `improvements_vs_best_baseline`, `recall_loss` and `recall_acceptable`.

**Entry points.**
- CLI: `archolith-bench menhir oracle [fixture] [--no-traces] [--out ...]` (offline, deterministic).
- Script: `python scripts/run_oracle_bench.py [fixture_path] [--out PATH] [--no-traces]`.
- The oracles, executor, models and F combiner are Menhir's (`menhir.services.retrieval_oracles`, `menhir.services.oracle_executor`, `menhir.domain.oracle_combiner`, `menhir.domain.oracles`); this package keeps the fixture model, metrics, E control, runner and validator. `semantic+evidence` was dropped from the ablation (Menhir evidence weight 0.0, not a default oracle).

**Fixtures.** Bundled in `fixtures/`; `DEFAULT_FIXTURE` in `models.py` names `oracle_demo.json`.
- `oracle_demo.json`: smoke and illustration fixture (10 memories, 6 queries) covering stale neighbour, wrong repo, historical-only, structure recovery and an anergic distractor.
- `oracle_hard.json`: harder cases from real history: high-support stale items, cross-repo scope collisions.
- `oracle_correlated.json`: correlated-evidence trap, one current truth against five stale echoes with stronger lexical match.
- `oracle_scope.json`: scope-lever isolation, a high-relevance wrong-repo distractor against in-scope fillers.

**Results.** A fresh `results/retrieval/oracle/<run_id>/oracle_run.json` by default; an explicit `--out` is used as given.

**Tests.** `tests/test_oracle_models.py`, `test_oracle_runner.py`, `test_oracle_validate.py`.

## Under investigation

BENCH PROTOTYPE, NOT MENHIR — under investigation (2026-11-29). Where the old bench copy measured better than Menhir's real code (lexical scorer, demo fixtures):

- `oracle_hard.json`, ladder E stale-hit rate: 0.0 (bench `FAMILY_ALPHA`, evidence 1.2) vs 0.0222 (Menhir `FAMILY_ALPHA`). Current-truth suppression: 1.0 vs 0.9778. E is a control, so there is no prototype arm. F is unchanged (stale 0.0222, wrong-scope 0.0); the F-vs-E stale edge disappeared.
- The larger case is the intent ladder: see `../intent/README.md`, "Under investigation".
