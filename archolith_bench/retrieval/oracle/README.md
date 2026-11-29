# Oracle combiner

**Area:** retrieval. **Status:** active (bench-first prototype, not wired into Menhir production).

**What it measures.** Whether combining cheap, deterministic retrieval oracles (semantic, scope, currentness, evidence, structure) ranks better than one semantic signal, and whether a log-space role-logit combiner beats a naive weighted sum on the failures the oracle layer exists to stop: stale hits, wrong-scope hits and current-truth suppression. The semantic oracle is a lexical stand-in, so numbers show the harness works and are not headline results.

Conditions (the ladder):
- `A_semantic`: semantic oracle only.
- `E_weighted`: one-pass weighted sum of all oracles.
- `F_logspace`: one-pass role-specific log-space combiner.

Promotion gate: `F_logspace` must improve on the best of A and E on the oracle-layer metrics without unacceptable recall loss. The artifact reports `promotion_gate` with `graduates`, `improvements_vs_best_baseline`, `recall_loss` and `recall_acceptable`.

**Entry points.**
- CLI: `archolith-bench menhir oracle [fixture] [--no-traces] [--out ...]` (offline, deterministic).
- Script: `python scripts/run_oracle_bench.py [fixture_path] [--out PATH] [--no-traces]`.
- The interface models, combiners, executor and oracles live in `archolith_bench/core/ranking/`, shared with the `intent` benchmark; this package keeps the fixture model, metrics, runner and validator.

**Fixtures.** Bundled in `fixtures/`; `DEFAULT_FIXTURE` in `models.py` names `oracle_demo.json`.
- `oracle_demo.json`: smoke and illustration fixture (10 memories, 6 queries) covering stale neighbour, wrong repo, historical-only, structure recovery and an anergic distractor.
- `oracle_hard.json`: harder cases from real history: high-support stale items, cross-repo scope collisions.
- `oracle_correlated.json`: correlated-evidence trap, one current truth against five stale echoes with stronger lexical match.
- `oracle_scope.json`: scope-lever isolation, a high-relevance wrong-repo distractor against in-scope fillers.

**Results.** A fresh `results/retrieval/oracle/<run_id>/oracle_run.json` by default; an explicit `--out` is used as given.

**Tests.** `tests/test_oracle_models.py`, `test_oracle_oracles.py`, `test_oracle_executor.py`, `test_oracle_combiner.py`, `test_oracle_runner.py`, `test_oracle_validate.py`.
