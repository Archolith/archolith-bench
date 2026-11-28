# R1 hybrid retrieval

**Area:** retrieval. **Status:** historical-active. The offline stub ladder runs anywhere and is a harness sanity device, not a source of headline numbers. The live and dummy runs need a throwaway or dummy Neo4j plus Menhir and are run by hand. Menhir removed its BM25 hybrid path on 2026-10-27 (#57/#96), so the live and dummy scripts now run only `A_current`; the `E_hybrid_a{alpha}` ladder in `runner.py` is Menhir-free (stub retrievers) and stays.

**What it measures.** Whether an attributed hybrid retriever (vector plus BM25 with a source-aware floor, swept over `hybrid_alpha`) beats today's fused recall on exact-string and symbol queries without regressing stale-hit or wrong-scope behaviour. Fixtures are a corpus of memories plus queries in seven families (`exact_error_string`, `symbol_name_query`, `paraphrased_debug_question`, `stale_semantic_neighbor`, `wrong_repo_same_topic`, `buried_relevant_memory`, `historical_only_vs_current_truth`); each memory carries scope, symbols, exact strings and a stale flag.

Conditions (the ladder):
- `A_current` today's fused recall (the baseline to beat).
- `E_hybrid_a{alpha}` attributed hybrid swept over alpha in 0.0, 0.25, 0.5, 0.75, 1.0 (1.0 is vector-only, 0.0 is BM25-only).

Metrics: `recall_at_5`, `exact_string_recall`, `symbol_recall`, `stale_hit_rate`, `wrong_scope_injection_rate`, plus per-family recall and latency.

Win gate: an E config graduates if it strictly beats `A_current` on every unsaturated improvement metric (`exact_string_recall`, `symbol_recall` below the saturation ceiling) without regressing a saturated one, `stale_hit_rate` or `wrong_scope_injection_rate` (within tolerance). A metric saturated at the baseline is exempt from must-beat. The graduating alpha that maximizes exact plus symbol recall is the recommended `hybrid_alpha`.

**Entry points.**
- CLI: `archolith-bench menhir r1 [fixture] [--k 5] [--out ...]` (offline, deterministic stub ladder).
- Script: `python scripts/run_r1_bench.py [fixture_path] [--out results/r1_run.json] [--k 5]` (offline stub ladder and win-gate verdict).
- Live: `python scripts/run_r1_live.py [fixture.json] [--k 5] [--candidate-k 50]` seeds a throwaway Neo4j (bolt 7688) through Menhir ingestion and runs `A_current`. Needs Neo4j, Menhir and an extraction LLM.
- Dummy: `python scripts/run_r1_dummy.py [fixtures/local/r1_dummy_gold.json]` runs `A_current` read-only against a clone of the live graph (hard-pinned to `$R1_DUMMY_BOLT`).
- Fixture producers: `scripts/mine_r1_gold.py` (mines `fixtures/local/r1_dummy_gold.json`) and `scripts/dump_prod_fixture.py` (writes `fixtures/local/r1_prod.json`).
- Autogen eval: `autogen_eval.py` and `autogen_eval_live.py` are library modules (corpus sampling and Neo4j corpus reader) with no CLI entry of their own.

**Fixtures.** Bundled in `fixtures/`; `DEFAULT_FIXTURE` in `models.py` names it.
- `r1_demo.json`: synthetic DEMO fixture (19 memories, 8 queries). The baseline saturates on it, so it cannot graduate a config.
- `fixtures/local/` (repo root, gitignored): production-derived fixtures produced by `dump_prod_fixture.py` and `mine_r1_gold.py`. Never committed; they stay there by policy.

**Results.** `results/r1_run.json` (CLI and `run_r1_bench.py`), `results/r1_live_run.json`, `results/r1_dummy_run.json`. Local run notes: `.agent/benchmark-notes/r1-live-demo-run.md`, `r1-dummy-gold-run.md`.

**Tests.** `tests/test_r1_metrics.py`, `test_r1_runner.py`, `test_autogen_eval.py`, `test_autogen_eval_live.py`, `test_graph_fingerprint.py`, `test_mine_r1_gold.py`.
