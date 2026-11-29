# Intent routing

**Area:** retrieval. **Status:** active (bench-first prototype, not wired into Menhir production).

Builds on the shared ranking core in `archolith_bench/core/ranking/` (models, combiner, executor, oracles), the same framework the `oracle` benchmark uses.

**What it measures.** Whether a deterministic, no-LLM task-intent signal changes which artifact surfaces first, for the right reason. Each fixture holds one topic's corpus with artifacts spanning content roles, so topic is constant and only the query's task intent varies. Headline is role-based intent-correct@1: the top result carries a role preferred for the true intent.

Arms:
- `semantic_only` and `oracle_default_no_intent`: no task intent (the floor and the default stack).
- `intent_on`: default oracles plus `IntentOracle` through the log-space combiner.
- `shuffle`: intent_on fed every wrong intent, averaged. Isolates intent from topic leakage.
- `no_harm`: orientation queries; adding intent must not drop nDCG@5.

Promotion gate (`promotion_gate.graduates`): intent beats the oracle default, shuffle collapses (margin check), and no-harm holds. The semantic oracle is a lexical stand-in unless `--scorer` selects an embedder.

**Entry points.**
- CLI: `archolith-bench menhir intent [fixture] [--out ...]` (offline, deterministic).
- Script: `python scripts/run_intent_bench.py [fixture_path] [--out PATH] [--scorer lexical|lmstudio|openai]`. The `lmstudio` and `openai` scorers need a live embedder.

**Fixtures.** Bundled in `fixtures/`; `DEFAULT_FIXTURE` in `models.py` names `intent_floor_corpus.json`.
- `intent_floor_corpus.json`: one topic (the source-aware floor recall change), seven artifacts across roles, semantic overlap held roughly flat.
- `intent_multi_topic_corpus.json`: four Menhir topics, 28 memories, 28 queries, 4 no-harm queries. Artifact text is identical within a topic so only the content role differs.

**Results.** A fresh `results/retrieval/intent/<run_id>/intent_run.json` by default; an explicit `--out` is used as given.

**Tests.** `tests/test_intent_oracle.py`.
