# Intent routing

**Area:** retrieval. **Status:** active. Every arm runs Menhir's real code (the CI pin) except the `bench_prototypes` entries below.

Runs Menhir's own classifier (`menhir.domain.query_intent`), role deriver, affinity matrix, `IntentOracle`, executor and log-space combiner. Bench-side: fixtures, metrics, validator, runner, the optional embedders (Menhir `SemanticScorer` implementations), `ForcedIntentOracle` (shuffle shim) and `prototype.py`.

**What it measures.** Whether a deterministic, no-LLM task-intent signal changes which artifact surfaces first, for the right reason. Each fixture holds one topic's corpus with artifacts spanning content roles, so topic is constant and only the query's task intent varies. Headline is role-based intent-correct@1: the top result carries a role preferred for the true intent.

Arms:
- `semantic_only` and `oracle_default_no_intent`: no task intent. Menhir. The latter is Menhir's `default_oracles()` minus the oracle named `intent`.
- `intent_on`: Menhir's `default_oracles()` (which includes `IntentOracle`) through the log-space combiner. Menhir.
- `shuffle`: intent_on with Menhir's intent oracle replaced (not appended) by `ForcedIntentOracle`, fed every wrong intent, averaged. Menhir plus the bench forced-intent shim.
- `bench_prototypes` (artifact section, `"menhir": false, "status": "investigate"`): reported separately, never in the arms or the gate.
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

## Under investigation

BENCH PROTOTYPE, NOT MENHIR — under investigation (2026-11-29). The old bench stack scored much better than Menhir's on the no-intent control (intent-correct@1, lexical scorer):

| Fixture | Bench copy | Menhir (pin) | Menhir + EvidenceOracle at alpha 1.2 (prototype) |
|---|---|---|---|
| `intent_floor_corpus` | 0.857 | 0.143 | 0.857 |
| `intent_multi_topic_corpus` | 0.429 | 0.571 | 0.429 |

Experiment: Menhir's `EvidenceOracle` at Menhir's weight 0.0 stays 0.143; raising `FAMILY_ALPHA["evidence"]` to 1.2 without the oracle stays 0.143; both together give 0.857. The cause is evidence-as-relevance at weight 1.2 (the bench default set included `EvidenceOracle`), not the temporal belief_bucket rule or oracle order. On the multi-topic fixture the same change is worse (0.429 vs 0.571), so it is not a clear win.

Question: should Menhir's no-intent stack weight evidence, i.e. is #572's evidence 0.0 costing intent-free ranking? The prototype is `prototype.py` (Menhir's own oracles with `FAMILY_ALPHA["evidence"]` patched, no copied code). Side effects of moving to Menhir: `intent_on` rose (floor 1.0 both; multi-topic 0.714 to 1.0) and the floor no-harm arm now passes trivially (1.0 vs 1.0).
