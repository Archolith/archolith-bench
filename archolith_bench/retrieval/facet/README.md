# Facet retrieval (R2)

**Area:** retrieval. **Status:** active (measures Menhir's real facet code in-process; needs `menhir` on PYTHONPATH). The `--embedder openai` option of the script needs `OPENAI_API_KEY`; the default run is offline and deterministic.

**What it measures.** Whether facet-first candidate generation (candidates by compatible facet overlap over actor, object, operation, file, symbol, test, time, evidence type, scope and belief bucket) plus a meet-point reranker beats honest baselines on retrieval quality, and specifically on stale hits, wrong-scope injection and support sufficiency. Correctness is always judged against the gold corpus; facet derivation only changes what the retriever sees. Facet index, meet-point reranker and facet derivation are Menhir's own (`menhir.domain.facets`, `menhir.domain.facet_derivation`, default discipline). BM25, embedding and RRF are labelled non-Menhir baselines; conditions B, C and E need a real embedder and are reported "not run" offline.

Conditions (the ladder), run in three facet modes (`gold`, `extracted`, `hybrid`):
- `A` BM25.
- `B` embedding top-k (real embedder only; else not run).
- `C` BM25 + embedding (RRF).
- `E` Menhir facet index + embedding rerank (real embedder only).
- `F_facet_meet` Menhir facet index + Menhir meet-point rerank.

Modes: `gold` (fixture facets), `extracted` (`derive_facets` over text only), `hybrid` (`derive_facets` with gold scope/belief/time metadata and file/symbol anchors). Condition D (graph/file-context) was removed: no in-process Menhir equivalent.

Promotion gate: `F_facet_meet` must improve `stale_hit_rate`, `wrong_scope_injection_rate` or `support_sufficiency` versus the best baseline, with recall@5 within a 0.10 tolerance of the best baseline. The artifact reports `promotion_gate` per mode with `graduates`, `improved_any`, `recall_loss`, `recall_acceptable` and `improvements_vs_best_baseline`.

**Entry points.**
- CLI: `archolith-bench menhir r2-facet [fixture] [--facet-scope all|regular] [--no-traces] [--out ...]` (offline, deterministic).
- Script: `python scripts/run_facet_bench.py [fixture_path] [--out PATH] [--no-traces] [--embedder none|openai] [--facet-scope all|regular]`.
- Fixture validator: `validate_fixture` in `validate.py` (errors vs quality warnings); run it before trusting a run on a new fixture.

**Fixtures.** Bundled in `fixtures/`; `DEFAULT_FIXTURE` and `R2_DRAFT_FIXTURE` in `models.py` name them.
- `facet_demo.json`: DEMO fixture (10 memories, 6 queries), a smoke and illustration corpus, not the benchmark fixture. Exercises a stale distractor, a wrong-repo distractor, a symbol rename, a paraphrase pair and a vague query where embedding should win.
- `facet_r2_draft.json`: DRAFT R2 fixture (50 memories, 20 queries) grounded in real menhir and archolith-bench history. It needs adversarial hardening with the maintainer (tighten distractors, confirm gold support ids, add harder paraphrases; R2 Risk #1, "fixture too clean") before its results are quoted as a benchmark.

**Results.** A fresh `results/retrieval/facet/<run_id>/facet_run.json` by default; an explicit `--out` is used as given. Local run notes: `.agent/benchmark-notes/facet-r2-*.md`.

**Tests.** `tests/test_facet_models.py`, `test_facet_baselines.py`, `test_facet_metrics.py`, `test_facet_runner.py`, `test_facet_validate.py`, `test_facet_anchor_noise.py`.

## Under investigation

`extractor.py` (`FacetExtractor`) is a bench-only prototype, not Menhir code, kept 2026-11-29 because it out-recalled Menhir's `derive_facets` in extracted mode. It runs as the separate corpus mode `extracted_bench_prototype`, reported under `artifact["bench_prototypes"]` (`"menhir": false, "status": "investigate"`), never in `modes` or the promotion gate. Its facets are fed to Menhir's own index and reranker (condition F), so only the facet derivation differs.

facet_demo, extracted mode, condition F:

| Facets from | recall@5 | stale_hit_rate | wrong_scope_injection_rate | support_sufficiency |
|---|---|---|---|---|
| Menhir `derive_facets` (text + source_id/learned_time only) | 0.500 | 0.000 | 0.000 | 0.333 |
| Bench prototype `FacetExtractor` | 0.833 | 0.267 | 0.533 | 0.833 |

Menhir's low stale/wrong-scope numbers are from returning little (recall 0.5), not from better discipline.

Suspected cause: the prototype infers repo/project/namespace from a closed vocabulary taken from the gold corpus (`_infer_extractor_config` in `runner.py`), which `derive_facets` does not (it takes scope from node metadata). Scope facets then drive overlap candidates and the wrong-scope penalty.

Question: does the gain come from real text signal that Menhir's `derive_facets` should adopt, or from fixture-vocabulary leakage? Test by running the prototype with an empty vocabulary (no repo/project/namespace), and by comparing the non-scope facets (operation/object/symbol/file) alone.
