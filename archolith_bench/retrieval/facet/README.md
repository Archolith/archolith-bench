# Facet retrieval (R2)

**Area:** retrieval. **Status:** active (bench-first prototype, not wired into Menhir production). The `--embedder openai` option of the script needs `OPENAI_API_KEY`; the default run is offline and deterministic.

**What it measures.** Whether facet-first candidate generation (candidates by compatible facet overlap over actor, object, operation, file, symbol, test, time, evidence type, scope and belief bucket) plus a meet-point reranker beats honest baselines on retrieval quality, and specifically on stale hits, wrong-scope injection and support sufficiency. Correctness is always judged against the gold corpus; the extractor only changes what the retriever sees. The embedding condition is a deterministic lexical stand-in, so conditions B, C and E are not an embedding comparison until a real scorer is plugged in.

Conditions (the ladder), run in three facet modes (`gold`, `extracted`, `hybrid`):
- `A` BM25.
- `B` embedding top-k (offline stand-in by default).
- `C` BM25 + embedding (RRF).
- `D` graph/file-context stand-in (file and symbol overlap).
- `E` facet index + embedding rerank.
- `F_facet_meet` facet index + meet-point rerank.

Promotion gate: `F_facet_meet` must improve `stale_hit_rate`, `wrong_scope_injection_rate` or `support_sufficiency` versus the best baseline, with recall@5 within a 0.10 tolerance of the best baseline. The artifact reports `promotion_gate` per mode with `graduates`, `improved_any`, `recall_loss`, `recall_acceptable` and `improvements_vs_best_baseline`.

**Entry points.**
- CLI: `archolith-bench menhir r2-facet [fixture] [--facet-scope all|regular] [--no-traces] [--out ...]` (offline, deterministic).
- Script: `python scripts/run_facet_bench.py [fixture_path] [--out PATH] [--no-traces] [--embedder stub|openai] [--facet-scope all|regular]`.
- Fixture validator: `validate_fixture` in `validate.py` (errors vs quality warnings); run it before trusting a run on a new fixture.

**Fixtures.** Bundled in `fixtures/`; `DEFAULT_FIXTURE` and `R2_DRAFT_FIXTURE` in `models.py` name them.
- `facet_demo.json`: DEMO fixture (10 memories, 6 queries), a smoke and illustration corpus, not the benchmark fixture. Exercises a stale distractor, a wrong-repo distractor, a symbol rename, a paraphrase pair and a vague query where embedding should win.
- `facet_r2_draft.json`: DRAFT R2 fixture (50 memories, 20 queries) grounded in real menhir and archolith-bench history. It needs adversarial hardening with the maintainer (tighten distractors, confirm gold support ids, add harder paraphrases; R2 Risk #1, "fixture too clean") before its results are quoted as a benchmark.

**Results.** A fresh `results/retrieval/facet/<run_id>/facet_run.json` by default; an explicit `--out` is used as given. Local run notes: `.agent/benchmark-notes/facet-r2-*.md`.

**Tests.** `tests/test_facet_models.py`, `test_facet_extractor.py`, `test_facet_index.py`, `test_facet_reranker.py`, `test_facet_baselines.py`, `test_facet_metrics.py`, `test_facet_runner.py`, `test_facet_validate.py`, `test_facet_anchor_noise.py`.
