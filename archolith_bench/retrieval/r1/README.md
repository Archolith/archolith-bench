# R1 retrieval instruments

**Area:** retrieval. **Status:** the R1 hybrid-retrieval ladder is **retired (2026-11-29)**. The live-Menhir instruments remain.

**Why retired.** R1 tested whether an attributed BM25 hybrid recall path (swept over `hybrid_alpha`, conditions `E_hybrid_a{alpha}`) beat today's fused recall. Menhir removed that hybrid path on 2026-10-27 (#57/#96), so the alpha sweep had nothing real to test. The offline `StubRetriever` (Jaccard/containment) was only a reimplementation of that path, and the win gate existed only to graduate an `E_hybrid` challenger over `A_current`. Deleted: `StubRetriever`, `build_stub_conditions`, `ALPHA_SWEEP`, `R1BenchmarkRunner`, `evaluate_win_gate`, and the `archolith-bench menhir r1` stub ladder. Old artifacts and run notes under `results/` and `.agent/benchmark-notes/` are kept as history.

**What remains.**
- `metrics.py`: recall, exact-string, symbol, stale-hit and wrong-scope metrics.
- `runner.py`: `ConditionResult` and `aggregate_metrics`, the shared scorer for the live scripts.
- `models.py`: fixture models (`R1Fixture`, `R1Memory`, `R1Query`).
- `retriever.py`: `MenhirLiveRetriever`, the seam over a real Menhir `RecallService` (`update_access=False`).
- `graph_fingerprint.py`: before/after write fingerprint that proves a run did not mutate the graph.
- `autogen_eval.py`, `autogen_eval_live.py`: library modules (corpus sampling, Neo4j corpus reader).
- `menhir_source.py`: resolves the Menhir checkout (`$MENHIR_ROOT/src` if set, else sibling `../menhir/src`) and records its commit.

**How to run (hand-run; needs Neo4j, Menhir and paid provider calls).** Both scripts run the single `A_current` condition (`RetrievalTuningConfig()`), call recall with `update_access=False`, and write `menhir: {root, commit, dirty}` into the output JSON. There is no win gate.
- Live: `python scripts/run_r1_live.py [fixture.json] [--k 5] [--candidate-k 50] [--out ...]` seeds a throwaway Neo4j (bolt 7688) through Menhir ingestion. Default fixture is `fixtures/r1_demo.json` (synthetic, 19 memories, 8 queries; the baseline saturates on it). Writes `r1_live_run.json`.
- Dummy: `python scripts/run_r1_dummy.py [fixtures/local/r1_dummy_gold.json] [--k 5] [--candidate-k 50] [--out ...]` runs read-only against a clone of the live graph (hard-pinned to `$R1_DUMMY_BOLT`). Writes `r1_dummy_run.json`.
- Fixture producers: `scripts/mine_r1_gold.py` (mines `fixtures/local/r1_dummy_gold.json`) and `scripts/dump_prod_fixture.py` (writes `fixtures/local/r1_prod.json`). `fixtures/local/` is gitignored by policy.

Results go to a fresh `results/retrieval/r1/<run_id>/` unless `--out` is given.

**Tests.** `tests/test_r1_metrics.py`, `test_r1_runner.py`, `test_autogen_eval.py`, `test_autogen_eval_live.py`, `test_graph_fingerprint.py`, `test_mine_r1_gold.py`.
