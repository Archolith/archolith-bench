# LongMemEval

**Area:** memory_qa. **Status:** implemented. The offline paths (stub Menhir client, `--offline-fixture`) run anywhere; real runs need a throwaway Menhir plus Neo4j and paid model calls.

**What it measures.** LongMemEval (long-term chat memory QA) in two modes. Mode A (`harness longmemeval`) puts the history in the prompt and compares direct against proxy arms through `core/ab.py`. Mode B (`harness longmemeval-menhir`, the staged runner and the build/CI tools) ingests the history into a throwaway Menhir graph and measures recall plus answer accuracy against a no-memory baseline. An offline run measures the harness, not memory quality.

- `longmemeval.py`, `memory_ab.py`, `scoring.py`, `checkpoint.py`, `drill_down.py`, `value_nodes.py`: the adapters, the memory A/B driver, the judges, the resumable checkpoint, and the drill-down and value-graph helpers.
- `staged/`: the staged pipeline (search, answer, judge) with run dirs, the arm config and tree serving.
- `build/`: the build CLI that resolves `builds/*.yaml` into the `LME_*` settings and runs the ingest pipeline (`pipeline.py`).
- `ci/`: the PR bench (budget proxy, stratified slice, baseline comparison, PR card). See `ci/README.md`.
- `dashboard.py`: the standalone `:8200` run dashboard (transitional; Menhir Recall Lab is the canonical owner).
- `lib/`: ingest, promotion, ledger, validation and the bench-surface manifest tooling.

**Entry points.** `archolith-bench harness longmemeval|longmemeval-menhir`, `archolith-bench dashboard`, and the short module entry points `python -m archolith_bench.build`, `python -m archolith_bench.staged` and `python -m archolith_bench.ci`. The short packages `archolith_bench/build`, `archolith_bench/staged` and `archolith_bench/ci` only run the modules here with `runpy`; nothing imports them. The launch wrappers and analysis scripts stay in `scripts/longmemeval/` (they are not moving), and `build_graph.sh` there runs `build/pipeline.py` by path.

**Fixtures.** `fixtures/longmemeval_sample.json` and `fixtures/longmemeval/` for offline runs; `arms/*.yaml` and `builds/*.yaml` for the staged and build CLIs. The knowledge-update (KU) buildout lives in `archolith-fixtures` (`archolith_fixtures/ku/`, `scripts/ku/run_ku.sh`, `results/ku/`).

**Results.** Evidence from the harness `--out` and `--output-dir` paths (without them, a fresh `results/memory_qa/longmemeval/<run_id>/`; `--resume` needs `--run-id <name>` or an explicit `--output-dir`), staged runs under `runs/`, build results under the `--results-dir` given, and `benchmarks/longmemeval-baseline.json` for the CI gate. Tracked-run provenance is listed in `scripts/longmemeval/bench-surface.yaml`.

**Tests.** `tests/test_harness.py`, `tests/test_scoring.py`, `tests/test_longmemeval_*.py`, `tests/test_lme_*.py`, `tests/test_staged_*.py`, `tests/test_build_*.py`, `tests/test_ci_*.py`, `tests/test_dashboard.py`, `tests/test_menhir_drill_down.py`, `tests/test_value_nodes.py`, `tests/test_import_boundaries.py`.
