# Adding a benchmark

## Real code only (owner rule, 2026-11-29)

A benchmark runs the **actual code of the product it measures**: Menhir, archolith-filter,
archolith-mcp-audit, or whatever the result is credited to.

- No reimplementations, copies, ports or stubs of product logic in a run path. Import the product
  (`from menhir...`, `from archolith_filter import ...`) or drive a served instance over its API.
- No silent fallbacks. If the product is missing, the run fails with a clear error; it never
  substitutes a stand-in. Menhir code is found through `archolith_bench/core/menhir_source.py`
  (installed or `PYTHONPATH`, else `$MENHIR_ROOT`, else `../menhir`).
- Test doubles live in `tests/doubles.py` and only test plumbing (loaders, scoring, CLI wiring).
  They never produce a published result. `tests/test_real_code_rule.py` fails on a `Stub*`,
  `Fake*`, `Mock*` or `Dummy*` class under `archolith_bench/`.
- Comparison baselines that are not the product (BM25, a bench control combiner) are allowed, but
  each is labelled `"menhir": false` (or the product's equivalent) in the artifact and its module
  header.
- **Keep-if-better.** If a bench version measured better than the product's real code, do not
  delete it yet. Keep it in a module headed `BENCH PROTOTYPE, NOT MENHIR — under investigation
  (<date>)`, report it only under the artifact's `bench_prototypes` section with
  `"menhir": false, "status": "investigate"`, keep it out of every gate, and record the numbers
  and the open question in the benchmark README's "Under investigation" section.
- Record which product code ran. Menhir ladders call `core.evidence.menhir_code_provenance()`;
  served runs record the served tree's commit.
- Bench-side input shaping (for example LongMemEval's claim segmenter) is allowed only when the
  shaping settings are in run provenance, the README says the score is product plus shaping, and
  a shaping-off arm exists (`builds/no-shaping.yaml`).

## Where things go

```
archolith_bench/<area>/<benchmark>/
    __init__.py, runner.py, models.py, metrics.py ...
    fixtures/*.json      small seed fixtures the tests and ladder read (packaged)
    README.md            Area / What it measures / Entry points / Fixtures / Results / Tests
```

- Areas: `agent_tasks`, `artifacts`, `belief_time`, `consolidation`, `external`, `memory_qa`,
  `retrieval`, `structured_state`. A new area must also be added to `AREAS` in
  `tests/test_import_boundaries.py`.
- No imports between benchmarks. Code two benchmarks share goes in `archolith_bench/core/`
  (`tests/test_import_boundaries.py`, empty allowlist).
- Capability fixtures (a corpus with questions, gold, graders and analysis, e.g. F5, KU) belong
  in the `archolith-fixtures` repo, not here.
- Results: `core/rundir.new_run_dir(area, benchmark)` gives a fresh
  `results/<area>/<benchmark>/<run_id>/`. Never write a fixed path that a second run overwrites.

## Registering it

In-process Menhir ladder (runs Menhir's pure domain code, CI-runnable):

1. `archolith_bench/menhir_ladders.py`: a `run_<name>()` that calls `ensure_menhir_importable()`
   first and wraps its artifact with `_with_provenance`.
2. `archolith_bench/cli.py`: a `menhir <name>` subparser (`add_menhir_run_args`) and an entry in
   the `runners` dict in `_run_menhir`.
3. `archolith_bench/core/capabilities.py`: a `Capability` row, status `in-process`.
4. Add it to `run_smoke` in `menhir_ladders.py` if it runs offline.
5. `tests/conftest.py`: add its test glob to the list skipped when `menhir` is not importable
   (CI sets `BENCH_REQUIRE_MENHIR=1`, so there it fails instead of skipping).
6. `tests/test_results_layout.py`: add it to the run-dir parametrize list.

Live benchmark (served Menhir or another live service): same steps, status `live-required`, a
target guard (`core/targets.assert_not_production` / `assert_not_prod`) and a
`--confirm-menhir-reset` style flag for anything that writes or deletes. No offline mode.

Harness benchmark (`archolith-bench harness <id>`): an adapter class in the area package,
registered in `ADAPTERS` (`archolith_bench/harness/__init__.py`), optionally a preset in
`harness/presets.py` and a pyproject extra.

Every benchmark, finally:

- the benchmark README;
- `.agent/scripts-index.md` (and the Menhir-repo scripts index) for any durable script;
- the CHANGELOG entry.
