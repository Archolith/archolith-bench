# archolith-bench Changelog

## 2026-11-29 - Real code only: every Menhir ladder runs Menhir's code

Owner rule (plan `archolith-bench-real-code-only-plan-2026-11-29.md`, archolith plans): a benchmark
runs the actual code of the product it measures. Rule, layout and registration:
`ADDING-A-BENCHMARK.md`.
- oracle/intent: bench copies (`core/ranking/`, `intent/{classifier,matrix,roles,oracle}.py`) removed;
  runs use Menhir's `default_oracles`, `OracleExecutor` and `LogSpaceOracleCombiner`. The weighted
  combiner stays as a labelled bench control; the evidence-weight variant is a bench prototype under
  investigation (no-intent floor 0.857 vs Menhir 0.143).
- facet: `menhir.domain.facets` in-process; the bench index, reranker and lexical stub are gone. The
  bench extractor is a prototype under investigation (recall@5 0.833 vs Menhir 0.500, suspected
  fixture-vocabulary leakage).
- R1 retired (its hybrid path no longer exists in Menhir); live R1 scripts record provenance and set
  `update_access=False`.
- L4: live only. Seeds through `ArtifactService` on a throwaway Neo4j, reads `find_artifacts` in
  Menhir's order; the bench ranker is a prototype arm (ties Menhir on the one-task fixture).
- Stubs moved to `tests/doubles.py`; `tests/test_real_code_rule.py` fails on a stub class in the
  package. LongMemEval Mode B, phase3, scalar-state and bootstrap-hygiene are live only (no offline
  fixture); `--offline-fixture` is refused for those adapters.
- Provenance: `artifact["menhir_provenance"]` and `EvidenceRecord.menhir_commit`. Menhir is found by
  `core/menhir_source.py` (installed, `$MENHIR_ROOT`, `../menhir`); the dead `menhir-frontier` paths are
  gone. CI sets `BENCH_REQUIRE_MENHIR=1` so a missing Menhir fails instead of skipping.
- extraction-bench is labelled a bench prototype; the `menhir extraction-models` command and capability
  row are removed. LongMemEval shaping is documented, and `builds/no-shaping.yaml` is the shaping-off arm.
- Served-Menhir provenance: `core.evidence.served_menhir_provenance()` labels how the commit is known
  (`checkout`, `asserted-root`, `unknown`). harness memory/phase3/scalar-state and bootstrap-hygiene take
  an optional `--menhir-root` and record `menhir_provenance`; CI results.json records the served tree.
  Both provenance helpers refuse a parent repo's commit for a Menhir export nested inside it.
- Overwriting producers now default to fresh run dirs: industry (`results/gates/industry/`), mteb,
  `run_phase4.sh`, `run_scalar_state_e2e.sh`, the LME analysis scripts
  (`results/memory_qa/longmemeval/analysis/<name>/`; capstone/answer_ab later phases need the run dir
  in an env var) and sprint v1 live. `python -m archolith_bench.core.rundir` serves shell scripts.
  Resume-by-design producers are listed as exceptions in `ADDING-A-BENCHMARK.md`, with the fixture
  location policy.
- The tracked F5 evidence record (`results/f5-supersession/`, 58 files) moved to archolith-fixtures
  `results/f5/` (fixtures d21fd6d); blobs verified identical, the README's paths rewritten.
- The last run-path stub is gone: `--offline-fixture` no longer swaps in a fake model that always
  answered "A". It still reads a bundled sample but calls the live proxy/model; tests inject
  `tests/doubles.canned_answer_send_chat` explicitly.

## 2026-11-29 - Reorg step 7b: suites and harness write fresh run dirs

Layout rule 6 for the suites, the harness and `report` (design:
`archolith-bench-results-layout-step7-design-2026-11-29.md` in the workspace plans).
- `proxy`, `filter`, `stack` and `audit` default `--output-dir` to a fresh
  `results/context_proxy/<suite>/<run_id>/`. `harness` and `menhir longmemeval` default to
  `results/<area>/<benchmark>/<run_id>/`, taken from the adapter's module, and only create it when
  something is written there (an explicit `--out` without `--resume` creates nothing).
- New `--run-id` on `proxy` and `harness`. `--resume` needs `--run-id` (an existing run dir) or an
  explicit `--output-dir`; otherwise it fails and names the newest run dir. `--run-id` without
  `--resume` refuses an existing dir. Every in-tree and workspace `--resume` caller already passes
  `--output-dir`, so none is affected.
- `report` reads the newest copy of `benchmark_*.json`, `filter_results.json` and
  `audit_comparison.json` from the context_proxy run dirs, else the legacy flat file.
- `industry` keeps writing its generated registry to `results/`. LME shell scripts are unchanged.

## 2026-11-29 - Reorg step 7a: ladders write fresh run dirs

Layout rule 6 for the Menhir ladders and their scripts (design:
`archolith-bench-results-layout-step7-design-2026-11-29.md` in the workspace plans).
- New `core/rundir.new_run_dir(area, benchmark)` creates `results/<area>/<benchmark>/<UTC time>-<6 hex>/`
  with `exist_ok=False`, and refuses a pair that is not a real benchmark package.
- `menhir r1|r2-facet|r3-belief|oracle|intent|l4-artifacts|r5-structure-temporal|bootstrap-hygiene` and
  the eight `scripts/run_*` ladder scripts default `--out` to a fresh run dir, resolved just before the
  write so a failed run leaves no empty dir. `menhir smoke` defaults to `results/smoke/menhir/<run_id>/`.
- An explicit `--out` / `--output-dir` is used as given. Old flat files under `results/` are not moved.
- Artifacts at the new defaults match main's (explicit `--out`), apart from timing fields.

## 2026-11-28 - `menhir longmemeval` runs again (#111)

- `_run_menhir` builds the harness Namespace from the `harness` parser's defaults, then applies the
  ladder's overrides, so later harness options (`--recall-limit`) can't be missing again.
- The ladder's hard-coded proxy arms (`direct,proxy_only,proxy_plus_filter`), rejected by the memory
  adapter since 2026-09-08, are replaced by the adapter's default memory arms, as `harness longmemeval-menhir` uses.
- New `tests/test_menhir_longmemeval_cli.py` runs the ladder offline through `cli.main`.

## 2026-11-28 - CI runs the Menhir-dependent tests (#116)

- The test and canary jobs put the Menhir checkout's `src` on `PYTHONPATH` and install
  `detect-secrets`. The r3/r5 ladders, engineering_evidence and sprint tests (about 88) were
  skipped silently by `tests/conftest.py` before; a new step fails the job if Menhir is not importable.
- Menhir pin bumped from f145640f (2026-09-07) to 7050cdd8 (2026-11-28). At the old pin three
  engineering_evidence tests fail (`depth_truncated`); at the new pin the suite is 2446 passed, 18 skipped.

## 2026-11-28 - Reorg step 6b: import boundaries enforced

- `memory_qa/longmemeval/dashboard.py` moved to `archolith_bench/dashboard.py`, an exempt
  orchestrator like `cli.py`: it renders LME runs and the scalar viewer. Only import paths changed
  (`cli.py`, `test_dashboard.py`, `test_scalar_viewer.py`, two docs).
- `tests/test_import_boundaries.py`: the allowlist is empty, and a new `test_allowlist_is_empty`
  keeps it so. Any import from one benchmark into another now fails. `harness/__init__.py` stays
  exempt as the public facade archolith-fixtures imports.

## 2026-11-28 - Reorg step 6a: shared ranking core

The oracle framework that the intent benchmark reused moved to `archolith_bench/core/ranking/`
(`models`, `oracles`, `executor`, `combiner`), so neither benchmark imports the other.
- `retrieval/oracle/models.py` keeps only the fixture model (`OracleMemory`, `OracleQuery`,
  `OracleFixture`, `DEFAULT_FIXTURE`); the interface objects and constants moved to
  `core/ranking/models.py`. `retrieval/oracle/__init__` now exports only oracle-benchmark names.
- No shims. Tests changed only in import paths; the `("intent", "oracle")` boundary allowlist entry is gone.
- `menhir oracle` and `menhir intent` outputs match main (oracle differs only in timing fields).

## 2026-11-28 - KU extraction P3: the KU buildout leaves the bench

The knowledge-update buildout now lives in archolith-fixtures (`archolith_fixtures/ku/`,
`scripts/ku/run_ku.sh`, `results/ku/`).
- Removed `run_knowledge_update_buildout.sh`, the five KU analysis scripts and `TYPED-VALUE-ARM.md`,
  `fixtures/longmemeval/knowledge_update_subset.json`, `results/lme-ku-buildout/` and
  `tests/test_typed_recall_packet_rescore.py`; the `.gitignore` allow-list for the KU results went
  with them.
- Tests whose subject moved were deleted (KU fixture gate check, KU wrapper checks, rescore-client
  facet rows, the canonical-run score test, the checked-in-ledger tests); no surviving assertion changed.
- `lib/ledger.py`: `--results` is now required on every verb; the `DEFAULT_*` KU paths are gone and
  the functions take their paths explicitly. `--csv`/`--markdown` still resolve inside `--results`.
- `INTERFACE.md` and `test_lme_public_interface.py`: `VERB_FACET_MAX` joins the guaranteed
  `menhir_client` names.
- CI no longer runs `ledger validate`; only the surface fingerprint report remains.

## 2026-11-28 - Reorg step 5: orphans and retired items archived

Owner-approved lists, removed from main; tag `archive/reorg-step5-2026-11-28` (at 6657a90) keeps them.
- Retired-Menhir modules (#97, #105): the `scalar_identity_*` panels, `menhir_checkout`,
  `event_history_acceptance` (module and analysis script), their `measure_*` scripts, tests and
  fixtures, and the r3 warden sub-ladder.
- Throwaways (`scripts/_*`, `trace_extraction_830ce83f.py`) and `experiments/context-quality`,
  `experiments/curator-worker-gate`.
- Orphan fixtures: `pricing/*.json`, the two recall-anchor corpora JSON files, three external
  result samples, the compositional/deterministic/event-history fixtures, `sprint_linux_ext4`, three
  unread `public_claims` files.
- Wrappers the CLI fully covers: `run_{r1,r3,l4,r5}_bench.py`. Facet, oracle and intent wrappers stay
  (flags with no CLI equivalent).
- Docs repointed; the scripts-index Beacon P3 plan link now points at the archived plan.

## 2026-11-28 - Task models, scoring and commit export move to `core/agent_task/` (reorg step 2g)

`beacon_eval/models.py` and `beacon_eval/scoring.py` moved whole to `core/agent_task/models.py`
and `core/agent_task/scoring.py`. `ANSWER_INSTRUCTIONS` moved from `beacon_eval/runner.py` into
`core/agent_task/models.py` (next to `ANSWER_KEYS`), and `export_commit`, `_ensure_source` and
`_checkout_git` into the new `core/agent_task/checkout.py`. Pure move, no behaviour change, no
compatibility re-exports: every importer (beacon_eval, engineering_evidence, scripts, tests)
imports from the new modules and `runner.__all__` no longer lists `ANSWER_INSTRUCTIONS` or
`ANSWER_KEYS`. Task data (`tasks/`, `repos.json`, `why_tasks*`) stays under `beacon_eval/`. The
`engineering_evidence -> beacon_eval` allowlist entry is removed.

Older entries: [`archive/CHANGELOG-archive.md`](archive/CHANGELOG-archive.md).
