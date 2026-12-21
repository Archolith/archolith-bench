# archolith-bench Changelog

## 2026-11-29 - A bad --run-id fails before the run; CI drops py3.11

- `--run-id` is checked when the arguments are parsed, and the harness resolves its run dir before
  `run_ab`, so a malformed or taken run id no longer runs the whole (paid) benchmark first. The four
  `test_run_id_must_be_a_plain_name` cases took 175s of the 7-minute local suite (each ran the
  benchmark against an unreachable proxy); they now take milliseconds. Test:
  `tests/test_run_id_fails_before_run.py`.
- CI tests only Python 3.12: the pinned Menhir source uses 3.12 syntax, so the 3.11 lane could only
  fail. `pyproject.toml` still says `requires-python = ">=3.11"`.

## 2026-11-29 - Ingestion manifests record what happened (composition audit CF-001..CF-008, CF-013)

- `core.ingest_manifest.IngestLedger`: ingest code records each namespace it writes and each reset's
  own result; `graph.kept` is true when any written namespace was not confirmed removed. Manifests
  gain `status` (`completed`, or `failed` for a run that raised after it started ingesting).
- `HttpMenhirClient.reset` returns whether the delete succeeded; `reset_phase3` adds `ok`. The memory,
  phase3 (with scenario namespaces), scalar-state and bootstrap-hygiene paths take a ledger, and cli
  writes their manifest in a `finally`. Memory inputs record `resume` and `record_turn_evidence`.
- `run_scalar_state_e2e.sh` passes `--neo4j-container` and, unless `--keep`, `--graph-ephemeral` to its
  four scripts, so they record `kept: false` and take a census; every live ingest script writes its
  manifest when it fails.
- `tests/test_ingest_manifest_rule.py` checks through the AST that a named writer really calls the
  manifest writer. Register: `IdeaProjects/.agent/reviews/archolith-bench-confirmed-findings-register.md`.

## 2026-11-29 - Every ingest path writes the ingestion manifest

- The manifest moved into `core/ingest_manifest.py` (`build_manifest`, `write_ingest_manifest_safely`,
  `add_snapshot`), with a `kind` and a `graph` section whose `kept` says whether the graph outlives
  the run. `lib/ingest_manifest.py` is now the LME build's wrapper over it.
- Wired into the build's `retry-failed`, the cli memory, phase3, scalar-state and bootstrap-hygiene
  harnesses, sprint v2 (with a census of its served graph), and the live ingest scripts
  (`scalar_*_live`, `scalar_phase_d`, `diagnose_mentions_provenance`, `probe_phase3_sum_rate`,
  `probe_rrf_scale`, `run_r1_live`). Scripts take `--ingest-manifest`; the default is
  `<out stem>.ingestion-manifest.json` (`core/ingest_manifest_paths.py`).
- `tests/test_ingest_manifest_rule.py` fails on any file that ingests and names no manifest writer
  or exemption. `ADDING-A-BENCHMARK.md` states the rule; `INTERFACE.md` lists the core names.
- Not run live: the census and the five scripts that need a live Menhir or Graphiti
  (`scalar_view_authority_live`, `scalar_leads_authority_live`, `diagnose_mentions_provenance`,
  `probe_rrf_scale`, `run_r1_live`) are checked only by ruff. Sprint v2's writer is tested
  directly; the full `_run_v2` was not driven.

## 2026-11-29 - Ingestion manifest on every LME build (Menhir ADR 0011)

- New `lib/ingest_manifest.py` (`ingest-manifest/1`): one record per built graph with code
  (checkouts, Menhir and graphiti-fork package versions, commit when pip recorded one, and a
  `record_sha256` that pins a wheel install), services, graph provenance, per-question totals, a
  read-only whole-graph census, LLM usage and cost, snapshots (`add-snapshot`), and an
  `unavailable` list for the replay material Menhir does not capture. Unreadable parts are
  recorded unavailable with the reason.
- The build writes `ingestion-manifest-<container>.json` at the end of `post_ingest`, while Neo4j
  serves the graph. A failure warns and does not fail the finished build. A resume keeps snapshots.
- Checked on the real pilot-30 records (totals, usage and package versions match the preservation
  handoff). The census was not run against a live graph. Tests: `tests/test_ingest_manifest.py`.

## 2026-11-29 - One checkout_state helper for commit stamps

- `core/evidence.py`: new public `checkout_state(root, *, include_untracked=True, short=False)` ->
  `{commit, dirty}`; `commit` is `unknown` unless `root` is its own repo's top level. Both
  provenance helpers now use it instead of their own git calls. New CLI
  `python -m archolith_bench.core.evidence checkout-state <root> [--tracked-only]` (INTERFACE.md).
- staged `_menhir_commit` and the IR gate's `_require_env` (`retrieval_quality.py`) use it, so an
  export nested in another repo is no longer stamped with that repo's commit. Same output format.
- Build `pipeline.git_facts` and `dependency_scalar_bridge_measurement._git_identity` use it too
  (new `safe_directory=True` keeps the latter's per-call trust). Their tests' git fakes now answer
  `--show-toplevel` (owner-approved test change).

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
