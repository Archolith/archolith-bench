## 2026-12-22 - Free recall checks for any question set

- `core/recall_check.py` checks recalled text without an answer or judge model. `compare` warns when a new run no longer carries evidence a base run carried, and exits 1 on an alarm. `changed` lists the questions whose recalled text differs and can carry the other answers into a new checkpoint, so a resumed paid run scores only what changed. `capture` saves recalled text from a built Menhir graph.
- It reads a small neutral question format. `longmemeval/lib/recall_alarm.py` is the LongMemEval reader for it. Limits and evidence: `archolith_bench/memory_qa/longmemeval/README.md`.
- `tests/test_recall_check.py`, `tests/test_recall_alarm.py`.

## 2026-12-21 - Dual-lane and append-epoch proxy arms; prompt-cache drift checks

- New arm `proxy_plus_filter_dual_lane`: results gain `dual_lane_summary` and a `dual_lane_acceptance` verdict (PASS, FAIL or INCONCLUSIVE), also listed in the experiment metadata.
- New arm `proxy_plus_filter_append_epoch`: sends `X-Bench-Cache-Drift-Guard: 1`, so the proxy refuses (409) a request whose cached prefix changed, before it reaches the provider. The proxy call runs before the direct one, and the run stops with a diagnostic file on drift or when the provider reports too little cache reuse. In the second case that turn's proxy call was already paid; its result is not in the checkpoint.
- Every proxy arm records `cache_drift_audit`. Existing arms keep their order and requests, and never stop on drift.
- A system message added late in the conversation (`late_system_append`) counts as a failed cache check.
- Tested offline only, not against a live proxy. Ported from `feat/cache-respecting-context` (six commits, plus the part of 04f816d they need). Tests: `test_cache_drift.py`, `test_cache_drift_display_cli.py`, `test_dual_lane_acceptance.py`, `test_dual_lane_arm.py`, `test_epoch_arm.py`, `test_proxy_run_benchmark.py`, `test_restart.py`, `test_chat_api.py`.

## 2026-12-21 - Proxy suite counts helper-model spend; current DeepSeek prices

- `total_effective_cost_usd` now includes everything the proxy spends on helper models: extractor and curator tokens (dropped before this), embeddings, and background curator passes. Extractor calls are priced at their own model's rate, embeddings at the text-embedding-3-small rate. Earlier proxy cost totals are too low and not comparable.
- The summary gains `helper_usage`, `extractor_model_usage`, the `pricing` used, and `helper_cost_complete`, which is false (with a printed warning) when helper spend may be missing: an extraction that reported no call, a background pass without usage, passes the proxy dropped (it keeps 50 per session), a resumed run, or a proxy with the curator on but no curator worker, which cannot show that its last pass ended. An extraction that crashed outright leaves no sign and is not detected.
- A known `--model` is priced without `--provider`. DeepSeek rates are those of 2026-12-21 (off-peak; `deepseek-flash` added, and `--provider <model>-peak` for peak hours). The June extraction-cost tables keep their numbers with a note that DeepSeek now costs more.
- Ported from `feat/cache-respecting-context` (25233e5, 4924a73, de15acf, 794424f). Tests: `test_cost_reporting.py`, `test_cost_model.py`, `test_cli_pricing.py`, `test_proxy_run_benchmark.py`.

## 2026-12-21 - Proxy suite measures the arm it names

Ported from `feat/cache-respecting-context` (11 commits). Proxy and stack results from before this change are not like-for-like.

- **Startup check:** every arm is checked against the proxy's `/admin/config` before the first paid call. The proxy refuses `filter_enabled` per session, so `proxy_only` and `proxy_plus_filter` used to run under whatever the proxy was started with. Start it with `FILTER_ENABLED=true` for filter-on arms and `stack`; the bench switches the filter off for `proxy_only` (in memory, whole proxy) and back on afterwards, so run one benchmark per proxy at a time.
- `proxy_typed_state` and `proxy_state_snippets` are refused: archolith-context no longer has `assembly_mode`, so they ran exactly like `proxy_plus_filter`.
- **Traces** are matched by turn id and request time. A missing trace now stops the run instead of reusing the last one.
- **Scoring:** keywords match whole words ("IP" no longer matches "zip"); tool-call answers are deferred, not scored as failed recall; restart scoring uses its own proxy session.
- **Fact probes** send `X-Bench-Probe: 1`, so the proxy does not store their answers as facts.
- **New output:** cache hit rates for both sides, task-success checks (`task_success_checks` in scenarios), and a pooled recall gate (`--recall-margin`, default 0.05; `--kill-criterion` selects the older rule).
- `PROXY_ADMIN_TOKEN` is sent as `X-Admin-Token` on config and trace calls, for proxies that set `ADMIN_TOKEN`.
- Tests: `tests/test_proxy_arm_preflight.py`, `tests/test_proxy_suite.py`, `tests/test_chat_api.py`.

## 2026-12-06 - `build --rebuild`: re-extract an existing graph in place (Menhir #469)

- `python -m archolith_bench.build --build <yaml> --rebuild --rebuild-run-name NAME --rebuild-max-spend USD [--approval-sha SHA]` runs Menhir's `ingest-reextract` on the existing capture-on graph (`ingest.graphiti_replay_capture: 1`), so a release that changes ingest code re-pays only the LLM calls whose request changed instead of a fresh build. Without `--approval-sha` it is a dry run that prints the sha to approve; with it, the apply runs `--apply --offline-snapshot` against the manifest's namespaces. Mutually exclusive with `--resume`, `--fresh`, `--retry-failed` and `--check`; inherited `LME_REBUILD*` exports are ignored.
- Gates: `check-retry --noncanonical` always (the Menhir commit differs on purpose; every behavior key must still match), the graph's provenance must record replay capture as enabled, Neo4j must already run, and nothing may serve the build's Menhir port. The apply records a `rebuild` provenance phase (`completed`, or left `started` after exit 3 so the same command resumes), writes `rebuild-<name>/rebuild-summary.json` (state, Menhir's spend, the telemetry spend delta, refused namespaces) and rewrites the ingestion manifest with a `rebuild` section (`kind` unchanged). Embedding backfill, promotion and date backfill are skipped.
- The graph is changed in place, and namespaces with anchored turns, Views or TypedAssertions are refused (they need a fresh build). Results from a rebuilt graph are labelled "re-extracted in place (not a fresh ingest)".
- `lib/ingest_manifest.py write --rebuild <summary.json>`. `tests/test_build_rebuild.py`.
- `CHANGELOG-archive.md`: the oldest dated entry moved there (10-entry limit).

## 2026-12-01 - Menhir #469 replay capture on for bench ingest

- `LME_GRAPHITI_REPLAY_CAPTURE` (default `1`; build YAML `ingest.graphiti_replay_capture`) sets Menhir's `MENHIR_GRAPHITI_REPLAY_CAPTURE` for LME ingest. Replay is bench-only for now (owner decision D1; Menhir keeps it off in production). Capture changes extraction prompts (declared attributes), seeds uuids from the twin, uses an exact vector scan and keeps raw responses and vectors in the run's telemetry sidecar, so capture-on builds are not comparable with earlier graphs.
- The setting is part of the run identity and a recorded-later key: a resume or retry that changes it, or that targets a graph built before it was recorded, is refused.
- `CHANGELOG-archive.md`: the oldest dated entry moved there (10-entry limit).

## 2026-11-28 - Sprint v2: archolith-harness agent, sprint-v2.1 prompts, served Menhir releases, run comparison

- `run_longitudinal_sprint_bench.py --agent archolith-harness` runs each session in the in-process harness (Responses API, Flex); `--harness-flex open|fallback` picks no session clock, or `--timeout-s` with a Standard resend. Rate-limit, quota and auth 429s halt the campaign; Flex capacity 429s are retried.
- Prompt set `sprint-v2.1` (recorded as `prompt_set`; the rubric stays `sprint-v2`): the Menhir arm is told to save with `add_memory` wherever the notes arm is told to write notes, names only lean-profile tools (`blast_radius` / `affected_tests` are `query_structure` query types), and is told the structural index's project name.
- With `--graph` and no `--serve` or `--menhir-mcp-url`, a live run serves `--menhir-release` (default `latest`, the highest `vX.Y.Z` tag of `--menhir-repo`): one worktree per tag under `~/.cache/archolith-bench/menhir-releases` (`ARCHOLITH_BENCH_RELEASE_CACHE`), installed with `uv sync --frozen`, recorded as `menhir_release` and in the run's resolved config, so a resume after a newer release is refused. `--serve <tree>` still serves an unreleased branch. Any served tree without the lean tool set is refused.
- `scripts/compare_sprint_runs.py RUN RUN...` prints per-arm means and first names every identity key that differs (Menhir release and commit, prompt set, rubric, fixture, agent and model); `--strict` exits 3 when the Menhir builds differ.
- `CHANGELOG-archive.md`: the oldest dated entry moved there (10-entry limit).

## 2026-11-21 - Streamlined harness: staged runs, build YAML and build CLI (PRs #59-#61, #63, #64)

- Staged runs (`python -m archolith_bench.staged`): run dirs, YAML arms and `MenhirSystem` over Menhir's `BackendClient` (#59); the rejected V2-V5 value arms are gone (#60); prompt files are hashed into the run id, with rerun and compare (#61). `staged run --serve <menhir tree> --graph builds/<x>.yaml` replaces `recall_ab.sh`.
- Graph builds (`python -m archolith_bench.build --build builds/<x>.yaml`): the build YAML resolves to the `LME_*` settings, LME ingest talks to Menhir only through `BackendClient` and Menhir build ops, and the pipeline moved from `build_graph.sh` into `archolith_bench.build.pipeline` (#63). `--retry-failed` replaces `retry.sh`, `--check` replaces `status.sh` and `lme.sh validate`, dead `lme.sh` verbs are retired (#64).
- The build CLI now resolves its settings in Python (`archolith_bench/build/settings.py`) and starts `pipeline.py` itself; it no longer runs `config.sh` or `build_graph.sh`. Both shell files remain for the shell tools that still use them, and `settings.py` must be kept in sync with `config.sh` (a parity test checks it).
- Capability fixtures (F5 decision supersession, and later the KU buildout and SSA-56) live in the private repo `Archolith/archolith-fixtures`, which depends on this bench for `run_flex`; the bench runs them.
- The layered graph store (`archolith_bench/graphs/`, #66) was reverted as more machinery than the goal needs: the bench serves Menhir trees over built graphs (`staged run --serve`), and a fixture keeps its own graph on a named Docker volume.
- Provenance names the code that served the graph (P8a.3): a build records the Menhir commit of `MENHIR_FRONTIER`, the tree that serves ingest (it recorded `MENHIR_MAIN`, which differed whenever the two were set apart), and `staged run --serve` records the graph's build (build id, Neo4j name, the build's commits and surface digest, from its provenance file via `--graph-results-dir`) beside the served tree's `menhir_commit`. Served runs therefore get new run ids; other runs keep theirs.
- `CHANGELOG-archive.md`: the oldest dated entry moved there (10-entry limit).

## 2026-10-29 - Wide ingest by default (`LME_INGEST_CONCURRENCY=30`); paid runs under $0.25 pre-approved with a cost ceiling

- `.agent/README.md` (LLM-call helpers) and `scripts/longmemeval/README.md` (Prerequisites) state the owner's standing rule: ingest as many namespaces at once as the system can handle within reason (every namespace of a staged fixture), parallel lanes, slices and shards, lowering it only for a measured, recorded limit. A paid run under $0.25 needs no owner go-ahead if a cost monitor with a manual ceiling (the cost guard, `rs-score.sh` ceilings, `run_flex(max_usd=...)`) covers it.
- `LME_INGEST_CONCURRENCY` now defaults to 30 (was 1) in `config.sh` and as `ingest.py`'s `--namespace-window` fallback; 30 namespaces at once was measured clean on 2026-10-29. The guarded KU reingest keeps its own 1-4 width.
- `CHANGELOG-archive.md`: the oldest dated entry moved there (10-entry limit).
- Removed `scripts/longmemeval/analysis/ablation_sweep.sh`, the `lme.sh ablation` verb and `LME_PORT_ABL`. Every arm set retired `MENHIR_FRONTIER_*` flags that Menhir ignores, so all arms ran the same config.
- LME answer model defaults to `gpt-6-luna` (was `gpt-4o`), on the Flex tier like every other LLM role (owner decision for the frozen run, Menhir #123). Covers `config.sh`, the rescore and answer/brief A/B fallbacks, and the KU buildout scripts' `BENCHMARK_MODEL`, which was hard-coded to `gpt-4o` alongside `--model "${LME_ANSWER_MODEL}"`. The answer model is part of the checkpoint name, so earlier gpt-4o checkpoints no longer resume.

## 2026-10-26 - LME answer prompt gives tailored suggestions for advice questions

- `_MEMORY_SYSTEM_PROMPT`: when a question asks for suggestions, tips, advice or recommendations, the answer model gives concrete suggestions tailored to what the memory shows about the user, and may use general knowledge for it, instead of saying the memory holds no suggestions. The prompt fingerprint changes, so existing checkpoints are not reused.
- Measured by replaying the answer step 3 times over the o500 src-spread-par recorded contexts (same recall, same judge): 0.803 to 0.813 mean; preference questions 0.722 to 0.844, other types within noise.
- `tests/test_longmemeval_answer_prompt.py`.
