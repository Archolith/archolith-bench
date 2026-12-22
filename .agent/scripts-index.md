# archolith-bench — Durable Script Index

Local counterpart to `projects/archolith/menhir/.agent/scripts-index.md`, which indexes every
durable script in **both** repos by the question it answers and defines the naming convention
(`_name.py` is a throwaway — delete it once its finding is written down, never index it; `name.py`
is a durable instrument — index it in the same commit that adds it). Keep the two indexes in sync:
this file holds the full per-script methodology; the menhir index holds a short cross-repo pointer
to each entry here.

## Experiment registry

`python -m archolith_bench.core.experiment_registry find <words>` searches the ideas already tried and
still open (`experiments/registry.csv`). `render` rebuilds the tables in `experiments/README.md`; `check`
reports malformed rows.

## Selective forgetting

`experiments/menhir-selective-forgetting/decisive_p0.py` freezes the S1–S5 fixtures and hand-labelled
calibration set and gates the live judge. `decisive_run.py` in the same directory captures the matched
Retain/Erase/Never pilot and controls on disposable remote Neo4j, replays the saved-packet prompt
comparison, and gates the separately approved full run. `decisive_report.py` renders staged evidence
and reconciles Luna Flex telemetry offline. Run instructions are in the experiment's `LUNA.md`.

## Scalar-identity / dependency-bridge research instruments

The scalar-identity acceptance, noisy, isolated and cumulative panels (`measure_scalar_identity_*`)
were archived in reorg step 5 (#97); tag `archive/reorg-step5-2026-11-28` keeps them.

The dependency-evidence bridge has a separate offline measurement runner:

```bash
python scripts/measure_dependency_scalar_bridge.py --menhir-root ../menhir \
  --json-out results/dependency-bridge/report.json \
  --markdown-out results/dependency-bridge/report.md
```

`measure_dependency_scalar_bridge.py` is the **Bench-owned, offline** evidence-bridge validator. It
strictly verifies the 48-case fixture SHA/version, builds raw candidates from supplied subject,
operation/value, claim text, and locators, and loads the real Menhir adapter, immutable evidence
models, and Phase-A dependency rule. It has no LLM, network, runtime, Neo4j, cache, or
bridge-to-baseline fallback lane. Gold candidate locators are supplied explicitly, so span
recognition is reported as `not_measured_gold_locator_supplied`; role and operation
classification remain `not_measured`. Outputs refuse overwrite and create parent directories.

The authoritative r2 execution is recorded in
`results/dependency-scalar-bridge/phase-a-v1-20260806-r2/report.{json,md}` for fixture SHA (over the
canonical JSON of its `cases`, not the file bytes)
`bde118508cf55c94bbd10fc88fbc625a0f465859a545f3ca79deb391a25ba57b`: 48 cases, 5/6 supported
identities/provenance exact, 0/14 unsupported composed, 0/28 false-current, 45/45 evidence
provenance, 45/45 bridge provenance, 179/192 cue exact, and edges 135 TP / 180 predicted / 144
gold (P .75/R .9375/F1 .8333). Proposal parity was 45/48 (three `temporal_past_only` adapter
drops); composer replay was stable 45/45; baseline composition was 2/48 (43 abstain, 3 drops).
R1 was the historical first execution with incomplete git provenance; r2 changed instrumentation
only and aggregates/cases are identical. Promotion remains `not_evaluable`, and recognition,
role/operation, performance, cache, and full replay gates remain unmeasured. The one supported miss
is bare `retain`; no post-hoc holdout tuning is permitted — broader support requires an independent
policy panel. Report SHA256: JSON
`53aff17ecd1d758f2d808050e9ac8e2512f269a3254ae2fee99f25d2696fc412`; Markdown
`3284c6d81d47e22907c7fcd6fe79993ca65fa386a7206366d9d079ac78999287`.

## Recall-packet evaluation instruments

`archolith_fixtures/ku/analysis/run_typed_recall_packet_rescore.py` (archolith-fixtures; moved out of
the bench) is a noncanonical,
recall-only comparison of Menhir Recall Lab's full or query-filtered typed packet against the
canonical KU78 recall checkpoint. It reuses an existing graph, performs no ingest or graph writes,
rejects incomplete answer/judge evidence, records code and fixture provenance, and writes task
transitions plus token totals under a new run directory. It requires a live read-only Recall Lab
endpoint and explicit answer/judge provider credentials.

`archolith_fixtures/ku/analysis/run_packet_shape_panel.py` (archolith-fixtures) is the paired preregistered held-out packet
shape panel. It excludes the five development cases, reuses the same production retrieval results
for both shapes, scores ten fixed strata, and labels every result noncanonical and recall-only. It
may make paid answer/judge calls and writes its registration, fixture, checkpoints, results, and
provenance under archolith-fixtures `results/ku/`.

## Free recall checks

`python -m archolith_bench.core.recall_check capture|compare|changed` answers, before anyone pays for answers:
did a recall change drop labelled evidence, and which questions does it affect at all? Works on any question set
in the format its docstring gives; `archolith_bench/memory_qa/longmemeval/lib/recall_alarm.py` takes the same
commands on LongMemEval files. No answer or judge calls. `lib/recall_gate.py` makes the check a condition of
large paid LongMemEval runs. Limits: `archolith_bench/memory_qa/longmemeval/README.md`.
Tests: `tests/test_recall_check.py`, `tests/test_recall_alarm.py`, `tests/test_recall_gate.py`.

## menhir ScalarStateView instruments (live here, documented in menhir)

`scripts/scalar_state_coverage.py` and its siblings (`run_scalar_state_e2e.sh`,
`inspect_scalar_state_graph.py`, `scalar_view_authority_live.py`, `scalar_leads_authority_live.py`,
`scalar_phase_d.py`) measure menhir's scalar/View ingest path. They live here because they import
`archolith_bench.structured_state.scalar_state_view.menhir_scalar_state` fixtures and the
`scalar_bolt` prod guard (same package).

Anyone working in menhir looks for them there and does not find them, then re-derives the answers by
hand. The index that prevents that is
`projects/archolith/menhir/.agent/workflows/scalar_state_measurement.md` — **keep it in sync when
adding, renaming, or removing an instrument here.**

Frozen methodology: every measured run uses a FRESH ISOLATED menhir+neo4j stack. Stacking rounds on
one stack is invalid for comparative yield.

## Agent repo-QA benchmark (formerly Beacon agent-task evaluation, P3)

`archolith-bench agent-repo-qa plan|run` (`archolith_bench/agent_tasks/agent_repo_qa/`; `beacon-eval` is a deprecated alias) answers: does a Beacon
endpoint help a coding agent orient, compared with `AGENTS.md` and docs alone, and with the beacon
pasted into the prompt? Conditions A (docs), B (+ Beacon MCP, the only MCP server), C (+
`beacon.generated.yaml` in the prompt); same model (`deepseek/deepseek-v4-flash` via OpenCode), same
pinned commit (`repos.json`). Each run gets a fresh export and a private OpenCode config with every
MCP server disabled (a port of cth.harness `createStrippedConfig`); B adds Beacon through
`OPENCODE_CONFIG_CONTENT`. Answers end in a fixed JSON block scored deterministically against gold
answers in `tasks/<repo>/<task>.json` (only owner-`reviewed` tasks run unless
`--include-unreviewed`). Paid: token use is summed from OpenCode events; the matrix stops before a
`--budget-tokens` cap (default 20M) and at the first rate-limit error, never retrying. Plan:
`IdeaProjects/.agent/archive/plans/beacon-p3-agent-task-evaluation-plan-2026-09-23.md`. Offline tests:
`tests/test_beacon_eval.py` (a stub replaces OpenCode).

