# LongMemEval Framework

> Paths: `lib/<x>.py` below means `archolith_bench/memory_qa/longmemeval/lib/<x>.py`;
> `analysis/...` is under this directory (`scripts/longmemeval/analysis/`).

A self-contained testing framework for LongMemEval (LME) Mode-B evaluations of menhir's recall and ingest capabilities against extended conversation memory haystacks.

## What This Measures

### Recall-Only A/B
Compares `no_memory` vs `menhir_recall` on a **shared, pre-built persistent graph**. Tests whether a menhir variant can correctly rank relevant episodic facts during retrieval. This is **blind to ingest-code changes** — both variants retrieve from the same graph, so only the recall/ranking path is tested.

Workflow: build → `python -m archolith_bench.staged run --serve <menhir tree> --graph builds/<x>.yaml` (once per tree) → `staged compare`

### Buildout A/B
Compares main vs frontier branch **ingest code** by building two fresh graphs from the same question slice, then running recall+QA on each. Isolates the contribution of ingest-time temporal reasoning, belief gate, and other graph-construction features. This **reveals ingest-code quality** that recall-only cannot see.

Workflow: one build YAML per tree (distinct `ns_prefix`, `neo4j_name`, `neo4j_vol`), each built with
`python -m archolith_bench.build --build builds/<x>.yaml --menhir-url <that tree's serve>`, then
`staged run` on each graph and `staged compare`. The KU buildout driver lives in archolith-fixtures
(contract: `archolith_bench/memory_qa/longmemeval/INTERFACE.md`).

### Analysis Harnesses
Measurement tools isolating specific aspects:
- **Answer matrix**: accuracy across 3 menhir configs × 6 question types (measures retrieval + generation separately)
- **MSC sweep**: minimal-sufficient-context (k vs accuracy curve) reveals the brief-construction bottleneck
- **Retrieval quality**: deterministic gold-presence-at-rank (no answer-model spend)
- **D0 retrieval entropy** (`analysis/entropy.sh [floor|delivered|both]`): distance-from-query-sufficient-state, GPT-free; FLOOR = evidence dispersion, DELIVERED = retriever walk to first gold hit
- **Analysis output dirs**: each analysis run writes a fresh `results/memory_qa/longmemeval/analysis/<name>/<run_id>/` (answer_ab, answer_ab_confirm, entropy, capstone, perception_tune, perception_write, acquisition_window, recall_lab_investigate). Env overrides (`AB_OUT`, `LME_ENTROPY_OUT`, `PT_OUT`, `PC_OUT`, `AW_OUT`, `BRIEF_OUT_DIR`) still win. Multi-phase flows never pick "latest": `capstone.sh delta` / `run --reuse-baseline` require `CAPSTONE_RUN_DIR` (the dir `run` printed), and `answer_ab.py MODE=score` requires `AB_OUT`.
- **Perception gate tuning** (`analysis/perception_tune.py`, env `PT_*`): live threshold/veto sweep of menhir-frontier's perception boundary over the counting + held-out slices (dataset+LLM, no graph)
- **Acquisition window** (`analysis/acquisition_window.py`, env `AW_*`): Lever A σ WINDOW measurement — extract acquisitions → timeline → read-time windowed count (rolling vs calendar) vs gold (dataset+LLM, no graph)
- **Arm C capstone** (`analysis/capstone.sh run|delta|cleanup`): the honest end-to-end — baseline D0 → gated perception writes real Views into the graph (`perception_write.py`) → post D0 → delta report (`perception_delta.py`, counting collapse + held-out Goodhart guard). Writes are source-tagged `perception-capstone`; `cleanup` removes them exactly.

## Stratification ⚠️ Load-Bearing

The LongMemEval dataset is grouped by `question_type`:
1. `temporal-reasoning` — "what happened earlier"
2. `multi-session` — facts across multiple conversation sessions
3. `knowledge-update` — user-stated facts that change over time
4. `single-session-user` — facts the user stated in one session
5. `single-session-assistant` — facts the assistant inferred in one session
6. `single-session-preference` — user preferences stated once

**⚠️ Bare `--limit N` takes the first N items, which are 100% `temporal-reasoning`.** This is a sampling trap. All fair runs **MUST** sweep all 6 types via `--subset <type>` with `LME_PER_TYPE` items each (configurable, default 15/type).

The built-in analysis harnesses (`matrix`, `msc`) already loop across all 6 types. `staged run` accepts `--subset` to run a single type.

## Prerequisites

- Docker (Neo4j 5.26, menhir serve)
- `archolith-bench` venv with `[longmemeval]` extra
- `menhir` venv (main branch, installed under `../../menhir` relative to bench root)
- `menhir-frontier` venv (optional, for frontier A/B). **As of 2026-07-15, `MENHIR_FRONTIER`
  defaults to `MENHIR_MAIN`** (the frontier branch merged to main, so `../../menhir-frontier` no
  longer exists) — only set `MENHIR_FRONTIER` explicitly if a real frontier fork checkout returns.
- OpenAI API key in `archolith-bench/.env` as `OPENAI_API_KEY`
- HuggingFace dataset: `xiaowu0162/longmemeval` (auto-cached)

**Parallelism and spend.** Run as parallel as the system can handle within reason. Ingest every
namespace of a fixture at once (`LME_INGEST_CONCURRENCY`, default 30; the staged campaign uses the
item count). Lower it only for a measured limit, and record why. Paid runs under $0.25 are pre-approved
when each has a cost monitor with a manual ceiling. Check recall for free first: runs above 30 questions
refuse to start without `--recall-check` or `--no-recall-check "<reason>"`
([how](../../archolith_bench/memory_qa/longmemeval/README.md#free-recall-checks)). The full spending rule is in
[`.agent/README.md`](../../.agent/README.md#parallelism-and-paid-run-approval-standing-owner-rule-2026-10-29).

## Quickstart

```bash
# 1. Build the persistent graph once (~1 day for 500-item oracle variant was measured with
#    LME_EXTRACT_MODEL=gpt-4.1-nano; now defaults to gpt-6-luna on Flex, which is slower --
#    this estimate is stale until re-measured)
python -m archolith_bench.build --build builds/default.yaml   # or: ./build_graph.sh 500

# 2. Check build progress (read-only; safe mid-ingest: live counts come from the build's own Menhir)
python -m archolith_bench.build --build builds/default.yaml --check   # --watch 30 to repeat

# 3. Recall-only A/B: main vs frontier on the built graph
python -m archolith_bench.staged run --arm arms/menhir_recall.yaml --fixture <fixture.json> \
  --serve ../menhir --graph builds/default.yaml \
  --no-recall-check "baseline"                         # one run per Menhir tree; later: --recall-check runs/<a>
python -m archolith_bench.staged compare runs/<a> runs/<b>

# 4. Analysis (stratified, all 6 types)
./analysis/answer_matrix.sh             # answer accuracy
./analysis/msc_sweep.sh node_plain      # minimal sufficient context (main config)

# 5. M1 IR gate (retrieval-only, no answer-model spend; needs a menhir server on LME_PORT_RQ):
#    run analysis/lib/retrieval_quality.py with the Menhir python, MENHIR_URL=http://localhost:$LME_PORT_RQ,
#    LME_BOLT and LME_NEO4J_PW set. LME_PER_TYPE=133 covers the full 500-item corpus; default 15 = 90 items.
```

For individual types:

```bash
python -m archolith_bench.staged run --arm arms/menhir_recall.yaml --fixture <fixture.json> \
  --serve <menhir tree> --graph builds/default.yaml --subset temporal-reasoning \
  --recall-check runs/<a>                              # or --no-recall-check "<reason>"
```

## Explicit consolidation lanes

Benchmark mode keeps the maintenance scheduler disabled. Builds invoke `/api/phase3/run`
after each namespace drains when any lane is requested. Select scalars with
`LME_SCALAR_STATE_ENABLED=1`; omitted lanes remain off. The KU driver (archolith-fixtures `scripts/ku/run_ku.sh`) requires scalars and
scalar history. Menhir archived the event-history lane on 2026-10-28, so `build_graph.sh` (and the
KU driver) refuse `LME_EVENT_HISTORY_ENABLED=1`; the setting stays only for provenance. Menhir removed the consolidation counter lane on 2026-10-28, so
`build_graph.sh` refuses `LME_COUNTER_STATE_ENABLED=1`.

The request and the server counter setting both reflect the counter selection. Requested
lanes must complete before a namespace enters the manifest. Events may legitimately produce
zero assertions; an event failure or evidence remaining beyond the watermark refuses the run,
including shared-budget exhaustion after partial processing. The harness requires the Menhir
Phase-3 response fields `counter_enabled`, `scalar_llm_calls`, and `event_dirty_after`.
Older servers cannot certify these requested lanes and are rejected.

Each manifest row retains `consolidation_requested`, `consolidation_result`, and the sample
count. `consolidation_llm_calls` counts all lanes, while `scalar_llm_calls` and `event_llm_calls`
count only their respective work. Final acceptance rechecks the receipts against the declared
run settings. Resuming with different lanes or missing completion receipts is refused.

## Graph Lifecycle

Graphiti author-node binding is selected with `LME_CANONICAL_SELF_BINDING_MODE=off|observe|enforce`
(default `off`, falling back to an explicitly supplied `MENHIR_CANONICAL_SELF_BINDING_MODE`).
The build validates and forwards the mode, records it in graph provenance, and refuses a resume with a
changed or previously unrecorded mode. `observe` records decisions without applying binding;
`enforce` applies the automatic-memory identity contract, not a guarantee of fact attribution.
Choose and freeze the mode before the final ingest; no mode or feature default is promoted here.

`LME_GRAPHITI_REPLAY_CAPTURE=0|1` (default `1`, falling back to an explicitly supplied `MENHIR_GRAPHITI_REPLAY_CAPTURE`) turns on Menhir's #469 Graphiti replay capture for ingest. It is on for bench only (owner decision D1; off in production) and needs a Menhir build that has the setting.

Anchored time is on by default for builds: `LME_ANCHORED_TIME_RESOLVER=1`, with
`LME_ANCHORED_TIME_MODEL` (and `_ATTACH_MODEL`) defaulting to `gpt-6-luna`. Since the #168 freeze
Menhir runs the attach check and expiry whenever the resolver is on; neither is a separate setting.
The resolver requires `LME_EXTRACT_PROVIDER=openai`. The build (and `--retry-failed`) refuses to start
Menhir when the environment sets a flag the serving tree lists as retired (`lib/retired_flags.py`).
`LME_OPENAI_SERVICE_TIER` (default `flex`) is forwarded as `MENHIR_OPENAI_SERVICE_TIER` (set in
`config.sh`, so the recall and analysis serves of every wrapper get it too, not only the build) and, for
the harness's answer and judge calls, as `BENCHMARK_SERVICE_TIER`; both apply it only to reasoning
models on the OpenAI endpoint. The harness fails an item (it is not checkpointed, so a resume
retries it) rather than scoring a failed answer or judge call. These settings
and `LME_EXTRACT_MODEL` are part of the graph's provenance identity: a resume that changes them,
or that sets them on a graph whose record predates them, is refused.

`build --retry-failed` serves Menhir with the build's own settings and runs
`run_provenance.py check-retry` first, refusing to re-enrich a graph whose recorded settings,
commits, or surface differ. It never creates or starts the graph, and records its pass as a
`retry-failed` phase. The reset and drain go through Menhir ops (`lib/retry_failed.py`), over this
build's manifest namespaces only.

1. **Build**: `python -m archolith_bench.build --build builds/<x>.yaml` (or `build_graph.sh [N]`) — ingest N items (default 30, full 500 in oracle mode takes ~1 day) into a fresh persistent Neo4j, then leave it up. Build finishes by promoting every manifest namespace to PERSISTENT scope through Menhir's `promote_namespace_scope` op (`lib/promote.py`), so builds end ready-to-recall. Idempotent and non-destructive. See [Memory scope](#memory-scope-regular-vs-session) below.
2. **Recall A/B**: `python -m archolith_bench.staged run --serve <menhir tree> --graph builds/<x>.yaml ...` per tree, then `staged compare` — serves that tree's source over the built graph for the search stage; read-only, never resets it. The run records both commits: `menhir_commit` is the served tree, and `graph` is the build it read (build id, Neo4j name, and the build's `menhir_commit`, `bench_commit` and `surface_digest` from `graph-provenance-<name>.json` under `--graph-results-dir`, default `$LME_RESULTS_DIR`; null when that file is missing). Both are part of the run id.
3. **Retry failed**: `python -m archolith_bench.build --build builds/<x>.yaml --retry-failed [--drain-timeout S]` — reset+drain this build's FAILED episodes.

**Rule**: Never reset a built graph. The manifest (`results/lme-ingest/manifest.json` for the
canonical `menhir-lme-neo4j` container; `manifest-<LME_NEO4J_NAME>.json` for any other container
name, e.g. a throwaway smoke build — see `config.sh:LME_MANIFEST_PATH`) tracks ingested items; a
fresh build needs all 500 questions re-ingested.

### Memory scope: regular vs. session

menhir stamps freshly-extracted `Entity` nodes as **`SESSION`** scope; only the consolidation
pass promotes reinforced facts to **`PERSISTENT`**. But consolidation is off in benchmark mode,
*and* it **deletes** low-sharpness one-off facts — which is most LME answer entities. So without
intervention every benchmark memory stays `SESSION` forever.

That matters because recall filters out `SESSION` nodes unless `include_session=True`
(`recall_service.py:937`). Consequences of leaving them `SESSION`:
- `build_context` returns **empty briefs** (it calls recall without `include_session`).
- Any plain (non-session) recall path sees **nothing**.

LME facts are durable knowledge the system should always recall, so we write them as **regular
memories**: the build pipeline calls Menhir's `promote_namespace_scope` op per namespace
(`lib/promote.py`), a `SESSION → PERSISTENT` flip (nodes + `RELATES_TO` edges), at the end of every build. This is **non-destructive** (nothing deleted,
unlike consolidation) and does **not** change existing recall-only A/B results — those already
pass `include_session=True`, so the nodes were always visible; promotion only *also* exposes them
to `build_context` and plain recall.

### Temporal grounding: verify dates from the ingest

The ingest now projects the session's historical `reference_time` into Graphiti. The earlier
missing projection was fixed in Menhir (`27d9bad`). `build_graph.sh` defaults to
`LME_BACKFILL_DATES=0`, so a fresh graph must have correct `valid_at` values without a repair.
Before accepting a candidate, run the isolated date smoke (`run_date_smoke.sh`) and inspect its
fixture comparison. This uses a separate container and volume and keeps backfill disabled.

For a bounded Oracle preflight, set `LME_FIXTURE_PATH` to an explicit JSON fixture and
`LME_REQUIRE_FRESH=1` before building. The build checks the fixture count and SHA-256 before
starting Docker, records both in provenance, and passes that exact fixture to the ingester.
Use a distinct container, volume, ports, and manifest for each attempt. A bare `build 5`
without a fixture selects the dataset's first five items and is not a per-type smoke.
The build accepts `OPENAI_API_KEY` from the process environment; it falls back to the bench
checkout's `.env` only when that variable is unset. Keep credentials out of fixtures and
provenance.

The backfill remains available for an explicitly chosen legacy repair, with a dry-run first:

```bash
./scripts/longmemeval/lme.sh backfill-dates --dry-run   # preview counts
./scripts/longmemeval/lme.sh backfill-dates             # apply (writes a revert snapshot first)
```

Do not use a backfill as proof that a new ingest handles historical dates. A repair writes a
revert snapshot under `results/lme-ingest/`; see `config.sh:LME_REVERT_SNAPSHOT_PATH`.

## Recall run record

Every staged run writes `runs/<arm>-<hash>/config.resolved.yaml`: the arm, fixture path and sha256,
prompt fingerprints and prompt-file hashes, renderer hash, the served Menhir commit (`+dirty` for
uncommitted changes), answer model and judge. The run id hashes it, so a changed setting is a new run.

## Per-run Telemetry

The build and `staged run --serve` export `MENHIR_MCP_TELEMETRY_DB` to a run-local SQLite
path (`$LME_RESULTS_DIR/mcp_telemetry.db` for builds, `<run dir>/mcp_telemetry.db` for
recall). This preserves vote receipts, lifecycle events, and scalar audit trails alongside results
so the dashboard's `ScalarTaskReader` can display them and the acceptance validator can check for
their presence.

Current Menhir builds also persist `llm_usage_events`, one terminal row per instrumented
provider-client call.
The row contains run/episode provenance, model and endpoint, latency, the raw provider usage object,
and exact input/output/total/cached/reasoning token fields when reported. Counts are not estimated:
`missing_usage_calls` identifies completed calls whose provider omitted usage. The knowledge-update
wrapper snapshots the ingest aggregate to `$LME_RESULTS_DIR/ingest_llm_usage.json` before recall,
including model/endpoint breakdowns. Recall uses the same run-local telemetry DB. After the harness,
the wrapper writes `$LME_RESULTS_DIR/run_llm_usage.json`, combining the final Menhir total with the
harness checkpoint's answer-model and optional LLM-judge totals, with per-arm and per-operation
breakdowns. Its `complete` flag is true only when both sources are present. Cost should be derived
later from these immutable token counts and the price schedule being evaluated.

## Acceptance Validation

`python -m archolith_bench.build --build builds/<x>.yaml --check --expected-items N` runs
`lib/validate_run.py` against the build's provenance file,
manifest, and telemetry DB. This acceptance command requires fresh-graph, clean-commit,
fingerprinted provenance and refuses to run without `--expected N`, so a short manifest cannot
pass. It emits a machine-readable JSON report covering:

- **manifest cardinality** (expected vs actual items)
- **zero failed episodes** (`failed_remaining` is known and zero for every manifest item;
  timed-out drains fail)
- **projection counts** (assertions, scalar_state Views)
- **provenance chain** (every extracted user source turn has a user-tier memory admitted on its
  TurnEvidence, every admitted turn has an evidence projection, and every typed assertion is
  founded on, or grounded through, TurnEvidence in its own namespace)
- **source-time integrity** (every Graphiti episode's `valid_at` is one of the haystack session
  dates the bench submitted, and every READY queue episode resolves to exactly one Graphiti
  episode whose `valid_at` equals its `reference_time`)
- **namespace isolation** (all namespaces start with the configured prefix, and no node or edge in
  a namespace links to another namespace)
- **commit immutability** (all attempts ran the same Menhir and bench code)
- **fresh, clean provenance** (new volume, required freshness, clean tracked/untracked source,
  and a recorded surface fingerprint)
- **canonical label** (warns if the run is marked noncanonical)
- **telemetry presence** (DB exists and has lifecycle events)
- **completed phases** (every recorded phase completed; empty phase history fails)

Exit 0 on PASS; exit 1 on any FAIL check. The report is also written to
`$LME_RESULTS_DIR/acceptance-report.json`.

## run_provenance.json Contract (append-only)

A buildout is resumable, so its provenance file outlives the process that created it. Every write
is therefore **additive** — `lib/run_provenance.py` owns the file, and neither wrapper may `cat >`
it. This applies to `run_provenance.json` and to `graph-provenance-<container>.json`.

| Field | Meaning |
|---|---|
| *(top level)* | Frozen after the first attempt. Describes the graph on disk — `graph_fresh`, `volume_pre_existed`, dataset, and the settings the data was actually ingested under. The IR gate (`analysis/lib/retrieval_quality.py`) reads `graph_fresh` from here. |
| `identity` | `run_id`, `arm`, fixture hash/count, container/volume, dataset, variant, namespace prefix, `menhir_commit`, and `bench_commit` (when supplied by that wrapper). A resume that disagrees on any recorded identity field is **refused**. Code commits are also immutable in canonical mode; set `LME_NONCANONICAL=1` to permit mixed-code resumes for development iteration (the output is labelled `noncanonical`). |
| `attempts[]` | Every attempt in full, first included, numbered, with `phases_interrupted`. |
| `latest_attempt` | Mirror of the most recent attempt, for readers that want current values. |
| `phases[]` | One entry per phase actually run. |
| `first_started_at` / `last_started_at` / `attempt_count` | Span of the whole run. |

Each phase entry records the state it inherited and the settings it truly ran under:

- `phase` — `build-graph`, `build-graph-checkpoint-continuation`, `recall-qa`, or `ingest-graph`
- `status` — `started`, `completed`, `failed`, or `interrupted`
- `manifest_items_at_start` / `manifest_question_ids_at_start` — what the phase inherited, which is
  what distinguishes a resumed phase from a fresh one
- `effective_settings` — read at phase start, not at preflight. The checkpoint continuation flips
  `require_fresh` and `ingest_stop_after_items`, so one preflight snapshot describes neither build
  phase. Includes commits/dirty state, `segmentation`, `strict_failure_policy`, the scalar
  threshold/`k`/call budget, the reconcile flags, the audit flags, and `turn_evidence_required`.

A phase is closed only on the success path, so a killed run leaves its phase `started`; the next
attempt's `begin` marks it `interrupted`. That is a fact worth seeing, not an error.

## Ingestion manifest (Menhir ADR 0011)

After a successful ingest, and again after `retry-failed`, while Neo4j still serves the graph,
the build writes `$LME_RESULTS_DIR/ingestion-manifest-<container>.json` (`lib/ingest_manifest.py`,
schema `ingest-manifest/1`, `kind: lme-build`). It is the per-graph record ADR 0011 section 7 asks
for. The shared parts come from `archolith_bench/core/ingest_manifest.py`, which every bench and
fixtures ingest path calls (see "Every ingest writes a manifest" in `ADDING-A-BENCHMARK.md`); the
build adds `services`, `graph_provenance` and `ingest`:

| Part | Contents |
|---|---|
| `code` | Menhir and bench checkout commit and dirty flag; `archolith-menhir` and `archolith-graphiti-core` versions from the serving venv, their commit when pip recorded one (VCS or editable install), and a `record_sha256` of each package's installed-file list, which pins a wheel install that has no commit |
| `graph` | `kept` (does the graph outlive the run), Neo4j container, image and volume, namespaces, and `census`: whole-graph node counts by label, relationship counts by type, Entity embedding size (read-only `cypher-shell`) |
| `services` | embedding model, reranker provider |
| `graph_provenance` | path and sha256 of `graph-provenance-<container>.json`, its identity, latest attempt and ingest phase |
| `ingest` | per-question manifest: item count, question types, namespaces, and totals (turns, episodes, TurnEvidence, TypedAssertion, Views, LLM tasks) |
| `llm_usage` | `run_llm_usage.json` (calls, tokens, cost), when the build wrote one |
| `snapshots` | preserved archives, added with `ingest_manifest.py add-snapshot <manifest> <archive> --label L` |
| `unavailable` | what ADR 0011 asks for that Menhir does not capture (raw extraction payloads, per-call sampling settings, `system_fingerprint`, rejected merge candidates) |

A part that cannot be read is `{"available": false, "reason": ...}`, never a guessed value. A
failed manifest is a warning: the ingest has already completed. A resumed build rewrites the
manifest and keeps its `snapshots`.

## Ledger: `ledger.csv` is the source, `LEDGER.md`'s table is generated

`LEDGER.md` carries real analysis — regression breakdowns, per-item tables, findings — and
that prose stays prose, hand-maintained. Its *scoreboard* was different: tabular data being
hand-typed, which meant nothing could join a score delta to a provenance delta without a
human reading both files.

So the scoreboard lives in `ledger.csv` under the `--results` directory (the KU ledger is archolith-fixtures `results/ku/ledger.csv`) and the markdown table is
generated from it. Edit the CSV, then render. Only the region between the
`BEGIN/END GENERATED SCOREBOARD` markers is rewritten; if those markers are missing the
generator refuses rather than guessing where the table is, because guessing would overwrite
analysis.

```bash
LIB=archolith_bench/memory_qa/longmemeval/lib

python $LIB/ledger.py render     # CSV -> the table in LEDGER.md
python $LIB/ledger.py validate   # rows vs. the closed vocabulary and the filesystem
python $LIB/ledger.py join A B   # score delta + surface blame, in one command
```

`join` is the question the ledger could not answer before: a score moved, where do I look
first? The delta comes from the CSV, the attribution from the surface fingerprints in each
run's provenance.

### Schema

The columns refuse to launder messy reality into clean numbers:

- `score` is empty unless the run produced exactly one usable score. A row reporting two arms
  (`v2c 0.667 / v2h 0.679`) keeps both in `score_raw` and leaves `score` empty — any single
  float there would be a fabrication.
- `status` is a closed vocabulary (`scored`, `multi_arm`, `killed`, `aborted`, `invalid`,
  `partial`, `measure_only`, `offline`), so an empty score always has a stated reason and is
  never ambiguous between *unscored* and *scored zero*.
- `canonical` is `""`, `superseded`, or `current`, and **at most one row may be `current`** —
  two rows claiming to be the current canonical evidence is an unresolved claim, not a
  formatting detail.

### `score.json`: the number, checkable

The buildout harness writes only `harness_recall/results.md` — rendered markdown. That is
why every `LEDGER.md` score was read by a human and retyped, and why six runs with real
scores never reached the scoreboard. `lib/score_extract.py` reads the authoritative source
instead — `harness_recall/.checkpoint_*.jsonl`, one line per (arm, task) carrying
`result.correct` — and writes per-arm `score.json` into the run directory. The buildout
wrapper now calls it after the harness; run it by hand on any older directory:

```bash
python archolith_bench/memory_qa/longmemeval/lib/score_extract.py <results>/<run>
```

It reproduces the hand-typed history exactly: 0.467, 0.346, 0.333 and 0.872 for the four
runs whose ledger rows carry a score and whose checkpoint survives, including
`68/78 recall vs 6/78 (0.077) no-memory` for the canonical run.

**It never picks a primary arm.** A run carries up to six (`no_memory`, `menhir_recall`,
`menhir_value_recall`, the v2/v3 variants), and which one a row quotes is a judgement:
`value-arm-verify-20260717` records **0.679**, its `menhir_value_recall` arm, while its
`menhir_recall` arm scored **0.333**. Auto-picking by name order publishes the wrong number.
So the ledger has a `primary_arm` column, and `validate` cross-checks the recorded score
against `score.json` for that arm — which catches a typo, a stale copy, and a number quoted
from the wrong arm. Two further guards: a declared arm absent from `score.json` fails, and an
arm whose item count disagrees with `items_total` warns.

`score_extract.py` also refuses to turn absence into zero — a run with no checkpoint raises
rather than reporting 0.0, because an aborted launch and a run that genuinely scored 0.0 are
different facts. It de-duplicates by (arm, task) with last-wins, since `--resume` appends and
a re-scored task would otherwise be counted twice.

### Severity model

`FAIL` means the ledger asserts something false; `WARN` means it is incomplete. Only `FAIL`
exits non-zero (use `--strict` to fail on warnings too), which keeps `validate` usable as a
gate instead of permanently red.

Validation runs in **both directions**. Rows → disk catches a row claiming a results directory
that is not there. Disk → rows catches the more dangerous case: a run that executed, wrote
provenance, and never reached the scoreboard, so its evidence exists but is invisible to
anyone reading the table. Note that `manifest.json` and `harness_recall/` are deliberately
*not* treated as score evidence — they prove ingest or recall ran, not that a number was
produced.

Both directions' checks need the evidence tree. `results/` is gitignored, so a fresh
checkout (CI included) has `ledger.csv` and none of the run directories: validate then skips
the on-disk cross-checks and says so in one WARN, while every schema and self-consistency
check still runs. Without that distinction, each row recording `has_results_dir=true` would
fail in CI for the one reason that is not a defect — the evidence was never committed. An
absent tree is *cannot check*, not *the claim is false*.

CI runs these as a named step (`Ledger and benchmark-surface reports`) on top of the suite's
own gates, so a red build names the offending row or file instead of reporting "a test
failed", and the WARN tier the tests ignore stays visible.

### Deliberate exclusions (`ledger-excluded.txt`)

Some run directories hold a real score but are not buildout results -- recall panels against an
existing graph, rescores, single-item diagnostics. Listing them in
`<results>/ledger-excluded.txt` (KU: archolith-fixtures `results/ku/ledger-excluded.txt`) as `<run_id>  <reason>` records that decision once
so the orphan finding stops reappearing and getting re-litigated.

Exclusion is kept honest by three guards, because "not in the scoreboard" must never become a
way to hide a result:

- **A reason is required.** An entry without one is refused outright.
- **Excluded runs are still counted** in one summary WARN, so the decision stays visible and
  their scores remain in each run's `score.json`.
- **A run that is both excluded and recorded FAILs**, and an exclusion naming a directory that
  no longer exists WARNs as stale.

**Current state of the real ledger: 0 FAIL, 24 WARN** (15 runs excluded as of 2026-09-08). The warnings are honest debt, not
noise: 24 rows cover 51 run directories, 9 directories hold a readable score with no row
(small-sample packet-shape and rescore panels — decide whether they belong in a *buildout*
scoreboard), and most pre-fingerprint runs cannot have their deltas attributed to files.

## Run cost: both halves, recorded

Recall/QA cost was always provider-reported in `harness_recall/results.md`. Ingest cost -- the
expensive half -- was not surfaced at all, so a 78-item buildout had an exactly-known $0.40
recall figure and an ingest figure nobody could state.

Menhir records the raw usage itself: `llm_usage_events` in the run's `mcp_telemetry.db`, written
via `infrastructure/telemetry/llm_usage_store.py`. That landed **2026-08-10**, which is why runs
before it (including `scalar-canonical-ku78-v1-20260806`) have no ingest tokens -- a date
problem, not a missing feature, and not backfillable.

`build_graph.sh` now writes `run_llm_usage.json` after every ingest, so a graph build records its
own cost whether or not anything later scores it. A wrapper that does score the graph overwrites
that file with the combined menhir+harness summary. When the harness produces no checkpoint the
buildout wrapper keeps the ingest-only summary rather than discarding it: losing the expensive
half because the scoring half failed is the failure this closes.

```bash
python archolith_bench/memory_qa/longmemeval/lib/summarize_llm_usage.py <run>/mcp_telemetry.db   --run-id <id> --output <run>/run_llm_usage.json          # ingest only
#   ... --harness-checkpoint <run>/harness_recall/.checkpoint_*.jsonl   # + recall
```

Rates live in `INGEST_RATES_USD_PER_1M` in that script: static and dated, matching
`core/metrics.py`'s convention. They are deliberately **not** `core.metrics.PRICING_DEFAULTS`,
which is keyed by provider and whose `openai` entry is gpt-4o ($2.50/$10.00), the former answer model;
ingest runs on gpt-4o-mini, 16x cheaper on input, so pricing ingest there would overstate a
buildout by roughly an order of magnitude.

**Cached input is priced at the cache rate.** Provider usage reports `input_tokens` as the FULL
prompt with `cached_input_tokens` as a SUBSET of it, so costing all input at the full rate
overcharges every cached call. That is not a rounding detail here: the 1-item smoke below had
33% of its input served from cache, and ignoring it overstated the run by 17%.

**An unknown model is reported, never priced at zero.** `unpriced_models` and `unpriced_calls`
say what could not be costed, and that row's `cost_usd` is `null` rather than `0.0` -- costing an
unrecognised model at zero would make a run carrying one look *cheaper* than one without it.
When `unpriced_calls` is non-zero, `cost_usd` is a floor.

**Measured 2026-09-08** (1-item date smoke, 23 turns): 96 chat calls + 23 embedding calls,
124,457 input / 5,334 output tokens of which **41,472 input (33%) were cache reads**, 0 calls
missing usage. Cost **$0.018759** cache-aware. The canonical 78-item run recorded 11,178 chat
calls (~143/item), which at that per-call rate is roughly **$2.20 ingest + $0.40 recall**.
Re-measure rather than trusting that extrapolation: the smoke item is one fixture item, not the
78-item average, and cache hit rate varies with how much prompt prefix repeats.

## Benchmark Surface Fingerprint (`bench-surface.yaml`)

A commit SHA does not establish what code a run executed. Two runs can share a SHA and
differ — a dirty tree, or an untracked file — and a file can change behavior in one commit
while `git log` attributes it to another. The assistant-turn gate in `claim_segmenter.py` is
the worked example: it was authored untracked, then swept into git by
`f49ab59 chore(bench): track 12 previously-untracked LME scripts`, so a commit-range diff
dates it wrongly and never names it.

`bench-surface.yaml` declares the paths that can move a score, tagged by pipeline stage
(`fixture` → `ingest` → `consolidate` → `recall` → `score` → `harness`).
`lib/bench_surface.py` hashes them into each run's provenance, so comparing two runs yields
file-level evidence instead of a commit-range guess.

```bash
# What is the surface right now?
python archolith_bench/memory_qa/longmemeval/lib/bench_surface.py fingerprint

# Why do these two runs differ?
python archolith_bench/memory_qa/longmemeval/lib/bench_surface.py blame \
  <results>/<run-a>/run_provenance.json \
  <results>/<run-b>/run_provenance.json
```

The KU driver (archolith-fixtures `scripts/ku/run_ku.sh`) calls `attach` after `begin`, recording the fingerprint
against the running attempt — per attempt, because separate attempts of one run may execute
different code.

Three properties it holds, because it is evidence and not a convenience:

- **A declared-but-absent file is recorded, not skipped.** Deleting a surface file changes
  the digest; a skipped path would leave it unchanged.
- **The manifest hashes itself** (`manifest_sha256` feeds `surface_digest`). Narrowing the
  surface is itself a change to what is tracked, so a shrunken declaration cannot go on
  looking stable.
- **A missing repo is an error, not a column of nulls** — an absent checkout would otherwise
  fingerprint as "every file deleted", which is wrong *and* stable across runs.

**Canonical resumes are gated on it.** Both wrappers compute the digest before writing their
attempt record (`fingerprint --digest-only`), so `run_provenance.py begin` treats it as immutable
identity alongside `menhir_commit`/`bench_commit`. A resume whose surface moved is refused with
exit 2: resuming would build one graph from two code states, making its score unattributable.
When the commits are identical the message says so explicitly, because that is the dirty-tree or
untracked-edit case no SHA comparison can see, and it names the two commands that find it.
`LME_NONCANONICAL=1` permits the drift and labels the run `noncanonical`.

Three boundaries on that gate:

- **Fingerprinting is non-fatal at launch.** A fingerprint is evidence about a run, not a
  precondition for it; refusing to launch would trade a recorded gap for no run at all. An empty
  digest therefore reads as *absent*, never as a digest of `""` -- otherwise two runs that both
  failed to fingerprint would look like they agreed on a code state.
- **A baseline without a digest stays resumable.** Only keys the earlier record actually carried
  are compared, so runs predating the fingerprint do not become unresumable.
- **A resume that drops the digest is refused.** If the baseline had one, an attempt without one
  cannot demonstrate it is running the same code.

When editing the surface: bias **broad**. A path listed that turns out not to matter costs
one extra line in a blame report; a path missing makes a real behavior change invisible.
`tests/test_lme_bench_surface.py` fails if any checked-in glob matches nothing, which catches
a renamed or deleted module silently shrinking coverage.

**Historical runs predate this.** Of 51 run directories, 16 have no `run_provenance.json` at
all, 18 of the remaining 35 record no dirty flag, 14 carry no `fixture_sha256`, and 5 ran with
a dirty tree. `blame` reports a run with no fingerprint as not-comparable rather than guessing.
Fingerprints are reconstructible via `git show` only for the runs that were clean *and* recorded
a full SHA; the 5 dirty runs and the 16 with no provenance are permanently unattributable.

## Menhir Recall Lab integration

Both `build_graph.sh` and the KU driver (archolith-fixtures `scripts/ku/run_ku.sh`) now export
`MENHIR_BENCH_RESULTS_ROOT` and `MENHIR_BENCH_ACTIVE_RUN_ID` so the Menhir Recall Lab
(`/explorer/recall-lab/bench-runs/`) can discover the run's artifacts and (for the active
run) display live graph projections alongside manifest and checkpoint data.

- `MENHIR_BENCH_RESULTS_ROOT` — set to `$BENCH_DIR/results` so the catalog discovers all runs.
- `MENHIR_BENCH_ACTIVE_RUN_ID` — derived as `$(basename "$LME_RESULTS_DIR")`, which is the
  subdirectory name under `results/` (e.g. `lme-ingest` for the persistent graph, or the
  `RUN_ID` for a KU buildout).

The recall Menhir subprocess in the KU driver also receives these vars
so live graph queries work during the recall/QA scoring phase.

## Configuration Reference

All hardcoded values are centralized in `config.sh` and environment-overridable. The build CLI
(`python -m archolith_bench.build`) does not source `config.sh`: it resolves the same defaults in
`archolith_bench/memory_qa/longmemeval/build/settings.py`, which must be kept in sync with `config.sh`
(`tests/test_build_settings.py` checks parity). The shell tools below still read `config.sh`:

```bash
# Neo4j
LME_NEO4J_NAME=menhir-lme-neo4j
LME_BOLT=7689
LME_HTTP=7476
LME_NEO4J_PW=lmedata123
LME_NEO4J_VOL=menhir-lme-data
LME_NEO4J_IMAGE=neo4j:5.26-community

# Ports (one per workflow + analysis)
LME_PORT_BUILD=8102             # build_graph.sh
LME_PORT_MATRIX=8112            # analysis/answer_matrix.sh
LME_PORT_MSC=8113               # analysis/msc_sweep.sh
LME_PORT_RQ=8109                # analysis/lib/retrieval_quality.py

# Models
LME_EXTRACT_MODEL=gpt-6-luna   # gpt-4o-mini is deprecated; not comparable to Zep/Mem0's mini numbers
LME_ANSWER_MODEL=gpt-6-luna
LME_JUDGE_MODEL=gpt-6-luna
LME_OPENAI_SERVICE_TIER=flex   # reasoning models only (Menhir and the harness)
LME_EMBED_MODEL=text-embedding-3-small
LME_SCORER=llm-judge

# Dataset
LONGMEMEVAL_VARIANT=oracle  # oracle|s|m (smaller variants for dev)
LME_LIMIT=30                # items to ingest
LME_RECALL_LIMIT=10         # recall top-k
LME_PER_TYPE=15             # stratified sample per question type (analysis)
LME_NONCANONICAL=0          # permit code-commit drift on resume (labels output noncanonical)

# Paths (auto-derived from git root, but overridable)
ARCH_DIR, BENCH_DIR, MENHIR_MAIN, MENHIR_FRONTIER  # MENHIR_FRONTIER now defaults to MENHIR_MAIN
LME_MANIFEST_PATH, LME_REVERT_SNAPSHOT_PATH        # derived, scoped by LME_NEO4J_NAME (config.sh)
```

Override via environment:

```bash
LME_ANSWER_MODEL=gpt-4-turbo LME_PER_TYPE=5 ./analysis/answer_matrix.sh
```

## Interpreting Results

### Recall-Only A/B
Compares two menhir variants (`no_memory` vs `menhir_recall`, or frontier vs main). The output markdown shows:
- **Arms**: typically `no_memory` (baseline) vs `menhir_recall` (test)
- **N**: number of questions run
- **Score**: LLM-judge score (0.0 = no correct facts, 1.0 = fully correct answer)

Example:
```
| Arm           | N  | Score  |
|---------------|----|--------|
| no_memory     | 30 | 0.150  |
| menhir_recall | 30 | 0.367  |
```

Frontier's oracle ranking improves recall by ~0.2 over baseline.

### Noise and Variability
With N=15/type (90 total), expect ±~0.13 standard error on the score. Report per-type, not just an average. Cross-run reproducibility is strong (node-plain hit 0.367 on three independent runs).

### Analysis Outputs
- **Answer matrix**: 3 configs × 6 types × 15 items = 270 questions. Reveals which config is strongest per type.
- **MSC sweep**: accuracy vs k (1, 2, 3, 5, 10). If plateau at k=5, brief construction is the bottleneck, not retrieval.
- **Retrieval quality**: gold-rank histogram (rank at which the answer's tokens first appear in top-k) — no answer-model cost.
- **Brief A/B** (`analysis/brief_ab.sh`, `RUN_SCORE=1` to score): does the frontier BriefBuilder brief beat the flat
  relevance brief? Serves menhir-frontier twice over the pre-built graph
  (`MENHIR_FRONTIER_BRIEF_BUILDER` off vs on), collects `/api/context` briefs each time (free),
  then answers + judges both. **The recall-only harness can't measure this** — it feeds
  `/api/recall`, never `/api/context` where the BriefBuilder lives. Collection is free; set
  `RUN_SCORE=1` to spend OpenAI (answer + judge). Needs `tiktoken` in the menhir venv, else
  build_context runs in heuristic mode and halves the token budget, squeezing out the Timeline.

  The BriefBuilder keeps the relevance-ranked list as the brief and **appends** a temporal
  Timeline below it (an earlier Timeline-*first* design measured −0.10 by burying the answer;
  append measured neutral, +0.03 within noise). The Timeline is retained because it is still the
  right container for genuinely temporal/supersession questions — it just must not displace
  relevance order. Toggle the feature with `MENHIR_FRONTIER_BRIEF_BUILDER` (default off).

### Campaign Findings (2026-07-02)

- **node-only is strongest**: no oracle, no frontier bells → 0.367. Simpler is better.
- **Frontier EvidenceAnchorWarden is selective**: On anecdotal questions (unreliable user claims), it returns zero results → 0.000 score. On other oracles it's neutral.
- **MSC plateaus at k=5**: ~400 tokens = 95% of ceiling. Bottleneck is brief construction (what to pack), not retrieval (ranking).

See `menhir-frontier/.agent/plans/anecdotal-recall-oracle-ladder.md` for the oracle-routing roadmap those measurements feed.

## KU-Buildout Ledger (mandatory)

The KU buildout lives in archolith-fixtures (`archolith_fixtures/ku/`, driver
`scripts/ku/run_ku.sh`, ledger `results/ku/`). Every knowledge-update buildout run **must** be
recorded in archolith-fixtures `results/ku/LEDGER.md` before the session ends. The ledger is the
single source of truth for what was tested, how it scored, and what fixture
produced the graph.

After any KU buildout run completes (or is killed):
1. Add a row to the **Scoreboard** table with run ID, date, N, segmentation
   mode, score (or `(killed)`), and extract model.
2. If the run completed scoring, add a **Per-Item Results** section listing
   PASS/FAIL question IDs.
3. If a new fixture or detector snapshot was used, record its SHA256 in the
   **Fixture** section and ensure the snapshot is saved in the run's results
   directory.
4. Update the **Run Infrastructure** table with container name and ports.
5. Note any new **Known Issues** discovered during the run.

The fixture file (archolith-fixtures `archolith_fixtures/ku/knowledge_update_subset.json`) and any
frozen detector snapshots (`claim_segmenter_frozen.py`) must be preserved in the
results directory of each run that used them.

### Current-code scalar reingest

`scripts/ku/run_ku.sh` in archolith-fixtures is the guarded 78-item scalar reingest. It refuses to run without
an explicit unique run ID and one of two pinned arms:

- `baseline`: current production gate (`3/3`, no attribute/scope/subject reconciliation);
- `candidate`: true `2/3` plus attribute/scope/subject reconciliation.

Both arms require a fresh graph, scalar consolidation, TurnEvidence, and View authority during
recall scoring. The driver validates the frozen fixture, records its SHA-256 and all effective
flags, enables consolidation and recall audit trails, refuses tracked dirty code, checks
Docker/image/ports/container/volume/result isolation, and stops Neo4j after the run while preserving
the stopped container and volume for inspection. Ingest defaults to two concurrent item namespaces:
the driver keeps one episode active in each namespace and submits its next episode only after the
prior one reaches a terminal state. This preserves chronological processing inside each namespace
while Menhir enriches distinct namespaces concurrently. Set `LME_KU_INGEST_CONCURRENCY=1` for the
legacy serial path; the guarded wrapper accepts widths 1 through 4 and records the effective value
in run and graph provenance. Resume resets are fail-closed and remove the incomplete namespace's
graph partition, scalar state, and TurnEvidence before resubmission. Each manifest row records
enrichment LLM-task and processing-attempt totals; a scalar window with residual FAILED episodes
stops before further paid work or consolidation.

For an independently reviewed spend gate, set `LME_KU_CHECKPOINT_ITEMS=2`. The ingester hard-limits
the first build to the first two fixture items, validates and persists their manifest, and then the
wrapper waits without starting item 3. After inspecting the live graph and audit evidence, create
the marker named in the wrapper log (`continue-after-checkpoint-2` in that run's results directory).
The same process then resumes from the manifest and processes the remaining 76 items before recall.
The checkpoint count and target are recorded in run and graph provenance.

Run the no-spend preflights first:

```bash
# from the archolith-fixtures checkout
BENCH_DIR=<archolith-bench checkout> \
  LME_KU_RUN_ID=scalar-current-baseline-20260728 LME_KU_ARM=baseline \
  scripts/ku/run_ku.sh --preflight-only
BENCH_DIR=<archolith-bench checkout> \
  LME_KU_RUN_ID=scalar-current-candidate-20260728 LME_KU_ARM=candidate \
  LME_KU_CHECKPOINT_ITEMS=2 \
  scripts/ku/run_ku.sh --preflight-only
```

Then run the two arms sequentially with the same commands minus `--preflight-only`. Do not compare
against the 2026-07-22 graph: it predates the resolved-twin binding and admission-provenance fixes.
Set `LME_KU_KEEP_NEO4J_UP=1` only when immediate live graph inspection is worth the Docker memory.
Set `LME_KU_ALLOW_RESUME=1` only to continue the same interrupted run ID; it deliberately disables
the fresh-storage guard for that resume. `LME_KU_ALLOW_DIRTY=1` is an explicit escape hatch for
development probes; results produced with it are not canonical benchmark evidence.

## Troubleshooting

### "no Neo4j on bolt ..."
`staged run --serve` requires the built graph to be up on the `--graph` build's bolt port. Run a build first (`python -m archolith_bench.build --build builds/<x>.yaml`).

### "Neo4j not ready"
The Docker container takes 10-20s to start. If it persists, check `docker ps` and `docker logs menhir-lme-neo4j`.

### Graph has 0 episodic nodes
The ingest may not have finished. Check `python -m archolith_bench.build --build builds/<x>.yaml --check` and wait for queue=0.

### FAILED episodes
The ingest script retries FAILED episodes once. If episodes still fail, they hit the per-job LLM budget (`LME_MAX_LLM_CALLS_PER_JOB`, default 100). Run `python -m archolith_bench.build --build builds/<x>.yaml --retry-failed` to reset+drain them.

A scalar build then **stops** on any residual FAILED episode. This gate is strict and has no
tolerance knob — a FAILED episode means a turn never reached the graph, so scalar views, user-founded
views and recall accuracy would all be computed over a namespace that does not match the transcript.
(`LME_KU_MAX_FAILURES_PER_NS` existed briefly and was reverted: it turned the stop into a log line
and let builds ship silently-lossy namespaces.) If the failures are phatic turns that legitimately
extract to zero edges, the fix is the evidence-only path below, not a tolerance.

### Adaptive segmentation: extraction vs. evidence
Under `LME_SEGMENTATION=adaptive`, a fact-free turn (`CONTEXT_ONLY`) is recorded as
`:TurnEvidence` and **not** sent to extraction, so it creates no episode that could fail. Turns are
never merged. Each user source turn has one stable evidence identity holding the original unsplit
text, and all episode segments from that turn cite the same UUID; repeated identical turns use
different source-position keys. CONTEXT_ONLY assistant turns carry their own `role`/`declarant`,
which prevents assistant words from being filed under `declarant="user"` (menhir's evidence
projection is fail-closed on `role='user' AND declarant='user'`).

If a knowledge update is missing from the graph, check whether its turn was classified
`CONTEXT_ONLY`: `segmentation_mode("user", text)` in `lib/claim_segmenter.py` is the decision, and
`is_context_only_user_turn` is the fail-open gate. It bypasses extraction only for provably phatic
acknowledgments and fact-free question frames; an unknown declarative or a first-person/possessive
clause inside a question is extracted. `has_durable_signals` provides additional positive signals:
state-change verbs (including a wh-question presupposition such as "Why did I move to Seattle?"),
correction markers, named subjects, possessive assertions ("my mom uses the same app"), frequencies
("three times a week"), and quantities. Bare yes/no questions remain conservative.

### Stale enrichment on resume
With `LME_KU_ALLOW_RESUME=1`, menhir's stale-lease recovery may already be enriching a previous
run's episodes into namespaces this build is about to own. The ingest waits for those
PENDING/ENRICHING rows to settle **before** resetting, then resets once. Order matters: a reset
deletes the rows that prove a worker is alive, so settlement checked afterwards reads zero against
a worker still mid-flight. If settlement cannot be confirmed — state unreadable, or still busy at
the timeout — the build **raises** rather than resetting anyway. Re-running costs time; resetting
under a live writer costs a corrupted namespace whose numbers still look plausible.

### Per-branch venv guard
If a menhir variant enforces interpreter identity (e.g., frontier's `runtime.py`), `staged run --serve <tree>` uses the tree's own `.venv` if it has one, else `--menhir-bin` (default `$MENHIR_MAIN_BIN`).

### Empty recall / empty build_context
If recall returns 0 results (or `build_context` returns an empty brief) on a graph you know has data, the memories are almost certainly still `SESSION`-scoped — `recall_service.py:937` drops `SESSION` nodes unless `include_session=True`. Fix: `lib/promote.py <manifest.json> <menhir_url>` (Menhir's `promote_namespace_scope` per namespace). See [Memory scope](#memory-scope-regular-vs-session). The recall-only harness sidesteps this by always passing `include_session=True`, but that flag only masks the scope issue for that one path — promotion is the real fix and is part of every build.

## Future Work

- Cross-platform portability (scripts assume Git Bash on Windows + Docker Desktop)
- Menhir preset configuration (currently hardcoded `knowledge`; should be launcher-driven)
- `top_k` configurability in the harness (partially done via `LME_RECALL_LIMIT` env knob)

## Standalone dashboard status

The `:8200` standalone dashboard (`archolith_bench/dashboard.py`) that displays checkpoint
progress and scalar task details is **transitional**. Menhir Recall Lab (`/explorer/recall-lab/bench-runs/`)
is the canonical owner for benchmark task inspection. The standalone dashboard is retained
as a temporary fallback until the Menhir explorer covers all scalar viewer detail. Do not
add new features to the standalone dashboard; extend the Menhir explorer instead.

## See Also

- `.agent/README.md` — main project index
- `menhir-frontier/.agent/plans/anecdotal-recall-oracle-ladder.md` — oracle routing roadmap
- `archolith-bench/archolith_bench/memory_qa/longmemeval/lib/` — Python support (ingest, promote, retry_failed, expected turns)
