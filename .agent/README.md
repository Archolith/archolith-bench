# archolith-bench — Project Context

> **menhir R2 facet work lives here** (`archolith_bench/retrieval/facet/`). For the cross-repo picture — how this
> ties into menhir's research ladder, what's owed, what not to re-litigate — read the archived menhir handoff:
> `menhir/.agent/archive/plans/chain-handoff.md`. Local R2 results + caveats: `.agent/benchmark-notes/facet-r2-demo-run.md`.

## Purpose
Unified benchmark suite for the archolith product family. Measures token savings, continuity, compression, and cross-product metrics across proxy, filter, audit, and stack scenarios.

## Real code only (owner rule, 2026-11-29)
Every benchmark runs the actual code of the product it measures (Menhir, archolith-filter,
archolith-mcp-audit, ...). No reimplementations, copies or stubs in a run path; test doubles live in
`tests/doubles.py` for plumbing tests only (`tests/test_real_code_rule.py` enforces the naming).
A bench version that measured better than the product's code is kept only as a labelled
`bench_prototypes` arm under investigation. Rule, layout and registration steps:
[`../ADDING-A-BENCHMARK.md`](../ADDING-A-BENCHMARK.md). `archolith-bench menhir list` shows each
Menhir capability's status: `in-process` (Menhir's real domain code on fixtures, runs in CI) or
`live-required` (a served throwaway Menhir).

## Suites
- **menhir** ladders: `in-process` r2-facet, r3-belief, r5-structure-temporal, oracle, intent; live-only bootstrap-hygiene and l4-artifacts. R1 was retired 2026-11-29 (its hybrid path no longer exists in Menhir).
- **LongMemEval** (Mode B, live only): build, staged, ci and `harness longmemeval-menhir`; see `archolith_bench/memory_qa/longmemeval/README.md`.
- **phase3 / scalar-state** (live only): `harness menhir-phase3`, `harness menhir-scalar-state`.
- **proxy**: Multi-turn token savings + continuity across experiment arms
- **filter**: Compression-ratio product claim on real corpora via archolith-filter
- **stack**: Experimental four-way comparison (direct/filter/proxy/proxy+filter)
- **audit**: MCP token-waste reduction before/after via archolith-audit
- **industry**: Product-to-benchmark coverage matrix tying Archolith claims to trusted external benchmark families
- **extraction-bench**: BENCH PROTOTYPE, not Menhir (a bench copy of the extraction pipeline, for shortlisting models)

## Docs map

- **What was tried on Menhir recall, and open ideas** -> [`../experiments/README.md`](../experiments/README.md).
  Look there before testing an idea; add a row to `experiments/registry.csv` when a test ends, whatever the result
- **Full per-script methodology** (scalar-identity/dependency-bridge research instruments, menhir
  ScalarStateView instruments) -> [`.agent/scripts-index.md`](scripts-index.md)
- **System design, data flow, file layout** -> [`.agent/architecture.md`](architecture.md)
- **Dataclass/schema reference** -> [`.agent/data_models.md`](data_models.md)
- **Pre-launch checklist** -> [`.agent/launch-readiness-tracker.md`](launch-readiness-tracker.md)
- **User-facing install/quickstart** -> [`../README.md`](../README.md)
- **Capability fixtures** (F5 decision supersession and the KU buildout; SSA-56 planned) -> the private repo
  `Archolith/archolith-fixtures` (sibling checkout `../archolith-fixtures`); this bench supplies `run_flex`
  and runs them

## Before writing a script, read the index

`projects/archolith/menhir/.agent/scripts-index.md` indexes **every durable script in both repos**
by the question it answers, and defines the naming convention: `_name.py` is a throwaway (delete it
once its finding is written down, never index it), `name.py` is a durable instrument (index it in
the same commit that adds it). **Keep the bench half of that index in sync** when you add, rename,
or remove a script here.

Before writing a new analysis script, check it there first. Two sessions in a row re-derived results
an existing instrument already produced. Full methodology for the bench-owned scalar-research and
ScalarStateView instruments (commands, fixtures, validated results) lives in
[`.agent/scripts-index.md`](scripts-index.md) — read that before touching `scripts/measure_*.py` or
`scripts/scalar_*.py`.

## How to Run
```bash
pip install -e .
python -m pip install -e ../archolith-filter
python -m pip install -e ../archolith-mcp-audit
pip install -e ".[all]"                 # optional filter/audit suite deps after sibling editable installs
archolith-bench proxy --list          # list scenarios (no proxy needed)
archolith-bench proxy --all --arms direct,proxy_only  # run against live proxy
archolith-bench industry --launch-only                # generate launch benchmark coverage matrix
archolith-bench menhir smoke --output-dir <dir>      # in-process Menhir ladders (needs menhir importable)
archolith-bench menhir bootstrap-hygiene --menhir-url <throwaway> --confirm-menhir-reset  # live only
```

## LLM-call helpers

**Flex is the default for non-live answering/judging.** Batch-style benchmark
LLM calls use OpenAI flex processing via `archolith_bench.core.openai_flex.run_flex`
(synchronous `service_tier: "flex"`, ~50% of standard price) instead of the
OpenRouter Batch API, which sat queued for hours at 0 complete with no
cancellation. Key contract points:

- Pricing rates ((input, output) $/1M at flex prices) must be passed in
  explicitly — no catalog lookup.
- 429 policy: capacity 429 (`resource_unavailable`) retries with exponential
  backoff up to `max_capacity_retries` (default 5) then stops the run; any
  other 429, plus 402/401/403, stop immediately with no retry. 408/5xx and
  httpx transport errors retry up to 5 times, then become per-request failures
  (run continues). Other 4xx are per-request failures without retry.
- JSONL checkpoint gives crash-safe resume; a `max_usd` cost cap stops
  scheduling once the running total (including checkpointed rows) reaches it.
- API keys and request bodies are never logged.

### Parallelism and paid-run approval (standing owner rule, 2026-10-29)
- **Run as parallel as possible.** Ingest as many namespaces at once as the system can handle within
  reason: for a staged fixture, every namespace at once (`LME_INGEST_CONCURRENCY` = fixture size;
  the staged campaign's default; `config.sh` and `ingest.py` default to 30). Lanes (`LANE_WORKERS`), slices and scoring
  shards also run in parallel. Lower parallelism only for a measured limit, such as a single-slot local
  model (calls just queue), capacity 429s that keep recurring, or Neo4j/host memory, and record the
  reason with the run.
- **Paid runs under $0.25 are pre-approved.** No owner go-ahead is needed, provided the run has a cost
  monitor with a manual ceiling: a guard on the run's own telemetry that stops it at a USD ceiling set
  explicitly for that run, e.g. the staged `cost_guard.py` ceiling, `rs-score.sh`'s Menhir and harness
  ceilings, or `run_flex(max_usd=...)`. Multiple ceilings must sum to under $0.25. Anything larger,
  or unmonitored, still needs explicit approval. Embeddings never need approval.
- **Check recall for free before paying to score it.** Run `capture`, then `compare` and `changed`, and pay only
  for the questions whose recalled text changed. LongMemEval runs above 30 questions refuse to start without
  `--recall-check` or `--no-recall-check "<reason>"`. See "Free recall checks" in
  [the LongMemEval README](../archolith_bench/memory_qa/longmemeval/README.md#free-recall-checks).

### Progress on long runs
Long bench loops (facet ladder, live recall) print a live heartbeat via
`archolith_bench/progress.py` — `ProgressReporter` / `track` / `run_ladder`. Progress goes
to **stderr**, so run the script directly (don't pipe stdout through `tail` — it buffers to
EOF and hides everything). Full usage + adoption guide:
[`.agent/workflows/bench-progress.md`](workflows/bench-progress.md).

## LongMemEval Framework

Memory-specific A/B testing for menhir's recall and ingest, consolidated under
`archolith_bench/memory_qa/longmemeval/` (code) and `scripts/longmemeval/` (`config.sh`, launch
wrappers, analysis, the runbook). Builds and runs go through `python -m archolith_bench.build` and
`python -m archolith_bench.staged`; `lme.sh` only keeps `backfill-dates`. See
`scripts/longmemeval/README.md` for the full runbook.

Quickstart:
```bash
python -m archolith_bench.build --build builds/default.yaml --check  # read-only progress
python -m archolith_bench.build --build builds/default.yaml  # persistent graph (~1 day for oracle)
python -m archolith_bench.build --build builds/no-shaping.yaml  # same, raw turns: Menhir without bench shaping
python -m archolith_bench.staged run --arm arms/menhir_recall.yaml --fixture <f.json> \
  --serve <menhir tree> --graph builds/default.yaml \
  --recall-check <earlier run>  # recall-only run against that graph; first run: --no-recall-check "<reason>"
./scripts/longmemeval/analysis/answer_matrix.sh # analysis: accuracy × config × question-type
```

**⚠️ Stratification (load-bearing):** the dataset is grouped by `question_type`, so a bare
`--limit N` samples only `temporal-reasoning` (the hardest type) — a fair run MUST sweep all 6
types via `--subset`. `analysis/answer_matrix.sh` and `analysis/msc_sweep.sh` already do; see the runbook's
Stratification section. Every value in `config.sh` is env-overridable; nothing is hardcoded in
the scripts. OpenAI key is read at runtime from `OPENAI_API_KEY` or `archolith-bench/.env`, never committed.

## Headline Numbers Policy

**`HEADLINE-NUMBERS.md` is the canonical source for any stat used in marketing copy or README headlines.**
Before writing any percentage or token count into archolith.dev or a product README:
1. Check `HEADLINE-NUMBERS.md` — if it isn't there, it isn't verified.
2. Run the benchmark, paste the result row into the table, note the commit.
3. Fixture data (from bundled `fixtures/`) is NOT a headline number — it demonstrates report format only.

## KU-Buildout Ledger

The KU buildout and its ledger live in archolith-fixtures.
**`archolith-fixtures/results/ku/LEDGER.md` must be updated after every knowledge-update
buildout run.** This includes the scoreboard, per-item results, fixture provenance,
and infrastructure details. See `scripts/longmemeval/README.md` § "KU-Buildout Ledger"
for the pointers and archolith-fixtures for the checklist. Do not end a session that ran a buildout without updating the
ledger.

## Launch Readiness

Use `.agent/launch-readiness-tracker.md` as the active pre-launch checklist.
The current posture is imminent pre-launch: fix Critical and High items first,
and defer polish unless it blocks installability, reproducibility, or trust.

## FOLLOW-UP
- `archolith-filter` and the `archolith-audit` distribution are optional extras (`filter`, `audit`, `all`) so base install remains usable before those sibling packages are published. For source checkouts, install sibling repos editable from `../archolith-filter` and `../archolith-mcp-audit` before `pip install -e ".[all]"`. The audit distribution imports as `archolith_mcp_audit`.
- The industry benchmark registry is launch-facing. Candidate benchmarks are gates, not completed evidence, until a tracked artifact exists under `benchmarks/`.
