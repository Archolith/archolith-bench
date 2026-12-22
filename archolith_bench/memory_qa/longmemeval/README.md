# LongMemEval

**Area:** memory_qa. **Status:** implemented. Mode B is live only: `harness longmemeval-menhir` and `menhir longmemeval` require `--menhir-url` (a throwaway Menhir plus Neo4j and paid model calls) and have no offline or stub path. Mode A (`harness longmemeval`) still takes `--offline-fixture`, which reads a bundled sample instead of the dataset but still calls the live proxy and model (it is not network-free).

**What it measures.** LongMemEval (long-term chat memory QA) in two modes. Mode A (`harness longmemeval`) puts the history in the prompt and compares direct against proxy arms through `core/ab.py`. Mode B (`harness longmemeval-menhir`, the staged runner and the build/CI tools) ingests the history into a throwaway Menhir graph and measures recall plus answer accuracy against a no-memory baseline. Mode A with `--offline-fixture` runs a small bundled sample, so it is a cheap smoke of the real proxy path, not a full result.

- `longmemeval.py`, `memory_ab.py`, `scoring.py`, `checkpoint.py`, `drill_down.py`, `value_nodes.py`: the adapters, the memory A/B driver, the judges, the resumable checkpoint, and the drill-down and value-graph helpers.
- `staged/`: the staged pipeline (search, answer, judge) with run dirs, the arm config and tree serving.
- `build/`: the build CLI that resolves `builds/*.yaml` into the `LME_*` settings and runs the ingest pipeline (`pipeline.py`).
- `ci/`: the PR bench (budget proxy, stratified slice, baseline comparison, PR card). See `ci/README.md`.
- `dashboard.py`: the standalone `:8200` run dashboard (transitional; Menhir Recall Lab is the canonical owner).
- `lib/`: ingest, promotion, ledger, validation and the bench-surface manifest tooling.

**What a Mode B score is.** Menhir's real ingest, recall and context code always runs; nothing in Mode B stands in for Menhir. The default build (`builds/default.yaml`) does shape turns on the bench side before Menhir sees them: `lib/claim_segmenter.py` (adaptive segmentation, store-only context turns) and, with `segmentation: adaptive-writer`, `lib/memory_writer.py`. So a default-build score is **Menhir plus bench ingest shaping**. The shaping settings (`segmentation`, `store_only_context`, `assistant_store_only`, writer model/granularity/prompt sha) are recorded in every build's run provenance. `builds/no-shaping.yaml` sends raw turns (`segmentation: none`, no store-only context) into its own graph, so Menhir alone is measurable and the shaping's effect is the difference between the two builds. The staged `legacy` arm renders context with the bench's `render_recall_snippets`, not Menhir's context builder; the `menhir` arm uses Menhir's own `build_context` text.

**Entry points.** `archolith-bench harness longmemeval|longmemeval-menhir`, `archolith-bench dashboard`, and the short module entry points `python -m archolith_bench.build`, `python -m archolith_bench.staged` and `python -m archolith_bench.ci`. The short packages `archolith_bench/build`, `archolith_bench/staged` and `archolith_bench/ci` only run the modules here with `runpy`; nothing imports them. The launch wrappers and analysis scripts stay in `scripts/longmemeval/` (they are not moving), and `build_graph.sh` there runs `build/pipeline.py` by path.

**Rebuild an existing graph (Menhir #469).** When a release changes ingest code, `python -m archolith_bench.build --build <yaml> --results-dir <dir> --rebuild --rebuild-run-name NAME --rebuild-max-spend USD` re-extracts the graph in place with Menhir's `ingest-reextract` instead of a fresh build. It needs a graph built with `ingest.graphiti_replay_capture: 1` (the default since 2026-12-01). The first run is a dry run that prints an approval sha and an estimate; rerun the same command with `--approval-sha <sha>` to apply. The graph is changed in place, so copy its volume first if the old graph is still needed. Namespaces with anchored turns, Views or TypedAssertions are refused and need a fresh build. Label results from a rebuilt graph "re-extracted in place", never as equal to a fresh ingest.

**Fixtures.** `fixtures/longmemeval_sample.json` and `fixtures/longmemeval/` for the Mode A sample run (still live proxy/model) and tests; `arms/*.yaml` and `builds/*.yaml` for the staged and build CLIs. The knowledge-update (KU) buildout lives in `archolith-fixtures` (`archolith_fixtures/ku/`, `scripts/ku/run_ku.sh`, `results/ku/`).

**Results.** Evidence from the harness `--out` and `--output-dir` paths (without them, a fresh `results/memory_qa/longmemeval/<run_id>/`; `--resume` needs `--run-id <name>` or an explicit `--output-dir`), staged runs under `runs/`, build results under the `--results-dir` given, and `benchmarks/longmemeval-baseline.json` for the CI gate. Tracked-run provenance is listed in `scripts/longmemeval/bench-surface.yaml`.

**Tests.** `tests/test_harness.py`, `tests/test_scoring.py`, `tests/test_longmemeval_*.py`, `tests/test_lme_*.py`, `tests/test_staged_*.py`, `tests/test_build_*.py`, `tests/test_ci_*.py`, `tests/test_dashboard.py`, `tests/test_menhir_drill_down.py`, `tests/test_value_nodes.py`, `tests/test_import_boundaries.py`.

## Free recall checks

Run these before paying to score a recall change. Runs above 30 questions refuse to start without them (see
"Required before a paid run" below). No answer or judge model is called (Menhir may embed the
question). The code is `archolith_bench/core/recall_check.py` and works on any question set; its docstring gives
the question format. The command below is the same tool with a LongMemEval reader.

```bash
RA="python -m archolith_bench.memory_qa.longmemeval.lib.recall_alarm"
# save recalled text from an already built graph, with the same recall flags as the paid run
$RA capture --menhir-url http://localhost:<port> --fixture <longmemeval.json> --out <new>
# did the change lose labelled answer turns? <base> and <new> are capture or paid-run directories
$RA compare <base> <new> --fixture <longmemeval.json>
# which questions recall something different, and carry the old answers of the others into a new run
$RA changed <base> <new> --reuse-into <run-dir>
```

`capture` accepts only a throwaway Menhir on a listed local port; allow another with `ARCHOLITH_BENCH_ALLOW_PORTS`.
Recall writes to the graph it reads, so serve a copy. It records the `menhir_recall` arm, with source memories on
unless `--no-source-memories`; it cannot reproduce `--drill-down` or the other arms.
Checked live on 2026-12-22: 20 LME-S questions recalled the same text, byte for byte, as the paid run on that graph.

**`compare`** exits 0 for no alarm, 1 for an alarm, 2 when it cannot judge (missing questions, unreadable text).

- It warns about lost evidence only. Gains mean nothing: a run with 25 source messages gained coverage on 52
  questions, lost none, and scored 363 against 369.
- It cannot see wrong sums, wrong dates or distraction, and it skips `_abs` questions.
- On 399 LME-S questions the model was right on 294 of 325 when every labelled turn was covered and 53 of 74
  otherwise. Simulated wrong recall on 8 questions always raised the alarm; on 4 it never did.
- No saved run has a proven answer loss, so the alarm is untested against a real one. The 0.6 cut was chosen on
  LongMemEval; check it before trusting the alarm on another dataset.

**`changed --reuse-into`** writes a checkpoint holding the answers whose recalled text is identical, and the
`no_memory` answers, which do not depend on recall. Score the rest with
`harness longmemeval-menhir ... --recall-only --resume --output-dir <run-dir>` and the base run's recall flags.

- It saves money and noise: two saved runs recalled identical text for 417 and 418 of 423 questions, and still
  flipped 23 and 19 answers. A change to the layout or the number of messages alters every question and saves
  nothing.
- Keep the answer model, prompt, gold answers and judge the same. The checkpoint name does not record the judge model.

### Required before a paid run

`harness longmemeval-menhir --recall-only --scorer llm-judge` and `staged run` exit 2 before any paid call when
more than 30 questions still need an answer, unless one of these is given. Each start adds a line to
`recall_check.jsonl` beside the run.

| | Harness | Staged run |
|---|---|---|
| Check | `--recall-check <base> <new>` | `--recall-check <base>`; its own search rows are the new recall |
| Skip | `--no-recall-check "<reason>"` | the same |

The check refuses on an alarm, when it cannot judge, when `<base>` lacks more than 30 of the questions about to be
paid for, or when `<new>` was captured with other recall settings, questions or wording. The harness also refuses while `<base>` already has answers for questions whose recalled text
is unchanged: carry them over with `changed --reuse-into`, then `--resume`. `<base>` may be a harness run, a
staged run or a capture.

Skip it for the first run on a new graph, another answer or judge model, arms other than `menhir_recall`,
`--drill-down`, or a deliberate repeat.

What it does not catch:

- A capture taken from another Menhir version or graph. Capture from the server you are about to score.
- A run split into parts of 30 or fewer, or library calls to `run_memory_ab`. Run `compare` on the whole set first.
- The `containment` scorer, runs that ingest first, and `staged rerun` (its recall cannot change).
- Staged runs cannot reuse old answers. The check prints how many questions changed; if few did, use the harness.
