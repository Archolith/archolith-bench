# LongMemEval public interface

This is the contract that archolith-fixtures (the KU buildout) relies on. It never runs bench
shell scripts by path and never imports a bench private name. Changing anything listed here
needs a coordinated archolith-fixtures change. `tests/test_lme_public_interface.py` fails if a
guarantee below breaks.

## 1. Build CLI

`python -m archolith_bench.build --build <yaml> [flags]`. The YAML may live anywhere and names
`dataset.fixture_path` and `dataset.fixture_sha256`. Flags:

| Flag | Meaning |
|---|---|
| `--build` | build YAML (required) |
| `--fresh` | require a fresh graph (`LME_REQUIRE_FRESH=1`) |
| `--resume` | resume an interrupted build (`LME_RESUME=1`); exclusive with `--fresh` |
| `--results-dir` | results directory; `build.resolved.yaml` is written here |
| `--stop-after-items` | stop after N items (the KU checkpoint) |
| `--check` | report progress; builds nothing |
| `--dry-run` | print the resolution and run nothing |

Build settings come from the YAML (`archolith_bench/memory_qa/longmemeval/build/config.py`
field table); the `LME_*` environment overrides are deprecated.

## 2. Recall and score CLI

`archolith-bench harness longmemeval-menhir [flags]` (also `python -m archolith_bench harness
...`). Flags the KU driver uses:

`--menhir-url`, `--recall-only`, `--model`, `--scorer`, `--judge-model`, `--format`,
`--subset`, `--output-dir`, `--out`, `--limit`, `--recall-limit`, `--resume`, `--no-recall-check`.

With `--recall-only --scorer llm-judge` and more than 30 unscored questions, the harness exits 2 before any paid
call unless `--recall-check <base> <new>` or `--no-recall-check "<reason>"` is given. The KU driver scores a graph
it has just built, so it passes `--no-recall-check`.

## 3. Run tools

Invoked as modules, never by path:

`python -m archolith_bench.memory_qa.longmemeval.lib.<tool>` with `<tool>` one of
`run_provenance`, `bench_surface`, `summarize_llm_usage`, `score_extract`, `ledger`.

Each module and its by-path invocation resolve the same files. `ledger` requires `--results`
on every verb (the bench ships no ledger of its own; the KU ledger lives in archolith-fixtures
`results/ku/`); `--csv` and `--markdown` default to `ledger.csv` and `LEDGER.md` inside
`--results`, and the exclusion list is read from `<results>/ledger-excluded.txt`.

`python -m archolith_bench.core.evidence checkout-state <root> [--tracked-only]` prints
`<commit> <true|false|null>` for a git checkout whose top level is `root` (`unknown null` for a
directory that is not its own repo, so an export inside another repo never borrows its commit).
Shell drivers use it instead of calling `git` themselves.

## 4. Recall rendering helpers

Public names in `archolith_bench.clients.menhir_client`:

- `format_authority_record`
- `recall_item_text`
- `is_verb_facet`
- `place_verb_facets`

## 5. Shared names

The KU analysis modules and F5 import these names. They are public; moving or renaming one (for
example in reorg step 6, which decides the harness facade's home) needs the coordinated
archolith-fixtures change.

| Module | Names |
|---|---|
| `archolith_bench.harness` | `ABResult`, `ArmResult`, `TaskResult`, `LLMJudgeScorer`, `MemoryCheckpoint`, `ab_result_to_dict`, `checkpoint_path_for`, `get_adapter`, `run_memory_ab`, `write_harness_evidence` |
| `archolith_bench.memory_qa.longmemeval.memory_ab` | `NO_MEMORY`, `SINGLE_RECALL` |
| `archolith_bench.clients.menhir_client` | `HttpMenhirClient`, `VERB_FACET_MAX` |
| `archolith_bench.memory_qa.longmemeval.lib.claim_segmenter` | `is_memory_bearing_assistant_output` |
| `archolith_bench.core.api` | `acall_with_flex_retry`, `openai_chat_kwargs` |
| `archolith_bench.core.pricing` | `RATES_PER_1M` |
| `archolith_bench.core.targets` | `assert_not_production` |
| `archolith_bench.core.openai_flex` | `run_flex` |
| `archolith_bench.core.serve` | `served_tree` |
| `archolith_bench.core.evidence` | `checkout_state`, `served_menhir_provenance`, `served_menhir_commit_label` |
| `archolith_bench.core.ingest_manifest` | `write_ingest_manifest_safely`, `write_ingest_manifest`, `build_manifest`, `file_ref`, `add_snapshot`, `SCHEMA_VERSION` |
