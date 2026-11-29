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
`--subset`, `--output-dir`, `--out`, `--limit`, `--recall-limit`, `--resume`.

## 3. Run tools

Invoked as modules, never by path:

`python -m archolith_bench.memory_qa.longmemeval.lib.<tool>` with `<tool>` one of
`run_provenance`, `bench_surface`, `summarize_llm_usage`, `score_extract`, `ledger`.

Each module and its by-path invocation resolve the same files. `ledger` takes `--results`
(its KU default goes away when the KU data leaves the bench; pass it explicitly); `--csv` and
`--markdown` default to `ledger.csv` and `LEDGER.md` inside `--results`, and the exclusion list
is read from `<results>/ledger-excluded.txt`.

## 4. Recall rendering helpers

Public names in `archolith_bench.clients.menhir_client`:

- `format_authority_record`
- `recall_item_text`
- `is_verb_facet`
- `place_verb_facets`
