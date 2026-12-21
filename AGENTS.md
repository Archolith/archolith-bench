# AGENTS.md

## Project Instructions For Coding Agents

1. Before making changes, read `.agent/README.md` and the files it routes you to for the task; do not preload the whole `.agent/` tree.
2. Start with `.agent/README.md` for project workflow and conventions.
3. Use `.agent/data_models.md` for entity and schema expectations.
4. Use `.agent/architecture.md` for system design and external API context.
5. Check `.agent/workflows/` for task-specific runbooks before executing operational actions.
6. If there is a conflict between code and `.agent` docs, call it out explicitly and ask for clarification.

## Scope

These instructions apply to the entire repository.

## Build / Lint / Test Commands

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Install optional benchmark-suite dependencies from the Archolith source checkout
python -m pip install -e ../archolith-filter
python -m pip install -e ../archolith-mcp-audit
pip install -e ".[all]"

# Run all tests
pytest

# Default pytest collection is limited to tests/; experiments/ are archival
# benchmark inputs and are excluded from launch-readiness test runs.

# Run single test file
pytest tests/test_metric_quality.py

# Lint
ruff check .

# Auto-fix lint issues
ruff check --fix .

# Run benchmark suites (requires UPSTREAM_API_KEY in .env for proxy/stack)
archolith-bench proxy --list
archolith-bench filter
archolith-bench audit --before fixtures/audit_before.json --after fixtures/audit_after.json
archolith-bench industry --launch-only

# Generate BENCHMARKS.md from results/
archolith-bench report
```

## Code Style

See `.agent/workflows/code_conventions.md` for full rules. Key points:

- Python 3.11+, 4 spaces indent, 120 char max line length
- Builtin generics (`list`, `dict`), `X | Y` unions, not `typing.List`/`Optional`
- `from __future__ import annotations` in all modules
- snake_case for modules/functions, PascalCase for classes
- Dataclasses with `field(default_factory=...)` for mutable defaults

## Project-Specific Notes

- **Real code only.** A benchmark runs the actual code of the product it measures (Menhir,
  archolith-filter, archolith-mcp-audit, ...): no reimplementations, copies or stubs in a run path,
  no silent fallback to a stand-in. Test doubles live in `tests/doubles.py` for plumbing tests only.
  A bench version that measured better than the product's code is kept only as a labelled
  `bench_prototypes` arm under investigation. Full rule and how to add a benchmark:
  [`ADDING-A-BENCHMARK.md`](ADDING-A-BENCHMARK.md).
- This is a **benchmark suite**, not a production service. It runs offline CLI sessions against a live proxy and upstream API.
- Configuration lives in `.env`; see README Configuration for `UPSTREAM_API_KEY`, `PROXY_URL`, `UPSTREAM_BASE_URL`, and `BENCHMARK_MODEL`.
- Token counting uses `archolith-maintenance` primitives with tiktoken when available and the shared fallback otherwise.
- Scenario files in `scenarios/` define multi-turn conversations with optional fact probes. Keep scenarios deterministic and reproducible.
- The ContinuityTracker in `context_proxy/proxy.py` measures repeat file reads, diagnostics, decision retention, and verification continuity across turns.
- The industry suite in `gates/industry.py` maps each product to trusted external benchmark families and launch gates; update it when benchmark standards or product scope change.
- Experiment arms in `archolith_bench/core/arms.py` map named configurations to proxy `/admin/config` overrides. Add new arms there, not inline.
- Checkpoint files (`.checkpoint_*.json`) enable resumable benchmark runs. They live in the run's output directory (`results/<area>/<benchmark>/<run_id>/`).
- Headline numbers must be sourced from `HEADLINE-NUMBERS.md` before appearing in any marketing copy or README.
- Fixture data in `fixtures/` is for demonstrating report format only — not a source of verified stats.
