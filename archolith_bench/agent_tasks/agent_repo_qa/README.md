# Agent repo-QA

**Area:** agent_tasks. **Status:** active. Formerly `beacon_eval`; renamed and moved here in reorg step 4. Offline planning and the stubbed tests run anywhere; live runs drive OpenCode against a paid model and are run by hand under a token or dollar budget.

**What it measures.** Whether a coding agent answers questions about a pinned repository more accurately and cheaply with different memory or orientation aids, on the same model and the same pinned commit. Answers end in a fixed JSON block and are scored deterministically against human-reviewed gold answers (an optional LLM judge grades gold points of saved answers). Beacon is one of the conditions, not the subject of the benchmark.

Conditions (`CONDITIONS` in `__init__.py`; default is `A`, `B`, `C`):
- `A` the checkout only (README, AGENTS.md, docs; normal file tools).
- `B` A plus the Beacon MCP endpoint.
- `C` A plus the built `beacon.generated.yaml` pasted into the prompt.
- `D` Beacon MCP only, built-in file and shell tools off (opt-in).
- `H` Beacon HTTP JSON only, via `webfetch` (opt-in).
- `M` A plus a Menhir memory MCP endpoint, read-only key (opt-in, for "why" tasks).
- `R` Beacon MCP over Streamable HTTP only (opt-in).

Condition names and the Beacon helpers (`mcp_servers.py`, `beacon_http_process`) keep their names because they are Beacon.

**Entry points.**
- CLI: `archolith-bench agent-repo-qa plan|run|rescore|judge` (`cli.py`). `beacon-eval` is a deprecated alias for one release and prints `beacon-eval is deprecated; use agent-repo-qa` on stderr.
- `--task-set main|why|adr|pins` selects `tasks/`, `why_tasks/`, `why_tasks_adr/` or `pins_tasks/`.
- Library: `runner.py` (matrix, budget, scoring, rescore), `judge.py`, `grounding.py`, `report.py`, `mcp_servers.py`. Shared pieces live in `core/agent_task`, `core/opencode` and `core/budget.py`.
- Environment variables (set in `core/opencode/isolation.py`):
  - `BENCH_AGENT_MEMORY_KEY` (was `BEACON_EVAL_MEMORY_KEY`): set by the bench itself in the child environment for condition M; never set it yourself.
  - `BENCH_AGENT_SERVICE_TIER` (was `BEACON_EVAL_SERVICE_TIER`): optional OpenAI service tier (for example `flex`) written into the run's model options. `BEACON_EVAL_SERVICE_TIER` is still read as a deprecated fallback for one release and prints a stderr line when it is the one used. Neither name starts with `OPENCODE_`, which the isolated environment strips.

**Fixtures.** Bundled data, all JSON: `repos.json` (pinned commits), `tasks/<repo>/` (the 20 orientation tasks, repos `beacon`, `llm`, `menhir`, `smolagents`), `why_tasks/menhir/` (memory-only "why" tasks), `why_tasks_adr/menhir-adr/` (ADR-answered), `why_tasks_retired/` and `pins_tasks/menhir/`. Only owner-`reviewed` tasks run unless `--include-unreviewed`. Not matched by the `*/*/fixtures/*.json` package-data pattern.

**Results.** Default `--workdir` is `results/agent_tasks/agent_repo_qa`. Saved runs under `results/beacon-eval` stay readable: `rescore` and `judge` take the directory through `--workdir`, and nothing hard-codes either path.

**Tests.** `tests/test_beacon_eval.py`, `test_beacon_eval_churn.py`, `test_beacon_eval_http_conditions.py`, `test_beacon_eval_lifecycle.py`, `test_beacon_eval_parallel.py`, `test_judge_cached_cost.py` (test file names keep `beacon_eval` until a later rename).
