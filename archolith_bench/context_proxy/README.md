# Context proxy

**Area:** context_proxy. **Status:** active. Formerly the `suites/` package (proxy, filter, audit, stack and their probe helpers); moved here in reorg step 4. The filter and audit suites run offline with no network; the proxy and stack suites need a live archolith-context proxy and an upstream model key and are paid, so they are run by hand.

**What it measures.** Whether the archolith-context proxy and archolith-filter cut token use without losing the conversation's working state.
- `proxy`: multi-turn scenarios replayed per experiment arm (`core/arms.py`), recording token, cost and quality metrics per turn, plus fact probes and a continuity tracker (repeat file reads, diagnostics, decision retention, verification).
- `filter`: compression ratio of archolith-filter over the sample tool outputs in `corpora/`.
- `stack`: the proxy suite run for the four-way comparison (direct, filter, proxy, proxy plus filter).
- `audit`: before/after comparison of two MCP audit reports (token-waste) through archolith-mcp-audit.

The modules import each other (`stack` runs `proxy`, `proxy` uses `checkpoints`, `continuity`, `probes`, `restart` and the filter), which is why they sit in one flat package, one boundary unit.

**Entry points.**
- CLI: `archolith-bench proxy`, `filter`, `stack` and `audit` (`cli.py`).
- Library: `proxy.py` (`run_benchmark`, `run_experiment`), `filter.py` (`run_filter_suite`), `stack.py` (`run_stack_suite`), `audit.py` (`run_audit_comparison`).
- Helpers: `checkpoints.py` (resumable runs), `continuity.py` (`ContinuityTracker`), `probes.py` (fact probes), `restart.py` (restart-bootstrap check), `token_estimator.py` (token-estimator validation), `dual_lane_acceptance.py` (dual-lane acceptance check).
- Optional sibling packages `archolith_filter` and `archolith_mcp_audit` are imported lazily; the modules import without them.

**Fixtures.** `scenarios/` (multi-turn conversations), `corpora/` (tool-output samples for filter), `fixtures/audit_before.json` and `fixtures/audit_after.json` (audit inputs).

**Results.** JSON and markdown under `--output-dir`, by default a fresh `results/context_proxy/<suite>/<run_id>/` per run; checkpoints (`.checkpoint_*.json`) go there too. `proxy --resume` needs `--run-id <name>` or an explicit `--output-dir`. `report` reads the newest copy of each file from those run dirs, else the legacy flat file under `results/`.

**Tests.** `tests/test_cost_reporting.py`, `test_metric_quality.py`, `test_proxy_remediation.py`, `test_proxy_run_benchmark.py`, `test_restart.py`, `test_suite_optional_imports.py`, `test_suite_smoke.py`, `test_token_estimator.py`, `test_dual_lane_arm.py`, `test_epoch_arm.py`, `test_cache_drift.py`, `test_dual_lane_acceptance.py`, `test_cache_drift_display_cli.py`.
