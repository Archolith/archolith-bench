# WRAPUP REVIEWED WITH FINDINGS — Phase 5 append-only epoch offline bench

**Date:** 2026-08-22  
**Agent:** OpenCode  
**Model:** `opencode/x-preview-f-free`  
**Status:** REVIEWED WITH FINDINGS  
**Plan / Ticket:** `C:\Users\thron\IdeaProjects\projects\archolith\.agent\plans\archolith-context-true-append-only-epochs-plan-2026-08-22.md` Phase 5 offline acceptance  
**Worktree:** `C:\Users\thron\IdeaProjects\projects\archolith\.agent\worktrees\bench-cache-respecting`  
**Branch:** `feat/cache-respecting-context`  
**Commits:** `04f816d55b43adc04fb32c68d0f72312b3f92080`  
**Verification Scope:** implementation commit `04f816d55b43adc04fb32c68d0f72312b3f92080`  
**Docs Updated:** None; architecture/workflow documentation is deferred to final closeout  
**Changelog Updated:** Not done; deferred to final closeout  

---

## Summary

Added the independent `proxy_plus_filter_append_epoch` arm and an offline acceptance scorer that computes exact prompt-prefix reuse from structural before/after artifacts, distinguishes prevented duplicates from duplicate deliveries, validates declared rollover reasons, requires three-way output digest agreement, measures sparse-ledger growth, preserves epoch trace evidence, and reports deterministic threshold sweeps. Restart scenarios can now declare and score `current_task` and `next_action` independently. Normal and restart session IDs use deterministic arm-specific cache markers.

No live API or proxy benchmark was run. The bounded live acceptance run remains a separate user-approved step.

## Files Changed

| File | Why |
|------|-----|
| `archolith_bench/arms.py` | Adds the append-epoch arm, cache marker, and deterministic session-ID helper. |
| `archolith_bench/core/scenario.py` | Adds declared restart-oracle fields. |
| `archolith_bench/suites/proxy.py` | Uses marked session IDs, preserves epoch trace fields, and passes arm/oracle data to restart scoring. |
| `archolith_bench/suites/restart.py` | Scores declared current-task and next-action expectations independently. |
| `archolith_bench/suites/epoch_offline.py` | Computes structural offline acceptance evidence and verdicts. |
| `archolith_bench/suites/epoch_threshold_sweep.py` | Reports deterministic threshold sweeps without changing invariants. |
| `tests/test_epoch_arm.py` | Verifies arm isolation, flags, posture, and cache markers. |
| `tests/test_epoch_offline.py` | Covers structural prompt vectors, duplicates, rollovers, output echoes, probes, lifecycle evidence, and sparse scaling. |
| `tests/test_epoch_threshold_sweep.py` | Verifies deterministic sweep reporting and invariant preservation. |
| `tests/test_restart.py` | Verifies independent declared-oracle scoring and runner wiring. |

## Verification

- `C:\Users\thron\AppData\Local\Programs\Python\Python312\python.exe -m pytest -q tests/test_epoch_arm.py tests/test_epoch_offline.py tests/test_epoch_threshold_sweep.py tests/test_restart.py tests/test_proxy_run_benchmark.py` — `PASS` — 51 passed.
- `C:\Users\thron\AppData\Local\Programs\Python\Python312\python.exe -m ruff check <all changed Python files>` — `PASS` — all checks passed.
- `C:\Users\thron\AppData\Local\Programs\Python\Python312\python.exe -m pytest -q` — `FAIL (environmental)` — 981 passed, 72 skipped, 3 failed because `MENHIR_ROOT` does not resolve to an installed Menhir checkout; the failing module is unchanged by this commit.
- Live proxy/API acceptance run — `NOT RUN` — prohibited by the offline task and requires explicit user approval.
- `artifact_validate` — `NOT RUN` — validator tool was unavailable in the harness and current tool set.

## Claim Cross-Check

- Summary checked against actual code/diff: yes
- Files Changed checked against actual modified files: yes
- Commit list checked against actual commit hashes or working-tree state: yes
- Verification results copied from actual command output: yes

## Completion Checklist

- Plan / acceptance criteria completed: partial; offline implementation and evidence pass, live acceptance remains unrun
- Docs updated as required: no; deferred to final closeout
- Changelog updated as required: no; deferred to final closeout
- Work committed: yes

## Assumptions

1. The three Menhir-dependent failures are environmental because no Menhir checkout or `MENHIR_ROOT` is present and the failing module is outside this commit.
2. Live acceptance remains opt-in because it incurs provider cost.

## Risks / Gaps

1. Provider cache-hit, recall parity, token-cost, and rollover-rate live thresholds are not yet measured.
2. Architecture/workflow/changelog documentation still needs final closeout updates.
3. Mechanical wrapup validation could not be run because `artifact_validate` was unavailable.

## Follow-Up Tasks

1. Obtain user approval before running the bounded live append-epoch arm.
2. Complete final architecture, workflow, and changelog updates after the live-run decision.
3. Run mechanical wrapup validation when the validator is available.

## Review Findings

- 2026-08-22 — Initial wrapup was stale after remediation: it listed only two fixes and 29 tests. The artifact was corrected to the committed final diff and independently verified results.
- 2026-08-22 — No remaining implementation finding in the offline bench scope. Live acceptance and final documentation remain explicitly open.
- Implementation score: 94/100 (A). Wrapup score after correction: 96/100 (A).
