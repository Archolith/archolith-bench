# Phase 3: view consolidation

**Area:** consolidation. **Status:** launch gate (core flow) plus characterization (scripted scenarios).

**What it measures.** Not an A/B. It checks the consumer side of Menhir's selective-capture pipeline: `:TurnEvidence` -> Phase 3 consolidation -> View writes -> abstention receipts -> supersession -> recall. The frozen producer's verdict is encoded in each fixture (`candidate`); junk turns are never posted. Given those decisions, does consolidation write the right Views, abstain visibly (never silently), supersede on correction, and stay idempotent?
- Core flow (`menhir_phase3.run_phase3`): reset -> capture phase-A candidates -> consolidate -> idempotent re-fold -> capture phase-B correction -> consolidate -> inspect Views, receipts and history. Four cases: stated measure, SUM fold, correction, junk. This is the launch gate.
- Scripted scenarios (`phase3_scenarios`): ambiguous correction, currency-worded SUM, count vs spend, negative correction, arrow correction, multi-namespace independence. Each is ordered phases plus typed assertions over View snapshots.
- Gate vs characterization: scenarios with `gate=True` count toward the suite verdict (`suite_verdict`). `gate=False` scenarios (count-vs-spend) document Menhir's current behavior on uncertain paths and never fail the verdict.

**Entry points.**
- `archolith-bench harness menhir-phase3 --offline-fixture stub`: runs the full driver, scenario suite and report against a deterministic in-memory stub (`StubPhase3Client`). No Menhir, Neo4j or network. It guards the harness, not Menhir.
- `archolith-bench harness menhir-phase3 --menhir-url <throwaway> --confirm-menhir-reset`: live mode. It needs only a throwaway Menhir (production URLs are refused) and writes to and tears down a throwaway namespace. The bearer comes from `MENHIR_AGENT_KEY`, `MENHIR_API_KEY` or `API_KEY`.
- `python scripts/probe_phase3_sum_rate.py`: repeated live SUM and count-vs-spend probes (see the runbook).

**Fixtures.** None on disk. Cases are code: `default_phase3_cases()` in `menhir_phase3.py` and `default_scenarios()` in `phase3_scenarios.py`. `fixture_hash` fingerprints the case set in the result.

**Results.** Written to the harness `--out` path (`--format` json or markdown), for example `results/menhir_phase3_view_consolidation.md`. Without `--out` / `--output-dir`, the harness writes `harness_menhir-phase3.<md|json>` into a fresh `results/consolidation/phase3/<run_id>/`.

**Tests.** `tests/test_menhir_phase3.py`, `tests/test_phase3_scenarios.py` (includes the offline CLI smoke).

**Write-ups.** `benchmarks/menhir-phase3-view-consolidation-2026-07-07.md`; live procedure in `benchmarks/RUNBOOK-phase3-live-characterization.md`.
