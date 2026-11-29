# Scalar state view

**Area:** structured_state. **Status:** live e2e integration benchmark (throwaway Menhir plus Neo4j), with an offline stub smoke and a counterfactual recall evaluation (Phase D). The viewer is a read-only inspection tool.

**What it measures.** The Menhir ScalarStateView (Piece C) path end to end: `/api/memory` ingest -> background scheduler tick -> typed-scalar perception (k-sample LLM, gate, bind) -> durable `:TypedAssertion` log -> deterministic fold -> materialized `scalar_state` Views, verified over bolt (shadow Views are not recall-visible).
- `menhir_scalar_state`: the driver (`run_scalar_state`), fixture sets (`SCALAR_FIXTURE_SETS`), invariant validators and report writers. It asserts structural invariants (one current View per slot, correct namespace, tier=agent, no duplicate current keys, no default-silo leakage), not exact stochastic values.
- `scalar_bolt`: the read-only bolt reader (`ScalarBoltReader`) with the `assert_not_prod` guard; READ transactions only.
- `scalar_phase_d`: Phase D counterfactual recall evaluation. Compares baseline recall against a View-aware answer composed offline, scored on seven separate dimensions. No production recall changes.
- `scalar_viewer`: the read-only data model behind the dashboard's one-task scalar-state explorer (evidence -> assertions -> Views).

**Entry points.**
- `archolith-bench harness menhir-scalar-state --offline-fixture stub`: full driver, invariants and report against a deterministic in-memory stub (`StubScalarStateClient`, which lives in `clients/menhir_client.py`). No Menhir, Neo4j or network. It guards the harness, not Menhir.
- `archolith-bench harness menhir-scalar-state --menhir-url <throwaway> --neo4j-uri <throwaway> --confirm-menhir-reset`: live mode. Launch profile in `benchmarks/RUNBOOK-scalar-state-e2e.md`; `bash scripts/run_scalar_state_e2e.sh` runs and tears down.
- `python scripts/scalar_state_coverage.py`, `python scripts/scalar_phase_d.py`: coverage matrix and Phase D runner (see `.agent/scripts-index.md`).
- The dashboard imports `scalar_viewer` for its scalar-state explorer.

**Fixtures.** None on disk. Cases are code: `default_scalar_state_cases()` and `third_party_scalar_state_cases()` in `menhir_scalar_state.py`; `fixture_hash` fingerprints the case set.

**Results.** Written to the harness `--out` path, for example `results/menhir_scalar_state_e2e.md`. Without `--out` / `--output-dir`, the harness writes `harness_menhir-scalar-state.<md|json>` into a fresh `results/structured_state/scalar_state_view/<run_id>/`.

**Tests.** `tests/test_menhir_scalar_state.py`, `tests/test_scalar_duration_seconds.py`, `tests/test_scalar_view_text_value.py`, `tests/test_scalar_phase_d.py`, `tests/test_scalar_viewer.py`.
