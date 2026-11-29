# Scalar research

**Area:** structured_state. **Status:** offline research instruments; no LLM, network, runtime or Neo4j.

**What it measures.**
- `dependency_scalar_bridge_measurement`: the 48-case dependency-evidence bridge. It measures evidence plumbing and the Menhir-owned Phase-A rule. Candidate operation, value, subject, claim text and gold locators are supplied inputs, not recognition predictions, and it never falls back from the bridge to the baseline composer.
- `dependency_evidence_spacy`: a bench-only dependency evidence emitter and pinned offline spaCy adapter. It emits the serialized shape of Menhir's immutable transport envelope (syntax-only, fail-closed), never a proposal or semantic identity.
- `scalar_spend_attribution`: offline historical scalar-spend attribution over a LongMemEval-style run directory (manifest, provenance, SQLite telemetry sidecar, recall checkpoint). It makes no service calls and infers no causal lift.

**Not yet moved.** The `scalar_identity_*` panels (`scalar_identity_acceptance_panel`, `scalar_identity_noisy_panel`, `scalar_identity_isolated_comparison`) and `event_history_acceptance` remain at the package top level until they are archived (archolith-bench #97).

**Entry points.**
- `python scripts/measure_dependency_scalar_bridge.py --menhir-root ../menhir --json-out ... --markdown-out ...`
- `python scripts/measure_scalar_spend_attribution.py <run_dir> ...`
- See `.agent/scripts-index.md` for the full commands.

**Fixtures.** `fixtures/dependency_evidence_bridge_ops_v1.json` (48 cases, SHA-pinned in the measurement module) and `fixtures/dependency_evidence_smoke_v1.json` (six-case smoke labels). Shipped as package data via `*/*/fixtures/*.json`.

**Results.** Written to the `--json-out` / `--markdown-out` paths, for example `results/dependency-scalar-bridge/`. The `results/<area>/<benchmark>/<run_id>/` layout comes in a later reorg step.

**Tests.** `tests/test_dependency_scalar_bridge_measurement.py`, `tests/test_dependency_evidence_bridge_fixture.py`, `tests/test_dependency_evidence_smoke.py`, `tests/test_dependency_evidence_spacy.py`, `tests/test_scalar_spend_attribution.py`.
