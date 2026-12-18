# Bootstrap hygiene

**Area:** artifacts. **Status:** active (acceptance gate).

**What it measures.** Whether a session's startup context, the recent and flagged memories a client bootstraps with, stays clean and scoped. The fixture holds explicit workspace keys, memory records and an off-topic query. Each record is one of: recent semantic memory, structural noise, a retention pin scoped `general` or `workspace:<key>`, or a stale-advisory sentinel.

The run passes only when every hard gate holds:
- `structural_recent_leakage_count` is 0;
- `cross_workspace_recent_leakage_count` and `cross_workspace_flagged_leakage_count` are 0;
- `general_pin_recall_rate` and `workspace_pin_recall_rate` are 1.0;
- `stale_anchor_advisory_preserved` is 1.0.

Each workspace is ingested into, and bootstraps from, its own namespace: both bootstrap calls send it as `X-Menhir-Namespace`, so pins are read per namespace. A pin of any scope from another workspace's namespace counts as cross-workspace flagged leakage, and each `general` pin is expected in the workspace whose namespace holds it.

Off-topic-query and input-token metrics are reported but don't gate.

**Entry points.**
- Live only, black-box against a throwaway Menhir (there is no offline mode): `archolith-bench menhir bootstrap-hygiene --menhir-url <url> --confirm-menhir-reset`. Production targets are refused.
- `--fixture` overrides the bundled fixture.

**Fixtures.** `fixtures/menhir_bootstrap_hygiene.json` (`DEFAULT_FIXTURE` in `models.py`).

**Results.** A fresh `results/artifacts/bootstrap_hygiene/<run_id>/menhir-bootstrap-hygiene.json` by default; an explicit `--out` is used as given. The command exits 2 when a gate fails.

**Tests.** `tests/test_bootstrap_hygiene.py`.
