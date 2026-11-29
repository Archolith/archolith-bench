"""Benchmark-local oracle pipeline (menhir R4-R7, bench-first).

Implements the *retrieval-altitude* oracle layer from menhir's
`docs/research/oracle-amplified-retrieval.md` and the runtime contract in
`oracle-runtime-interfaces.md`, as a falsifiable bench prototype. Like the facet
package this lives in archolith-bench: R4-R7 are build-first rungs,
but nothing here is wired into menhir production.

The shared ranking pieces live in `archolith_bench.core.ranking` (also used by the
intent benchmark): the interface models, the cheap RetrievalOracles, the bounded
OracleExecutor and the Weighted (E) / LogSpace (F, the R7 baseline) combiners.

Pieces here (all pure Python, deterministic, explainable):
- `models`    — the fixture model (OracleMemory/OracleQuery/OracleFixture).
- `metrics`   — recall/precision/MRR/NDCG + stale-hit / wrong-scope / current-truth
                suppression / historical preservation / ranking determinism.
- `runner`    — condition ladder A_semantic / E_weighted / F_logspace + promotion gate.
"""

from __future__ import annotations

from .models import OracleFixture, OracleMemory, OracleQuery
from .runner import OracleBenchmarkRunner, evaluate_promotion_gate, run_ablation
from .validate import Finding, has_errors, validate_oracle_fixture

__all__ = [
    "OracleBenchmarkRunner",
    "OracleFixture",
    "OracleMemory",
    "OracleQuery",
    "evaluate_promotion_gate",
    "run_ablation",
    "Finding",
    "has_errors",
    "validate_oracle_fixture",
]
