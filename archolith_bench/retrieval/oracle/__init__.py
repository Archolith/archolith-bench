"""Oracle benchmark (menhir R4-R7): a ladder over Menhir's real oracle code.

The oracles, bounded executor and log-space combiner are Menhir product code
(`menhir.services.retrieval_oracles`, `menhir.services.oracle_executor`,
`menhir.domain.oracle_combiner`); this package holds only what is benchmark-side:
- `models`    — the fixture model (OracleMemory/OracleQuery/OracleFixture).
- `metrics`   — recall/precision/MRR/NDCG + stale-hit / wrong-scope / current-truth
                suppression / historical preservation / ranking determinism.
- `baseline`  — the ladder-E weighted-sum control (Menhir ships only the F combiner).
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
