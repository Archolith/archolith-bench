"""Shared retrieval-ranking core (menhir R4-R7), used by the oracle and intent benchmarks.

- `models`   -- QueryContext/CandidateMemory/OracleResult/OraclePacket and the role enums.
- `oracles`  -- the RetrievalOracle protocol and the cheap oracles (Semantic/Structure/Scope/Temporal/Evidence).
- `executor` -- the bounded, deterministic OracleExecutor.
- `combiner` -- WeightedOracleCombiner (E) and LogSpaceOracleCombiner (F, the R7 baseline).
"""
