"""Benchmark-local R1 instruments (the BM25-hybrid ladder is retired, 2026-11-29).

R1 once tested menhir's attributed hybrid recall path (vector + BM25) against the
fused baseline. Menhir removed that path on 2026-10-27, so the stub ladder, alpha
sweep and win gate were deleted. What remains: the shared metrics and scorer, the
fixture models, the live-Menhir retriever seam, the graph write fingerprint and the
autogen eval helpers. This package consumes menhir as a library (``recall(trace=True)``)
and never modifies menhir ``src/``.
"""
