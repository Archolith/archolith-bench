"""BENCH PROTOTYPE, NOT MENHIR — under investigation (2026-11-29)

Question: does Menhir's no-intent oracle stack lose to the old bench stack because the
evidence family carries weight 0.0 (#572) and `EvidenceOracle` is not a default oracle?

Experiment (2026-11-29, lexical scorer, intent-correct@1 of the no-intent control):
the bench copy scored 0.857 on `intent_floor_corpus`; Menhir's `default_oracles()` minus the
intent oracle scores 0.143. Adding Menhir's own `EvidenceOracle` at Menhir weight 0.0 stays
0.143; raising `FAMILY_ALPHA["evidence"]` to the bench's 1.2 without the oracle stays 0.143;
BOTH together give 0.857. So the difference is evidence-as-relevance at weight 1.2, not the
temporal belief_bucket rule and not the default-set order. No copied code is needed: this
arm is Menhir's own oracles + combiner with `FAMILY_ALPHA["evidence"]` temporarily patched.

It is reported only under the artifact's `bench_prototypes`; it never enters the Menhir
arms or the promotion gate.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Iterator

from menhir.domain import oracle_combiner
from menhir.domain.oracle_combiner import LogSpaceOracleCombiner
from menhir.domain.oracles import QueryContext
from menhir.domain.query_intent import classify_intent, primary_intent
from menhir.services.oracle_executor import OracleExecutor
from menhir.services.retrieval_oracles import EvidenceOracle, default_oracles

from . import metrics as M
from .models import IntentFixture

BENCH_EVIDENCE_ALPHA = 1.2


@contextmanager
def evidence_weight(alpha: float) -> Iterator[None]:
    old = oracle_combiner.FAMILY_ALPHA["evidence"]
    oracle_combiner.FAMILY_ALPHA["evidence"] = alpha
    try:
        yield
    finally:
        oracle_combiner.FAMILY_ALPHA["evidence"] = old


def run_evidence_weight_prototype(fixture: IntentFixture, semantic_scorer=None) -> dict:
    """intent-correct@1 of the no-intent control with EvidenceOracle at the bench weight."""
    cands = fixture.candidates
    by_id = {c.id: c for c in cands}
    oracles = [o for o in default_oracles(semantic_scorer) if o.name != "intent"] + [EvidenceOracle()]
    total = 0.0
    with evidence_weight(BENCH_EVIDENCE_ALPHA):
        for q in fixture.queries:
            true = primary_intent(classify_intent(q.text)[0])
            ctx = QueryContext(text=q.text, intent="current")
            grouped = asyncio.run(OracleExecutor(oracles).evaluate(ctx, cands))
            ranked, _ = LogSpaceOracleCombiner().rank(ctx, grouped)
            total += M.intent_correct_at_1(by_id[ranked[0]].metadata if ranked else None, true)
    return {
        "name": "no_intent_stack_with_evidence_weight_1.2",
        "menhir": False,
        "status": "investigate",
        "intent_correct_at_1_no_intent": round(total / (len(fixture.queries) or 1), 4),
        "evidence_alpha": BENCH_EVIDENCE_ALPHA,
    }
