"""Shuffle-ablation arm: Menhir's IntentOracle with the classified intent overridden.

Menhir has no forced-intent counterpart (the product always classifies the query text), so
this is the one bench-side shim: a subclass of Menhir's `IntentOracle` that changes ONLY
which intent is used. With no `forced_intent` it is exactly Menhir's `IntentOracle`; with one
it feeds `[forced_intent]` through the same Menhir role-derivation, affinity resolution and
weight mapping and emits the same result shape.
"""

from __future__ import annotations

from menhir.domain.artifact_role import derive_content_role
from menhir.domain.intent_affinity import affinity_to_weight, resolve_affinity
from menhir.domain.oracles import CandidateMemory, OraclePolarity, OracleResult, OracleTarget, QueryContext
from menhir.domain.query_intent import TaskIntent
from menhir.services.retrieval_oracles import IntentOracle


class ForcedIntentOracle(IntentOracle):
    def __init__(self, forced_intent: TaskIntent | None = None) -> None:
        self.forced_intent = forced_intent

    def evaluate(self, query: QueryContext, candidate: CandidateMemory) -> OracleResult:
        if self.forced_intent is None:
            return super().evaluate(query, candidate)
        aff, win_intent, win_role = resolve_affinity(
            [self.forced_intent], derive_content_role(candidate.metadata)
        )
        weight = affinity_to_weight(aff)
        return OracleResult(
            oracle=self.name, probability=weight, confidence=1.0,
            polarity=OraclePolarity.SUPPORT if weight > 0 else OraclePolarity.NEUTRAL,
            target=OracleTarget.RELEVANCE, source_family=self.source_family,
            note=f"{win_intent.value}:{win_role.value}={aff.value} w={weight:.2f}",
        )
