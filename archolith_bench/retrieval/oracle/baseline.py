"""BENCH CONTROL, NOT MENHIR (artifact: "menhir": false). Ladder E: the naive weighted-sum baseline.

Menhir ships only the log-space combiner (ladder F, `LogSpaceOracleCombiner`); the flat
weighted sum is the *control* F must beat, so it has no product counterpart and lives here.
It consumes Menhir's own `OracleResult`/`OraclePacket` types and Menhir's `FAMILY_ALPHA`
support weights, so it weighs the same evidence the product combiner does.
"""

from __future__ import annotations

from menhir.domain.oracle_combiner import FAMILY_ALPHA
from menhir.domain.oracles import OraclePacket, OraclePolarity, OracleResult, QueryContext


class WeightedOracleCombiner:
    """Ladder E: flat one-pass weighted sum of oracle evidence (single score)."""

    name = "weighted"

    def rank(
        self, query: QueryContext, grouped: dict[str, list[OracleResult]]
    ) -> tuple[list[str], dict[str, OraclePacket]]:
        packets: dict[str, OraclePacket] = {}
        raw: dict[str, float] = {}
        for cid, results in grouped.items():
            score = 0.0
            missing = 0
            for r in results:
                alpha = FAMILY_ALPHA.get(r.source_family, 1.0)
                magnitude = alpha * r.probability * r.confidence * r.directness * r.scope_match
                if r.polarity == OraclePolarity.SUPPORT:
                    score += magnitude
                elif r.polarity == OraclePolarity.CONTRADICT:
                    score -= magnitude
                elif r.polarity == OraclePolarity.MISSING:
                    missing += 1
            raw[cid] = score
            packets[cid] = OraclePacket(
                candidate_id=cid,
                results=results,
                role_logits={"score": score},
                combined_probability=0.0,
                uncertainty=missing / (len(results) or 1),
                rationale=[r.note for r in results if r.note],
            )
        incoming = {cid: i for i, cid in enumerate(raw)}
        ranked = sorted(raw, key=lambda cid: (-raw[cid], incoming[cid]))
        return ranked, packets
