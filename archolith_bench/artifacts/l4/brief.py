"""ColdStartBrief v0: bucket Menhir's artifact rows into a task-shaped brief (bench-side scoring).

Menhir has no cold-start brief builder, so this module is bench-side scoring of Menhir's
output. It takes the dict rows ``MemoryGraphAdapter.find_artifacts`` returns
(``artifact_id, type, summary, body, status, source, anchors, superseded_by, evidence``), in the
order given, and buckets them:

    trusted (current)      -> a FACT bucket (failed_approaches / decisions / risks)
    candidate              -> hypotheses            (never a fact)
    historical/superseded  -> stale_or_contradicted (flagged, never asserted as current)

This is NOT a ColdStartOracle (no LLM synthesis): deterministic bucketing plus a recommended
first action. Schema is a subset of ``docs/research/cold-start-brief.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence


class Epistemic(str, Enum):
    FACT = "fact"             # trusted, current
    HYPOTHESIS = "hypothesis"  # candidate
    HISTORICAL = "historical"  # superseded


def _is_historical(row: Mapping[str, Any]) -> bool:
    return row.get("status") == "historical" or bool(row.get("superseded_by"))


def _is_trusted_current(row: Mapping[str, Any]) -> bool:
    return row.get("status") == "trusted" and not _is_historical(row)


def _epistemic(row: Mapping[str, Any]) -> Epistemic:
    if _is_historical(row):
        return Epistemic.HISTORICAL
    if row.get("status") == "candidate":
        return Epistemic.HYPOTHESIS
    return Epistemic.FACT


@dataclass(frozen=True)
class BriefItem:
    artifact_id: str
    artifact_type: str
    text: str
    epistemic: Epistemic
    evidence_refs: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "artifact_id": self.artifact_id,
            "type": self.artifact_type,
            "text": self.text,
            "epistemic": self.epistemic.value,
            "evidence": list(self.evidence_refs),
        }


@dataclass
class ColdStartBriefV0:
    task: str
    failed_approaches: list[BriefItem] = field(default_factory=list)
    decisions: list[BriefItem] = field(default_factory=list)
    risks: list[BriefItem] = field(default_factory=list)
    hypotheses: list[BriefItem] = field(default_factory=list)
    stale_or_contradicted: list[BriefItem] = field(default_factory=list)
    recommended_first_action: str | None = None

    def facts(self) -> list[BriefItem]:
        """The FACT-labeled items (trusted, current)."""
        return [*self.failed_approaches, *self.decisions, *self.risks]

    def render(self) -> str:
        lines = [f"TASK: {self.task}"]
        for label, items in (
            ("FAILED APPROACHES (avoid)", self.failed_approaches),
            ("DECISIONS", self.decisions),
            ("RISKS", self.risks),
            ("HYPOTHESES (unverified)", self.hypotheses),
            ("STALE / CONTRADICTED", self.stale_or_contradicted),
        ):
            for it in items:
                refs = f" [{', '.join(it.evidence_refs)}]" if it.evidence_refs else ""
                lines.append(f"{label}: {it.text} ({it.epistemic.value}){refs}")
        if self.recommended_first_action:
            lines.append(f"RECOMMENDED FIRST ACTION: {self.recommended_first_action}")
        return "\n".join(lines)

    def token_count(self) -> int:
        return len(self.render().split())

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "failed_approaches": [i.to_dict() for i in self.failed_approaches],
            "decisions": [i.to_dict() for i in self.decisions],
            "risks": [i.to_dict() for i in self.risks],
            "hypotheses": [i.to_dict() for i in self.hypotheses],
            "stale_or_contradicted": [i.to_dict() for i in self.stale_or_contradicted],
            "recommended_first_action": self.recommended_first_action,
        }


def _item(row: Mapping[str, Any]) -> BriefItem:
    return BriefItem(
        artifact_id=str(row.get("artifact_id", "")),
        artifact_type=str(row.get("type", "")),
        text=str(row.get("summary", "")),
        epistemic=_epistemic(row),
        evidence_refs=tuple(f"{e.get('kind')}:{e.get('ref')}" for e in row.get("evidence") or []),
    )


def build_brief(*, task: str, rows: Sequence[Mapping[str, Any]]) -> ColdStartBriefV0:
    """Bucket ``rows`` (Menhir artifact rows, order preserved) into a ColdStartBrief v0."""
    brief = ColdStartBriefV0(task=task)
    for row in rows:
        item = _item(row)
        if _is_historical(row):
            brief.stale_or_contradicted.append(item)       # flagged, not current
        elif row.get("status") == "candidate":
            brief.hypotheses.append(item)                  # hypothesis, never fact
        elif row.get("type") == "failure":
            brief.failed_approaches.append(item)
        elif row.get("type") == "decision":
            brief.decisions.append(item)
        elif row.get("type") == "incident":
            brief.risks.append(item)
    brief.recommended_first_action = _recommend(rows)
    return brief


def _recommend(rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Deterministic first action: avoid the first current trusted FAILURE, prefer its corrective DECISION."""
    failures = [r for r in rows if r.get("type") == "failure" and _is_trusted_current(r)]
    if not failures:
        return None
    fa = failures[0]
    rec = f"Avoid the known failed approach ({fa.get('artifact_id')}): {fa.get('summary')}"
    fa_anchors = set(fa.get("anchors") or [])
    corrective = next(
        (r for r in rows
         if r.get("type") == "decision" and _is_trusted_current(r) and set(r.get("anchors") or []) & fa_anchors),
        None,
    )
    if corrective:
        rec += f". Prefer {corrective.get('artifact_id')}: {corrective.get('summary')}"
    return rec
