"""LongMemEval reader for the free recall checks in ``core/recall_check.py``; same commands and options.

    python -m archolith_bench.memory_qa.longmemeval.lib.recall_alarm capture --menhir-url URL --fixture F --out DIR
    python -m archolith_bench.memory_qa.longmemeval.lib.recall_alarm compare BASE NEW --fixture F
    python -m archolith_bench.memory_qa.longmemeval.lib.recall_alarm changed BASE NEW [--reuse-into DIR]
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from ....core import recall_check
from ....core.recall_check import CannotJudge, Evidence, Question

_SESSION_DATE = re.compile(r"(\d{4})/(\d\d)/(\d\d) \(\w+\) (\d\d:\d\d)")


def read_questions(fixture: list[dict]) -> list[Question]:
    """Turns labelled ``has_answer`` are the evidence. ``_abs`` questions have no answer, so no evidence."""
    questions = []
    for row in fixture:
        evidence = []
        labelled = [] if row["question_id"].endswith("_abs") else [
            (date, turn["content"]) for date, session in zip(row["haystack_dates"], row["haystack_sessions"], strict=True)
            for turn in session if turn.get("has_answer")]
        for date, content in labelled:
            stamp = _SESSION_DATE.match(date)
            if not stamp:
                raise CannotJudge(f"{row['question_id']}: unreadable session date {date!r}")
            evidence.append(Evidence(content, f"{stamp[1]}-{stamp[2]}-{stamp[3]}T{stamp[4]}"))
        questions.append(Question(row["question_id"], row["question"], str(row["answer"]),
                                  str(row.get("question_type", "unknown")), tuple(evidence)))
    return questions


def main(argv: list[str] | None = None, *, client_factory: Callable[..., Any] | None = None) -> int:
    return recall_check.main(argv, read=read_questions, namespace_template="lme-{question_id}",
                             client_factory=client_factory)


if __name__ == "__main__":
    raise SystemExit(main())
