"""Stops a large paid LongMemEval run until the free recall checks have been run, or skipped for a stated reason.

Used by ``harness longmemeval-menhir --recall-only --scorer llm-judge`` and by ``staged run``. See "Free recall
checks" in the package README.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ....core import recall_check
from ....core.recall_check import BASELINE_ARM, CAPTURE_NAME, DEFAULT_ARM, CannotJudge
from .recall_alarm import read_questions

FREE_LIMIT = 30  # CI slices, smoke runs and small leftovers after reuse stay below this
RECORD_NAME = "recall_check.jsonl"  # one line per start, so a resume keeps the earlier check
SKIP_HINT = '--no-recall-check "<reason>" skips this, for example for the first run on a new graph'
_TOOL = "python -m archolith_bench.memory_qa.longmemeval.lib.recall_alarm"


class Refused(Exception):
    """The paid run must not start."""


def _reason(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("give a reason")
    return value.strip()


def add_skip_arg(group: Any) -> None:
    group.add_argument("--no-recall-check", type=_reason, default=None, metavar="REASON",
                       help=f"Score more than {FREE_LIMIT} LongMemEval questions without the free recall check; "
                            "the reason is saved with the run")


def _items_by_id(items: list[dict]) -> dict[str, dict]:
    # The ids the harness and the staged runner give their rows.
    return {str(item.get("question_id") or f"item-{i}"): item for i, item in enumerate(items)}


def _load_base(path: Path) -> tuple[Path, dict[str, dict]]:
    """A checkpoint, a capture, or a staged run directory."""
    search = path / "search.jsonl"
    if not search.is_file():
        return recall_check.load_run(path, DEFAULT_ARM)
    rows = {str(r["item_id"]): {"result": {"recalled": r["context"], "question": r["question"]}}
            for r in recall_check.read_rows(search)}
    if not rows:
        raise CannotJudge(f"{search}: no recalled text")
    return search, rows


def _load_capture(path: Path, settings: dict[str, Any]) -> tuple[Path, dict[str, dict]]:
    file, rows = recall_check.load_run(path, DEFAULT_ARM)
    recorded = recall_check.read_rows(file)[0].get("settings")
    if not recorded:
        raise CannotJudge(f"{file} is not a capture; NEW must be a {CAPTURE_NAME} of the recall about to be scored")
    different = [k for k, v in settings.items() if recorded.get(k) != v]
    if different:
        raise CannotJudge(f"{file} was captured with other recall settings than this run: {', '.join(different)}")
    return file, rows


def _compare(base: dict[str, dict], new: dict[str, dict], items: dict[str, dict],
             pending: Collection[str]) -> dict[str, Any]:
    """The alarm on this run's questions. Raises unless both runs asked them in the same words."""
    missing = [i for i in items if i not in new]
    if missing:
        raise CannotJudge(f"the new recall lacks {len(missing)} of this run's {len(items)} questions, e.g. {missing[0]}")
    unchecked = sum(i not in base for i in pending)
    if unchecked > FREE_LIMIT:
        raise CannotJudge(f"the base run lacks {unchecked} of the {len(pending)} questions this run would pay for")
    for name, run in (("base", base), ("new", new)):
        reworded = [i for i, item in items.items()
                    if i in run and run[i]["result"].get("question", item["question"]) != item["question"]]
        if reworded:
            raise CannotJudge(f"{len(reworded)} questions are worded differently in the {name} run, e.g. {reworded[0]}")
    try:
        questions = read_questions(list(items.values()))
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise CannotJudge(f"these questions carry no readable evidence labels: {exc!r}") from exc
    report = recall_check.compare_runs(*({i: row["result"] for i, row in run.items()} for run in (base, new)), questions)
    split = recall_check.changed_questions({i: base[i] for i in items if i in base}, new)
    report["same_text"], report["changed_text"] = len(split["same"]), len(split["changed"])
    report["not_in_base"] = sum(i not in base for i in items)
    recall_check.print_report(report)
    print(f"Same recalled text: {len(split['same'])}; changed: {len(split['changed'])}; "
          f"not in the base run: {report['not_in_base']}")
    if report["alarm"]:
        raise Refused("recall lost labelled evidence. Look at the lost questions before paying to score them")
    return {"report": report, "same": split["same"]}


def save_record(out_dir: Path, record: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / RECORD_NAME).open("a", encoding="utf-8") as out:
        out.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}) + "\n")


def _skip(reason: str, pending: int) -> dict[str, Any]:
    print(f"  [recall check] skipped: {reason}")
    return {"skipped": reason, "questions_to_score": pending}


def _capture_flags(settings: dict[str, Any]) -> str:
    flags = f"--recall-limit {settings['recall_limit']} --namespace-template \"{settings['namespace_template']}\""
    if not settings["source_memories"]:
        flags += " --no-source-memories"
    if settings["counted_authority_only"]:
        flags += " --counted-authority-only"
    return flags


def check_harness(*, items: list[dict], done: Collection[str], arms: list[str], settings: dict[str, Any],
                  drill_down: bool, checkpoint_name: str,
                  runs: tuple[Path, Path] | None, skip_reason: str | None) -> dict[str, Any] | None:
    """Raise ``Refused`` unless this judged recall-only run may start. Returns what to save with the run, if anything.

    ``done`` holds the question ids already scored for every recall arm; ``runs`` is (BASE, NEW capture).
    """
    by_id = _items_by_id(items)
    pending = [i for i in by_id if i not in done]
    recall_arms = [a for a in arms if a != BASELINE_ARM]
    if not recall_arms or not pending:
        return None
    if skip_reason:
        return _skip(skip_reason, len(pending))
    if runs is None:
        if len(pending) <= FREE_LIMIT:
            return None
        raise Refused(
            f"this would pay to score {len(pending)} questions without the free recall check. Run first:\n"
            f"  {_TOOL} capture --menhir-url <url> --fixture <longmemeval.json> --out <new> {_capture_flags(settings)}\n"
            f"  {_TOOL} compare <base> <new> --fixture <longmemeval.json>\n"
            f"  {_TOOL} changed <base> <new> --reuse-into <run-dir>   (only if <base> is a scored harness run)\n"
            f"then repeat this command with --recall-check <base> <new> --resume --output-dir <run-dir>.\n{SKIP_HINT}")
    if drill_down or recall_arms != [DEFAULT_ARM]:
        raise Refused(f"a capture holds only plain {DEFAULT_ARM} recall, so it cannot check these arms or "
                      f"--drill-down.\n{SKIP_HINT}")
    base_path, new_path = runs
    try:
        base_file, base = _load_base(base_path)
        new_file, new = _load_capture(new_path, settings)
        if base_file.resolve() == new_file.resolve():
            raise CannotJudge("BASE and NEW are the same file")
        found = _compare(base, new, by_id, pending)
    except (CannotJudge, OSError, KeyError, TypeError, ValueError) as exc:
        raise Refused(f"the recall check gave no verdict: {exc}\n{SKIP_HINT}") from exc
    todo = set(pending)
    reusable = [i for i in found["same"] if i in todo and base[i]["result"].get("correct") is not None]
    if reusable and base_file.name == checkpoint_name:
        raise Refused(
            f"{len(reusable)} of the {len(pending)} questions recall the same text as {base_file.parent}, which "
            f"already has their answers. Carry them over, then score the rest:\n"
            f"  {_TOOL} changed {base_path} {new_path} --reuse-into <run-dir>\n"
            f"  (this command) --resume --output-dir <run-dir>\n"
            f"If the judge model differs, or you want fresh answers: {SKIP_HINT}")
    return {"base": str(base_file), "new": str(new_file), "questions_to_score": len(pending),
            "report": found["report"]}


def check_staged(*, items: list[dict], search_rows: list[dict], done: Collection[str], run_dir: Path,
                 base_path: Path | None, skip_reason: str | None) -> dict[str, Any] | None:
    """Raise ``Refused`` unless a staged run may answer. Its own search rows are the new recall."""
    pending = [str(r["item_id"]) for r in search_rows if str(r["item_id"]) not in done]
    if not pending or (len(pending) <= FREE_LIMIT and base_path is None and not skip_reason):
        return None
    by_id = _items_by_id(items)
    # The answer stage answers every saved search row, not only the questions this command selected.
    extra = sum(i not in by_id for i in pending)
    if extra:
        raise Refused(f"{run_dir} holds {extra} unanswered questions outside this command's --limit/--subset, and "
                      "they would be answered too. Use the --limit/--subset of the search, or another --runs-dir")
    if skip_reason:
        return _skip(skip_reason, len(pending))
    if base_path is None:
        raise Refused(
            f"this would pay to answer {len(pending)} questions without the free recall check. The search rows are "
            f"saved in {run_dir}; repeat the command with --stages answer,judge --recall-check <base>, an earlier "
            f"run or capture.\n{SKIP_HINT}")
    new = {str(r["item_id"]): {"result": {"recalled": r["context"], "question": r["question"]}} for r in search_rows}
    try:
        base_file, base = _load_base(base_path)
        if base_file.resolve() == (run_dir / "search.jsonl").resolve():
            raise CannotJudge("BASE is this run")
        found = _compare(base, new, by_id, pending)
    except (CannotJudge, OSError, KeyError, TypeError, ValueError) as exc:
        raise Refused(f"the recall check gave no verdict: {exc}\n{SKIP_HINT}") from exc
    return {"base": str(base_file), "questions_to_score": len(pending), "report": found["report"]}
