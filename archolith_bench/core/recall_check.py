"""Free checks on recalled text, for any question set, before paying a model to answer.

``capture`` saves what a built Menhir graph recalls for each question. ``compare`` warns when a new run no
longer carries evidence that a base run carried. ``changed`` lists the questions whose recalled text differs,
and can carry the old answers of the others into a new run. No answer or judge model is called.

    python -m archolith_bench.core.recall_check capture --menhir-url URL --questions Q --out DIR
    python -m archolith_bench.core.recall_check compare BASE NEW --questions Q
    python -m archolith_bench.core.recall_check changed BASE NEW [--reuse-into DIR]

Q is a JSON list or JSONL, one object per question:

    {"id": "q1", "question": "...", "answer": "...", "type": "...", "namespace": "...",
     "evidence": [{"text": "the passage that holds the answer", "source": "where it came from"}]}

Only ``id`` and ``question`` are required. ``compare`` skips questions without evidence. With ``source``, only
recalled items from that source count. For Menhir text a source is the minute of the conversation, such as
``2024-03-05T09:15``. A run made by another system gives its own ``items`` (``text`` and optional ``source``)
beside ``recalled``.

``compare`` can only warn that evidence was lost. Coverage gains say nothing about answers: longer recall always
covers more. Exit codes: 0 finished without an alarm, 1 alarm, 2 cannot judge or stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

DEFAULT_ARM = "menhir_recall"
BASELINE_ARM = "no_memory"  # answered without recall, so a recall change cannot affect it
CAPTURE_NAME = "recall_capture.jsonl"
CUT = 0.6  # chosen on half of the LongMemEval questions, checked on the other half
SENSITIVITY_CUTS = (0.5, 0.6, 0.7)
ALPHA = 0.05


@dataclass(frozen=True)
class Item:
    words: frozenset[str]
    source: str | None = None


@dataclass(frozen=True)
class Evidence:
    text: str
    source: str | None = None


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    answer: str = ""
    type: str = "unknown"
    evidence: tuple[Evidence, ...] = field(default=())
    namespace: str | None = None


_STOP = frozenset("""a an the i my me we our you your user users is are was were be been being am do does did done
have has had to of in on at for from by with and or but if as it its this that these those there here what which who
whom whose when where why how many much long often can could would should will shall may might not no yes so than then
about into over after before also just any some all more most other their they them he she his her
including last day days acceptable answer said""".split())
_NUMBERS = {word: str(i) for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen".split())}
_NUMBERS.update({"once": "1", "twice": "2", "twenty": "20", "thirty": "30"})

_SOURCE_BLOCK = "Source memories (raw episodes"
_FACT = re.compile(r"- .*?\| said (\d{4}-\d\d-\d\dT\d\d:\d\d)\S* \| (.*)")
_MESSAGE = re.compile(r"  - (\d{4}-\d\d-\d\dT\d\d:\d\d)\S* \| (.*)", re.S)


class CannotJudge(Exception):
    """The inputs do not support a verdict."""


def _content(text: str) -> frozenset[str]:
    """Lower-case words without stop words, with number words and simple endings normalised."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower().replace("\u2019", "'").replace("'s", ""))
    words = set()
    for word in re.findall(r"\d+(?:[.:]\d+)*|[a-z]+", text):
        word = _NUMBERS.get(word, word)
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
        elif len(word) > 4 and word.endswith("ed"):
            word = word[:-2]
        words.add(word)
    return frozenset(words - _STOP)


def parse_items(recalled: str) -> list[Item]:
    """Dated facts and source messages in one text recalled by Menhir."""
    derived, _, sources = recalled.partition(_SOURCE_BLOCK)
    items = []
    for line in derived.splitlines():
        if fact := _FACT.match(line):
            items.append(Item(_content(re.sub(r"\| belief:.*$", "", fact[2])), fact[1]))
    for chunk in re.split(r"\n(?=  - \d{4}-)", sources)[1:]:
        if message := _MESSAGE.match(chunk):
            items.append(Item(_content(message[2]), message[1]))
    return items


def loss_p_value(lost: int, gained: int) -> float:
    """One-sided sign test: chance of at least this many losses if losses and gains were equally likely."""
    n = lost + gained
    return sum(math.comb(n, k) for k in range(lost, n + 1)) / 2**n if n else 1.0


def _items(result: dict) -> list[Item]:
    if (given := result.get("items")) is None:
        return parse_items(result["recalled"])
    try:
        return [Item(_content(i["text"]), i.get("source")) for i in given]
    except (AttributeError, KeyError, TypeError) as exc:
        raise CannotJudge("a run's items must be objects with a text and an optional source") from exc


def compare_runs(base: dict[str, dict], new: dict[str, dict], asked: list[Question]) -> dict[str, Any]:
    """Evidence coverage in two runs, each given as question id -> result with ``recalled`` or ``items``."""
    questions = {q.id: q for q in asked if q.id in base and q.evidence}
    if not questions:
        raise CannotJudge("no question in the base run has labelled evidence")
    missing = [i for i in questions if i not in new]
    if missing:
        raise CannotJudge(f"the new run lacks {len(missing)} of {len(questions)} questions, e.g. {missing[0]}")
    items = {name: {i: _items(run[i]) for i in questions} for name, run in (("base", base), ("new", new))}
    for name, parsed in items.items():
        readable = sum(bool(v) for v in parsed.values())
        if readable * 2 < len(questions):
            raise CannotJudge(f"only {readable} of {len(questions)} recalled texts in the {name} run have readable "
                              "items; the text format may have changed, or the run needs its own items")

    # Rarity comes from the base run alone, so one pair of runs is always weighted the same way.
    frequency = Counter(w for parsed in items["base"].values() for item in parsed for w in item.words)
    total = sum(len(parsed) for parsed in items["base"].values())

    def weight(words: frozenset[str]) -> float:
        # Sorted: set order varies between processes and would change the last digits of the sum.
        return sum(math.log(1 + total / (1 + frequency[w])) for w in sorted(words))

    def key_words(question: Question, evidence: Evidence) -> frozenset[str]:
        """The sentence closest to the question and answer: a long turn is mostly about other things."""
        wanted = _content(question.question) | _content(question.answer)
        sentences = [_content(s) for s in re.split(r"(?<=[.!?])\s+|\n+", evidence.text)]
        return max(sentences, key=lambda s: weight(s & wanted))

    held: dict[str, dict[str, list[float]]] = {"base": {}, "new": {}}
    for i, question in questions.items():
        keys = [(e.source, key_words(question, e)) for e in question.evidence]
        for name in held:
            held[name][i] = [
                max((weight(key & item.words) / (weight(key) or 1.0) for item in items[name][i]
                     if source is None or item.source == source), default=0.0)
                for source, key in keys
            ]

    def covered(name: str, i: str, cut: float) -> float:
        return mean(share >= cut for share in held[name][i])

    if not any(covered(name, i, CUT) for name in held for i in questions):
        raise CannotJudge("neither run covers any labelled evidence; check the evidence text and its sources")

    cuts = {}
    for cut in SENSITIVITY_CUTS:
        change = {i: covered("new", i, cut) - covered("base", i, cut) for i in questions}
        lost = [i for i in questions if change[i] < 0]
        gained = [i for i in questions if change[i] > 0]
        cuts[cut] = {"lost": lost, "gained": gained, "p": loss_p_value(len(lost), len(gained))}
    main = cuts[CUT]
    kind = {i: q.type for i, q in questions.items()}
    return {
        "questions": len(questions),
        "alarm": main["p"] < ALPHA,
        "fully_covered": {name: sum(covered(name, i, CUT) == 1 for i in questions) for name in held},
        "mean_recalled_chars": {name: round(mean(len(run[i]["recalled"]) for i in questions))
                                for name, run in (("base", base), ("new", new))},
        "cuts": {str(c): {"lost": len(v["lost"]), "gained": len(v["gained"]), "p": v["p"]} for c, v in cuts.items()},
        "by_type": {t: {"questions": sum(k == t for k in kind.values()),
                        "lost": sum(kind[i] == t for i in main["lost"]),
                        "gained": sum(kind[i] == t for i in main["gained"])} for t in sorted(set(kind.values()))},
        "lost_ids": main["lost"],
    }


def _read_rows(path: Path) -> list[dict]:
    """JSONL rows. A torn final line (a killed run) is dropped; a bad line elsewhere is an error."""
    lines = [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    rows = []
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if number == len(lines):
                break
            raise CannotJudge(f"{path}: line {number} is not valid JSON") from exc
        if not isinstance(row, dict):
            raise CannotJudge(f"{path}: line {number} is not a JSON object")
        rows.append(row)
    return rows


def load_run(source: Path, arm: str) -> tuple[Path, dict[str, dict]]:
    """The run's file, and question id -> last row, from a checkpoint or capture file or a directory holding one."""
    if source.is_dir():
        found = sorted([*source.glob(".checkpoint_*.jsonl"), *source.glob(CAPTURE_NAME)])
        if len(found) != 1:
            names = ", ".join(p.name for p in found) or "none"
            raise CannotJudge(f"{source}: expected one checkpoint or {CAPTURE_NAME}, found: {names}")
        source = found[0]
    elif not source.is_file():
        raise CannotJudge(f"{source}: not found")
    rows = {}
    for row in _read_rows(source):
        if row.get("arm") != arm:
            continue
        if not isinstance(row.get("result"), dict) or not isinstance(row["result"].get("recalled"), str) \
                or "task_id" not in row:
            raise CannotJudge(f"{source}: a row for {arm} has no recalled text")
        rows[str(row["task_id"])] = row
    if not rows:
        raise CannotJudge(f"{source}: no rows for arm {arm}")
    return source, rows


def read_questions(rows: list[dict]) -> list[Question]:
    """The format in this module's docstring."""
    return [Question(str(row["id"]), str(row["question"]), str(row.get("answer") or ""),
                     str(row.get("type") or "unknown"),
                     tuple(Evidence(str(e["text"]), e.get("source")) for e in row.get("evidence") or ()),
                     row.get("namespace")) for row in rows]


def _load_questions(path: Path, read: Callable[[list[dict]], list[Question]]) -> list[Question]:
    try:
        text = path.read_text(encoding="utf-8")
        rows = json.loads(text) if text.lstrip().startswith("[") else [
            json.loads(line) for line in text.split("\n") if line.strip()]
    except (OSError, ValueError) as exc:
        raise CannotJudge(f"cannot read questions {path}: {exc}") from exc
    try:
        questions = read(rows)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise CannotJudge(f"{path} is not in the expected question format: {exc!r}") from exc
    if len({q.id for q in questions}) != len(questions):
        raise CannotJudge(f"{path}: question ids are not unique")
    return questions


def changed_questions(base: dict[str, dict], new: dict[str, dict]) -> dict[str, list[str]]:
    """Base questions by whether the new run recalled exactly the same text."""
    def text(rows: dict[str, dict], i: str) -> str:
        return rows[i]["result"]["recalled"]

    return {
        "same": [i for i in base if i in new and text(base, i) == text(new, i)],
        "changed": [i for i in base if i in new and text(base, i) != text(new, i)],
        "not_in_new": [i for i in base if i not in new],
    }


def _changed(args: argparse.Namespace) -> int:
    source, base = load_run(args.base, args.arm)
    _, new = load_run(args.new, args.arm)
    reworded = [i for i in base if i in new and None not in (
        asked := [rows[i]["result"].get("question") for rows in (base, new)]) and asked[0] != asked[1]]
    if reworded:
        raise CannotJudge(f"{len(reworded)} questions are worded differently in the two runs, e.g. {reworded[0]}")
    split = changed_questions(base, new)
    score = split["changed"] + split["not_in_new"]
    print(f"Same recalled text: {len(split['same'])} of {len(base)}")
    print(f"Changed: {len(split['changed'])}; not in the new run: {len(split['not_in_new'])}")
    if args.ids_out:
        args.ids_out.write_text("".join(f"{i}\n" for i in score), encoding="utf-8")
    if args.reuse_into:
        _reuse(source, [base[i] for i in split["same"]], args.reuse_into)
    return 0


def _reuse(source: Path, rows: list[dict], out: Path) -> None:
    """Start a new checkpoint from the old answers, so a resumed paid run scores only the other questions."""
    def scored(row: dict) -> bool:
        result = row.get("result") or {}
        return "response_text" in result and result.get("correct") is not None

    if not all(map(scored, rows)):
        raise CannotJudge(f"{source} holds recalled text without scored answers; nothing to reuse")
    baseline = {r["task_id"]: r for r in _read_rows(source) if r.get("arm") == BASELINE_ARM and scored(r)}
    if rows and rows[0]["arm"] != BASELINE_ARM:
        rows = [*rows, *baseline.values()]
    out.mkdir(parents=True, exist_ok=True)
    target = out / source.name
    try:
        with target.open("x", encoding="utf-8") as f:
            f.writelines(json.dumps({**r, "reused_from": source.resolve().parent.name}, ensure_ascii=False) + "\n" for r in rows)
    except FileExistsError as exc:
        raise CannotJudge(f"{target} already exists; use a new directory") from exc
    print(f"Wrote {len(rows)} old answers to {target}")


def _print_report(report: dict[str, Any]) -> None:
    full, chars = report["fully_covered"], report["mean_recalled_chars"]
    print(f"Questions compared: {report['questions']}")
    print(f"All evidence covered: base {full['base']}, new {full['new']}")
    print(f"Mean recalled characters: base {chars['base']}, new {chars['new']}")
    for cut, row in report["cuts"].items():
        note = "" if float(cut) == CUT else "  (sensitivity only)"
        print(f"  cut {cut}: lost {row['lost']}, gained {row['gained']}, p={row['p']:.3f}{note}")
    for kind, row in report["by_type"].items():
        print(f"  {kind}: {row['questions']} questions, lost {row['lost']}, gained {row['gained']}")
    if report["lost_ids"]:
        print("Lost coverage: " + ", ".join(report["lost_ids"]))
    print("ALARM: recall lost labelled evidence; check recall before paying to score" if report["alarm"]
          else "No alarm: this does not show the change is safe or better")


def _compare(args: argparse.Namespace, read: Callable[[list[dict]], list[Question]]) -> int:
    runs = [{i: row["result"] for i, row in load_run(p, args.arm)[1].items()} for p in (args.base, args.new)]
    report = compare_runs(*runs, _load_questions(args.questions, read))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_report(report)
    return 1 if report["alarm"] else 0


def _capture(args: argparse.Namespace, read: Callable[[list[dict]], list[Question]],
             client_factory: Callable[..., Any] | None) -> int:
    from .api import API_KEY
    from ..clients.menhir_client import HttpMenhirClient
    from .targets import assert_not_production

    try:
        assert_not_production(args.menhir_url)
    except SystemExit as exc:  # its exit code would be 1, which means an alarm here
        raise CannotJudge(str(exc)) from exc
    try:
        args.namespace_template.format(question_id="q")
    except (IndexError, KeyError, ValueError) as exc:
        raise CannotJudge(f"bad --namespace-template {args.namespace_template!r}: {exc!r}") from exc
    questions = _load_questions(args.questions, read)
    settings = {
        "menhir_url": args.menhir_url, "recall_limit": args.recall_limit,
        "namespace_template": args.namespace_template, "source_memories": args.source_memories,
        "counted_authority_only": args.counted_authority_only,
        "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
    }
    path = args.out / CAPTURE_NAME
    rows = _read_rows(path) if path.is_file() else []
    if rows and rows[0].get("settings") != settings:
        raise CannotJudge(f"{path} was captured with other settings; use a new --out directory")
    done = {row["task_id"] for row in rows[1:]}
    args.out.mkdir(parents=True, exist_ok=True)
    # Rewriting the rows that parsed drops a torn final line before anything is appended to it.
    partial = path.with_suffix(".tmp")
    partial.write_text("".join(json.dumps(r) + "\n" for r in rows or [{"settings": settings}]), encoding="utf-8")
    partial.replace(path)

    todo = [q for q in questions[:args.limit] if q.id not in done]
    print(f"Capturing {len(todo)} questions ({len(done)} already recorded)")
    client = (client_factory or HttpMenhirClient)(
        args.menhir_url, source_memories=args.source_memories,
        api_key=os.getenv("MENHIR_AGENT_KEY") or os.getenv("MENHIR_API_KEY") or API_KEY,
        counted_authority_only=args.counted_authority_only)
    with path.open("a", encoding="utf-8") as out:
        for number, question in enumerate(todo, 1):
            task_id = question.id
            namespace = question.namespace or args.namespace_template.format(question_id=task_id)
            try:
                snippets = client.recall(namespace, question.question, limit=args.recall_limit)
            except Exception as exc:
                raise CannotJudge(f"recall failed on {task_id} after {number - 1} new rows: {exc}") from exc
            # Joined exactly as the paid harness does for this arm, so the two can be compared.
            result = {"task_id": task_id, "question": question.question, "recalled": "\n".join(snippets)}
            out.write(json.dumps({"arm": DEFAULT_ARM, "task_id": task_id, "result": result}) + "\n")
            out.flush()
            if number % 25 == 0 or number == len(todo):
                print(f"  {number}/{len(todo)}", flush=True)
    print(f"Saved {path}")
    recalled = [row["result"]["recalled"] for row in _read_rows(path)[1:]]
    empty = sum(not text.strip() for text in recalled)
    if recalled and empty == len(recalled):
        raise CannotJudge("every recall was empty; check the graph and the namespaces")
    if empty:
        print(f"Empty recall on {empty} of {len(recalled)} questions")
    return 0


def _parser(namespace_template: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Free checks on recalled text, before paid scoring.")
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare", help="compare a new run's recalled text with a base run's")
    compare.add_argument("base", type=Path, help="checkpoint or capture file, or a directory holding one")
    compare.add_argument("new", type=Path)
    compare.add_argument("--questions", "--fixture", type=Path, required=True, help="questions with labelled evidence")
    compare.add_argument("--arm", default=DEFAULT_ARM)
    compare.add_argument("--json", type=Path, help="also write the numbers here")
    changed = commands.add_parser(
        "changed", help="list questions whose recalled text differs",
        description="Reuse old answers only when the answer model, prompt and judge stay the same.")
    changed.add_argument("base", type=Path, help="the scored run")
    changed.add_argument("new", type=Path, help="a capture of the new recall")
    changed.add_argument("--arm", default=DEFAULT_ARM)
    changed.add_argument("--ids-out", type=Path, help="write the ids that need scoring here, one per line")
    changed.add_argument("--reuse-into", type=Path,
                         help="start a checkpoint in this directory from the old answers with unchanged recall")
    capture = commands.add_parser(
        "capture", help="save recalled text from a built graph, without answers",
        description="Menhir may make query-embedding calls. No answer or judge model is called.")
    capture.add_argument("--menhir-url", required=True, help="a throwaway Menhir serving the built graph")
    capture.add_argument("--questions", "--fixture", type=Path, required=True)
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--limit", type=int, help="use only the first N questions")
    capture.add_argument("--recall-limit", type=int, default=20)
    capture.add_argument("--namespace-template", default=namespace_template,
                         help="used when a question names no namespace (default: %(default)s)")
    capture.add_argument("--source-memories", action=argparse.BooleanOptionalAction, default=True,
                         help="on by default, as in the paid harness")
    capture.add_argument("--counted-authority-only", action="store_true")
    return parser


def main(argv: list[str] | None = None, *, read: Callable[[list[dict]], list[Question]] = read_questions,
         namespace_template: str = "{question_id}", client_factory: Callable[..., Any] | None = None) -> int:
    """``read`` turns a dataset's own rows into questions, so an adapter needs nothing else."""
    args = _parser(namespace_template).parse_args(argv)
    try:
        if args.command == "changed":
            return _changed(args)
        return _compare(args, read) if args.command == "compare" else _capture(args, read, client_factory)
    except (CannotJudge, OSError, ValueError) as exc:  # a traceback would exit 1, which means an alarm
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
