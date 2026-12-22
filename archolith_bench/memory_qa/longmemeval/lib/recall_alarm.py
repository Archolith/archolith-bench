"""Free recall alarm: does recalled text still carry LongMemEval's labelled answer turns?

No answer or judge model is called. ``capture`` saves the recalled text of an already built graph;
``compare`` checks a new run against a base run. It can only warn that evidence was lost. Coverage gains
say nothing about answers: longer recall always covers more.

    python -m archolith_bench.memory_qa.longmemeval.lib.recall_alarm capture --menhir-url URL --fixture F --out DIR
    python -m archolith_bench.memory_qa.longmemeval.lib.recall_alarm compare BASE NEW --fixture F

Exit codes: 0 no alarm (or capture finished), 1 alarm, 2 cannot judge (or capture stopped).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from typing import Any

DEFAULT_ARM = "menhir_recall"
CAPTURE_NAME = "recall_capture.jsonl"
CUT = 0.6
SENSITIVITY_CUTS = (0.5, 0.6, 0.7)
ALPHA = 0.05

Item = tuple[str, set[str]]  # (minute stamp, content words)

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
_SESSION_DATE = re.compile(r"(\d{4})/(\d\d)/(\d\d) \(\w+\) (\d\d:\d\d)")


class CannotJudge(Exception):
    """The inputs do not support a verdict."""


def _content(text: str) -> set[str]:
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
    return words - _STOP


def parse_items(recalled: str) -> list[Item]:
    """Dated facts and source messages in one recalled text."""
    derived, _, sources = recalled.partition(_SOURCE_BLOCK)
    items = []
    for line in derived.splitlines():
        if fact := _FACT.match(line):
            items.append((fact[1], _content(re.sub(r"\| belief:.*$", "", fact[2]))))
    for chunk in re.split(r"\n(?=  - \d{4}-)", sources)[1:]:
        if message := _MESSAGE.match(chunk):
            items.append((message[1], _content(message[2])))
    return items


def loss_p_value(lost: int, gained: int) -> float:
    """One-sided sign test: chance of at least this many losses if losses and gains were equally likely."""
    n = lost + gained
    return sum(math.comb(n, k) for k in range(lost, n + 1)) / 2**n if n else 1.0


def _labelled_turns(question: dict, weight: Callable[[set[str]], float]) -> list[Item]:
    """(session minute, words of the key sentence) for every turn labelled as holding the answer."""
    wanted = _content(question["question"]) | _content(str(question["answer"]))
    turns = []
    for date, session in zip(question["haystack_dates"], question["haystack_sessions"], strict=True):
        for turn in session:
            if not turn.get("has_answer"):
                continue
            stamp = _SESSION_DATE.match(date)
            if not stamp:
                raise CannotJudge(f"{question['question_id']}: unreadable session date {date!r}")
            sentences = [_content(s) for s in re.split(r"(?<=[.!?])\s+|\n+", turn["content"])]
            turns.append((f"{stamp[1]}-{stamp[2]}-{stamp[3]}T{stamp[4]}",
                          max(sentences, key=lambda s: weight(s & wanted))))
    return turns


def compare_runs(base: dict[str, str], new: dict[str, str], fixture: list[dict]) -> dict[str, Any]:
    """Coverage of the labelled turns in two runs, each given as question id -> recalled text."""
    questions = {
        q["question_id"]: q for q in fixture
        if q["question_id"] in base and not q["question_id"].endswith("_abs")
        and any(t.get("has_answer") for s in q["haystack_sessions"] for t in s)
    }
    if not questions:
        raise CannotJudge("no question in the base run has a labelled answer turn in this fixture")
    missing = [i for i in questions if i not in new]
    if missing:
        raise CannotJudge(f"the new run lacks {len(missing)} of {len(questions)} questions, e.g. {missing[0]}")
    items = {name: {i: parse_items(run[i]) for i in questions} for name, run in (("base", base), ("new", new))}
    for name, parsed in items.items():
        readable = sum(bool(v) for v in parsed.values())
        if readable * 2 < len(questions):
            raise CannotJudge(f"only {readable} of {len(questions)} recalled texts in the {name} run have dated "
                              "facts or messages; the text format may have changed")

    # Rarity comes from the base run alone, so one pair of runs is always weighted the same way.
    frequency = Counter(w for parsed in items["base"].values() for _, words in parsed for w in words)
    total = sum(len(parsed) for parsed in items["base"].values())

    def weight(words: set[str]) -> float:
        # Sorted: set order varies between processes and would change the last digits of the sum.
        return sum(math.log(1 + total / (1 + frequency[w])) for w in sorted(words))

    held: dict[str, dict[str, list[float]]] = {"base": {}, "new": {}}
    for i, question in questions.items():
        turns = _labelled_turns(question, weight)
        for name in held:
            held[name][i] = [
                max((weight(key & words) / (weight(key) or 1.0) for t, words in items[name][i] if t == stamp),
                    default=0.0)
                for stamp, key in turns
            ]

    def covered(name: str, i: str, cut: float) -> float:
        return mean(share >= cut for share in held[name][i])

    cuts = {}
    for cut in SENSITIVITY_CUTS:
        change = {i: covered("new", i, cut) - covered("base", i, cut) for i in questions}
        lost = [i for i in questions if change[i] < 0]
        gained = [i for i in questions if change[i] > 0]
        cuts[cut] = {"lost": lost, "gained": gained, "p": loss_p_value(len(lost), len(gained))}
    main = cuts[CUT]
    kind = {i: str(q.get("question_type", "unknown")) for i, q in questions.items()}
    return {
        "questions": len(questions),
        "alarm": main["p"] < ALPHA,
        "fully_covered": {name: sum(covered(name, i, CUT) == 1 for i in questions) for name in held},
        "mean_recalled_chars": {name: round(mean(len(run[i]) for i in questions))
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


def load_recalled(source: Path, arm: str) -> dict[str, str]:
    """Question id -> recalled text, from a checkpoint or capture file, or a directory holding one."""
    if source.is_dir():
        found = sorted([*source.glob(".checkpoint_*.jsonl"), *source.glob(CAPTURE_NAME)])
        if len(found) != 1:
            names = ", ".join(p.name for p in found) or "none"
            raise CannotJudge(f"{source}: expected one checkpoint or {CAPTURE_NAME}, found: {names}")
        source = found[0]
    elif not source.is_file():
        raise CannotJudge(f"{source}: not found")
    recalled = {}
    for row in _read_rows(source):
        if row.get("arm") != arm:
            continue
        try:
            recalled[str(row["task_id"])] = str(row["result"]["recalled"])
        except (KeyError, TypeError) as exc:
            raise CannotJudge(f"{source}: a row for {arm} has no recalled text") from exc
    if not recalled:
        raise CannotJudge(f"{source}: no rows for arm {arm}")
    return recalled


def _load_fixture(path: Path) -> list[dict]:
    try:
        fixture = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CannotJudge(f"cannot read fixture {path}: {exc}") from exc
    if not isinstance(fixture, list):
        raise CannotJudge(f"fixture {path} is not a list of questions")
    return fixture


def _print_report(report: dict[str, Any]) -> None:
    full, chars = report["fully_covered"], report["mean_recalled_chars"]
    print(f"Questions compared: {report['questions']}")
    print(f"Every labelled turn covered: base {full['base']}, new {full['new']}")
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


def _compare(args: argparse.Namespace) -> int:
    report = compare_runs(load_recalled(args.base, args.arm), load_recalled(args.new, args.arm),
                          _load_fixture(args.fixture))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_report(report)
    return 1 if report["alarm"] else 0


def _capture(args: argparse.Namespace, client_factory: Callable[..., Any] | None) -> int:
    from ....cli import _resolve_menhir_bearer_key
    from ....clients.menhir_client import HttpMenhirClient
    from ....core.targets import assert_not_production

    assert_not_production(args.menhir_url)
    fixture = _load_fixture(args.fixture)
    settings = {
        "menhir_url": args.menhir_url, "recall_limit": args.recall_limit,
        "namespace_template": args.namespace_template, "source_memories": args.source_memories,
        "counted_authority_only": args.counted_authority_only,
        "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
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

    todo = [q for q in fixture[:args.limit] if not q["question_id"].endswith("_abs") and q["question_id"] not in done]
    print(f"Capturing {len(todo)} questions ({len(done)} already recorded)")
    client = (client_factory or HttpMenhirClient)(
        args.menhir_url, api_key=_resolve_menhir_bearer_key(), source_memories=args.source_memories,
        counted_authority_only=args.counted_authority_only)
    with path.open("a", encoding="utf-8") as out:
        for number, question in enumerate(todo, 1):
            task_id = question["question_id"]
            namespace = args.namespace_template.format(question_id=task_id)
            try:
                snippets = client.recall(namespace, question["question"], limit=args.recall_limit)
            except Exception as exc:
                raise CannotJudge(f"recall failed on {task_id} after {number - 1} new rows: {exc}") from exc
            # Joined exactly as the paid harness does for this arm, so the two can be compared.
            result = {"task_id": task_id, "question": question["question"], "recalled": "\n".join(snippets)}
            out.write(json.dumps({"arm": DEFAULT_ARM, "task_id": task_id, "result": result}) + "\n")
            out.flush()
            if number % 25 == 0 or number == len(todo):
                print(f"  {number}/{len(todo)}", flush=True)
    print(f"Saved {path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recall_alarm", description="Free check for lost evidence in recalled text.")
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare", help="compare a new run's recalled text with a base run's")
    compare.add_argument("base", type=Path, help="checkpoint or capture file, or a directory holding one")
    compare.add_argument("new", type=Path)
    compare.add_argument("--fixture", type=Path, required=True, help="LongMemEval JSON with has_answer labels")
    compare.add_argument("--arm", default=DEFAULT_ARM)
    compare.add_argument("--json", type=Path, help="also write the numbers here")
    capture = commands.add_parser(
        "capture", help="save recalled text from a built graph, without answers",
        description="Menhir may make query-embedding calls. No answer or judge model is called.")
    capture.add_argument("--menhir-url", required=True, help="a throwaway Menhir serving the built graph")
    capture.add_argument("--fixture", type=Path, required=True)
    capture.add_argument("--out", type=Path, required=True)
    capture.add_argument("--limit", type=int, help="use only the first N fixture items")
    capture.add_argument("--recall-limit", type=int, default=20)
    capture.add_argument("--namespace-template", default="lme-{question_id}")
    capture.add_argument("--source-memories", action="store_true")
    capture.add_argument("--counted-authority-only", action="store_true")
    return parser


def main(argv: list[str] | None = None, *, client_factory: Callable[..., Any] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _compare(args) if args.command == "compare" else _capture(args, client_factory)
    except CannotJudge as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
