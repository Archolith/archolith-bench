"""Registry of recall and memory experiments: what was tried, what it showed, what is open.

``experiments/registry.csv`` is the source. The tables in ``experiments/README.md`` are
generated from it.

    python -m archolith_bench.core.experiment_registry render         # CSV -> README tables
    python -m archolith_bench.core.experiment_registry check          # rows valid, tables current
    python -m archolith_bench.core.experiment_registry find <words>   # rows holding every word
"""

from __future__ import annotations

import argparse
import csv
import re
from datetime import date
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "experiments" / "registry.csv"
README_PATH = ROOT / "experiments" / "README.md"

BEGIN_MARKER = "<!-- BEGIN GENERATED REGISTRY -- edit registry.csv, then render -->"
END_MARKER = "<!-- END GENERATED REGISTRY -->"

FIELDS = (
    "id",
    "date",
    "area",
    "idea",
    "data",
    "result",
    "outcome",
    "state",
    "lesson",
    "next",
    "cost_usd",
    "evidence",
)
REQUIRED = ("id", "date", "area", "idea", "result", "outcome", "state", "evidence")

AREAS = {
    "source-messages": "Choosing source messages",
    "entity-recall": "Finding and ranking entities",
    "answer-layout": "What the reader is given",
    "no-answer": "Telling that memory has no answer",
    "scalar-ingest": "Extracting values at write time",
    "conflict-detection": "Spotting contradictions",
    "measurement": "How we measure",
}
OUTCOMES = {
    "win": "better on answers or on the measure it targeted",
    "no-gain": "level, inside noise",
    "loss": "worse, or failed its own test",
    "unclear": "too small or confounded to say",
    "invalid": "the mechanism did not run, or the setup was wrong",
    "offline-only": "promising without answer scoring; not a win yet",
    "diagnostic": "a measurement, not a change",
    "open": "not tried yet",
}
STATES = {
    "on": "in use",
    "off": "built, switched off by default",
    "removed": "built, then deleted",
    "not-built": "never in the product",
}

_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_DATE = re.compile(r"\d{4}-\d\d(-\d\d)?")
_COST = re.compile(r"\d+(\.\d+)?")


class RegistryError(RuntimeError):
    """The registry cannot be read or rendered."""


def read_rows(csv_path: Path = CSV_PATH) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise RegistryError(f"{csv_path}: columns must be {', '.join(FIELDS)}")
        rows = list(reader)
    for number, row in enumerate(rows, start=1):
        if None in row or None in row.values():
            raise RegistryError(f"{csv_path}: entry {number} has the wrong number of columns")
    return rows


def _is_date(text: str) -> bool:
    if not _DATE.fullmatch(text):
        return False
    try:
        date.fromisoformat(text if len(text) == 10 else f"{text}-01")
    except ValueError:
        return False
    return True


def problems(rows: list[dict[str, str]]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for row in rows:
        name = row["id"] or "(no id)"
        found += [f"{name}: {field} is empty" for field in REQUIRED if not row[field].strip()]
        if not _ID.fullmatch(row["id"]):
            found.append(f"{name}: id must be lowercase words joined by hyphens")
        if row["id"] in seen:
            found.append(f"{name}: id is used twice")
        seen.add(row["id"])
        if not _is_date(row["date"]):
            found.append(f"{name}: date must be YYYY-MM-DD or YYYY-MM")
        for field, allowed in (("area", AREAS), ("outcome", OUTCOMES), ("state", STATES)):
            if row[field] not in allowed:
                found.append(f"{name}: {field} must be one of {', '.join(allowed)}")
        if row["cost_usd"] and not _COST.fullmatch(row["cost_usd"]):
            found.append(f"{name}: cost_usd must be a plain number or empty")
        if row["outcome"] == "open" and not row["next"].strip():
            found.append(f"{name}: an open idea needs a first step in next")
        if any("\n" in value or "\r" in value for value in row.values()):
            found.append(f"{name}: a field holds a line break")
    return found


def _cell(text: str) -> str:
    return text.replace("|", "\\|").strip()


def _table(headings: tuple[str, ...], lines: list[tuple[str, ...]]) -> str:
    rows = [headings, ("---",) * len(headings), *lines]
    return "\n".join("| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows)


def render_tables(rows: list[dict[str, str]]) -> str:
    ordered = sorted(rows, key=lambda row: row["date"], reverse=True)
    parts = [
        "## Open ideas",
        _table(
            ("Idea", "What is known", "First step", "See"),
            [
                (f"`{row['id']}` {row['idea']}", row["result"], row["next"], row["evidence"])
                for area in AREAS
                for row in ordered
                if row["outcome"] == "open" and row["area"] == area
            ],
        ),
        "## Tried",
    ]
    for area, title in AREAS.items():
        tried = [row for row in ordered if row["area"] == area and row["outcome"] != "open"]
        if not tried:
            continue
        parts.append(f"### {title}")
        parts.append(
            _table(
                ("Experiment", "Date", "Data", "Result", "Outcome", "Lesson", "Try again only if"),
                [
                    (
                        f"`{row['id']}` {row['idea']}",
                        row["date"],
                        row["data"],
                        row["result"],
                        f"**{row['outcome']}**, {row['state']}",
                        row["lesson"],
                        row["next"],
                    )
                    for row in tried
                ],
            )
        )
    return "\n\n".join(parts)


def render_text(rows: list[dict[str, str]], text: str) -> str:
    """``text`` with the block between the markers replaced; all other prose is kept."""
    if text.count(BEGIN_MARKER) != 1 or text.count(END_MARKER) != 1:
        raise RegistryError("the README needs exactly one pair of registry markers")
    head, _, rest = text.partition(BEGIN_MARKER)
    if END_MARKER not in rest:
        raise RegistryError("the README's registry markers are out of order")
    tail = rest.partition(END_MARKER)[2]
    return f"{head}{BEGIN_MARKER}\n\n{render_tables(rows)}\n\n{END_MARKER}{tail}"


def find(rows: list[dict[str, str]], words: list[str]) -> list[dict[str, str]]:
    wanted = [word.lower() for word in words]
    return [row for row in rows if all(word in " ".join(row.values()).lower() for word in wanted)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    verbs = parser.add_subparsers(dest="verb", required=True)
    verbs.add_parser("render", help="write the README tables from the CSV")
    verbs.add_parser("check", help="validate the CSV and that the README is current")
    verbs.add_parser("find", help="print rows holding every word").add_argument("words", nargs="+")
    args = parser.parse_args(argv)

    try:
        rows = read_rows()
        if args.verb == "find":
            matches = find(rows, args.words)
            for row in matches:
                print(f"{row['id']} ({row['date']}, {row['outcome']}, {row['state']}): {row['idea']}")
                for field in ("data", "result", "lesson", "next", "evidence"):
                    if row[field]:
                        print(f"  {field}: {row[field]}")
            return 0 if matches else 1
        found = problems(rows)
        text = README_PATH.read_text(encoding="utf-8")
        rendered = render_text(rows, text) if not found else text
    except (RegistryError, csv.Error, OSError) as error:
        print(error, file=sys.stderr)
        return 2
    if args.verb == "check" and rendered != text:
        found.append("experiments/README.md is out of date: run render")
    if found:
        print("\n".join(found), file=sys.stderr)
        return 2
    if args.verb == "render":
        README_PATH.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"{len(rows)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
