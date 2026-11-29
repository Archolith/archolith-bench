"""Benchmarks run the real product code (ADDING-A-BENCHMARK.md, "Real code only").

Test doubles belong in tests/ (tests/doubles.py) and only test plumbing. A stub or
fake class inside the package could be reached by a run and reported as a result.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "archolith_bench"
DOUBLE_NAME = re.compile(r"(Stub|Fake|Mock|Dummy)", re.IGNORECASE)


def _double_classes() -> list[str]:
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and DOUBLE_NAME.search(node.name):
                found.append(f"{path.relative_to(PACKAGE.parent).as_posix()}:{node.lineno} {node.name}")
    return found


def test_no_test_double_classes_in_the_package():
    assert _double_classes() == [], "move test doubles to tests/doubles.py"


def test_the_scan_sees_a_double():
    tree = ast.parse("class StubMenhirClient:\n    pass\n")
    names = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    assert DOUBLE_NAME.search(names[0])
