"""On-disk run directory with append-only, resumable stage files."""

from __future__ import annotations

import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

import yaml

STAGE_NAMES = ("search", "answers", "judged")

_PKG_ROOT = Path(__file__).resolve().parents[1]


def benchmark_results_root(area: str, benchmark: str, *, root: Path = Path("results"),
                           check_package: bool = True) -> Path:
    """`root/<area>/<benchmark>`, refusing a pair that is not a real benchmark.

    A benchmark is a package `archolith_bench/<area>/<benchmark>/` or, in the flat
    `context_proxy` area, a module `archolith_bench/<area>/<benchmark>.py`. The check keeps
    the results layout from drifting away from the code layout.
    """
    if check_package and not (
        (_PKG_ROOT / area / benchmark / "__init__.py").is_file()
        or (_PKG_ROOT / area / f"{benchmark}.py").is_file()
    ):
        raise ValueError(f"not a benchmark package: archolith_bench/{area}/{benchmark}")
    return Path(root) / area / benchmark


def latest_run_dir(parent: Path) -> Path | None:
    """The newest run dir under `parent` (run ids start with a UTC timestamp), or None."""
    if not Path(parent).is_dir():
        return None
    runs = [p for p in Path(parent).iterdir() if p.is_dir()]
    return max(runs, key=lambda p: p.name) if runs else None


def new_run_dir(area: str, benchmark: str, *, root: Path = Path("results"),
                check_package: bool = True, subdir: str | None = None) -> Path:
    """Create a fresh `root/<area>/<benchmark>[/<subdir>]/<UTC time>-<6 hex>/` (layout rule 6).

    The directory is created with exist_ok=False, so a default run can never write into
    an earlier run's directory.
    """
    parent = benchmark_results_root(area, benchmark, root=root, check_package=check_package)
    if subdir:
        parent = parent / subdir
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for _ in range(8):
        path = parent / f"{stamp}-{secrets.token_hex(3)}"
        try:
            path.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return path
    raise FileExistsError(f"could not create a fresh run dir under {parent}")


class RunConfigMismatch(RuntimeError):
    """The run directory already holds a different resolved config."""


class StageFile:
    """One JSONL stage file; a truncated trailing line is ignored."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        out: list[dict] = []
        text = self.path.read_text(encoding="utf-8")
        for line in text.split("\n"):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def done_ids(self) -> set[str]:
        return {str(r["item_id"]) for r in self.records() if "item_id" in r}

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_nl = False
        if self.path.exists() and self.path.stat().st_size:
            with open(self.path, "rb") as f:
                f.seek(-1, os.SEEK_END)
                needs_nl = f.read(1) != b"\n"
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            if needs_nl:
                f.write("\n")
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


class RunDir:
    """`root/run_id` with a resolved config and stage files."""

    def __init__(self, root: Path, run_id: str) -> None:
        self.root = Path(root)
        self.run_id = run_id
        self.path = self.root / run_id

    def write_config(self, resolved: dict) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        target = self.path / "config.resolved.yaml"
        content = yaml.safe_dump(resolved, sort_keys=True)
        if target.exists():
            if target.read_text(encoding="utf-8") != content:
                raise RunConfigMismatch(f"{target} differs from the config being run")
            return
        target.write_text(content, encoding="utf-8")

    def stage(self, name: str) -> StageFile:
        if name not in STAGE_NAMES:
            raise ValueError(f"unknown stage: {name}")
        return StageFile(self.path / f"{name}.jsonl")

    def write_report(self, report: dict) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        lines = [f"# {self.run_id}", "", f"n: {report.get('n')}", f"accuracy: {report.get('accuracy')}"]
        if report.get("unofficial"):
            u = report["unofficial"]
            lines.append(f"unofficial (substance) judge: n={u['n']} accuracy={u['accuracy']}")
        lines.append("")
        for qtype, row in sorted((report.get("per_type") or {}).items()):
            lines.append(f"- {qtype}: n={row['n']} accuracy={row['accuracy']}")
        (self.path / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _main(argv: list[str] | None = None) -> int:
    """Create a fresh run dir and print its path (for shell scripts)."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m archolith_bench.core.rundir",
                                 description="Create a fresh results run dir and print its path.")
    ap.add_argument("area")
    ap.add_argument("benchmark")
    ap.add_argument("--subdir", default=None)
    ap.add_argument("--root", default="results")
    ap.add_argument("--no-check-package", action="store_true")
    args = ap.parse_args(argv)
    path = new_run_dir(args.area, args.benchmark, root=Path(args.root),
                       check_package=not args.no_check_package, subdir=args.subdir)
    print(path.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
