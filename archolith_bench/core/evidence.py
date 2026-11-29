"""Shared evidence publisher for benchmark artifacts."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class EvidenceRecord:
    title: str
    command: str
    commit: str
    product: str
    ability: str
    fixture_or_live_source: str
    model_provider: str
    environment_caveats: list[str]
    public_copy_allowed: bool
    metric_rows: list[dict[str, Any]]
    artifact: dict[str, Any] = field(default_factory=dict)
    menhir_commit: str = ""
    generated_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def current_commit(cwd: Path | None = None) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def checkout_state(
    root: Path | str, *, include_untracked: bool = True, short: bool = False, safe_directory: bool = False
) -> dict[str, Any]:
    """``{commit, dirty}`` for the git checkout whose top level is ``root``.

    ``commit`` is ``"unknown"`` and ``dirty`` is ``None`` unless ``root`` is its own repository's
    top level. Required because git walks up: a non-git export inside another repo would otherwise
    report that repo's commit (test_served_provenance nested-export cases). ``include_untracked``
    False ignores untracked files for ``dirty``; ``short`` gives ``--short`` shas; ``safe_directory``
    trusts ``root`` for this call (a checkout owned by another user, e.g. a container mount).
    """
    root = Path(root)
    trust = ["-c", f"safe.directory={root.resolve()}"] if safe_directory else []

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *trust, *args], cwd=str(root), text=True, capture_output=True, check=False)

    unknown: dict[str, Any] = {"commit": "unknown", "dirty": None}
    try:
        top = git("rev-parse", "--show-toplevel")
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != root.resolve():
            return unknown
        head = git("rev-parse", *(["--short"] if short else []), "HEAD")
        if head.returncode != 0 or not head.stdout.strip():
            return unknown
        status = git("status", "--porcelain", *([] if include_untracked else ["--untracked-files=no"]))
    except OSError:
        return unknown
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return {"commit": head.stdout.strip(), "dirty": dirty}


def menhir_code_provenance() -> dict[str, Any]:
    """Which Menhir code ran: the imported ``menhir`` package's checkout HEAD plus a dirty flag.

    Resolves ``menhir.__file__`` up to the enclosing git checkout. ``commit`` is ``"unknown"`` when
    that tree is not a git checkout (e.g. the CI archive) or Menhir is not importable;
    ``dirty`` is then ``None``.
    """
    try:
        import menhir
    except ImportError:
        return {"commit": "unknown", "dirty": None, "root": None}
    package_file = getattr(menhir, "__file__", None)
    if not package_file:
        return {"commit": "unknown", "dirty": None, "root": None}
    start = Path(package_file).resolve().parent
    root = next((p for p in (start, *start.parents) if (p / ".git").exists()), None)
    # Required because the nearest .git may belong to an unrelated repo holding a Menhir export
    # (e.g. bench/.tmp/menhir-pin/src/menhir); only Menhir's own <root>/src/menhir layout counts.
    if root is not None and start not in (root / "src" / "menhir", root / "menhir"):
        root = None
    if root is None:
        return {"commit": "unknown", "dirty": None, "root": None}
    state = checkout_state(root, short=True)
    return {**state, "root": str(root)}


def served_menhir_provenance(
    *,
    menhir_url: str | None,
    menhir_root: Path | None = None,
    launched_from_root: bool = False,
) -> dict[str, Any]:
    """Which Menhir code a SERVED Menhir claims to run, with an honest ``source`` label.

    ``checkout``: bench launched the serve from ``menhir_root`` (caller says so).
    ``asserted-root``: a root was given for a URL bench did not launch; the server is NOT verified
    against it. ``unknown``: no root, so ``commit`` is ``"unknown"`` and ``dirty`` is ``None``.
    ``commit`` is the full sha (``git rev-parse HEAD``).
    """
    if menhir_root is None:
        return {"commit": "unknown", "dirty": None, "root": None, "url": menhir_url, "source": "unknown"}
    root = Path(menhir_root)
    source = "checkout" if launched_from_root else "asserted-root"
    return {**checkout_state(root), "root": str(root), "url": menhir_url, "source": source}


def served_menhir_commit_label(prov: dict[str, Any]) -> str:
    """``<sha>[+dirty][ (asserted)]`` or ``unknown`` for a ``served_menhir_provenance`` dict."""
    if prov.get("commit") in (None, "unknown"):
        return "unknown"
    label = prov["commit"] + ("+dirty" if prov.get("dirty") else "")
    if prov.get("source") == "asserted-root":
        label += " (asserted)"
    return label


def menhir_commit_label() -> str:
    """``<sha>``, ``<sha>+dirty``, or ``unknown`` for the Menhir code that ran."""
    prov = menhir_code_provenance()
    if prov["commit"] == "unknown":
        return "unknown"
    return prov["commit"] + ("+dirty" if prov["dirty"] else "")


def publish_evidence(record: EvidenceRecord, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(asdict(record), indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        path.write_text(render_evidence_markdown(record), encoding="utf-8")
    return path


def render_evidence_markdown(record: EvidenceRecord) -> str:
    lines = [
        f"# {record.title}",
        "",
        "## Metadata",
        "",
        f"- Command: `{record.command}`",
        f"- Commit: `{record.commit}`",
        f"- Menhir commit: `{record.menhir_commit or 'n/a'}`",
        f"- Product: `{record.product}`",
        f"- Ability: `{record.ability}`",
        f"- Fixture/live source: `{record.fixture_or_live_source}`",
        f"- Model/provider: `{record.model_provider}`",
        f"- Public copy allowed: `{str(record.public_copy_allowed).lower()}`",
        f"- Generated at: `{record.generated_at}`",
        "",
    ]
    if record.environment_caveats:
        lines.extend(["## Environment Caveats", ""])
        lines.extend(f"- {c}" for c in record.environment_caveats)
        lines.append("")

    if record.metric_rows:
        keys = list(record.metric_rows[0].keys())
        lines.extend(["## Metrics", ""])
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "|".join("---" for _ in keys) + "|")
        for row in record.metric_rows:
            lines.append("| " + " | ".join(_fmt(row.get(k)) for k in keys) + " |")
        lines.append("")

    lines.extend([
        "## Artifact",
        "",
        "```json",
        json.dumps(record.artifact, indent=2, ensure_ascii=False, sort_keys=True),
        "```",
        "",
    ])
    return "\n".join(lines)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return ""
    return str(value).replace("|", "\\|")


def _main(argv: list[str] | None = None) -> int:
    """``python -m archolith_bench.core.evidence checkout-state <root> [--tracked-only]``.

    Prints ``<commit> <true|false|null>`` for shell drivers (``null``: dirty state unknown).
    """
    import argparse

    parser = argparse.ArgumentParser(prog="python -m archolith_bench.core.evidence")
    sub = parser.add_subparsers(dest="command", required=True)
    state_p = sub.add_parser("checkout-state", help="commit and dirty flag of a git checkout's top level")
    state_p.add_argument("root", type=Path)
    state_p.add_argument("--tracked-only", action="store_true", help="ignore untracked files for dirty")
    args = parser.parse_args(argv)
    state = checkout_state(args.root, include_untracked=not args.tracked_only)
    print(state["commit"], json.dumps(state["dirty"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
