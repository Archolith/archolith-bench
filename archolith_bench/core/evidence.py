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
    commit = current_commit(root)
    if commit == "unknown":
        return {"commit": "unknown", "dirty": None, "root": str(root)}
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(root), text=True, capture_output=True, check=False
        )
    except OSError:
        return {"commit": commit, "dirty": None, "root": str(root)}
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return {"commit": commit, "dirty": dirty, "root": str(root)}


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
    commit = "unknown"
    dirty: bool | None = None
    try:
        # Required because git walks up: a non-git export inside another repo would otherwise
        # report that repo's commit as Menhir's (test_served_provenance non-git-inside-repo case).
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], cwd=str(root), text=True, capture_output=True, check=False
        )
        own_repo = top.returncode == 0 and Path(top.stdout.strip()).resolve() == root.resolve()
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True, capture_output=True, check=False
        )
        if own_repo and head.returncode == 0 and head.stdout.strip():
            commit = head.stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain"], cwd=str(root), text=True, capture_output=True, check=False
            )
            dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    except OSError:
        pass
    return {"commit": commit, "dirty": dirty, "root": str(root), "url": menhir_url, "source": source}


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
