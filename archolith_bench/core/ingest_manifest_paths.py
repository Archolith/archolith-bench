"""Where a script's ingestion manifest goes (see ``core/ingest_manifest.py``)."""

from __future__ import annotations

from pathlib import Path

from archolith_bench.core.rundir import new_run_dir

REPO_ROOT = Path(__file__).resolve().parents[2]


def manifest_path_for(
    out: Path | str | None,
    explicit: Path | str | None = None,
    *,
    area: str,
    benchmark: str,
) -> Path:
    """The manifest path for a script run.

    An explicit ``--ingest-manifest`` wins; else next to the ``--out`` file as
    ``<out stem>.ingestion-manifest.json``; else ``ingestion-manifest.json`` in a fresh run dir
    under ``<repo>/results/<area>/<benchmark>``.
    """
    if explicit:
        return Path(explicit)
    if out:
        out = Path(out)
        return out.with_name(f"{out.stem}.ingestion-manifest.json")
    run_dir = new_run_dir(area, benchmark, root=REPO_ROOT / "results", check_package=False)
    return run_dir / "ingestion-manifest.json"
