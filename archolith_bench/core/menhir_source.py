"""Find the Menhir source the in-process benchmarks import.

Benchmarks run Menhir's real code, never a bench copy. Resolution order:

1. ``menhir`` already importable (installed, or on ``PYTHONPATH``, as in CI): use it as is.
2. ``$MENHIR_ROOT/src`` when ``MENHIR_ROOT`` is set.
3. The sibling checkout ``../menhir/src``.

Which tree actually ran is recorded by ``core.evidence.menhir_code_provenance``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[2]
SIBLING_MENHIR_SRC = BENCH_ROOT.parent / "menhir" / "src"


def resolve_menhir_src() -> Path:
    """``$MENHIR_ROOT/src`` if set, else the sibling ``../menhir/src``."""
    root = os.environ.get("MENHIR_ROOT")
    if root:
        return Path(root).expanduser().resolve() / "src"
    return SIBLING_MENHIR_SRC


def ensure_menhir_importable() -> None:
    """Make ``import menhir`` work, or raise ``ModuleNotFoundError`` naming where it looked."""
    if importlib.util.find_spec("menhir") is not None:
        return
    src = resolve_menhir_src()
    if not (src / "menhir").is_dir():
        raise ModuleNotFoundError(
            f"menhir is not importable and no Menhir source was found at {src}. "
            "Install Menhir, put its src on PYTHONPATH, or set MENHIR_ROOT to the checkout root."
        )
    sys.path.insert(0, str(src))
