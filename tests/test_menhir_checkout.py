"""menhir_checkout helpers; moved verbatim from test_deterministic_scalar_shadow.py (#57)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from archolith_bench.menhir_checkout import CaptureError, _validate_menhir_import_identity


def _menhir_root() -> Path:
    candidates = []
    if os.environ.get("MENHIR_ROOT"):
        candidates.append(Path(os.environ["MENHIR_ROOT"]))
    candidates.extend((Path.cwd() / "menhir", Path.cwd().parent / "menhir"))
    for candidate in candidates:
        # The deterministic extractor was removed from Menhir main on 2026-10-27.
        if (candidate / "src" / "menhir" / "services" / "deterministic_scalar_extractor.py").is_file():
            return candidate.resolve()
    pytest.skip("set MENHIR_ROOT to a Menhir checkout of archive/bucket1-features-2026-10-27")


def test_menhir_import_identity_rejects_module_outside_selected_root(tmp_path):
    outside = tmp_path / "other-menhir" / "src" / "menhir" / "services" / "typed_scalar_rules.py"
    outside.parent.mkdir(parents=True)
    outside.write_text("", encoding="utf-8")
    module = SimpleNamespace(__name__="menhir.services.typed_scalar_rules", __file__=str(outside))

    with pytest.raises(CaptureError, match="Menhir import identity mismatch.*selected root.*imported from"):
        _validate_menhir_import_identity(_menhir_root(), (module,))
