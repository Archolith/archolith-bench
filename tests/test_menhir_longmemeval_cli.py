"""`archolith-bench menhir longmemeval` runs offline end to end (#111).

The ladder used to build the harness Namespace by hand, so options added to the
`harness` parser later (`--recall-limit`) were missing, and its hard-coded proxy
arms were rejected by the memory adapter. It now starts from the harness parser's
defaults.
"""

from __future__ import annotations

import json
from pathlib import Path

from archolith_bench import cli

REPO = Path(__file__).resolve().parents[1]


def test_menhir_longmemeval_runs_offline_with_the_memory_arms(tmp_path: Path) -> None:
    out = tmp_path / "lme.json"
    cli.main([
        "menhir", "longmemeval",
        "--offline-fixture", str(REPO / "fixtures" / "longmemeval_sample.json"),
        "--format", "json", "--out", str(out), "--output-dir", str(tmp_path),
    ])
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert list(payload["arms"]) == ["no_memory", "menhir_recall"]
    assert all(arm["n"] == 3 for arm in payload["arms"].values())
