"""`archolith-bench menhir longmemeval` is live-only: it requires --menhir-url (#111).

The ladder builds the harness Namespace from the harness parser's defaults so options added to
`harness` later (`--recall-limit`) are never missing. There is no offline mode: a benchmark runs
the real product, so without a Menhir URL the command refuses to run.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from archolith_bench import cli


def test_menhir_longmemeval_requires_menhir_url(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit) as exc:
        cli.main(["menhir", "longmemeval", "--format", "json", "--output-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert "--menhir-url" in capsys.readouterr().err


def test_menhir_longmemeval_has_no_offline_fixture_flag(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit) as exc:
        cli.main([
            "menhir", "longmemeval", "--menhir-url", "http://localhost:8099",
            "--offline-fixture", "x.json", "--output-dir", str(tmp_path),
        ])
    assert exc.value.code == 2
