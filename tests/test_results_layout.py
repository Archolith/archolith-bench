"""Results layout rule 6: default outputs go to a fresh results/<area>/<benchmark>/<run_id>/."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from archolith_bench import cli
from archolith_bench.core.rundir import new_run_dir


def test_new_run_dir_is_fresh_and_under_area_and_benchmark(tmp_path: Path) -> None:
    first = new_run_dir("retrieval", "oracle", root=tmp_path)
    second = new_run_dir("retrieval", "oracle", root=tmp_path)
    assert first != second
    for path in (first, second):
        assert path.is_dir() and not any(path.iterdir())
        assert path.parent == tmp_path / "retrieval" / "oracle"


def test_new_run_dir_refuses_a_pair_that_is_not_a_benchmark_package(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a benchmark package"):
        new_run_dir("retrieval", "no_such_benchmark", root=tmp_path)
    assert not (tmp_path / "retrieval").exists()
    assert new_run_dir("smoke", "menhir", root=tmp_path, check_package=False).is_dir()


@pytest.mark.parametrize("command, area, bench, filename", [
    (["oracle"], "retrieval", "oracle", "oracle_run.json"),
    (["intent"], "retrieval", "intent", "intent_run.json"),
    (["l4-artifacts"], "artifacts", "l4", "l4_run.json"),
    (["bootstrap-hygiene", "--offline"], "artifacts", "bootstrap_hygiene", "menhir-bootstrap-hygiene.json"),
])
def test_ladder_default_out_never_overwrites(tmp_path: Path, monkeypatch, command, area, bench, filename) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        try:
            cli.main(["menhir", *command])
        except SystemExit as exc:  # bootstrap-hygiene exits 2 when its gate fails; the artifact is still written
            assert exc.code in (0, 2, None)
    runs = sorted((tmp_path / "results" / area / bench).iterdir())
    assert len(runs) == 2
    for run in runs:
        assert json.loads((run / filename).read_text(encoding="utf-8"))
    assert not list((tmp_path / "results").glob("*.json"))


def test_explicit_out_is_used_as_given(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "mine.json"
    cli.main(["menhir", "oracle", "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8"))
    assert not (tmp_path / "results").exists()
