"""A bad or taken --run-id fails before the benchmark runs, not after a (paid) run."""

from __future__ import annotations

from pathlib import Path

import pytest

from archolith_bench import cli

REPO = Path(__file__).resolve().parents[1]
LME = ["harness", "longbench-v2", "--offline-fixture", str(REPO / "fixtures" / "longbench_v2_sample.json")]


@pytest.fixture
def no_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("the benchmark ran before --run-id was checked")

    monkeypatch.setattr("archolith_bench.harness.run_ab", refuse)


@pytest.mark.parametrize("run_id", ["../escape", "a/b", ".hidden", ""])
def test_malformed_run_id_is_a_usage_error(tmp_path: Path, monkeypatch, no_run, capsys, run_id: str) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main([*LME, "--run-id", run_id])
    assert exc.value.code == 2
    assert "--run-id" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_taken_run_id_fails_before_the_run(tmp_path: Path, monkeypatch, no_run) -> None:  # noqa: ANN001
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results" / "external" / "longbench_v2" / "r1").mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        cli.main([*LME, "--run-id", "r1"])
    assert exc.value.code == 2
