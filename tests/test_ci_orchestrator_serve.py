"""The CI PR bench's menhir launch goes through core.serve and its allow-listed port."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

from archolith_bench.memory_qa.longmemeval.ci import orchestrator
from archolith_bench.core import serve as core_serve
from archolith_bench.core.targets import DEFAULT_ALLOWED_PORTS, assert_allowed_target


class _FakeProxy:
    base_url = "http://127.0.0.1:1"

    def __init__(self, **kwargs) -> None:  # noqa: ANN003
        self.kwargs = kwargs

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def is_killed(self) -> bool:
        return False

    def enforce_caps(self):  # noqa: ANN201
        return None


def _stub_world(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.delenv("ARCHOLITH_BENCH_ALLOW_PORTS", raising=False)
    monkeypatch.setattr(orchestrator, "BudgetProxy", _FakeProxy)
    monkeypatch.setattr(orchestrator, "load_baseline", lambda path: {})
    monkeypatch.setattr(orchestrator, "_is_port_available", lambda port: True)
    monkeypatch.setattr(core_serve.subprocess, "Popen",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not start menhir")))
    monkeypatch.setattr(orchestrator, "run_stratified_slice",
                        lambda **k: (_ for _ in ()).throw(AssertionError("must not run the slice")))


def _config(tmp_path: Path, **kwargs) -> orchestrator.OrchestratorConfig:
    repo_root = Path(__file__).parents[1]
    return orchestrator.OrchestratorConfig(
        pr_number=5, head_sha="abc", repo_root=str(repo_root), runs_dir=str(tmp_path),
        menhir_dir=str(tmp_path), menhir_python=sys.executable, **kwargs)


def test_default_menhir_port_is_18090_and_allow_listed() -> None:
    assert orchestrator.OrchestratorConfig(pr_number=1, head_sha="x").menhir_port == 18090
    assert 18090 in DEFAULT_ALLOWED_PORTS
    assert_allowed_target("http://127.0.0.1:18090", what="menhir serve port")


def test_default_port_reaches_core_serve(monkeypatch, tmp_path: Path) -> None:
    _stub_world(monkeypatch, tmp_path)
    seen: dict = {}

    @contextmanager
    def fake_served(launch, **kwargs):  # noqa: ANN001, ANN003
        seen.update(kwargs, launch=launch)
        raise core_serve.ServeError("stop here")
        yield  # pragma: no cover

    monkeypatch.setattr(orchestrator, "served_menhir", fake_served)
    result = orchestrator.run_bench_for_pr(_config(tmp_path))
    assert result.killed and result.kill_reason == "stop here"
    assert seen["port"] == 18090
    assert seen["launch"].argv[1:] == ("-m", "menhir", "serve")
    assert seen["bolt_uri"] == "bolt://localhost:7689"
    assert seen["log_dir"] == tmp_path / "5"


def test_port_8090_is_refused_before_starting_anything(monkeypatch, tmp_path: Path) -> None:
    _stub_world(monkeypatch, tmp_path)
    result = orchestrator.run_bench_for_pr(_config(tmp_path, menhir_port=8090))
    assert result.killed
    assert "8090" in (result.kill_reason or "")
    assert "real local Menhir" in (result.kill_reason or "")


def test_cli_default_port_is_18090(monkeypatch) -> None:
    from archolith_bench.memory_qa.longmemeval.ci import __main__ as ci_main

    seen: list[int] = []

    def fake_run(config):  # noqa: ANN001, ANN202
        seen.append(config.menhir_port)
        return orchestrator.OrchestratorResult(killed=True, kill_reason="x")

    monkeypatch.setattr(ci_main, "run_bench_for_pr", fake_run)
    monkeypatch.setattr(sys, "argv", ["archolith-bench-ci", "--pr", "1", "--head-sha", "x"])
    assert ci_main.main() == 1
    assert seen == [18090]
