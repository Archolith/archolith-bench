"""core.serve: the guarded Menhir launcher, exercised with a fake menhir (no real Menhir)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from archolith_bench.core import serve as core_serve
from archolith_bench.core.serve import Launch, ServeError, served_menhir, stop_tree
from archolith_bench.core.targets import ProdBoltRefused, TargetRefused

FAKE = """\
import http.server, json, os
port = int(os.environ["MENHIR_API_PORT"])
out = os.environ.get("FAKE_OUT")
if out:
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"env": dict(os.environ), "pid": os.getpid()}, fh)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/api/health" else 404)
        self.end_headers()
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launch(tmp_path: Path, body: str = FAKE) -> Launch:
    script = tmp_path / "fake_menhir.py"
    script.write_text(body, encoding="utf-8")
    return Launch.binary(sys.executable, cwd=tmp_path, args=(str(script),))


def _env(**extra: str) -> dict[str, str]:
    return {**os.environ, **extra}


def _no_popen(*a, **k):
    raise AssertionError("Popen must not be called")


def test_serves_yields_working_url_and_stops(tmp_path: Path, monkeypatch):
    port = _free_port()
    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", str(port))
    with served_menhir(_launch(tmp_path), port=port, env=_env(), health_s=30) as served:
        assert served.url == f"http://127.0.0.1:{port}"
        assert core_serve.http_ok(f"{served.url}/api/health")
        assert served.proc.poll() is None
    assert served.proc.poll() is not None
    assert not core_serve.http_ok(f"http://127.0.0.1:{port}/api/health")


def test_unlisted_port_refused_before_popen(tmp_path: Path, monkeypatch):
    port = _free_port()
    monkeypatch.delenv("ARCHOLITH_BENCH_ALLOW_PORTS", raising=False)
    monkeypatch.setattr(core_serve.subprocess, "Popen", _no_popen)
    with pytest.raises(TargetRefused):
        with served_menhir(_launch(tmp_path), port=port, env=_env(), health_s=1):
            pass


def test_reserved_port_and_prod_bolt_refused_even_when_allow_listed(tmp_path: Path, monkeypatch):
    port = _free_port()
    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", f"8090,7687,{port}")
    monkeypatch.setattr(core_serve.subprocess, "Popen", _no_popen)
    with pytest.raises(TargetRefused):
        with served_menhir(_launch(tmp_path), port=8090, env=_env(), health_s=1):
            pass
    with pytest.raises(ProdBoltRefused):
        with served_menhir(_launch(tmp_path), port=port, env=_env(), health_s=1,
                           bolt_uri="bolt://localhost:7687"):
            pass


def test_child_gets_empty_env_file_that_is_removed_after(tmp_path: Path, monkeypatch):
    port = _free_port()
    out = tmp_path / "child-env.json"
    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", str(port))
    env = _env(FAKE_OUT=str(out), ENV_FILE="caller-value", MENHIR_API_PORT="1", MENHIR_API_HOST="0.0.0.0")
    with served_menhir(_launch(tmp_path), port=port, env=env, health_s=30):
        child = json.loads(out.read_text(encoding="utf-8"))["env"]
        env_file = Path(child["ENV_FILE"])
        assert child["ENV_FILE"] != "caller-value"
        assert env_file.is_file() and env_file.stat().st_size == 0
        assert child["MENHIR_API_PORT"] == str(port)
        assert child["MENHIR_API_HOST"] == "127.0.0.1"
    assert not env_file.exists()


def test_log_dir_files_exist_and_handles_close(tmp_path: Path, monkeypatch):
    port = _free_port()
    logs = tmp_path / "logs"
    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", str(port))
    with served_menhir(_launch(tmp_path), port=port, env=_env(), health_s=30, log_dir=logs):
        assert (logs / "menhir-stdout.log").is_file()
        assert (logs / "menhir-stderr.log").is_file()
    for name in ("menhir-stdout.log", "menhir-stderr.log"):
        renamed = (logs / name).rename(logs / f"{name}.moved")  # fails on Windows if still open
        renamed.unlink()


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_child_has_own_process_group_and_stop_tree_spares_us(tmp_path: Path, monkeypatch):
    port = _free_port()
    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", str(port))
    with served_menhir(_launch(tmp_path), port=port, env=_env(), health_s=30) as served:
        assert os.getpgid(served.proc.pid) != os.getpgrp()
        stop_tree(served.proc)
        assert served.proc.poll() is not None
    os.kill(os.getpid(), 0)  # still alive


def test_child_that_exits_immediately_is_a_serve_error(tmp_path: Path, monkeypatch):
    port = _free_port()
    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", str(port))
    with pytest.raises(ServeError, match="exited early"):
        with served_menhir(_launch(tmp_path, "raise SystemExit(3)\n"), port=port, env=_env(), health_s=30):
            pass


def test_dead_bolt_is_a_serve_error(tmp_path: Path, monkeypatch):
    port, bolt = _free_port(), _free_port()
    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", f"{port},{bolt}")
    monkeypatch.setattr(core_serve.subprocess, "Popen", _no_popen)
    with pytest.raises(ServeError, match="no Neo4j"):
        with served_menhir(_launch(tmp_path), port=port, env=_env(), health_s=1,
                           bolt_uri=f"bolt://localhost:{bolt}"):
            pass


def test_wait_healthy_false_for_exited_process():
    class Exited:
        def poll(self) -> int:
            return 1

    assert not core_serve.wait_healthy(Exited(), 65534, 0.01)  # type: ignore[arg-type]


def test_subprocess_module_is_not_shadowed():
    assert core_serve.subprocess is subprocess


def test_missing_binary_is_a_serve_error_and_cleans_up(tmp_path: Path, monkeypatch):
    port = _free_port()
    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", str(port))
    missing = Launch.binary(tmp_path / "no-such-menhir.exe", cwd=tmp_path)
    with pytest.raises(ServeError, match="could not start"):
        with served_menhir(missing, port=port, env=_env(), health_s=1, log_dir=tmp_path / "logs"):
            pass
    for name in ("menhir-stdout.log", "menhir-stderr.log"):
        (tmp_path / "logs" / name).unlink()  # handles were closed
