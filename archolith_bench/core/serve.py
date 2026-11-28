"""Serve a Menhir for a benchmark run: one guarded, health-checked, tree-killing launcher.

Every caller (staged runs, the CI PR bench, sprint scripts) used to start Menhir its own way.
This is the shared path: the port and bolt target are checked against the allow-list before
anything starts, the child gets an empty ``ENV_FILE`` and its own process group, and it is
stopped as a tree on exit.
"""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit

from archolith_bench.core.opencode.process import _child_kwargs, _kill_tree
from archolith_bench.core.targets import assert_allowed_target, assert_not_prod


class ServeError(RuntimeError):
    pass


def http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:  # noqa: S310 - loopback health URL
            return 200 <= resp.status < 300
    except (OSError, ValueError):
        return False


def wait_http(url: str, tries: int, *, alive=lambda: True) -> bool:
    for _ in range(tries):
        if http_ok(url):
            return True
        if not alive():
            return False
        time.sleep(2)
    return http_ok(url)


def serve_bin(tree: Path, fallback: str | None) -> str:
    """The tree's own venv ``menhir`` when it has one (a branch may guard interpreter identity),
    else ``fallback``."""
    for name in ("menhir.exe", "menhir"):
        for sub in ("Scripts", "bin"):
            candidate = tree / ".venv" / sub / name
            if candidate.is_file():
                return str(candidate)
    if not fallback:
        raise ServeError(f"{tree} has no .venv menhir; pass --menhir-bin (or set MENHIR_MAIN_BIN)")
    return fallback


@dataclass(frozen=True)
class Launch:
    """What to run to start a Menhir serve, and from where."""

    argv: tuple[str, ...]
    cwd: Path

    @classmethod
    def tree(cls, tree: Path, *, port: int, fallback_bin: str | None) -> Launch:
        tree = Path(tree)
        return cls((serve_bin(tree, fallback_bin), "serve", "--port", str(port)), tree)

    @classmethod
    def binary(cls, path: str | Path, *, cwd: Path, args: tuple[str, ...] = ("serve",)) -> Launch:
        return cls((str(path), *args), Path(cwd))

    @classmethod
    def python_module(cls, python: str | Path, *, source_dir: Path) -> Launch:
        return cls((str(python), "-m", "menhir", "serve"), Path(source_dir))


def bench_env(
    *,
    port: int,
    bolt_uri: str,
    neo4j_password: str,
    log_dir: str | Path,
    telemetry_db: str | Path,
    benchmark_mode: bool = True,
) -> dict[str, str]:
    """The settings every served bench Menhir needs: own log dir and telemetry, loopback API,
    tracing off, every API key blank, and the Neo4j it reads."""
    return {
        "MENHIR_LOG_DIR": str(log_dir),
        "MENHIR_BENCHMARK_MODE": "1" if benchmark_mode else "0",
        "MENHIR_API_HOST": "127.0.0.1",
        "MENHIR_API_PORT": str(port),
        "MENHIR_MCP_TELEMETRY_DB": str(telemetry_db),
        "OTEL_SDK_DISABLED": "true",
        "LANGFUSE_TRACING_ENABLED": "false",
        "LANGFUSE_PUBLIC_KEY": "",
        "LANGFUSE_SECRET_KEY": "",
        "LANGFUSE_HOST": "",
        "MENHIR_OPERATOR_KEY": "",
        "MENHIR_AGENT_KEY": "",
        "MENHIR_READONLY_KEY": "",
        "MENHIR_API_KEY": "",
        "NEO4J_URI": bolt_uri,
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": neo4j_password,
        "NEO4J_DATABASE": "neo4j",
    }


@dataclass
class Served:
    url: str
    proc: subprocess.Popen


def _bolt_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=5):
            return True
    except OSError:
        return False


def stop_tree(proc: subprocess.Popen) -> None:
    """End *proc* and its whole tree, reap it.

    ``_kill_tree`` is safe for a child with no pipes and no registered pumps: it reads
    ``proc.stdin/stdout/stderr`` as optional (None is skipped), pops an absent pump list as
    empty, and its ``_unregister_child`` discards an unregistered process harmlessly.
    On POSIX it signals the process group, so the child must have been started with
    ``_child_kwargs()`` (served_menhir does).
    """
    _kill_tree(proc)


def wait_healthy(proc: subprocess.Popen, port: int, timeout_s: float) -> bool:
    """True once ``/api/health`` answers 200 while *proc* is alive; False on exit or timeout."""
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/api/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:  # noqa: S310 - loopback health URL
                if resp.status == 200 and proc.poll() is None:
                    return True
        except (OSError, ValueError):
            pass
        time.sleep(1.0)
    return False


@contextmanager
def served_menhir(
    launch: Launch,
    *,
    port: int,
    env: dict[str, str],
    health_s: float,
    bolt_uri: str | None = None,
    log_dir: Path | None = None,
) -> Iterator[Served]:
    """Start *launch* on 127.0.0.1:*port*, yield it once healthy, stop its tree on exit.

    *env* is the child's whole base environment (os.environ is not merged); the host, port
    and an empty ``ENV_FILE`` always override it.
    """
    url = f"http://127.0.0.1:{port}"
    assert_allowed_target(url, what="menhir serve port")
    if bolt_uri:
        assert_not_prod(bolt_uri)
    # Something already answering would pass our health check while our serve fails to bind.
    if http_ok(f"{url}/api/health"):
        raise ServeError(f"something already serves {url}; stop it or pick another port")
    if bolt_uri:
        parts = urlsplit(bolt_uri)
        bolt_host, bolt_port = parts.hostname or "127.0.0.1", parts.port
        if bolt_port is None or not _bolt_open(bolt_port, bolt_host):
            raise ServeError(f"no Neo4j on bolt {bolt_host}:{bolt_port} ({bolt_uri}); "
                             "start the built graph (and its tunnel) first")
    fd, env_name = tempfile.mkstemp(prefix="menhir-empty-env-")
    os.close(fd)
    env_file = Path(env_name)
    child_env = dict(env)
    child_env.update({"MENHIR_API_HOST": "127.0.0.1", "MENHIR_API_PORT": str(port),
                      "ENV_FILE": str(env_file)})
    handles: list[IO] = []
    proc: subprocess.Popen | None = None
    try:
        streams: dict[str, IO] = {}
        if log_dir is not None:
            log_dir = Path(log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            for name in ("stdout", "stderr"):
                handle = (log_dir / f"menhir-{name}.log").open("w", encoding="utf-8")
                handles.append(handle)
                streams[name] = handle
        try:
            proc = subprocess.Popen(list(launch.argv), cwd=str(launch.cwd), env=child_env,
                                    **streams, **_child_kwargs())
        except OSError as e:
            raise ServeError(f"could not start {launch.argv[0]}: {e}") from e
        if not wait_healthy(proc, port, health_s):
            if proc.poll() is not None:
                raise ServeError(f"menhir exited early ({proc.returncode}) before becoming healthy on {url}")
            raise ServeError(f"menhir did not become healthy on {url} within {health_s}s")
        if proc.poll() is not None:
            raise ServeError(f"our menhir exited, yet {url} answers; refusing")
        yield Served(url, proc)
    finally:
        try:
            if proc is not None:
                stop_tree(proc)
        finally:
            for handle in handles:
                handle.close()
            env_file.unlink(missing_ok=True)
