"""The throwaway Neo4j a benchmark graph lives in: one docker container, started and checked here.

The password is never on a command line. ``docker run -e NEO4J_AUTH`` carries the name only and
docker reads the value from the client environment (``docker_env``); readiness runs
``docker exec -e NEO4J_PASSWORD`` the same way.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from archolith_bench.core.targets import assert_not_prod

PASSWORD_ENV = "LME_NEO4J_PW"
# A throwaway-graph default, not a credential: the ONE place this literal lives.
DEFAULT_PASSWORD = "lmedata123"

CLOSE_POLICIES = ("keep", "stop", "remove", "remove_volume")


class Neo4jError(RuntimeError):
    pass


def password(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    return source.get(PASSWORD_ENV) or DEFAULT_PASSWORD


@dataclass(frozen=True)
class Neo4jSpec:
    name: str
    image: str
    bolt: int
    http: int
    volume: str | None
    heap: str
    password_env: str = PASSWORD_ENV


@dataclass(frozen=True)
class Neo4jState:
    container_exists: bool
    volume_exists: bool
    running: bool


def run_args(spec: Neo4jSpec) -> list[str]:
    """``docker run`` argv. Ports bind loopback only: the docker host may be remote (reach it
    through an ssh -L tunnel). NEO4J_AUTH is name-only; see ``docker_env``."""
    args = [
        "docker", "run", "-d", "--name", spec.name,
        "-p", f"127.0.0.1:{spec.bolt}:7687",
        "-p", f"127.0.0.1:{spec.http}:7474",
        "-e", "NEO4J_AUTH",
        "-e", f"NEO4J_server_memory_heap_max__size={spec.heap}",
    ]
    if spec.volume:
        args += ["-v", f"{spec.volume}:/data"]
    args.append(spec.image)
    return args


def docker_env(spec: Neo4jSpec, base: Mapping[str, str]) -> dict[str, str]:
    """*base* plus NEO4J_AUTH, for every docker call that creates or checks the container."""
    return {**base, "NEO4J_AUTH": f"neo4j/{password(base)}"}


def _ok(args: list[str], env: Mapping[str, str]) -> bool:
    return subprocess.run(["docker", *args], env=dict(env), capture_output=True).returncode == 0


def probe(spec: Neo4jSpec, env: Mapping[str, str]) -> Neo4jState:
    volume_exists = bool(spec.volume) and _ok(["volume", "inspect", spec.volume], env)
    container_exists = _ok(["container", "inspect", spec.name], env)
    running = False
    if container_exists:
        r = subprocess.run(["docker", "container", "inspect", "--format", "{{.State.Running}}", spec.name],
                           env=dict(env), capture_output=True, text=True)
        running = (r.stdout or "").strip() == "true"
    return Neo4jState(container_exists, volume_exists, running)


def _docker(args: list[str], env: Mapping[str, str], what: str) -> None:
    rc = subprocess.run(args, env=dict(env)).returncode
    if rc != 0:
        raise Neo4jError(f"{what} failed (exit {rc})")


def ensure_running(spec: Neo4jSpec, env: Mapping[str, str], *, create: bool = True) -> bool:
    """Start the container, creating it when absent and *create* is set.

    True when the graph is fresh: created here AND its volume did not exist (``docker run -v``
    silently reattaches an existing named volume). The caller runs its own gates on ``probe``
    before this.
    """
    assert_not_prod(f"bolt://localhost:{spec.bolt}")
    denv = docker_env(spec, env)
    state = probe(spec, denv)
    if state.running:
        return False
    if state.container_exists:
        _docker(["docker", "start", spec.name], denv, f"docker start {spec.name}")
        return False
    if not create:
        raise Neo4jError(f"{spec.name} is not running; it does not exist and creating it is off "
                         f"(docker start {spec.name})")
    _docker(run_args(spec), denv, f"docker run {spec.name}")
    return not state.volume_exists


def wait_ready(spec: Neo4jSpec, env: Mapping[str, str], timeout_s: float = 120,
               *, sleep: Callable[[float], None] | None = None) -> bool:
    """True once ``cypher-shell`` answers ``RETURN 1`` with the password; a listening port is not enough."""
    pause = sleep or time.sleep
    cenv = {**env, "NEO4J_PASSWORD": password(env)}
    cmd = ["docker", "exec", "-e", "NEO4J_PASSWORD", spec.name, "cypher-shell", "-u", "neo4j", "RETURN 1"]
    waited = 0.0
    # Wall clock too: one exec may take up to its own 30 s timeout, so counting sleeps alone
    # could stretch timeout_s many times over.
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if subprocess.run(cmd, env=cenv, capture_output=True, timeout=30).returncode == 0:
                return True
        except (subprocess.TimeoutExpired, OSError):
            pass
        if waited >= timeout_s or time.monotonic() >= deadline:
            return False
        pause(2)
        waited += 2


def close(spec: Neo4jSpec, env: Mapping[str, str], policy: str = "keep") -> None:
    if policy not in CLOSE_POLICIES:
        raise ValueError(f"unknown close policy {policy!r}; expected one of {', '.join(CLOSE_POLICIES)}")
    if policy == "keep":
        return
    cenv = dict(env)
    if policy == "stop":
        subprocess.run(["docker", "stop", spec.name], env=cenv, capture_output=True)
        return
    subprocess.run(["docker", "rm", "-f", spec.name], env=cenv, capture_output=True)
    if policy == "remove_volume" and spec.volume:
        subprocess.run(["docker", "volume", "rm", spec.volume], env=cenv, capture_output=True)
