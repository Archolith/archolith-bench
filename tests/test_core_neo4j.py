"""core.neo4j: argv, env and lifecycle against a stubbed subprocess (no docker)."""

from __future__ import annotations

import subprocess

import pytest

from archolith_bench.core import neo4j as n4
from archolith_bench.core.neo4j import Neo4jError, Neo4jSpec
from archolith_bench.core.targets import ProdBoltRefused

SPEC = Neo4jSpec(name="lme-n4", image="neo4j:5-community", bolt=7789, http=7776, volume="lme-vol", heap="2G")


class Docker:
    """Records every subprocess.run; ``exists``/``volume``/``running`` drive the inspect answers."""

    def __init__(self, *, exists=False, volume=False, running=False, exec_codes=(0,)):
        self.exists, self.volume, self.running = exists, volume, running
        self.exec_codes = list(exec_codes)
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, cmd, env=None, **kwargs):
        cmd = list(cmd)
        self.calls.append((cmd, {"env": env, **kwargs}))
        rc, out = 0, ""
        if cmd[:3] == ["docker", "volume", "inspect"]:
            rc = 0 if self.volume else 1
        elif cmd[:3] == ["docker", "container", "inspect"]:
            if "--format" in cmd:
                out = "true" if self.running else "false"
            else:
                rc = 0 if self.exists else 1
        elif cmd[:2] == ["docker", "exec"]:
            rc = self.exec_codes.pop(0) if len(self.exec_codes) > 1 else self.exec_codes[0]
        return type("R", (), {"returncode": rc, "stdout": out})()

    def verbs(self) -> list[str]:
        return [" ".join(c[:3]) for c, _ in self.calls]


@pytest.fixture
def docker(monkeypatch):
    def install(**kw) -> Docker:
        d = Docker(**kw)
        monkeypatch.setattr(subprocess, "run", d)
        return d

    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", "7789")
    return install


def test_run_args_binds_loopback_and_carries_no_password():
    args = n4.run_args(SPEC)
    assert args[:5] == ["docker", "run", "-d", "--name", "lme-n4"]
    assert "127.0.0.1:7789:7687" in args and "127.0.0.1:7776:7474" in args
    assert args[args.index("-v") + 1] == "lme-vol:/data" and args[-1] == "neo4j:5-community"
    assert "NEO4J_AUTH" in args
    assert not any("neo4j/" in a or n4.DEFAULT_PASSWORD in a for a in args)


def test_run_args_has_no_volume_flag_without_a_volume():
    args = n4.run_args(Neo4jSpec("x", "img", 1, 2, None, "1G"))
    assert "-v" not in args


def test_docker_env_carries_neo4j_auth():
    env = n4.docker_env(SPEC, {"PATH": "x", n4.PASSWORD_ENV: "s3cret"})
    assert env["NEO4J_AUTH"] == "neo4j/s3cret" and env["PATH"] == "x"


def test_password_default_and_env_override(monkeypatch):
    assert n4.password({}) == n4.DEFAULT_PASSWORD
    assert n4.password({n4.PASSWORD_ENV: "pw"}) == "pw"
    monkeypatch.setenv(n4.PASSWORD_ENV, "from-os")
    assert n4.password() == "from-os"
    monkeypatch.delenv(n4.PASSWORD_ENV)
    assert n4.password() == n4.DEFAULT_PASSWORD


def test_probe_reports_container_volume_and_running(docker):
    docker(exists=True, volume=True, running=True)
    assert n4.probe(SPEC, {}) == n4.Neo4jState(True, True, True)
    docker()
    assert n4.probe(SPEC, {}) == n4.Neo4jState(False, False, False)


def test_ensure_running_starts_an_existing_stopped_container(docker):
    d = docker(exists=True, volume=True)
    assert n4.ensure_running(SPEC, {}) is False
    assert ["docker", "start", "lme-n4"] in [c for c, _ in d.calls]
    assert not any(c[:2] == ["docker", "run"] for c, _ in d.calls)


def test_ensure_running_leaves_a_running_container_alone(docker):
    d = docker(exists=True, volume=True, running=True)
    assert n4.ensure_running(SPEC, {}) is False
    assert not any(c[:2] in (["docker", "run"], ["docker", "start"]) for c, _ in d.calls)


def test_ensure_running_creates_and_is_fresh_only_when_the_volume_is_new(docker):
    d = docker()
    assert n4.ensure_running(SPEC, {n4.PASSWORD_ENV: "pw"}) is True
    run_call = next((c, k) for c, k in d.calls if c[:2] == ["docker", "run"])
    assert run_call[0] == n4.run_args(SPEC)
    assert run_call[1]["env"]["NEO4J_AUTH"] == "neo4j/pw"
    d = docker(volume=True)
    assert n4.ensure_running(SPEC, {}) is False
    assert any(c[:2] == ["docker", "run"] for c, _ in d.calls)


def test_ensure_running_without_create_raises(docker):
    d = docker(volume=True)
    with pytest.raises(Neo4jError, match=r"lme-n4 is not running.*docker start lme-n4"):
        n4.ensure_running(SPEC, {}, create=False)
    assert not any(c[:2] == ["docker", "run"] for c, _ in d.calls)


def test_ensure_running_refuses_bolt_7687_before_any_docker_call(docker, monkeypatch):
    monkeypatch.setenv("ARCHOLITH_BENCH_ALLOW_PORTS", "7687")
    d = docker()
    prod = Neo4jSpec("p", "img", 7687, 7474, "v", "1G")
    with pytest.raises(ProdBoltRefused):
        n4.ensure_running(prod, {})
    assert d.calls == []


def test_a_failed_docker_run_raises(docker, monkeypatch):
    d = docker()
    real = d.__call__

    def failing(cmd, env=None, **kw):
        r = real(cmd, env=env, **kw)
        if list(cmd)[:2] == ["docker", "run"]:
            return type("R", (), {"returncode": 125, "stdout": ""})()
        return r

    monkeypatch.setattr(subprocess, "run", failing)
    with pytest.raises(Neo4jError, match="exit 125"):
        n4.ensure_running(SPEC, {})


def test_wait_ready_uses_cypher_shell_with_the_password_only_in_env(docker):
    d = docker()
    assert n4.wait_ready(SPEC, {n4.PASSWORD_ENV: "s3cret"}, sleep=lambda s: None) is True
    cmd, kw = d.calls[0]
    assert cmd[:2] == ["docker", "exec"] and "cypher-shell" in cmd and "RETURN 1" in cmd
    assert cmd[cmd.index("-e") + 1] == "NEO4J_PASSWORD"
    assert "s3cret" not in " ".join(cmd)
    assert kw["env"]["NEO4J_PASSWORD"] == "s3cret"


def test_wait_ready_retries_until_exit_zero(docker):
    d = docker(exec_codes=(1, 1, 0))
    sleeps: list[float] = []
    assert n4.wait_ready(SPEC, {}, sleep=sleeps.append) is True
    assert sleeps == [2, 2] and len(d.calls) == 3


def test_wait_ready_gives_up_after_the_timeout(docker):
    d = docker(exec_codes=(1,))
    sleeps: list[float] = []
    assert n4.wait_ready(SPEC, {}, timeout_s=6, sleep=sleeps.append) is False
    assert sleeps == [2, 2, 2] and len(d.calls) == 4


@pytest.mark.parametrize("policy, expected", [
    ("keep", []),
    ("stop", [["docker", "stop", "lme-n4"]]),
    ("remove", [["docker", "rm", "-f", "lme-n4"]]),
    ("remove_volume", [["docker", "rm", "-f", "lme-n4"], ["docker", "volume", "rm", "lme-vol"]]),
])
def test_close_policies(docker, policy, expected):
    d = docker()
    n4.close(SPEC, {}, policy)
    assert [c for c, _ in d.calls] == expected


def test_close_defaults_to_keep_and_rejects_an_unknown_policy(docker):
    d = docker()
    n4.close(SPEC, {})
    assert d.calls == []
    with pytest.raises(ValueError):
        n4.close(SPEC, {}, "nuke")
    assert d.calls == []


def test_wait_ready_stops_at_the_wall_clock_deadline_even_when_execs_are_slow(docker, monkeypatch):
    d = docker(exec_codes=(1,))
    clock = iter([0.0, 200.0])  # the first exec "took" 200 s, past timeout_s=120
    monkeypatch.setattr(n4.time, "monotonic", lambda: next(clock))
    assert n4.wait_ready(SPEC, {}, timeout_s=120, sleep=lambda _s: None) is False
    assert len(d.calls) == 1
