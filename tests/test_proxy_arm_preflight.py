"""Arms are checked before the first paid call, and the proxy filter follows each arm."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from archolith_bench.context_proxy import stack
from archolith_bench.core import api
from archolith_bench.core.arms import ARMS
from archolith_bench.core.scenario import Scenario

PROXY = "http://proxy.test/v1"


class FakeProxy:
    """The proxy's /admin/config, optionally behind an admin token."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, filter_enabled: bool, token: str = "") -> None:
        self.filter_enabled = filter_enabled
        self.token = token
        self.posts: list[dict] = []
        monkeypatch.delenv("PROXY_ADMIN_TOKEN", raising=False)
        real_client = httpx.Client
        monkeypatch.setattr(api.httpx, "Client", lambda: real_client(transport=httpx.MockTransport(self._handle)))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/admin/config"
        if self.token and request.headers.get("X-Admin-Token") != self.token:
            return httpx.Response(401)
        if request.method == "GET":
            return httpx.Response(200, json={"filter_enabled": self.filter_enabled})
        assert request.url.params["persist"] == "false"
        body = json.loads(request.content)
        self.posts.append(body)
        self.filter_enabled = body["filter_enabled"]
        return httpx.Response(200, json={"updated": body, "rejected": {}, "persisted": False})


def _arms(*names: str) -> dict[str, dict]:
    return {name: ARMS[name] for name in names}


def test_filter_on_proxy_runs_filter_on_and_off_arms(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeProxy(monkeypatch, filter_enabled=True)
    api.verify_arms_runnable(PROXY, _arms("direct", "proxy_only", "proxy_plus_filter"))


def test_filter_off_proxy_refuses_a_filter_on_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    proxy = FakeProxy(monkeypatch, filter_enabled=False)
    with pytest.raises(api.ArmPreflightError, match="FILTER_ENABLED=true"):
        api.verify_arms_runnable(PROXY, _arms("proxy_only", "proxy_plus_filter"))
    assert proxy.posts == []


@pytest.mark.parametrize("arm", ["proxy_typed_state", "proxy_state_snippets"])
def test_arms_the_proxy_cannot_apply_are_refused(monkeypatch: pytest.MonkeyPatch, arm: str) -> None:
    FakeProxy(monkeypatch, filter_enabled=True)
    with pytest.raises(api.ArmPreflightError, match="assembly_mode"):
        api.verify_arms_runnable(PROXY, _arms(arm))


def test_admin_token_is_sent_and_its_absence_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeProxy(monkeypatch, filter_enabled=True, token="proxy-admin")
    with pytest.raises(api.ArmPreflightError, match="PROXY_ADMIN_TOKEN"):
        api.verify_arms_runnable(PROXY, _arms("proxy_plus_filter"))
    monkeypatch.setenv("PROXY_ADMIN_TOKEN", "proxy-admin")
    api.verify_arms_runnable(PROXY, _arms("proxy_plus_filter"))


def test_filter_is_switched_back_on_after_a_failed_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    proxy = FakeProxy(monkeypatch, filter_enabled=True)
    with pytest.raises(RuntimeError, match="boom"):
        with api.filter_setting_for_arm(PROXY, ARMS["proxy_only"]):
            assert proxy.filter_enabled is False
            raise RuntimeError("boom")
    assert proxy.filter_enabled is True


def test_filter_off_proxy_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    proxy = FakeProxy(monkeypatch, filter_enabled=False)
    with api.filter_setting_for_arm(PROXY, ARMS["proxy_only"]):
        pass
    assert proxy.posts == []


def test_stack_runs_each_arm_under_its_own_filter_setting(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    proxy = FakeProxy(monkeypatch, filter_enabled=True)
    seen: dict[str, bool] = {}

    def fake_run_benchmark(_scenario: Scenario, arm: str, *_args: object, **_kwargs: object) -> dict:
        seen[arm] = proxy.filter_enabled
        return {}

    monkeypatch.setattr(stack, "run_benchmark", fake_run_benchmark)
    scenario = Scenario(name="s", description="", system_prompt="", turns=["hi"])
    stack.run_stack_suite([scenario], PROXY, "http://direct.test/v1", "m", output_dir=tmp_path)
    assert seen["proxy_only"] is False
    assert seen["proxy_plus_filter"] is True
    assert proxy.filter_enabled is True


def test_stack_refuses_before_any_arm_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    FakeProxy(monkeypatch, filter_enabled=False)
    ran: list[str] = []
    monkeypatch.setattr(stack, "run_benchmark", lambda _s, arm, *_a, **_k: ran.append(arm) or {})
    scenario = Scenario(name="s", description="", system_prompt="", turns=["hi"])
    with pytest.raises(api.ArmPreflightError):
        stack.run_stack_suite([scenario], PROXY, "http://direct.test/v1", "m", output_dir=tmp_path)
    assert ran == []
