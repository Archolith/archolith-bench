"""The ingestion manifest's graph section comes from what a run wrote and what its resets did.

Counterexamples for the audit findings: the recorded namespaces are the ones ingested into
(CF-001, CF-004, CF-013), a failed or dry-run reset leaves ``kept`` True (CF-002), and a run
that raises after ingesting still writes a ``failed`` manifest (CF-005). These drive the real
library functions with local fakes standing in for Menhir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import pytest

from archolith_bench import cli as cli_module
from archolith_bench.artifacts.bootstrap_hygiene import BootstrapFixture, BootstrapHygieneRunner
from archolith_bench.artifacts.bootstrap_hygiene.runner import is_structural
from archolith_bench.clients.menhir_client import HttpMenhirClient, Phase3MenhirClient
from archolith_bench.consolidation.phase3.menhir_phase3 import run_phase3
from archolith_bench.consolidation.phase3.phase3_scenarios import run_scenario_suite
from archolith_bench.core.ingest_manifest import IngestLedger
from archolith_bench.memory_qa.longmemeval.memory_ab import run_memory_ab
from tests.doubles import StubPhase3Client

URL = "http://127.0.0.1:18090"
FIXTURE = (Path(__file__).resolve().parents[1] / "archolith_bench" / "artifacts" / "bootstrap_hygiene"
           / "fixtures" / "menhir_bootstrap_hygiene.json")


def _send(chat_client, base_url, api_key, messages, model, **kw):  # noqa: ANN001, ANN003, ANN202
    return "ok", 1.0, {"prompt_tokens": 1, "completion_tokens": 1}


# ---- memory (CF-001, CF-002) ----

class MemoryClient:
    """Hands out g1, g2, ... and answers reset with *reset_result*."""

    def __init__(self, reset_result: object = True) -> None:
        self.reset_result = reset_result
        self.groups = 0
        self.reset_calls: list[str] = []

    def new_group(self) -> str:
        self.groups += 1
        return f"g{self.groups}"

    def record_turn_evidence(self, namespace: str, text: str, **kwargs) -> dict:  # noqa: ANN003
        return {"turn_id": "t"}

    def ingest(self, group_id: str, role: str, content: str, **kwargs) -> None:  # noqa: ANN003
        pass

    def recall(self, group_id: str, query: str, limit: int = 10, **kwargs) -> list[str]:  # noqa: ANN003
        return []

    def reset(self, group_id: str) -> object:
        self.reset_calls.append(group_id)
        return self.reset_result


class TwoItemAdapter:
    benchmark_id = "tiny"
    name = "tiny"

    def load_items(self, subset, limit, fixture_path) -> list[dict]:  # noqa: ANN001
        return [{"question_id": "q1"}, {"question_id": "q2"}]

    def sessions(self, item: dict) -> list[list[dict]]:
        return [[{"role": "user", "content": "I have 20 coins"}]]

    def question(self, item: dict) -> str:
        return "how many coins?"

    def build_messages(self, memory_context: str, question: str) -> list[dict]:
        return [{"role": "user", "content": memory_context + question}]

    def score(self, item: dict, response_text: str) -> bool:
        return True


def _memory_run(client: MemoryClient, **kwargs) -> IngestLedger:  # noqa: ANN003
    ledger = IngestLedger()
    run_memory_ab(TwoItemAdapter(), arms=("menhir_recall",), client=client, send_fn=_send,
                  ledger=ledger, **kwargs)
    return ledger


def test_memory_ledger_records_the_groups_ingested_into_not_the_template() -> None:
    ledger = _memory_run(MemoryClient(True), reset_confirmed=True)

    assert ledger.written == ["g1", "g2"]
    assert ledger.reset_confirmed == ["g1", "g2"]
    assert ledger.kept is False


def test_memory_dry_run_reset_leaves_the_graph_kept() -> None:
    client = MemoryClient(True)
    ledger = _memory_run(client, reset_confirmed=True, dry_run_reset=True)

    assert client.reset_calls == []
    assert ledger.graph()["namespaces"] == ["g1", "g2"]
    assert ledger.kept is True


def test_memory_failed_reset_leaves_the_graph_kept() -> None:
    ledger = _memory_run(MemoryClient(False), reset_confirmed=True)

    assert ledger.written == ["g1", "g2"]
    assert ledger.reset_confirmed == []
    assert ledger.kept is True


def test_memory_reset_returning_none_is_not_a_confirmed_removal() -> None:
    assert _memory_run(MemoryClient(None), reset_confirmed=True).kept is True


def test_memory_recall_only_writes_nothing() -> None:
    client = MemoryClient(True)
    ledger = _memory_run(client, recall_only=True)

    assert client.groups == 0
    assert ledger.written == []
    assert ledger.kept is False


# ---- the real client's reset results (CF-002) ----

def _http(cls, status: int, body: object = None):  # noqa: ANN001, ANN202
    client = cls("http://menhir.test")
    client._client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(status, json=body) if body is not None else httpx.Response(status)))
    return client


@pytest.mark.parametrize("status", [200, 204])
def test_http_reset_returns_true_on_2xx(status: int) -> None:
    assert _http(HttpMenhirClient, status).reset("ns") is True


@pytest.mark.parametrize("status", [400, 500])
def test_http_reset_returns_false_on_error(status: int) -> None:
    assert _http(HttpMenhirClient, status).reset("ns") is False


def test_http_reset_returns_false_when_the_request_raises() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = HttpMenhirClient("http://menhir.test")
    client._client = httpx.Client(transport=httpx.MockTransport(boom))
    assert client.reset("ns") is False


def test_reset_phase3_failure_dict_has_ok_false() -> None:
    result = _http(Phase3MenhirClient, 500).reset_phase3("ns")

    assert result == {"namespace": "ns", "nodes_deleted": 0, "turn_evidence_deleted": 0, "ok": False}


def test_reset_phase3_success_keeps_the_body_and_adds_ok_true() -> None:
    body = {"namespace": "ns", "nodes_deleted": 3, "turn_evidence_deleted": 2}
    assert _http(Phase3MenhirClient, 200, body).reset_phase3("ns") == {**body, "ok": True}


# ---- phase3 (CF-002, CF-004) ----

class Phase3Client(StubPhase3Client):
    """StubPhase3Client whose resets report ``ok``; resets of *failing* namespaces fail."""

    def __init__(self, failing: set[str] | None = None) -> None:
        super().__init__()
        self.failing = failing or set()

    def reset_phase3(self, namespace: str) -> dict:
        result = super().reset_phase3(namespace)
        return {**result, "ok": namespace not in self.failing}


def _phase3_run(client: Phase3Client) -> tuple[IngestLedger, str]:
    ledger = IngestLedger()
    result = run_phase3(client, namespace="p3-core", reset_confirmed=True, ledger=ledger)
    run_scenario_suite(client, base_namespace="p3-scn", ledger=ledger)
    return ledger, result.namespace


def test_phase3_records_core_and_scenario_namespaces_and_confirmed_resets() -> None:
    ledger, core = _phase3_run(Phase3Client())

    assert core == "p3-core"
    assert ledger.written[0] == "p3-core"
    scenario = [ns for ns in ledger.written if ns.startswith("p3-scn-")]
    assert "p3-scn-multi-namespace-0" in scenario and "p3-scn-multi-namespace-1" in scenario
    assert len(scenario) == len(ledger.written) - 1
    assert ledger.kept is False


def test_phase3_failed_teardown_is_kept() -> None:
    ledger, core = _phase3_run(Phase3Client(failing={"p3-core"}))

    assert ledger.kept is True
    assert core in ledger.written and core not in ledger.reset_confirmed
    assert any(ns.startswith("p3-scn-") for ns in ledger.graph()["namespaces"])


def test_phase3_failed_scenario_teardown_is_kept() -> None:
    ledger, _ = _phase3_run(Phase3Client(failing={"p3-scn-multi-namespace-1"}))

    assert ledger.kept is True
    assert "p3-scn-multi-namespace-1" not in ledger.reset_confirmed


def test_phase3_pre_run_reset_is_not_a_removal() -> None:
    """The isolate reset precedes the write; with cleanup off nothing is confirmed removed."""
    ledger = IngestLedger()
    run_phase3(Phase3Client(), namespace="p3-core", reset_confirmed=True, cleanup=False, ledger=ledger)

    assert ledger.written == ["p3-core"]
    assert ledger.reset_confirmed == []
    assert ledger.kept is True


# ---- bootstrap hygiene (CF-013) ----

class BootstrapClient:
    def __init__(self, fixture: BootstrapFixture, failing: set[str] | None = None,
                 raise_on_bootstrap: bool = False) -> None:
        self.fixture = fixture
        self.failing = failing or set()
        self.raise_on_bootstrap = raise_on_bootstrap
        self.groups = 0
        self.reset_calls: list[str] = []

    def __enter__(self):  # noqa: ANN204
        return self

    def __exit__(self, *exc) -> None:  # noqa: ANN002
        pass

    def new_group(self) -> str:
        self.groups += 1
        return f"bh-{self.groups}"

    def ingest_raw(self, group_id: str, content: str, **kwargs) -> None:  # noqa: ANN003
        pass

    def ingest(self, group_id: str, role: str, content: str, **kwargs) -> None:  # noqa: ANN003
        pass

    def bootstrap_flagged(self, reader_id: str, workspace: str, **kwargs) -> dict:  # noqa: ANN003
        if self.raise_on_bootstrap:
            raise RuntimeError("menhir went away")
        return {"items": []}

    def bootstrap_context(self, reader_id: str, workspace: str, namespace: str, **kwargs) -> dict:  # noqa: ANN003
        return {"recent": []}

    def recall_raw(self, group_id: str, query: str, limit: int = 10) -> dict:
        return {"results": []}

    def reset(self, group_id: str) -> bool:
        self.reset_calls.append(group_id)
        return group_id not in self.failing


def test_bootstrap_records_its_namespaces_and_confirmed_resets() -> None:
    fixture = BootstrapFixture.from_file(FIXTURE)
    assert any(is_structural(r) for r in fixture.records)
    ledger = IngestLedger()
    BootstrapHygieneRunner(fixture, BootstrapClient(fixture), ledger=ledger).run()

    assert ledger.written == [f"bh-{i + 1}" for i in range(len(fixture.workspaces))]
    assert ledger.written
    assert ledger.kept is False


def test_bootstrap_failed_reset_is_kept() -> None:
    fixture = BootstrapFixture.from_file(FIXTURE)
    ledger = IngestLedger()
    BootstrapHygieneRunner(fixture, BootstrapClient(fixture, failing={"bh-1"}), ledger=ledger).run()

    assert ledger.kept is True
    assert "bh-1" in ledger.written and "bh-1" not in ledger.reset_confirmed


# ---- cli: a raised run still writes a failed manifest (CF-005) ----

def _manifest(path: Path) -> dict:
    assert path.is_file(), f"manifest not written: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_cli_memory_harness_that_raises_after_ingest_writes_a_failed_manifest(monkeypatch, tmp_path: Path) -> None:
    from archolith_bench.harness import get_adapter

    class RaisingClient(MemoryClient):
        def __init__(self, url, **kwargs) -> None:  # noqa: ANN001, ANN003
            super().__init__(True)

        def ingest(self, group_id: str, role: str, content: str, **kwargs) -> None:  # noqa: ANN003
            raise RuntimeError("ingest died")

        def close(self) -> None:
            pass

    adapter = get_adapter("longmemeval-menhir")
    item = {"question_id": "q1", "question": "q", "answer": "a",
            "haystack_sessions": [[{"role": "user", "content": "hi"}]]}
    monkeypatch.setattr(type(adapter), "load_items", lambda self, subset, limit, fixture_path: [item])
    monkeypatch.setattr("archolith_bench.harness.HttpMenhirClient", RaisingClient)
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    out = tmp_path / "ev.json"
    args = argparse.Namespace(
        benchmark_id="longmemeval-menhir", list_adapters=False, arms="menhir_recall",
        offline_fixture=None, menhir_url=URL, menhir_root=None, model="m", recall_limit=10,
        confirm_menhir_reset=True, dry_run_menhir_reset=True, recall_only=False,
        namespace_template="lme-{question_id}", format="json", output_dir=tmp_path, out=out,
        publish_evidence=None, public_copy=False, command_text="t", scorer="containment",
        judge_api_key="", judge_model="j", judge_url=None, resume=False, subset=None, limit=1,
        no_record_turn_evidence=False,
    )
    with pytest.raises(RuntimeError, match="ingest died"):
        cli_module._run_harness(args)

    doc = _manifest(tmp_path / "ev.ingestion-manifest.json")
    assert doc["status"] == "failed"
    assert doc["graph"]["kept"] is True
    assert doc["graph"]["namespaces"] == ["g1"]
    assert doc["outputs"] == {}
    assert not out.exists()


def test_cli_phase3_harness_that_raises_writes_a_failed_manifest(monkeypatch, tmp_path: Path) -> None:
    from archolith_bench.harness import get_adapter

    class DiesInScenarios(Phase3Client):
        def run_phase3(self, namespace: str, **kwargs) -> dict:  # noqa: ANN003
            if namespace.startswith("phase3-scn-"):
                raise RuntimeError("consolidation died")
            return super().run_phase3(namespace, **kwargs)

    monkeypatch.setattr("archolith_bench.harness.Phase3MenhirClient", lambda url, api_key="": DiesInScenarios())
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    args = argparse.Namespace(
        menhir_url=URL, menhir_root=None, confirm_menhir_reset=True, model="m", format="json",
        out=tmp_path / "p3.json", output_dir=tmp_path, publish_evidence=None, public_copy=False,
    )
    with pytest.raises(RuntimeError, match="consolidation died"):
        cli_module._run_phase3_harness(args, get_adapter("menhir-phase3"))

    doc = _manifest(tmp_path / "p3.ingestion-manifest.json")
    assert doc["status"] == "failed"
    assert doc["graph"]["kept"] is True  # the first scenario namespace was written, never reset
    core, scenario = doc["graph"]["namespaces"][0], doc["graph"]["namespaces"][1:]
    assert core in doc["graph"]["reset_confirmed"]
    assert scenario and all(ns.startswith("phase3-scn-") for ns in scenario)
    assert "verdict" not in doc["outputs"]


def test_cli_bootstrap_hygiene_that_raises_writes_a_failed_manifest(monkeypatch, tmp_path: Path) -> None:
    fixture = BootstrapFixture.from_file(FIXTURE)
    client = BootstrapClient(fixture, raise_on_bootstrap=True)
    monkeypatch.setattr("archolith_bench.clients.menhir_client.HttpMenhirClient",
                        lambda url, api_key="": client)
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    out = tmp_path / "bh.json"
    with pytest.raises(RuntimeError, match="menhir went away"):
        cli_module.main(["menhir", "bootstrap-hygiene", "--menhir-url", URL, "--confirm-menhir-reset",
                         "--out", str(out)])

    doc = _manifest(tmp_path / "bh.ingestion-manifest.json")
    assert doc["status"] == "failed"
    assert doc["graph"]["namespaces"] == client.reset_calls and client.reset_calls
    assert doc["graph"]["kept"] is False  # the runner's finally reset every namespace it wrote
    assert not out.exists()
