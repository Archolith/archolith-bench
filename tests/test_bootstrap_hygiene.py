"""Tests for the Menhir startup hygiene benchmark (live-only; these cover bench-side plumbing)."""

from __future__ import annotations

from pathlib import Path

import pytest

from archolith_bench.artifacts.bootstrap_hygiene import BootstrapFixture, BootstrapHygieneRunner
from archolith_bench.artifacts.bootstrap_hygiene.runner import is_structural, score_bootstrap_responses
from archolith_bench.cli import main


FIXTURE = Path(__file__).resolve().parents[1] / "archolith_bench" / "artifacts" / "bootstrap_hygiene" / "fixtures" / "menhir_bootstrap_hygiene.json"


def _recorded_clean_responses(fixture: BootstrapFixture) -> tuple[dict, dict]:
    """A canned recording of a Menhir that behaves correctly (plumbing input, not a Menhir result)."""
    pins = [r for r in fixture.records if r.flagged]
    recent = [r for r in fixture.records if not r.flagged and not is_structural(r)]
    bundles = {
        ws: {
            "flagged": [
                {"content": r.content}
                for r in pins
                if r.bootstrap_scope in {"general", f"workspace:{ws}"} and r.workspace == ws
            ],
            "recent": [{"content": r.content} for r in recent if r.workspace == ws],
        }
        for ws in fixture.workspaces
    }
    negative = {"results": [{"content": "x", "stale_anchor_info": {"a": 1}, "stale_advisory": "verify"}]}
    return bundles, negative


def test_fixture_carries_a_structural_row() -> None:
    fixture = BootstrapFixture.from_file(FIXTURE)

    assert [r.id for r in fixture.records if is_structural(r)] == ["struct-alpha"]


def test_scoring_a_clean_recorded_response_passes() -> None:
    fixture = BootstrapFixture.from_file(FIXTURE)
    bundles, negative = _recorded_clean_responses(fixture)

    artifact = score_bootstrap_responses(fixture, bundles, negative, structural_seeded=1)

    assert artifact["mode"] == "live"
    assert artifact["passed"] is True
    assert artifact["metrics"]["structural_recent_leakage_count"] == 0
    assert artifact["metrics"]["general_pin_recall_rate"] == 1.0
    assert artifact["metrics"]["workspace_pin_recall_rate"] == 1.0
    assert artifact["metrics"]["stale_anchor_advisory_preserved"] == 1.0


def test_scoring_detects_a_structural_row_in_recent() -> None:
    fixture = BootstrapFixture.from_file(FIXTURE)
    bundles, negative = _recorded_clean_responses(fixture)
    struct = next(r for r in fixture.records if is_structural(r))
    bundles["alpha"]["recent"].append({"content": struct.content})

    artifact = score_bootstrap_responses(fixture, bundles, negative, structural_seeded=1)

    assert artifact["metrics"]["structural_recent_leakage_count"] == 1
    assert artifact["passed"] is False


def test_scoring_counts_a_general_pin_from_another_namespace_as_leakage() -> None:
    fixture = BootstrapFixture.from_file(FIXTURE)
    bundles, negative = _recorded_clean_responses(fixture)
    beta_general = next(
        r for r in fixture.records if r.bootstrap_scope == "general" and r.workspace == "beta"
    )
    bundles["alpha"]["flagged"].append({"content": beta_general.content})

    artifact = score_bootstrap_responses(fixture, bundles, negative, structural_seeded=1)

    assert artifact["metrics"]["cross_workspace_flagged_leakage_count"] == 1
    assert artifact["passed"] is False


def test_scoring_requires_each_namespace_to_return_its_own_general_pin() -> None:
    fixture = BootstrapFixture.from_file(FIXTURE)
    bundles, negative = _recorded_clean_responses(fixture)
    bundles["beta"]["flagged"] = [
        item for item in bundles["beta"]["flagged"] if "general" not in item["content"]
    ]

    artifact = score_bootstrap_responses(fixture, bundles, negative, structural_seeded=1)

    assert artifact["metrics"]["general_pin_recall_rate"] == 0.5
    assert artifact["passed"] is False


def test_scoring_fails_when_no_structural_row_was_seeded() -> None:
    fixture = BootstrapFixture.from_file(FIXTURE)
    bundles, negative = _recorded_clean_responses(fixture)

    artifact = score_bootstrap_responses(fixture, bundles, negative, structural_seeded=0)

    assert artifact["gates"]["structural_rows_seeded"] is False
    assert artifact["passed"] is False


def test_runner_seeds_structural_rows_through_raw_ingest() -> None:
    """Plumbing: the structural row goes through ingest_raw with project-scan provenance."""
    fixture = BootstrapFixture.from_file(FIXTURE)
    bundles, negative = _recorded_clean_responses(fixture)

    class RecordingClient:
        def __init__(self) -> None:
            self.raw: list[tuple[str, str, str]] = []
            self.ingested: list[str] = []
            self.reset_calls: list[str] = []
            self.flagged_namespaces: dict[str, object] = {}
            self.context_namespaces: dict[str, object] = {}

        def new_group(self) -> str:
            return f"ns-{len(self.reset_calls)}-{id(self)}-{len(self.raw)}-{len(self.ingested)}"

        def ingest_raw(self, group_id: str, content: str, *, source: str, wait: bool = True) -> None:
            self.raw.append((group_id, content, source))

        def ingest(self, group_id: str, role: str, content: str, **_: object) -> None:
            self.ingested.append(content)

        def bootstrap_flagged(self, reader_id: str, workspace: str, **kwargs: object) -> dict:
            self.flagged_namespaces[workspace] = kwargs.get("namespace")
            return {"items": bundles[workspace]["flagged"]}

        def bootstrap_context(self, reader_id: str, workspace: str, namespace: str, **_: object) -> dict:
            self.context_namespaces[workspace] = namespace
            return {"recent": bundles[workspace]["recent"]}

        def recall_raw(self, group_id: str, query: str, limit: int = 10) -> dict:
            return negative

        def reset(self, group_id: str) -> None:
            self.reset_calls.append(group_id)

    client = RecordingClient()
    artifact = BootstrapHygieneRunner(fixture, client).run()

    assert [(c, s) for _, c, s in client.raw] == [
        ("Directory: alpha/bootstrap-hygiene/legacy-structural-sentinel", "project-scan")
    ]
    assert all("Directory:" not in c for c in client.ingested)
    assert artifact["observations"]["structural_rows_seeded"] == 1
    assert len(client.reset_calls) == len(fixture.workspaces)
    # Menhir scopes the bootstrap receipt by namespace, so both calls name the same one.
    assert client.flagged_namespaces == client.context_namespaces
    assert all(client.flagged_namespaces.values())


def test_cli_requires_menhir_url(capsys) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit) as exc:
        main(["menhir", "bootstrap-hygiene", "--fixture", str(FIXTURE)])

    assert exc.value.code == 1
    assert "--menhir-url" in capsys.readouterr().err


def test_cli_has_no_offline_flag() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["menhir", "bootstrap-hygiene", "--offline"])

    assert exc.value.code == 2


def test_http_client_sends_the_namespace_header_on_both_bootstrap_calls() -> None:
    """Menhir rejects a bootstrap context whose namespace is only in the body (Menhir #1428)."""
    import httpx

    from archolith_bench.clients.menhir_client import HttpMenhirClient

    seen: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.headers.get("X-Menhir-Namespace")))
        return httpx.Response(200, json={})

    client = HttpMenhirClient("http://bootstrap-probe.invalid", api_key="k")
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    client.bootstrap_flagged("reader", "alpha", namespace="group-a")
    client.bootstrap_context("reader", "alpha", "group-a")

    assert seen == [
        ("/api/bootstrap/flagged", "group-a"),
        ("/api/bootstrap/context", "group-a"),
    ]
