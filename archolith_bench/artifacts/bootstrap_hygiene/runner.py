"""Runner for the Menhir recent/bootstrap hygiene acceptance gate."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .models import BootstrapFixture, BootstrapRecord

if TYPE_CHECKING:
    from ...core.ingest_manifest import IngestLedger


def _tokens(value: str) -> set[str]:
    return {token.strip(".,:;!?()[]{}\"'").casefold() for token in value.split() if token}


def _allowed_scopes(workspace: str) -> set[str]:
    return {"general", f"workspace:{workspace.casefold()}"}


def is_structural(record: BootstrapRecord) -> bool:
    """A fixture row Menhir treats as structure: a marked role, or a legacy project-scan row."""
    return record.structure_role is not None or "project-scan" in record.source.casefold()


def _contains(items: list[dict[str, Any]], record: BootstrapRecord) -> bool:
    needle = record.content.casefold()
    return any(needle in str(item).casefold() for item in items)


class BootstrapHygieneRunner:
    """Run the bootstrap-hygiene gate against a live (throwaway) Menhir through a black-box client."""

    def __init__(self, fixture: BootstrapFixture, client: Any, ledger: IngestLedger | None = None) -> None:
        self.fixture = fixture
        self.client = client
        self.ledger = ledger

    def run(self) -> dict[str, Any]:
        client = self.client
        ledger = self.ledger
        namespaces: dict[str, str] = {}
        for workspace in self.fixture.workspaces:
            namespaces[workspace] = client.new_group()
            if ledger is not None:
                ledger.wrote(namespaces[workspace])
        reader_ids = {workspace: f"bootstrap-hygiene-{namespaces[workspace]}" for workspace in namespaces}
        print(f"bootstrap-hygiene throwaway namespaces: {namespaces}")
        try:
            structural_seeded = 0
            for row in self.fixture.records:
                if is_structural(row):
                    # Seed through Menhir's real ingest API with the provenance Menhir's own
                    # structural predicate keys on (source=project-scan + Directory:/File:/Project:
                    # content). ingest_raw sends the exact body: ingest() would prefix "user: " and
                    # the row would no longer look structural.
                    client.ingest_raw(
                        namespaces[row.workspace], row.content, source=row.source or "project-scan"
                    )
                    structural_seeded += 1
                    continue
                client.ingest(
                    namespaces[row.workspace],
                    "user",
                    row.content,
                    source="user",
                    flagged=row.flagged,
                    bootstrap_scope=row.bootstrap_scope,
                )

            bundles: dict[str, dict[str, Any]] = {}
            for workspace in self.fixture.workspaces:
                flagged = client.bootstrap_flagged(
                    reader_ids[workspace], workspace, namespace=namespaces[workspace]
                )
                context = client.bootstrap_context(
                    reader_ids[workspace], workspace, namespaces[workspace]
                )
                bundles[workspace] = {
                    "flagged": list(flagged.get("items", [])),
                    "recent": list(context.get("recent", [])),
                }
            negative = client.recall_raw(
                namespaces[self.fixture.workspaces[0]], self.fixture.negative_query
            )
            return score_bootstrap_responses(
                self.fixture, bundles, negative, structural_seeded=structural_seeded
            )
        finally:
            for namespace in namespaces.values():
                reset_ok = client.reset(namespace)
                if ledger is not None:
                    ledger.removed(namespace, reset_ok)


def score_bootstrap_responses(
    fixture: BootstrapFixture,
    bundles: dict[str, dict[str, Any]],
    negative: dict[str, Any],
    *,
    structural_seeded: int,
) -> dict[str, Any]:
    """Bench-side scoring of recorded Menhir responses (plumbing; the responses are Menhir's)."""
    records = fixture.records
    general = [row for row in records if row.bootstrap_scope == "general"]
    workspace_pins = [
        row for row in records if (row.bootstrap_scope or "").startswith("workspace:")
    ]
    structural = [row for row in records if is_structural(row)]
    recent_cross = sum(
        _contains(bundles[workspace]["recent"], row)
        for workspace in fixture.workspaces
        for row in records
        if row.workspace != workspace and not row.flagged and not is_structural(row)
    )
    # Each workspace bootstraps in its own namespace, so a pin of any scope stored in another
    # workspace's namespace is cross-workspace leakage, and a `general` pin is expected only in
    # the workspace whose namespace holds it.
    flagged_cross = sum(
        _contains(bundles[workspace]["flagged"], row)
        for workspace in fixture.workspaces
        for row in (*workspace_pins, *general)
        if row.workspace != workspace
    )
    general_hits = sum(
        _contains(bundles[row.workspace]["flagged"], row) for row in general
    )
    workspace_hits = sum(
        _contains(bundles[row.workspace]["flagged"], row) for row in workspace_pins
    )
    negative_count = len(negative.get("results", []))
    bootstrap_text = " ".join(
        str(item)
        for bundle in bundles.values()
        for lane in ("flagged", "recent")
        for item in bundle[lane]
    )
    stale_items = [
        item
        for item in negative.get("results", [])
        if item.get("stale_anchor_info") is not None
    ]
    structural_leaks = sum(
        item.get("structure_role") is not None
        or any(row.content.casefold() in str(item).casefold() for row in structural)
        for bundle in bundles.values()
        for item in bundle["recent"]
    )
    metrics: dict[str, int | float] = {
        "structural_recent_leakage_count": structural_leaks,
        "cross_workspace_recent_leakage_count": recent_cross,
        "cross_workspace_flagged_leakage_count": flagged_cross,
        "general_pin_recall_rate": general_hits / max(1, len(general)),
        "workspace_pin_recall_rate": workspace_hits / max(1, len(workspace_pins)),
        "stale_anchor_advisory_preserved": float(
            all(item.get("stale_advisory") for item in stale_items)
        ),
        "negative_query_returned_count": negative_count,
        "negative_query_false_positive_rate": negative_count / max(1, len(records)),
        "bootstrap_input_tokens": len(bootstrap_text.split()),
    }
    gates = {
        "structural_rows_seeded": structural_seeded > 0,
        "structural_recent_leakage_count": metrics["structural_recent_leakage_count"] == 0,
        "cross_workspace_recent_leakage_count": metrics["cross_workspace_recent_leakage_count"] == 0,
        "cross_workspace_flagged_leakage_count": metrics["cross_workspace_flagged_leakage_count"] == 0,
        "general_pin_recall_rate": metrics["general_pin_recall_rate"] == 1.0,
        "workspace_pin_recall_rate": metrics["workspace_pin_recall_rate"] == 1.0,
        "stale_anchor_advisory_preserved": metrics["stale_anchor_advisory_preserved"] == 1.0,
    }
    return {
        "fixture": fixture.name,
        "mode": "live",
        "metrics": metrics,
        "gates": gates,
        "passed": all(gates.values()),
        "observations": {
            "workspaces": bundles,
            "stale_items_observed": len(stale_items),
            "structural_rows_seeded": structural_seeded,
        },
    }
