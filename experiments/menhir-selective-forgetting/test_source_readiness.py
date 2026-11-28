"""Offline checks of the selective-forgetting source readiness gate."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest

from test_menhir_lane import SourceReadinessError, _ensure_source_search


def response(status=None, *, is_error=False):
    lines = ["status: READY"]
    if status is not None:
        lines.append(f"source_search_status: {status}")
    return SimpleNamespace(content=[SimpleNamespace(text="\r\n".join(lines))], isError=is_error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("responses", "observations", "repair_count", "should_pass"),
    [
        ([response("READY")], ["READY"], 0, True),
        ([response("PENDING"), response("READY")], ["PENDING", "READY"], 1, True),
        ([response("PENDING")] * 2, ["PENDING", "PENDING"], 1, False),
        ([response("UNKNOWN")], ["UNKNOWN"], 0, False),
        ([response("UNAVAILABLE")], ["UNAVAILABLE"], 0, False),
        ([response()], ["INVALID"], 0, False),
        ([response("READY", is_error=True)], ["INVALID"], 0, False),
        ([response("READY\nsource_search_status: PENDING")], ["INVALID"], 0, False),
    ],
)
async def test_gate_requires_verified_source_readiness(responses, observations, repair_count, should_pass):
    client = SimpleNamespace(call_tool=AsyncMock(side_effect=responses))
    repair = AsyncMock(return_value={"counts": {"written": 1}})
    entry = {"uuid": "original-receipt", "namespace": "fixture"}
    if should_pass:
        await _ensure_source_search(client, entry, repair)
    else:
        with pytest.raises(SourceReadinessError, match="expected source_search_status READY"):
            await _ensure_source_search(client, entry, repair)

    assert entry["source_search_observations"] == observations
    assert repair.await_count == repair_count
    expected = call("get_enrichment_status", {"episode_uuid": "original-receipt", "namespace": "fixture"})
    assert client.call_tool.await_args_list == [expected] * len(observations)
