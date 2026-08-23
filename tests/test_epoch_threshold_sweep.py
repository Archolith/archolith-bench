"""Tests for the deterministic Phase 5 threshold-sweep reporter."""

from __future__ import annotations

import pytest

from archolith_bench.suites.epoch_threshold_sweep import (
    DEFAULT_GRID,
    sweep_thresholds,
)


def _result(capsule: int = 512, ceiling: int = 60000, fraction: float = 0.35,
            stale: float = 0.35, quality: float = 0.9, prefix: float = 1.0,
            tokens: int = 1000, rollover: float = 0.0,
            invariants: bool = True) -> dict:
    return {
        "config": {
            "context_capsule_max_tokens": capsule,
            "context_epoch_max_prompt_tokens": ceiling,
            "context_fraction": fraction,
            "context_epoch_stale_fraction": stale,
        },
        "quality": quality,
        "exact_prefix_rate": prefix,
        "token_cost": tokens,
        "rollover_rate": rollover,
        "invariants_pass": invariants,
    }


def test_sweep_is_deterministic_and_ordered() -> None:
    results = [_result(), _result(quality=0.8)]
    first = sweep_thresholds(results)
    second = sweep_thresholds(list(reversed(results)))
    assert first == second
    assert all(
        set(row["config"]) == set(DEFAULT_GRID) for row in first
    )


def test_sweep_reports_all_metrics_per_cell() -> None:
    rows = sweep_thresholds([_result()])
    assert len(rows) == 1
    row = rows[0]
    assert row["runs"] == 1
    assert row["quality_mean"] == 0.9
    assert row["exact_prefix_reuse_rate"] == 1.0
    assert row["token_cost_total"] == 1000
    assert row["rollover_rate_mean"] == 0.0
    assert row["invariants_all_pass"] is True


def test_sweep_aggregates_matching_cells() -> None:
    rows = sweep_thresholds([
        _result(tokens=500, quality=0.8),
        _result(tokens=700, quality=1.0),
        _result(capsule=256),
    ])
    cell = next(r for r in rows if r["config"]["context_capsule_max_tokens"] == 512)
    assert cell["runs"] == 2
    assert cell["token_cost_total"] == 1200
    assert cell["quality_mean"] == 0.9
    assert sum(r["runs"] for r in rows) == 3


def test_empty_cells_are_skipped() -> None:
    rows = sweep_thresholds([_result(capsule=1024)])
    assert len(rows) == 1
    assert rows[0]["config"]["context_capsule_max_tokens"] == 1024


def test_invariants_never_weakened_by_thresholds() -> None:
    """A failing-invariant fixture stays failing regardless of the cell."""
    rows = sweep_thresholds([
        _result(invariants=False, quality=1.0, prefix=1.0),
    ])
    assert rows[0]["invariants_all_pass"] is False


def test_none_rates_reported_as_none_not_zero() -> None:
    fixture = {**_result(), "exact_prefix_rate": None, "rollover_rate": None}
    rows = sweep_thresholds([fixture])
    assert rows[0]["exact_prefix_reuse_rate"] is None
    assert rows[0]["rollover_rate_mean"] is None


def test_missing_grid_key_rejected() -> None:
    with pytest.raises(ValueError):
        sweep_thresholds([_result()], grid={"context_capsule_max_tokens": [512]})
