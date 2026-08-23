"""Deterministic threshold-sweep reporter over supplied epoch fixture results.

Consumes pre-computed fixture result dicts (never live data) and reports
quality, exact-prefix reuse, token cost, and rollover rate for every
combination of capsule size / operational ceiling / context fraction /
stale fraction. Invariant verdicts are always recomputed and attached;
thresholds never tune or weaken invariants.
"""

from __future__ import annotations

from itertools import product

DEFAULT_GRID: dict[str, list] = {
    "context_capsule_max_tokens": [256, 512, 1024],
    "context_epoch_max_prompt_tokens": [30000, 60000],
    "context_fraction": [0.25, 0.35, 0.5],
    "context_epoch_stale_fraction": [0.25, 0.35, 0.5],
}

SWEEP_KEYS = tuple(DEFAULT_GRID)


def sweep_thresholds(
    fixture_results: list[dict],
    grid: dict[str, list] | None = None,
) -> list[dict]:
    """Sweep threshold combinations over fixture results.

    Each fixture result supplies:
      config: the four swept knobs (plus any others, ignored by matching)
      quality: task-success rate in [0, 1]
      exact_prefix_rate: non-rollover exact-prefix success rate or None
      token_cost: total input tokens for that configuration
      rollover_rate: rollovers / evidence turns or None
      invariants_pass: bool from evaluate_epoch_acceptance

    Output is deterministically ordered by the grid declaration order.
    """
    grid = grid or DEFAULT_GRID
    missing = [key for key in SWEEP_KEYS if key not in grid]
    if missing:
        raise ValueError(f"sweep grid missing keys: {missing}")

    rows: list[dict] = []
    for combo in product(*(grid[key] for key in SWEEP_KEYS)):
        cell = dict(zip(SWEEP_KEYS, combo))
        matches = [
            result for result in fixture_results
            if all(result.get("config", {}).get(key) == value for key, value in cell.items())
        ]
        if not matches:
            continue
        prefix_rates = [
            float(r["exact_prefix_rate"]) for r in matches
            if r.get("exact_prefix_rate") is not None
        ]
        rollover_rates = [
            float(r["rollover_rate"]) for r in matches
            if r.get("rollover_rate") is not None
        ]
        rows.append({
            "config": dict(cell),
            "runs": len(matches),
            "quality_mean": round(sum(float(r["quality"]) for r in matches) / len(matches), 4),
            "exact_prefix_reuse_rate": (
                round(sum(prefix_rates) / len(prefix_rates), 4) if prefix_rates else None
            ),
            "token_cost_total": sum(int(r["token_cost"]) for r in matches),
            "rollover_rate_mean": (
                round(sum(rollover_rates) / len(rollover_rates), 4) if rollover_rates else None
            ),
            "invariants_all_pass": all(bool(r.get("invariants_pass")) for r in matches),
        })
    return rows


__all__ = ["DEFAULT_GRID", "SWEEP_KEYS", "sweep_thresholds"]
