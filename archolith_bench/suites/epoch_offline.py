"""Offline Phase 5 evidence scoring for append-only context epochs.

Pure structural analysis over offline turn artifacts (canonical prompt bytes,
envelope/output digests, delivered revision ids, work counters) plus proxy
trace fields as corroborating evidence. No network I/O, no API calls, no
reimplementation of epoch mechanics: every metric derives from fields the run
artifacts already record.
"""

from __future__ import annotations

from collections import Counter

PASS = "PASS"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"

# Exact proxy trace field names (TurnTrace / set_context_epoch). These are
# CORROBORATING evidence only -- structural checks are computed from the
# offline artifacts below.
EPOCH_TRACE_FIELDS = (
    "context_epoch_id",
    "context_epoch_version",
    "context_epoch_turn",
    "context_epoch_started",
    "context_epoch_rollover_reason",
    "context_epoch_prefix_bytes",
    "context_epoch_prefix_match",
    "context_capsule_items",
    "context_capsule_tokens",
    "context_capsule_duplicates_skipped",
    "context_cursor_from_turn",
    "context_cursor_to_turn",
    "context_ledger_bytes",
    "context_transform_count",
    "context_exact_repeat_count",
    "context_exact_repeat_chars_saved",
    "context_client_head_length",
    "context_client_tail_length",
    "context_output_boundary_match",
    "context_predicted_reuse_through_output",
)

# Offline per-turn artifact schema (structural oracle inputs).
OFFLINE_ARTIFACT_FIELDS = (
    "outbound_prompt",           # canonical serialized outbound prompt bytes/text
    "envelope_digest",           # digest of the tool/message envelope
    "upstream_output_digest",    # raw upstream output digest
    "client_visible_digest",     # client-visible output digest
    "next_client_echo_digest",   # next-turn client echo of prior output
    "delivered_revision_ids",    # capsule revision ids actually delivered this turn
    "insertion_count",           # explicit insertion operations
    "transform_count",           # explicit transform operations
    "transcript_bytes",          # transcript size this turn (scaling control)
)

# Rollover reasons the plan/proxy telemetry emits. Any other reason is an
# undeclared rollover and fails acceptance.
DECLARED_ROLLOVER_REASONS = frozenset({
    "new_epoch",
    "explicit_reset",
    "client_history_divergence",
    "client_history_diverged",
    "client_head_mismatch",
    "client_tail_mismatch",
    "client_tail_ambiguous",
    "envelope_changed",
    "request_envelope_changed",
    "prompt_digest_mismatch",
    "token_ceiling",
    "context_budget",
    "stale_context_pending",
    "task_pivot_pending",
})


def _check(status: str, *, value=None, threshold=None, reason: str = "") -> dict:
    return {"status": status, "value": value, "threshold": threshold, "reason": reason}


def _turns(run: dict) -> list[dict]:
    return [t for t in run.get("turns", []) if isinstance(t, dict)]


def _epoch_traces(turns: list[dict]) -> list[dict]:
    return [
        turn.get("trace", {}) for turn in turns
        if isinstance(turn, dict) and not turn.get("trace", {}).get("bench_probe")
    ]


def _artifacts(turns: list[dict]) -> list[dict]:
    return [
        turn.get("artifact") or {} for turn in turns
        if isinstance(turn, dict) and not turn.get("trace", {}).get("bench_probe")
    ]


def _has_epoch_evidence(trace: dict) -> bool:
    return bool(trace.get("context_epoch_id"))


def compute_exact_prefix(turns: list[dict]) -> list[tuple[str, bool] | None]:
    """Structural exact-prefix computation over consecutive turn artifacts.

    For each non-rollover turn sharing an epoch with its predecessor and
    carrying artifacts for both, checks that the previous canonical outbound
    prompt is a byte-prefix of the next AND the envelope digests are equal.
    Returns one entry per probe-visible turn index: None when unscoreable,
    else ("reason", ok).
    """
    results: list[tuple[str, bool] | None] = []
    prev_artifact: dict | None = None
    prev_trace: dict | None = None
    for turn in turns:
        if not isinstance(turn, dict):
            results.append(None)
            continue
        trace = turn.get("trace", {})
        if trace.get("bench_probe"):
            continue  # probes do not advance the prefix chain
        artifact = turn.get("artifact") or {}
        entry: tuple[str, bool] | None = None
        if (
            prev_artifact is not None
            and artifact.get("outbound_prompt")
            and str(trace.get("context_epoch_id") or "") == str(prev_trace["context_epoch_id"])
            and not trace.get("context_epoch_rollover_reason")
            and not prev_trace.get("context_epoch_rollover_reason")
        ):
            prefix_ok = artifact["outbound_prompt"].startswith(
                prev_artifact["outbound_prompt"]
            )
            envelope_ok = (
                artifact.get("envelope_digest") == prev_artifact.get("envelope_digest")
                or not artifact.get("envelope_digest")
                and not prev_artifact.get("envelope_digest")
            )
            entry = ("exact_prefix", bool(prefix_ok and envelope_ok))
        results.append(entry)
        prev_artifact, prev_trace = artifact, trace
    return results


def _delivered_duplicates(turns: list[dict]) -> list[str]:
    """Revision ids delivered more than once within the same epoch."""
    seen: dict[tuple[str, str], int] = {}
    duplicated: set[str] = set()
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        trace = turn.get("trace", {})
        epoch_id = str(trace.get("context_epoch_id") or "")
        for revision_id in (turn.get("artifact") or {}).get("delivered_revision_ids") or []:
            key = (epoch_id, str(revision_id))
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > 1:
                duplicated.add(str(revision_id))
    return sorted(duplicated)


def summarize_epochs(run: dict) -> dict:
    """Aggregate structural epoch evidence from offline artifacts + traces."""
    turns = _turns(run)
    traces = _epoch_traces(turns)
    artifacts = _artifacts(turns)
    evidence = [t for t in traces if _has_epoch_evidence(t)]

    rollovers = [t for t in evidence if t.get("context_epoch_rollover_reason")]
    rollover_reason_counts = Counter(
        str(t.get("context_epoch_rollover_reason")) for t in rollovers
    )
    non_rollover = [
        t for t in evidence if not t.get("context_epoch_rollover_reason")
        and t.get("context_epoch_prefix_match") is not None
    ]
    exact_prefix_success = sum(
        1 for t in non_rollover if t.get("context_epoch_prefix_match") is True
    )

    # Structural exact-prefix computation over offline artifacts.
    computed = [entry for entry in compute_exact_prefix(turns) if entry is not None]
    computed_ok = sum(1 for _, ok in computed if ok)

    # Monotonic predicted reusable prefix inside each epoch: prefix_bytes must
    # never decrease between consecutive turns sharing an epoch_id.
    by_epoch: dict[str, list[tuple[int, int]]] = {}
    for t in evidence:
        by_epoch.setdefault(str(t["context_epoch_id"]), []).append(
            (int(t.get("context_epoch_version") or 0),
             int(t.get("context_epoch_prefix_bytes") or 0))
        )
    monotonic_violations = 0
    for series in by_epoch.values():
        series.sort()
        for (_, prev_bytes), (_, curr_bytes) in zip(series, series[1:]):
            if curr_bytes < prev_bytes:
                monotonic_violations += 1

    # Output-boundary reuse requires three explicit digests to agree; the
    # proxy's context_output_boundary_match is corroboration only.
    echo_verified = sum(
        1 for art in artifacts
        if art.get("upstream_output_digest")
        and art.get("upstream_output_digest")
        == art.get("client_visible_digest") == art.get("next_client_echo_digest")
    )
    unverified_prediction = sum(
        1 for trace, art in zip(traces, artifacts)
        if trace.get("context_predicted_reuse_through_output") is True
        and not (
            art.get("upstream_output_digest")
            and art.get("upstream_output_digest")
            == art.get("client_visible_digest") == art.get("next_client_echo_digest")
        )
    )

    # Duplicates PREVENTED vs duplicates DELIVERED are distinct signals.
    duplicates_skipped = sum(
        int(t.get("context_capsule_duplicates_skipped") or 0) for t in evidence
    )
    duplicate_delivered = _delivered_duplicates(turns)
    delivered_revision_count = sum(
        len((a.get("delivered_revision_ids") or [])) for a in artifacts
    )

    first_ledger = next(
        (int(t.get("context_ledger_bytes") or 0) for t in evidence), 0
    )
    last_ledger = next(
        (int(t.get("context_ledger_bytes") or 0) for t in reversed(evidence)), 0
    )
    ledger_growth = max(last_ledger - first_ledger, 0)
    insertions = sum(int(a.get("insertion_count") or 0) for a in artifacts)
    transforms = sum(int(a.get("transform_count") or 0) for a in artifacts)
    transcript_bytes = sum(int(a.get("transcript_bytes") or 0) for a in artifacts)

    return {
        # Structural exact-prefix (computed oracle).
        "exact_prefix_computed_turns": len(computed),
        "exact_prefix_computed_success": computed_ok,
        "exact_prefix_computed_rate": (
            round(computed_ok / len(computed), 4) if computed else None
        ),
        # Corroborating proxy telemetry.
        "proxy_prefix_match_success_turns": exact_prefix_success,
        "proxy_non_rollover_scored_turns": len(non_rollover),
        "epoch_evidence_turns": len(evidence),
        "epochs_seen": len(by_epoch),
        # Duplicates prevented (positive telemetry, never a failure).
        "duplicate_revisions_skipped": duplicates_skipped,
        # Duplicates delivered (acceptance failure when > 0).
        "duplicate_delivered_revisions": duplicate_delivered,
        "delivered_revision_count": delivered_revision_count,
        "rollover_turns": len(rollovers),
        "rollover_rate": round(len(rollovers) / len(evidence), 4) if evidence else None,
        "rollover_reasons": dict(sorted(rollover_reason_counts.items())),
        "monotonic_prefix_violations": monotonic_violations,
        "output_echo_verified_turns": echo_verified,
        "output_boundary_unverified_predictions": unverified_prediction,
        "sparse_ledger_bytes_first": first_ledger,
        "sparse_ledger_bytes_last": last_ledger,
        "sparse_ledger_bytes_growth": ledger_growth,
        "insertion_operations": insertions,
        "transform_operations": transforms,
        "exact_tool_repeats_deduplicated": sum(
            int(t.get("context_exact_repeat_count") or 0) for t in evidence
        ),
        "exact_tool_repeat_chars_saved": sum(
            int(t.get("context_exact_repeat_chars_saved") or 0) for t in evidence
        ),
        "work_units": insertions + transforms,
        "transcript_bytes_total": transcript_bytes,
        "non_prefix_fallback_turns": sum(
            1 for t in evidence if t.get("context_epoch_prefix_match") is False
        ),
        "history_shaping_turns": sum(
            1 for t in evidence if t.get("history_shaped")
        ),
        "context_omission_turns": sum(
            1 for t in evidence
            if str(t.get("context_block_mode") or "off") != "off"
            and not (
                t.get("context_block_delivered")
                or t.get("relevant_context_delivered")
            )
        ),
    }


def _tool_envelope_parity(turns: list[dict]) -> dict:
    """Direct/treatment posture parity: tool-call presence must agree."""
    comparable = [
        (turn.get("direct", {}), turn.get("arm", {}))
        for turn in turns
        if isinstance(turn, dict) and "direct" in turn and "arm" in turn
    ]
    mismatches = sum(
        1 for direct, arm in comparable
        if bool(direct.get("has_tool_calls")) != bool(arm.get("has_tool_calls"))
    )
    return {
        "comparable_turns": len(comparable),
        "tool_envelope_mismatches": mismatches,
        "tool_envelope_parity": mismatches == 0 if comparable else None,
    }


def evaluate_epoch_acceptance(run: dict) -> dict:
    """Evaluate pre-registered Phase 5 acceptance criteria without network I/O.

    Per-turn fixtures may declare expectations under turn["expected"]:
      rollover (bool), revisions (int), local_rewrite (bool).
    """
    summary = summarize_epochs(run)
    turns = _turns(run)
    traces = _epoch_traces(turns)
    evidence = [t for t in traces if _has_epoch_evidence(t)]
    checks: dict[str, dict] = {}

    if not evidence:
        return {
            "verdict": INCONCLUSIVE,
            "checks": {"epoch_evidence": _check(
                INCONCLUSIVE, reason="no turns carried epoch trace evidence")},
            "summary": summary,
            "tool_envelope_parity": _tool_envelope_parity(turns),
        }

    # Exact prefix: computed structurally from offline artifacts. Proxy
    # context_epoch_prefix_match is reported separately as corroboration.
    computed_turns = summary["exact_prefix_computed_turns"]
    if computed_turns:
        checks["exact_prefix_non_rollover"] = _check(
            PASS if summary["exact_prefix_computed_success"] == computed_turns else FAIL,
            value=summary["exact_prefix_computed_success"],
            threshold=computed_turns,
            reason="" if summary["exact_prefix_computed_rate"] == 1.0
            else "previous outbound prompt is not an exact byte-prefix of the next "
                 "(or envelope digests diverged)",
        )
    else:
        checks["exact_prefix_non_rollover"] = _check(
            INCONCLUSIVE,
            reason="no scoreable non-rollover turns with structural prompt artifacts")

    # Duplicates DELIVERED fail; duplicates SKIPPED are positive telemetry and
    # are surfaced separately without gating the verdict.
    delivered_dupes = summary["duplicate_delivered_revisions"]
    checks["zero_duplicate_delivered_revisions"] = _check(
        PASS if not delivered_dupes else FAIL,
        value=delivered_dupes, threshold=[],
        reason="revision ids delivered more than once within an epoch"
        if delivered_dupes else "",
    )
    checks["duplicates_skipped_telemetry"] = _check(
        PASS, value=summary["duplicate_revisions_skipped"], threshold=None,
        reason="duplicates prevented are positive telemetry, not failures",
    )

    repeat_expectations: list[tuple[str, int, int]] = []
    for turn in turns:
        expected = turn.get("expected") or {}
        if "exact_tool_repeats" not in expected:
            continue
        repeat_expectations.append((
            str(expected.get("label") or turn.get("turn", "?")),
            int(expected["exact_tool_repeats"]),
            int(turn.get("trace", {}).get("context_exact_repeat_count") or 0),
        ))
    if repeat_expectations:
        missed = [item for item in repeat_expectations if item[1] != item[2]]
        checks["expected_exact_tool_repeats"] = _check(
            PASS if not missed else FAIL,
            value={"expected_vs_actual": repeat_expectations},
            threshold="each declared exact repeat is replaced before append",
            reason="known repeated tool payload was not deduplicated" if missed else "",
        )

    undeclared = sorted(
        reason for reason in summary["rollover_reasons"]
        if reason not in DECLARED_ROLLOVER_REASONS
    )
    checks["declared_rollovers_only"] = _check(
        PASS if not undeclared else FAIL,
        value=summary["rollover_reasons"], threshold=sorted(DECLARED_ROLLOVER_REASONS),
        reason=f"undeclared rollover reasons: {undeclared}" if undeclared else "",
    )

    checks["reusable_prefix_monotonic"] = _check(
        PASS if summary["monotonic_prefix_violations"] == 0 else FAIL,
        value=summary["monotonic_prefix_violations"], threshold=0,
    )

    # Reuse-through-output prediction requires raw upstream, client-visible,
    # and next-client-echo digests all equal (three-way agreement computed
    # here; context_output_boundary_match alone is insufficient).
    checks["output_boundary_gated"] = _check(
        PASS if summary["output_boundary_unverified_predictions"] == 0 else FAIL,
        value=summary["output_boundary_unverified_predictions"], threshold=0,
        reason="reuse-through-output predicted without three-way digest agreement"
        if summary["output_boundary_unverified_predictions"] else "",
    )

    # Expected file/lifecycle changes yield exactly the expected revision count.
    revision_expectations: list[tuple[str, int, int]] = []
    seen_versions: dict[str, set[int]] = {}
    for turn in turns:
        expected = turn.get("expected") or {}
        trace = turn.get("trace", {})
        eid = str(trace.get("context_epoch_id") or "")
        if eid:
            seen_versions.setdefault(eid, set()).add(
                int(trace.get("context_epoch_version") or 0))
        if "revisions" in expected:
            actual = len(seen_versions.get(str(expected.get("epoch_id") or eid), set()))
            revision_expectations.append((
                str(expected.get("label") or turn.get("turn", "?")),
                int(expected["revisions"]), actual,
            ))
    if revision_expectations:
        bad = [item for item in revision_expectations if item[1] != item[2]]
        checks["expected_revisions_exact"] = _check(
            PASS if not bad else FAIL,
            value={"expected_vs_actual": revision_expectations},
            threshold="each declared expectation matches observed distinct versions",
        )
    else:
        checks["expected_revisions_exact"] = _check(
            INCONCLUSIVE, reason="no per-turn revision expectations declared")

    # Local response rewrite must never predict reuse through output.
    rewrite_predictions = sum(
        1 for turn in turns
        if (turn.get("expected") or {}).get("local_rewrite")
        and turn.get("trace", {}).get("context_predicted_reuse_through_output") is True
    )
    checks["local_rewrite_no_output_reuse"] = _check(
        PASS if rewrite_predictions == 0 else FAIL,
        value=rewrite_predictions, threshold=0,
    )

    # Sparse-ledger growth scales with explicit insertions/transforms from the
    # offline artifacts, NOT with transcript bytes.
    work_units = summary["work_units"]
    per_work_unit_cap = run.get("ledger_bytes_per_insertion_cap")
    if per_work_unit_cap and work_units > 0 and summary["insertion_operations"] >= 0:
        per_work_unit = summary["sparse_ledger_bytes_growth"] / work_units
        transcript_ratio = (
            summary["sparse_ledger_bytes_growth"] / summary["transcript_bytes_total"]
            if summary["transcript_bytes_total"] else None
        )
        checks["sparse_ledger_scaling"] = _check(
            PASS if per_work_unit <= float(per_work_unit_cap) else FAIL,
            value={
                "ledger_bytes_per_work_unit": round(per_work_unit, 2),
                "transcript_bytes_total": summary["transcript_bytes_total"],
                "ledger_growth_per_transcript_byte": (
                    round(transcript_ratio, 6) if transcript_ratio is not None else None
                ),
            },
            threshold=per_work_unit_cap,
        )
    else:
        checks["sparse_ledger_scaling"] = _check(
            INCONCLUSIVE, reason="no ledger cap or no artifact work units to scale against")

    parity = _tool_envelope_parity(turns)
    if parity["comparable_turns"]:
        checks["posture_parity"] = _check(
            PASS if parity["tool_envelope_mismatches"] == 0 else FAIL,
            value=parity["tool_envelope_mismatches"], threshold=0,
        )
    else:
        checks["posture_parity"] = _check(
            INCONCLUSIVE, reason="no paired direct/arm turns")

    marker = run.get("cache_marker_expected")
    marker_ok = all(
        marker in str(turn.get("session_id", "")) for turn in turns
    ) if marker and turns else None
    checks["stable_arm_markers"] = (
        _check(PASS, value=marker, threshold=marker)
        if marker_ok else
        _check(INCONCLUSIVE, reason="no cache marker expectation supplied")
        if marker_ok is None else
        _check(FAIL, value=marker, threshold=marker,
               reason="a session id is missing the expected cache marker")
    )

    restart = run.get("restart") or {}
    if restart.get("oracle_source") == "declared":
        independent = (
            restart.get("current_task_score") is not None
            and restart.get("next_action_score") is not None
            and "current_task" in restart and "next_action" in restart
        )
        checks["restart_independent_oracle"] = _check(
            PASS if independent else FAIL,
            value={
                "current_task_score": restart.get("current_task_score"),
                "next_action_score": restart.get("next_action_score"),
            },
            threshold="both fields scored against declared oracle independently",
        )
    else:
        checks["restart_independent_oracle"] = _check(
            INCONCLUSIVE, reason="restart oracle was not declared for this run")

    statuses = [c["status"] for c in checks.values()]
    verdict = (
        FAIL if FAIL in statuses
        else PASS if all(s == PASS for s in statuses)
        else INCONCLUSIVE
    )
    return {
        "verdict": verdict,
        "checks": checks,
        "summary": summary,
        "tool_envelope_parity": parity,
    }


__all__ = [
    "DECLARED_ROLLOVER_REASONS",
    "EPOCH_TRACE_FIELDS",
    "OFFLINE_ARTIFACT_FIELDS",
    "compute_exact_prefix",
    "evaluate_epoch_acceptance",
    "summarize_epochs",
]
