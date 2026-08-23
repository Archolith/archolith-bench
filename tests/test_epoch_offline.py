"""Table-driven offline fixtures for Phase 5 epoch evidence scoring.

Fixtures carry the offline structural artifact schema (canonical outbound
prompts, envelope/output digests, delivered revision ids, explicit work
counters) plus proxy TurnTrace fields as corroborating evidence.
"""

from __future__ import annotations

import copy
import socket

from archolith_bench.suites.epoch_offline import (
    EPOCH_TRACE_FIELDS,
    OFFLINE_ARTIFACT_FIELDS,
    compute_exact_prefix,
    evaluate_epoch_acceptance,
    summarize_epochs,
)

FAIL = "FAIL"


def _trace(**overrides) -> dict:
    trace = {field: None for field in EPOCH_TRACE_FIELDS}
    trace.update({
        "context_epoch_id": "e1",
        "context_epoch_version": 1,
        "context_epoch_turn": 1,
        "context_epoch_started": False,
        "context_epoch_rollover_reason": "",
        "context_epoch_prefix_bytes": 1000,
        "context_epoch_prefix_match": True,
        "context_capsule_items": 2,
        "context_capsule_tokens": 64,
        "context_capsule_duplicates_skipped": 0,
        "context_cursor_from_turn": 1,
        "context_cursor_to_turn": 2,
        "context_ledger_bytes": 200,
        "context_transform_count": 1,
        "context_exact_repeat_count": 0,
        "context_exact_repeat_chars_saved": 0,
        "context_client_head_length": 3,
        "context_client_tail_length": 2,
        "context_output_boundary_match": True,
        "context_predicted_reuse_through_output": False,
    })
    trace.update(overrides)
    return trace


def _artifact(
    prompt: str,
    *,
    envelope_digest: str = "env-1",
    upstream_output_digest: str | None = None,
    client_visible_digest: str | None = None,
    next_client_echo_digest: str | None = None,
    delivered_revision_ids: list[str] | None = None,
    insertion_count: int = 1,
    transform_count: int = 0,
    transcript_bytes: int = 500,
) -> dict:
    return {
        "outbound_prompt": prompt,
        "envelope_digest": envelope_digest,
        "upstream_output_digest": upstream_output_digest,
        "client_visible_digest": client_visible_digest,
        "next_client_echo_digest": next_client_echo_digest,
        "delivered_revision_ids": list(delivered_revision_ids or []),
        "insertion_count": insertion_count,
        "transform_count": transform_count,
        "transcript_bytes": transcript_bytes,
    }


def _turn(trace: dict, *, probe: bool = False, direct_tools: bool = False,
          arm_tools: bool | None = None, expected: dict | None = None,
          session_id: str = "bench-proxy_plus_filter_append_epoch-epoch-p5-s1",
          artifact: dict | None = None) -> dict:
    return {
        "direct": {"has_tool_calls": direct_tools},
        "arm": {"has_tool_calls": direct_tools if arm_tools is None else arm_tools},
        "trace": {**trace, "bench_probe": probe},
        "session_id": session_id,
        "artifact": artifact if artifact is not None else _artifact("p"),
        **({"expected": expected} if expected else {}),
    }


def _base_run(turns: list[dict], **run_overrides) -> dict:
    run = {
        "arm": "proxy_plus_filter_append_epoch",
        "cache_marker_expected": "epoch-p5",
        "turns": turns,
        "restart": {
            "oracle_source": "declared",
            "current_task": "migrate the ordering module",
            "next_action": "rerun the test suite",
            "current_task_score": 1.0,
            "next_action_score": 0.75,
        },
        "ledger_bytes_per_insertion_cap": 512,
    }
    run.update(run_overrides)
    return run


def test_known_exact_tool_repeat_is_gated_and_savings_reported() -> None:
    turns = [
        _turn(
            _trace(context_epoch_version=1, context_epoch_started=True),
            artifact=_artifact("first\n"),
        ),
        _turn(
            _trace(
                context_epoch_version=2,
                context_exact_repeat_count=1,
                context_exact_repeat_chars_saved=8192,
            ),
            artifact=_artifact("first\nmarker\n"),
            expected={"exact_tool_repeats": 1, "label": "models.py reread"},
        ),
    ]

    result = evaluate_epoch_acceptance(_base_run(turns))

    assert result["checks"]["expected_exact_tool_repeats"]["status"] == "PASS"
    assert result["summary"]["exact_tool_repeats_deduplicated"] == 1
    assert result["summary"]["exact_tool_repeat_chars_saved"] == 8192


def test_known_exact_tool_repeat_missing_fails_immediately() -> None:
    turns = [
        _turn(
            _trace(context_epoch_version=1, context_epoch_started=True),
            artifact=_artifact("first\n"),
        ),
        _turn(
            _trace(context_epoch_version=2, context_exact_repeat_count=0),
            artifact=_artifact("first\nfull-repeat\n"),
            expected={"exact_tool_repeats": 1, "label": "models.py reread"},
        ),
    ]

    result = evaluate_epoch_acceptance(_base_run(turns))

    check = result["checks"]["expected_exact_tool_repeats"]
    assert check["status"] == FAIL
    assert "not deduplicated" in check["reason"]


VECTORS: list[dict] = [
    {
        # Ordinary extension: canonical prompts are byte-prefixes of the
        # next turn's prompt and envelopes are identical every turn.
        "name": "ordinary_extension",
        "turns": [
            _turn(_trace(context_epoch_version=1, context_epoch_turn=1,
                         context_epoch_started=True),
                  artifact=_artifact("turn-one\n")),
            _turn(_trace(context_epoch_version=2, context_epoch_turn=2,
                         context_epoch_prefix_bytes=1500),
                  artifact=_artifact("turn-one\nturn-two\n")),
            _turn(_trace(context_epoch_version=3, context_epoch_turn=3,
                         context_epoch_prefix_bytes=2000),
                  artifact=_artifact("turn-one\nturn-two\nturn-three\n"),
                  expected={"revisions": 3, "label": "ordinary extension"}),
        ],
        "expect_summary": {
            "epoch_evidence_turns": 3,
            "exact_prefix_computed_rate": 1.0,
            "duplicate_delivered_revisions": [],
            "rollover_turns": 0,
            "monotonic_prefix_violations": 0,
            "non_prefix_fallback_turns": 0,
        },
        "expect_checks_pass": True,
    },
    {
        # One capsule delivered, no update on the next turn (same version).
        "name": "one_capsule_no_update",
        "turns": [
            _turn(_trace(),
                  artifact=_artifact("a\n", delivered_revision_ids=["r1"])),
            _turn(_trace(context_epoch_version=1),
                  artifact=_artifact("a\nb\n", delivered_revision_ids=[])),
        ],
        "expect_summary": {
            "exact_prefix_computed_rate": 1.0,
            "delivered_revision_count": 1,
        },
        "expect_checks_pass": True,
    },
    {
        # Duplicates PREVENTED (skipped) are positive telemetry and pass.
        "name": "skipped_duplicate_still_passes",
        "turns": [
            _turn(_trace(),
                  artifact=_artifact("a\n", delivered_revision_ids=["r1"])),
            _turn(_trace(context_epoch_version=1,
                         context_capsule_duplicates_skipped=2),
                  artifact=_artifact("a\nb\n")),
        ],
        "expect_summary": {
            "duplicate_revisions_skipped": 2,
            "duplicate_delivered_revisions": [],
        },
        "expect_checks_pass": True,
    },
    {
        # An actually repeated DELIVERED revision id within one epoch fails.
        "name": "delivered_duplicate_fails",
        "turns": [
            _turn(_trace(),
                  artifact=_artifact("a\n", delivered_revision_ids=["r1"])),
            _turn(_trace(context_epoch_version=2),
                  artifact=_artifact("a\nb\n", delivered_revision_ids=["r1"])),
        ],
        "expect_summary": {"duplicate_delivered_revisions": ["r1"]},
        "expect_checks_fail": ["zero_duplicate_delivered_revisions"],
    },
    {
        # DSML retry: structured dispatch failed, prompt went off-prefix.
        "name": "dsml_retry",
        "turns": [
            _turn(_trace(), artifact=_artifact("stable-prefix\n")),
            _turn(_trace(context_epoch_prefix_match=False),
                  artifact=_artifact("rewritten-divergent-prompt\n")),
        ],
        "expect_summary": {"non_prefix_fallback_turns": 1},
        "expect_checks_fail": ["exact_prefix_non_rollover"],
    },
    {
        # Transport retry / failed dispatch: no trace evidence for that turn.
        "name": "transport_retry_failed_dispatch",
        "turns": [
            _turn(_trace(), artifact=_artifact("a\n")),
            _turn({**_trace(), "context_epoch_id": "", "context_epoch_version": 0},
                  artifact=_artifact("a\nb\n")),
        ],
        "expect_summary": {
            "epoch_evidence_turns": 1,
            "proxy_non_rollover_scored_turns": 1,
        },
        "expect_checks_pass": False,
    },
    {
        # Clean stream: raw upstream, client-visible, and next-client-echo
        # digests all agree; reuse through output is trustworthy.
        "name": "clean_stream",
        "turns": [
            _turn(_trace(), artifact=_artifact(
                "a\n", upstream_output_digest="out-1",
                client_visible_digest="out-1", next_client_echo_digest="out-1")),
            _turn(_trace(context_epoch_version=2), artifact=_artifact("a\nb\n")),
        ],
        "expect_summary": {
            "output_echo_verified_turns": 1,
            "output_boundary_unverified_predictions": 0,
        },
        "expect_checks_pass": True,
    },
    {
        # Partial stream: three-way digests disagree; prediction must be
        # absent -- disagreement fails even if the proxy flag claims a match.
        "name": "partial_stream",
        "turns": [
            _turn(_trace(context_output_boundary_match=True),
                  artifact=_artifact(
                      "a\n", upstream_output_digest="raw-1",
                      client_visible_digest="vis-1", next_client_echo_digest="echo-1")),
        ],
        "expect_summary": {"output_echo_verified_turns": 0},
        "expect_checks_fail": ["output_boundary_gated"],
        "mutate": lambda t: t[0]["trace"].update(
            context_predicted_reuse_through_output=True),
    },
    {
        # Local response rewrite in-epoch must never predict output reuse.
        "name": "local_rewrite",
        "turns": [
            _turn(_trace(context_transform_count=3,
                         context_predicted_reuse_through_output=False),
                  artifact=_artifact("a\n", insertion_count=3, transform_count=0,
                                     transcript_bytes=400),
                  expected={"local_rewrite": True}),
        ],
        "expect_summary": {"work_units": 3},
        "expect_checks_pass": True,
    },
    {
        # Real rollover label (token_ceiling): declared trigger, new epoch.
        "name": "rollover_full_history",
        "turns": [
            _turn(_trace(context_epoch_id="e1", context_epoch_version=4,
                         context_epoch_rollover_reason="token_ceiling"),
                  artifact=_artifact("e1-final\n")),
            _turn(_trace(context_epoch_id="e2", context_epoch_version=1,
                         context_epoch_turn=2, context_epoch_started=True,
                         context_epoch_prefix_bytes=300),
                  artifact=_artifact("e2-start\n")),
            _turn(_trace(context_epoch_id="e2", context_epoch_version=2,
                         context_epoch_turn=3, context_epoch_prefix_bytes=600),
                  artifact=_artifact("e2-start\ne2-more\n")),
        ],
        "expect_summary": {
            "rollover_turns": 1,
            "rollover_reasons": {"token_ceiling": 1},
            "epochs_seen": 2,
            "monotonic_prefix_violations": 0,
            "exact_prefix_computed_rate": 1.0,
        },
        "expect_checks_pass": True,
    },
    {
        # Missing/ambiguous anchor: prefix_match unknown -> not scoreable.
        "name": "missing_anchor",
        "turns": [_turn(_trace(context_epoch_prefix_match=None),
                        artifact=_artifact("a\n"))],
        "expect_summary": {"proxy_non_rollover_scored_turns": 0},
        "expect_checks_inconclusive": ["exact_prefix_non_rollover"],
    },
    {
        # Envelope change (real proxy label): declared rollover trigger.
        "name": "envelope_change",
        "turns": [
            _turn(_trace(context_epoch_rollover_reason="envelope_changed"),
                  artifact=_artifact("pre-envelope-change\n", envelope_digest="env-a")),
            _turn(_trace(context_epoch_version=2, context_epoch_turn=2),
                  artifact=_artifact("pre-envelope-change\npost\n",
                                     envelope_digest="env-b")),
        ],
        "expect_summary": {"rollover_reasons": {"envelope_changed": 1}},
        "expect_checks_pass": True,
    },
    {
        # Probe isolation: bench-probe turns never enter epoch evidence.
        "name": "probe_isolation",
        "turns": [
            _turn(_trace(), probe=True, artifact=_artifact("probe-prompt\n")),
            _turn(_trace(), artifact=_artifact("base\n")),
            _turn(_trace(context_epoch_version=2), artifact=_artifact("base\nnext\n")),
        ],
        "expect_summary": {"epoch_evidence_turns": 2},
        "expect_checks_pass": True,
    },
    {
        # Explicit lifecycle delivery vs omission.
        "name": "explicit_lifecycle_vs_omission",
        "build": lambda: [
            _turn({**_trace(), "context_block_mode": "auto",
                   "context_block_delivered": True,
                   "relevant_context_delivered": True,
                   "history_shaped": False},
                  artifact=_artifact("lifecycle-a\n")),
            _turn({**_trace(), "context_block_mode": "auto",
                   "context_block_delivered": False,
                   "relevant_context_delivered": False,
                   "history_shaped": False},
                  artifact=_artifact("lifecycle-a\nlifecycle-b\n")),
        ],
        "expect_summary": {
            "context_omission_turns": 1,
            "history_shaping_turns": 0,
            "exact_prefix_computed_rate": 1.0,
        },
        "expect_checks_pass": True,
    },
    {
        # Irreducible capacity: sparse ledger scaling against explicit
        # insertion/transform counters.
        "name": "irreducible_capacity",
        "turns": [
            _turn(_trace(context_ledger_bytes=100),
                  artifact=_artifact("sparse-a\n", insertion_count=1,
                                     transform_count=0, transcript_bytes=300)),
            _turn(_trace(context_ledger_bytes=250, context_epoch_version=2),
                  artifact=_artifact("sparse-a\nsparse-b\n", insertion_count=1,
                                     transform_count=1, transcript_bytes=600)),
        ],
        "expect_summary": {
            "sparse_ledger_bytes_growth": 150,
            "work_units": 3,
            "insertion_operations": 2,
            "transform_operations": 1,
        },
        "expect_checks_pass": True,
    },
]


def _materialize(vector: dict) -> dict:
    turns = copy.deepcopy(vector["build"]()) if vector.get("build") \
        else copy.deepcopy(vector["turns"])
    if vector.get("pre_mutate"):
        turns = vector["pre_mutate"](turns)
    if vector.get("post_add"):
        turns = vector["post_add"](turns)
    if vector.get("mutate"):
        vector["mutate"](turns)
    return _base_run([dict(t, trace={**t["trace"]}) for t in turns])


def test_all_core_vectors_present() -> None:
    names = {v["name"] for v in VECTORS}
    assert names == {
        "ordinary_extension", "one_capsule_no_update",
        "skipped_duplicate_still_passes", "delivered_duplicate_fails",
        "dsml_retry", "transport_retry_failed_dispatch", "clean_stream",
        "partial_stream", "local_rewrite", "rollover_full_history",
        "missing_anchor", "envelope_change", "probe_isolation",
        "explicit_lifecycle_vs_omission", "irreducible_capacity",
    }


def test_table_driven_vectors() -> None:
    for vector in VECTORS:
        run = _materialize(vector)
        summary = summarize_epochs(run)
        for key, value in vector.get("expect_summary", {}).items():
            assert summary[key] == value, f"{vector['name']}.{key}: {summary[key]} != {value}"

        result = evaluate_epoch_acceptance(run)
        for key in vector.get("expect_checks_fail", []):
            assert result["checks"][key]["status"] == "FAIL", f"{vector['name']}.{key}"
        for key in vector.get("expect_checks_inconclusive", []):
            assert result["checks"][key]["status"] == "INCONCLUSIVE", f"{vector['name']}.{key}"
        if vector.get("expect_checks_pass"):
            failing = {
                k: c for k, c in result["checks"].items() if c["status"] == "FAIL"
            }
            assert not failing, f"{vector['name']}: unexpected failures {failing}"


def test_acceptance_full_pass_and_verdict() -> None:
    run = _materialize(next(v for v in VECTORS if v["name"] == "ordinary_extension"))
    result = evaluate_epoch_acceptance(run)
    assert result["verdict"] == "PASS"
    assert all(c["status"] == "PASS" for c in result["checks"].values())


def test_exact_prefix_byte_equality_failure_detected() -> None:
    """A later prompt missing prior bytes fails even when the proxy claims a match."""
    run = _materialize(next(v for v in VECTORS if v["name"] == "ordinary_extension"))
    run["turns"][2]["artifact"]["outbound_prompt"] = "truncated\n"
    run["turns"][2]["trace"]["context_epoch_prefix_match"] = True
    check = evaluate_epoch_acceptance(run)["checks"]["exact_prefix_non_rollover"]
    assert check["status"] == FAIL


def test_envelope_divergence_fails_exact_prefix() -> None:
    run = _materialize(next(v for v in VECTORS if v["name"] == "ordinary_extension"))
    run["turns"][2]["artifact"]["envelope_digest"] = "env-changed"
    check = evaluate_epoch_acceptance(run)["checks"]["exact_prefix_non_rollover"]
    assert check["status"] == "FAIL"


def test_duplicate_delivered_revision_fails_but_skipped_does_not() -> None:
    good = _materialize(next(v for v in VECTORS if v["name"] == "skipped_duplicate_still_passes"))
    checks = evaluate_epoch_acceptance(good)["checks"]
    assert checks["zero_duplicate_delivered_revisions"]["status"] == "PASS"
    bad = _materialize(next(v for v in VECTORS if v["name"] == "delivered_duplicate_fails"))
    result = evaluate_epoch_acceptance(bad)
    assert result["checks"]["zero_duplicate_delivered_revisions"]["status"] == "FAIL"
    assert result["verdict"] == "FAIL"


def test_unknown_rollover_reason_fails() -> None:
    run = _materialize(next(v for v in VECTORS if v["name"] == "rollover_full_history"))
    run["turns"][0]["trace"]["context_epoch_rollover_reason"] = "vibes"
    result = evaluate_epoch_acceptance(run)
    assert result["checks"]["declared_rollovers_only"]["status"] == "FAIL"


def test_declared_labels_accepted() -> None:
    from archolith_bench.suites.epoch_offline import DECLARED_ROLLOVER_REASONS

    for label in (
        "new_epoch", "explicit_reset", "client_history_divergence",
        "client_history_diverged", "client_head_mismatch",
        "client_tail_mismatch", "client_tail_ambiguous",
        "envelope_changed", "request_envelope_changed",
        "prompt_digest_mismatch", "token_ceiling", "context_budget",
        "stale_context_pending", "task_pivot_pending",
    ):
        assert label in DECLARED_ROLLOVER_REASONS
    for invented in (
        "client_head_divergence", "client_tail_divergence", "client_ambiguity",
        "capacity", "stale_fraction", "envelope_change",
    ):
        assert invented not in DECLARED_ROLLOVER_REASONS


def test_output_echo_requires_three_way_agreement() -> None:
    run = _materialize(next(v for v in VECTORS if v["name"] == "clean_stream"))
    run["turns"][0]["trace"]["context_predicted_reuse_through_output"] = True
    assert evaluate_epoch_acceptance(run)["checks"]["output_boundary_gated"]["status"] == "PASS"
    run["turns"][0]["artifact"]["next_client_echo_digest"] = "drifted"
    assert evaluate_epoch_acceptance(run)["checks"]["output_boundary_gated"]["status"] == "FAIL"


def test_sparse_scaling_short_vs_long_transcript() -> None:
    def _run(transcript_bytes_per_turn: int) -> dict:
        base = _materialize(
            next(v for v in VECTORS if v["name"] == "irreducible_capacity"))
        for turn in base["turns"]:
            turn["artifact"]["transcript_bytes"] = transcript_bytes_per_turn
        return base

    short = summarize_epochs(_run(300))
    long = summarize_epochs(_run(900_000))
    assert short["sparse_ledger_bytes_growth"] == long["sparse_ledger_bytes_growth"] == 150
    assert long["transcript_bytes_total"] > short["transcript_bytes_total"] * 100
    for run in (_run(300), _run(900_000)):
        check = evaluate_epoch_acceptance(run)["checks"]["sparse_ledger_scaling"]
        assert check["status"] == "PASS"
        assert check["value"]["ledger_bytes_per_work_unit"] == 50.0


def test_tool_envelope_parity_mismatch_fails() -> None:
    run = _materialize(next(v for v in VECTORS if v["name"] == "ordinary_extension"))
    run["turns"][0] = {**run["turns"][0], "arm": {"has_tool_calls": True}}
    result = evaluate_epoch_acceptance(run)
    assert result["checks"]["posture_parity"]["status"] == "FAIL"
    assert result["tool_envelope_parity"]["tool_envelope_mismatches"] == 1


def test_missing_cache_marker_fails() -> None:
    run = _materialize(next(v for v in VECTORS if v["name"] == "ordinary_extension"))
    run["turns"][0]["session_id"] = "bench-other-arm-9"
    assert evaluate_epoch_acceptance(run)["checks"]["stable_arm_markers"]["status"] == "FAIL"


def test_artifact_schema_fields_are_canonical() -> None:
    art = _artifact("x")
    assert set(art) == set(OFFLINE_ARTIFACT_FIELDS)


def test_evaluator_never_uses_network(monkeypatch) -> None:
    def deny(*args, **kwargs):
        raise AssertionError("offline evaluator attempted network access")

    monkeypatch.setattr(socket.socket, "connect", deny)
    run = _materialize(next(v for v in VECTORS if v["name"] == "ordinary_extension"))
    assert evaluate_epoch_acceptance(copy.deepcopy(run))["verdict"] == "PASS"


def test_trace_preservation_keeps_exact_proxy_names() -> None:
    from archolith_bench.suites.proxy import _preserve_dual_lane_trace

    raw = _trace()
    narrowed = _preserve_dual_lane_trace(raw, {"assembly_mode": "curator"})
    for field in EPOCH_TRACE_FIELDS:
        assert narrowed[field] == raw[field], field


def test_compute_exact_prefix_reports_pairwise_results() -> None:
    run = _materialize(next(v for v in VECTORS if v["name"] == "ordinary_extension"))
    results = [r for r in compute_exact_prefix(run["turns"]) if r is not None]
    assert results == [("exact_prefix", True), ("exact_prefix", True)]
