"""Tests for the intent benchmark (menhir IntentOracle, Phase 4).

The classifier, role deriver, affinity matrix and IntentOracle are Menhir's own code
(covered by Menhir's tests); these tests cover the bench-side pieces: the forced-intent
shim, the runner wiring over Menhir's oracle stack, the validator and the embedders.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from menhir.domain.oracles import CandidateMemory, OraclePolarity, QueryContext
from menhir.domain.query_intent import TaskIntent
from menhir.services.retrieval_oracles import IntentOracle

from archolith_bench.retrieval.intent.forced import ForcedIntentOracle
from archolith_bench.retrieval.intent.models import IntentFixture
from archolith_bench.retrieval.intent.runner import _ALL_INTENTS, IntentBenchmarkRunner

FIXTURE = Path(__file__).resolve().parent.parent / "archolith_bench" / "retrieval" / "intent" / "fixtures" / "intent_floor_corpus.json"


# --- forced-intent shim (bench-side) ----------------------------------------

def test_forced_oracle_without_intent_is_menhirs_oracle() -> None:
    ctx = QueryContext(text="why is the floor failing")
    cand = CandidateMemory(id="f", content="x", metadata={"artifact_type": "failure"})
    assert isinstance(ForcedIntentOracle(), IntentOracle)
    assert ForcedIntentOracle().evaluate(ctx, cand) == IntentOracle().evaluate(ctx, cand)


def test_forced_oracle_overrides_only_the_intent() -> None:
    # Query text says "debug" (prefers failure); forcing EXPLAIN_DECISION must flip to decision.
    ctx = QueryContext(text="why is the floor failing")
    failure = CandidateMemory(id="f", content="x", metadata={"artifact_type": "failure"})
    decision = CandidateMemory(id="d", content="x", metadata={"artifact_type": "decision"})
    forced = ForcedIntentOracle(TaskIntent.EXPLAIN_DECISION)
    assert forced.evaluate(ctx, decision).probability > forced.evaluate(ctx, failure).probability
    assert forced.evaluate(ctx, decision).polarity is not OraclePolarity.CONTRADICT
    assert forced.name == IntentOracle.name


def test_all_intents_derive_from_menhir_taskintent() -> None:
    assert set(_ALL_INTENTS) == set(TaskIntent) - {TaskIntent.UNDERSTAND_SYSTEM}


def test_intent_arm_changes_ranking_vs_no_intent_control() -> None:
    fx = IntentFixture.from_file(FIXTURE)
    runner = IntentBenchmarkRunner(fx)
    differs = [q.id for q in fx.queries if runner._rank_full_no_intent(q.text) != runner._rank_intent(q.text)]
    assert differs, "the intent arm must differ from the no-intent control on at least one query"


# --- end-to-end -------------------------------------------------------------

def test_fixture_loads() -> None:
    fx = IntentFixture.from_file(FIXTURE)
    assert fx.memories and fx.queries and fx.no_harm_queries


def test_ladder_graduates() -> None:
    art = IntentBenchmarkRunner(IntentFixture.from_file(FIXTURE)).run()
    ic = art["intent_correct_at_1"]
    assert ic["intent_on"] > ic["oracle_default_no_intent"]   # beats Menhir's default stack
    assert art["determinism"] == 1.0
    assert art["promotion_gate"]["graduates"] is True


def test_bench_prototype_is_separate_and_not_gating() -> None:
    art = IntentBenchmarkRunner(IntentFixture.from_file(FIXTURE)).run()
    (proto,) = art["bench_prototypes"]
    assert proto["menhir"] is False and proto["status"] == "investigate"
    assert 0.0 <= proto["intent_correct_at_1_no_intent"] <= 1.0
    assert "bench_prototypes" not in art["promotion_gate"]
    assert "bench" not in " ".join(art["intent_correct_at_1"])


# --- validator --------------------------------------------------------------

def test_validator_clean_on_shipped_fixture() -> None:
    from archolith_bench.retrieval.intent.validate import has_errors, validate_intent_fixture
    findings = validate_intent_fixture(IntentFixture.from_file(FIXTURE))
    assert not has_errors(findings)


def test_validator_flags_single_role_corpus() -> None:
    from archolith_bench.retrieval.intent.models import IntentMemory, IntentQuery
    from archolith_bench.retrieval.intent.validate import validate_intent_fixture
    fx = IntentFixture(
        name="x", description="",
        memories=[IntentMemory(id=f"m{i}", text="floor recall topic", artifact_type="reference") for i in range(3)],
        queries=[IntentQuery(id="q", text="why is the floor failing")],
    )
    codes = {f.code for f in validate_intent_fixture(fx)}
    assert "SINGLE-ROLE-CORPUS" in codes
    assert "NO-PREFERRED-ROLE" in codes  # debug prefers no reference-only corpus role


MULTI_TOPIC = Path(__file__).resolve().parent.parent / "archolith_bench" / "retrieval" / "intent" / "fixtures" / "intent_multi_topic_corpus.json"


def test_multi_topic_validates_and_graduates() -> None:
    from archolith_bench.retrieval.intent.validate import has_errors, validate_intent_fixture
    fx = IntentFixture.from_file(MULTI_TOPIC)
    assert not has_errors(validate_intent_fixture(fx))
    art = IntentBenchmarkRunner(fx).run()
    # role carried by metadata only -> embedder-invariant; shuffle must collapse below intent_on
    assert art["promotion_gate"]["graduates"] is True
    ic = art["intent_correct_at_1"]
    assert ic["shuffle_ablation"] < ic["intent_on"]
    assert ic["intent_on"] > ic["oracle_default_no_intent"]


# --- embedder (hermetic math; network test skips when offline) ---------------

def test_embedder_cosine_and_clamp() -> None:
    from archolith_bench.retrieval.intent.embedder import LMStudioEmbeddingScorer
    s = LMStudioEmbeddingScorer()
    s._cache["search_query: a"] = [1.0, 0.0]
    s._cache["search_document: a"] = [1.0, 0.0]
    s._cache["search_document: b"] = [0.0, 1.0]
    assert s.similarity("a", "a") == 1.0          # identical -> cosine 1
    assert s.similarity("a", "b") == 0.0          # orthogonal -> clamped to 0


def test_embedder_live_or_skip() -> None:
    from archolith_bench.retrieval.intent.embedder import EmbedderUnavailable, LMStudioEmbeddingScorer
    s = LMStudioEmbeddingScorer()
    try:
        sim = s.similarity("source aware floor recall", "source aware floor recall")
    except EmbedderUnavailable:
        pytest.skip("embedding endpoint offline")
    assert 0.0 <= sim <= 1.0


def test_validator_flags_dangling_and_mismatch() -> None:
    from archolith_bench.retrieval.intent.models import IntentMemory, IntentQuery
    from archolith_bench.retrieval.intent.validate import has_errors, validate_intent_fixture
    fx = IntentFixture(
        name="x", description="",
        memories=[
            IntentMemory(id="dec", text="floor recall decision", artifact_type="decision"),
            IntentMemory(id="fail", text="floor recall failure", artifact_type="failure"),
            IntentMemory(id="bench", text="floor recall benchmark", artifact_type="benchmark"),
        ],
        queries=[
            IntentQuery(id="q_bad", text="why did we choose the floor", expected_top="ghost"),  # dangling
            IntentQuery(id="q_mis", text="why did we choose the floor", expected_top="fail"),    # explain->failure not preferred
        ],
    )
    findings = validate_intent_fixture(fx)
    codes = {f.code for f in findings}
    assert has_errors(findings)
    assert "DANGLING-EXPECTED" in codes
    assert "EXPECTED-TOP-MISMATCH" in codes
