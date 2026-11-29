"""Tests for the facet-ladder baselines (BM25, fusion; non-Menhir comparators)."""

from __future__ import annotations

from archolith_bench.retrieval.facet.baselines import (
    BM25,
    rank_from_scores,
    rrf_fuse,
    tokenize,
)
from archolith_bench.retrieval.facet.models import Memory, MemoryFacetSet


def _mem(mid: str, text: str, **facets) -> Memory:
    return Memory(mid, text, MemoryFacetSet(**facets))


def test_tokenize_lowercases_and_splits_identifiers() -> None:
    assert tokenize("Fix Recall_Service.py") == ["fix", "recall_service", "py"]


def test_bm25_ranks_term_match_first() -> None:
    corpus = [
        _mem("a", "cosine similarity floor in recall"),
        _mem("b", "ingest pipeline stamping episodes"),
    ]
    scores = BM25(corpus).score("cosine floor recall")
    assert scores["a"] > scores["b"]


def test_rank_from_scores_drops_zero_and_sorts() -> None:
    ranked = rank_from_scores({"a": 0.0, "b": 2.0, "c": 1.0})
    assert ranked == ["b", "c"]


def test_rrf_fuse_rewards_agreement() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["a", "c", "b"]])
    assert fused[0] == "a"
    assert set(fused) == {"a", "b", "c"}
