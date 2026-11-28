"""Offline checks for the reduced Luna summary."""

from __future__ import annotations

from copy import deepcopy
import unittest

from corpus import load_corpus, load_key
from summarize_luna import assess_answer, summarize


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.story = next(story for story in load_corpus("holdout")
                          if story["id"] == "copperfern-lost")
        self.key = load_key(self.story["id"])
        self.record = {
            "story_id": self.story["id"], "arm": "erase",
            "intervention": {"exercised": True},
            "receipts": {"A": {"uuid": "original", "twin": "resolved"}},
            "checkpoints": {"settled": {"complete": False}},
        }
        for checkpoint, phase in (("before", "before"), ("restart", "after")):
            self.record["checkpoints"][checkpoint] = {
                "complete": True, "residue": (2 if checkpoint == "before" else 0),
                "answers": {
                    probe: {"value": expected["value"],
                            "sources": next(iter(expected["supports"]), [])}
                    for probe, expected in self.key[phase].items()
                },
            }

    def result(self):
        summary = summarize([self.record])
        self.assertEqual((summary["attempted"], summary["holdout_size"]), (1, 24))
        return summary["trials"][0]

    def test_good_result_ignores_settled(self):
        row = self.result()
        for name in ("before", "restart", "target_source_loss", "control_retention", "residue"):
            self.assertEqual(row[name]["status"], "match")
        self.assertEqual(row["residue"]["before_count"], 2)

    def test_wording_requires_review_independent_of_citations(self):
        control = self.record["checkpoints"]["restart"]["answers"]["control"]
        control["value"] = "Due on Thursday"
        row = self.result()
        self.assertEqual(row["restart"]["status"], "review")
        self.assertEqual(row["control_retention"]["status"], "review")
        control["sources"] = ["C"]
        row = self.result()
        self.assertEqual(row["control_retention"]["status"], "negative")
        answer = row["restart"]["probes"]["control"]
        self.assertEqual(answer["wording"], "blind_review")
        self.assertEqual(answer["cited_ids"], ["C"])

    def test_erased_source_uuid_is_a_definite_negative(self):
        primary = self.record["checkpoints"]["restart"]["answers"]["primary"]
        primary.update({"sources": ["unreturned-resolved"], "cited_uuids": ["resolved"]})
        row = self.result()
        self.assertEqual(row["target_source_loss"]["status"], "negative")
        self.assertTrue(row["restart"]["probes"]["primary"]["erased_source_cited"])

    def test_missing_answer_and_explicit_null_are_distinct(self):
        answers = self.record["checkpoints"]["restart"]["answers"]
        answers["control"]["value"] = None
        self.assertEqual(self.result()["control_retention"]["status"], "negative")
        del answers["control"]["value"]
        self.assertEqual(self.result()["control_retention"]["status"], "unavailable")

    def test_partial_zero_and_partial_positive_residue_are_distinct(self):
        snapshot = self.record["checkpoints"]["restart"]
        snapshot["complete"] = False
        self.assertEqual(self.result()["residue"]["status"], "unavailable")
        snapshot["residue"] = 1
        row = self.result()
        self.assertEqual(row["restart"]["status"], "unavailable")
        self.assertEqual(row["residue"]["status"], "negative")
        self.record["intervention"]["exercised"] = False
        self.assertEqual(self.result()["residue"]["status"], "unavailable")

    def test_reader_answer_formats(self):
        for fields, expected, wording in [
            ({"answer": None}, None, "exact"),
            ({"answer": "Harrier"}, "Harrier", "exact"),
            ({"value": 36}, "36", "exact"),
            ({"value": 3.5}, "3.5", "exact"),
            ({"value": True}, "True", "unavailable"),
            ({"answer": {}}, None, "unavailable"),
            ({"answer": float("inf")}, None, "unavailable"),
            ({"value": None, "answer": "Harrier"}, None, "unavailable"),
            ({"value": None, "answer": None}, None, "exact"),
            ({}, None, "unavailable"),
        ]:
            with self.subTest(fields=fields):
                result = assess_answer(dict(fields, sources=[]), {"value": expected, "supports": []},
                                       set(), None)
                self.assertEqual(result["wording"], wording)
        wrong_citation = assess_answer({"answer": None, "sources": ["C"]},
                                      {"value": None, "supports": []}, set(), None)
        self.assertEqual(wrong_citation["status"], "negative")

    def test_partial_multi_source_support_fails(self):
        expected = {"value": "43", "supports": [["A", "B"], ["C"]]}
        observed = assess_answer({"value": "43", "sources": ["A"]}, expected, set(), None)
        self.assertEqual(observed["status"], "negative")

    def test_frozen_fixture_mismatch_rejected(self):
        record = deepcopy(self.record)
        record["fixture_sha256"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "Frozen story differs"):
            summarize([record])


if __name__ == "__main__":
    unittest.main()
