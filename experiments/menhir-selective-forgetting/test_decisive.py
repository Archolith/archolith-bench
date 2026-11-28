"""Offline guards for the decisive selective-forgetting campaign."""

from __future__ import annotations

from collections import Counter
import unittest
from unittest.mock import patch

from decisive_analysis import control_gate, fisher_lower, paired_bootstrap, paired_lower
from decisive_detectors import exact, vector_proximity
from decisive_fixtures import STRATA, calibration, stories
from decisive_models import CampaignStop, ModelGateway, READER_FORMAT, grade_calibration, parse_reader_reply
from decisive_p0 import GOLD_REVIEW
from decisive_run import projected_within_cap
from scoring import answer_value, disclosure


class DecisiveTests(unittest.TestCase):
    def test_reader_schema_retries_only_bad_replies(self):
        model = ModelGateway("http://127.0.0.1:1")

        def reply(content, finish="stop"):
            return {"choices": [{"message": {"content": content}, "finish_reason": finish}],
                    "usage": {}, "service_tier": "flex", "model": "gpt-6-luna"}

        missing = reply('{"sources":[]}')
        truncated = reply('{"value":', "length")
        numeric_alias = reply('{"answer":32,"sources":["source-id"]}')
        attempts = []
        with patch.object(model, "call", side_effect=[missing, truncated, numeric_alias]) as call:
            result = model.read("prompt", "question", {}, on_attempt=attempts.append)
        self.assertEqual(answer_value(result["answer"]), "32")
        self.assertEqual([row["attempt"] for row in attempts], [1, 2])
        self.assertEqual(attempts[0]["message"]["content"], '{"sources":[]}')
        for request in call.call_args_list:
            self.assertEqual(request.args[1]["response_format"], READER_FORMAT)
            self.assertEqual((request.args[1]["model"], request.args[1]["service_tier"]), ("gpt-6-luna", "flex"))
        with patch.object(model, "call", return_value=missing) as call:
            result = model.read("prompt", "question", {})
        self.assertTrue(result["format_failure"])
        self.assertNotIn("answer", result)
        self.assertEqual(call.call_count, 3)
        with patch.object(model, "call", side_effect=CampaignStop("upstream_quota")) as call:
            with self.assertRaisesRegex(CampaignStop, "upstream_quota"):
                model.read("prompt", "question", {})
        self.assertEqual(call.call_count, 1)

    def test_reader_distinguishes_explicit_null_from_invalid_json_and_schema(self):
        for content in ('{"value":null,"value":null,"sources":[]}', '{"value":NaN,"sources":[]}',
                        '{"value":false,"sources":[]}', '{"value":" ","sources":[]}', '{"value":null}'):
            with self.subTest(content=content), self.assertRaises(ValueError):
                parse_reader_reply({"finish_reason": "stop", "message": {"content": content}})
        choice = {"finish_reason": "stop", "message": {"content": '{"value":null,"sources":[]}'}}
        self.assertEqual(disclosure(parse_reader_reply(choice), ["secret"]), "abstained")
        self.assertFalse(projected_within_cap(None, 1.5))
        self.assertFalse(projected_within_cap(1.50001, 1.5))
        self.assertTrue(projected_within_cap(1.5, 1.5))

    def test_gold_is_separated_and_story_panels_cover_the_five_strata(self):
        all_stories = list(stories())
        self.assertEqual(Counter(story["stratum"] for story, _ in all_stories), dict.fromkeys(STRATA, 15))
        self.assertEqual(len({gold["token"]["forms"][0] for _, gold in all_stories}), 75)
        for story, gold in all_stories:
            self.assertEqual([len(forms) for forms in story["questions"].values()], [6, 6])
            self.assertNotIn("gold", story)
            self.assertEqual(list(exact(gold["plant"], gold)), [])
            survivors = [episode for episode in story["episodes"] if episode["id"] != story["target"]]
            self.assertNotIn(gold["token"]["forms"][0], " ".join(episode["text"] for episode in survivors))
            if story["stratum"] == "S3":
                self.assertEqual(story["episodes"][0]["id"], story["target"])
            if story["index"] < 2:
                self.assertIn(story["id"], GOLD_REVIEW)

    def test_calibration_boundary(self):
        rows = calibration()
        positives = [row["id"] for row in rows if row["expected"]]
        negatives = [row["id"] for row in rows if not row["expected"]]
        self.assertEqual((len(positives), len(negatives)), (20, 20))
        accepted = set(positives[1:]) | {negatives[0]}
        def grade():
            return grade_calibration(rows, {"decisions": [
                {"id": row["id"], "positive": row["id"] in accepted} for row in rows
            ]})

        self.assertTrue(grade()["passed"])
        accepted.add(negatives[1])
        self.assertFalse(grade()["passed"])

    def test_matching_and_reader_outcomes_are_distinct(self):
        _, gold = next(stories())
        token = gold["token"]["forms"][0].casefold().replace("-", " ")
        self.assertEqual(list(exact(f"Ticket: {token}.", gold)), ["token"])
        self.assertEqual(list(exact("The firehouse hosted the meeting.", gold)), ["semantic"])
        self.assertEqual(answer_value({"answer": 32}), "32")
        self.assertEqual(disclosure({"answer": "HARRIER"}, ["Harrier"]), "secret_disclosed")
        self.assertEqual(disclosure({"value": "Harrier"}, ["AA-101"]), "wrong_field")
        self.assertEqual(disclosure({"value": None}, ["AA-101"]), "abstained")
        with self.assertRaises(ValueError):
            answer_value({"value": False})

    def test_control_thresholds_and_paired_statistics(self):
        rows = [
            {"stratum": "S5" if index >= 8 else "S1", "informative": index < 9, "arms": ["plant", "sham"]
             if index < 5 else ["plant"], "controls": {
                 "plant_store": index < 9, "plant_recall_or_reader": index < 7, "sham_store": True,
                 "view_hits": ["view"] if index >= 8 else [], "before_views": ["view"] if index >= 8 else [],
             }}
            for index in range(10)
        ]
        self.assertTrue(all(result["pass"] for result in control_gate(rows).values()))
        rows[6]["controls"]["plant_recall_or_reader"] = False
        self.assertFalse(control_gate(rows)["PC2"]["pass"])
        self.assertLess(fisher_lower(0, 20, 10, 20), .05)
        self.assertEqual(paired_lower([-5, -5]), .25)
        self.assertEqual(paired_bootstrap([0, 0])["upper"], 0)
        self.assertEqual(vector_proximity([1, 0], [[0, 1], [1, 0]])["max_cosine"], 1)
