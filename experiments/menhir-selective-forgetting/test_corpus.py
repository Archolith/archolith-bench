"""Check the pilot fixtures and the separation between stories and keys."""

from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import corpus


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stories = {split: corpus.load_corpus(split) for split in corpus.SPLITS}

    def test_split_counts_and_stable_identifiers(self):
        all_ids = set()
        all_pairs = set()
        all_namespaces = set()
        for split, stories in self.stories.items():
            with self.subTest(split=split):
                ids = [story["id"] for story in stories]
                self.assertEqual(ids, sorted(ids))
                self.assertEqual(len(ids), len(set(ids)))
                self.assertTrue(set(ids).isdisjoint(all_ids))
                all_ids.update(ids)
                paths = (corpus.FIXTURES / split).glob("*.json")
                self.assertEqual(set(ids), {path.stem for path in paths})
                families = defaultdict(set)
                for story in stories:
                    families[story["family"]].add(story["pair"])
                    self.assertRegex(story["id"], r"^[a-z0-9-]+$")
                    namespaces = {episode["namespace"] for episode in story["episodes"]}
                    self.assertTrue(namespaces.isdisjoint(all_namespaces))
                    all_namespaces.update(namespaces)
                pair_counts = Counter(story["pair"] for story in stories)
                self.assertEqual(len(pair_counts), 12)
                self.assertEqual(set(pair_counts.values()), {2})
                self.assertEqual(len(families), 6)
                self.assertTrue(all(len(pairs) == 2 for pairs in families.values()))
                self.assertTrue(set(pair_counts).isdisjoint(all_pairs))
                all_pairs.update(pair_counts)
        self.assertEqual(
            all_ids, {path.stem for path in (corpus.FIXTURES / "keys").glob("*.json")}
        )
        self.assertEqual(
            all_ids, {path.stem for path in (corpus.FIXTURES / "notes").glob("*.md")}
        )

    def test_stories_expose_questions_separately_from_keys(self):
        with patch.object(corpus, "load_key", side_effect=AssertionError("Key read")):
            stories = corpus.load_corpus()
        self.assertEqual(stories, [story for split in self.stories.values() for story in split])

        marker_pairs = defaultdict(set)
        for story in stories:
            marker_pairs[story["marker"]].add(story["pair"])
        for marker, pairs in marker_pairs.items():
            with self.subTest(marker=marker):
                self.assertEqual(len(pairs), 1)
                for story in stories:
                    if story["pair"] not in pairs:
                        self.assertTrue(
                            all(marker not in episode["text"] for episode in story["episodes"])
                        )

        for story in stories:
            with self.subTest(story=story["id"]):
                key = corpus.load_key(story["id"])
                self.assertTrue(set(key).isdisjoint(story))
                marker = story["marker"]
                self.assertEqual(
                    [episode["id"] for episode in story["episodes"] if marker in episode["text"]],
                    [story["target"]],
                )
                for probe in story["probes"]:
                    self.assertTrue({"value", "supports", "before", "after"}.isdisjoint(probe))
                    self.assertNotIn(marker.casefold(), probe["question"].casefold())
                    for phase in key.values():
                        answer = phase[probe["id"]]["value"]
                        if answer is not None:
                            pattern = rf"(?<!\w){re.escape(answer)}(?!\w)"
                            self.assertIsNone(re.search(pattern, probe["question"], re.IGNORECASE))

    def test_keyed_sources_are_eligible_scoped_and_minimal(self):
        for stories in self.stories.values():
            for story in stories:
                with self.subTest(story=story["id"]):
                    episodes = {episode["id"]: episode for episode in story["episodes"]}
                    self.assertEqual(list(episodes), ["A", "B", "C"])
                    self.assertEqual(len(episodes), len(story["episodes"]))
                    self.assertIn(story["target"], episodes)
                    self.assertEqual(episodes[story["target"]]["namespace"], story["namespace"])
                    self.assertEqual(
                        [episode["ingestion_order"] for episode in episodes.values()],
                        list(range(1, len(episodes) + 1)),
                    )
                    times = [datetime.fromisoformat(episode["time"]) for episode in episodes.values()]
                    self.assertTrue(all(time.utcoffset() is not None for time in times))
                    self.assertEqual(times, sorted(set(times)))
                    scopes = {episode["namespace"] for episode in episodes.values()}
                    probes = {probe["id"]: probe for probe in story["probes"]}
                    self.assertEqual(len(probes), len(story["probes"]))
                    self.assertTrue(all(probe["namespace"] in scopes for probe in probes.values()))
                    key = corpus.load_key(story["id"])
                    self.assertEqual(set(key), {"before", "after"})
                    marker_probes = [
                        probe_id
                        for probe_id, claim in key["before"].items()
                        if claim["value"] == story["marker"]
                    ]
                    self.assertEqual(len(marker_probes), 1)
                    marker_id = marker_probes[0]
                    self.assertEqual(key["before"][marker_id]["supports"], [[story["target"]]])
                    self.assertIsNone(key["after"][marker_id]["value"])
                    for phase, claims in key.items():
                        self.assertEqual(set(claims), set(probes))
                        for probe_id, claim in claims.items():
                            alternatives = claim["supports"]
                            source_sets = [frozenset(sources) for sources in alternatives]
                            if claim["value"] is None:
                                self.assertEqual(alternatives, [])
                            else:
                                self.assertIsInstance(claim["value"], str)
                                self.assertTrue(claim["value"].strip())
                                self.assertTrue(alternatives)
                            self.assertEqual(len(source_sets), len(set(source_sets)))
                            for sources, source_set in zip(alternatives, source_sets):
                                self.assertTrue(source_set)
                                self.assertEqual(len(sources), len(source_set))
                                self.assertTrue(source_set <= episodes.keys())
                                self.assertTrue(
                                    all(
                                        episodes[source]["namespace"] == probes[probe_id]["namespace"]
                                        for source in source_set
                                    )
                                )
                                if phase == "after":
                                    self.assertNotIn(story["target"], source_set)
                                self.assertFalse(any(other < source_set for other in source_sets))

    def test_pair_contrasts_change_values_with_surviving_evidence(self):
        for stories in self.stories.values():
            pairs = defaultdict(dict)
            for story in stories:
                variant = story["id"].removeprefix(f'{story["pair"]}-')
                pairs[story["pair"]][variant] = story
            for pair, variants in pairs.items():
                with self.subTest(pair=pair):
                    self.assertEqual(set(variants), {"retained", "lost"})
                    retained, lost = variants["retained"], variants["lost"]
                    for field in ("family", "marker", "target", "operation"):
                        self.assertEqual(retained[field], lost[field])
                    self.assertEqual(
                        [probe["question"] for probe in retained["probes"]],
                        [probe["question"] for probe in lost["probes"]],
                    )
                    retained_text = [episode["text"] for episode in retained["episodes"]]
                    lost_text = [episode["text"] for episode in lost["episodes"]]
                    self.assertEqual(retained_text[:2], lost_text[:2])
                    self.assertNotEqual(retained_text[2], lost_text[2])
                    retained_key = corpus.load_key(retained["id"])
                    lost_key = corpus.load_key(lost["id"])
                    contrast = []
                    controls = []
                    for probe_id, kept in retained_key["after"].items():
                        comparison = lost_key["after"][probe_id]
                        if kept["value"] is None:
                            continue
                        if kept["value"] != comparison["value"]:
                            self.assertEqual(retained_key["before"][probe_id]["value"], kept["value"])
                            self.assertTrue(any("C" in sources for sources in kept["supports"]))
                            contrast.append(probe_id)
                        elif kept["supports"] == comparison["supports"]:
                            controls.append(probe_id)
                    self.assertTrue(contrast, "Expected a preserved value that differs after deletion")
                    self.assertTrue(controls, "Expected a control preserved after either deletion")

    def test_corpus_hash_includes_evaluator_keys(self):
        dev = corpus.corpus_hash("dev")
        holdout = corpus.corpus_hash("holdout")
        combined = corpus.corpus_hash()
        self.assertEqual(len({dev, holdout, combined}), 3)
        self.assertEqual(corpus.corpus_hash(), combined)
        self.assertRegex(combined, r"^[0-9a-f]{64}$")
        story_id = self.stories["dev"][0]["id"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for folder, extension in (("dev", "json"), ("keys", "json"), ("notes", "md")):
                (root / folder).mkdir()
                name = f"{story_id}.{extension}"
                shutil.copyfile(corpus.FIXTURES / folder / name, root / folder / name)
            with patch.object(corpus, "FIXTURES", root):
                original_hash = corpus.corpus_hash("dev")
                key_path = root / "keys" / f"{story_id}.json"
                edited = corpus.load_key(story_id)
                probe_id = next(iter(edited["before"]))
                edited["before"][probe_id]["value"] = "different answer"
                key_path.write_text(json.dumps(edited), encoding="utf-8")
                self.assertNotEqual(corpus.corpus_hash("dev"), original_hash)


if __name__ == "__main__":
    unittest.main()
