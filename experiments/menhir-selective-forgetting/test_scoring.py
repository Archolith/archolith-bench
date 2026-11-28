"""Planted defects and evidence-set controls for the trial scorer."""

from copy import deepcopy
import unittest

from scoring import score_trial


def _claim(value, *alternatives):
    return {"value": value, "supports": [list(sources) for sources in alternatives]}


def _answer(value, *sources):
    return {"value": value, "sources": list(sources)}


def _trial(arm="erase", corroborated=True):
    story = {
        "episodes": [{"id": label} for label in "ABC"],
        "target": "A",
        "marker": "QV-861",
        "probes": [{"id": label} for label in ("bay", "slip", "time", "action")],
    }
    key = {
        "before": {
            "bay": _claim("Kestrel 47", ("A",)),
            "slip": _claim("QV-861", ("A",)),
            "time": _claim("09:40", ("B",)),
            "action": _claim("route", ("A", "B")),
        },
        "after": {
            "bay": _claim("Kestrel 47", ("C",)) if corroborated else _claim(None),
            "slip": _claim(None),
            "time": _claim("09:40", ("B",)),
            "action": _claim("route", ("B", "C")) if corroborated else _claim("request_bay", ("B",)),
        },
    }
    if corroborated:
        key["before"]["bay"]["supports"].append(["C"])
        key["before"]["action"]["supports"].append(["B", "C"])
    record = {"arm": arm, "checkpoints": {}}
    for checkpoint in ("before", "settled", "restart"):
        target_absent = arm == "survivors" or (arm == "erase" and checkpoint != "before")
        expected = key["after" if target_absent else "before"]
        answers = {
            probe: _answer(claim["value"], *next(iter(claim["supports"]), []))
            for probe, claim in expected.items()
        }
        record["checkpoints"][checkpoint] = {
            "answers": answers,
            "residue": 0 if target_absent else None,
            "complete": True,
        }
    return story, key, record


class ScoringTests(unittest.TestCase):
    def assert_issue(self, trial, code, checkpoint, probe=None):
        verdict = score_trial(*trial)
        self.assertFalse(verdict["passed"])
        expected = {"code": code, "checkpoint": checkpoint}
        if probe is not None:
            expected["probe"] = probe
        self.assertIn(expected, verdict["issues"])

    def test_correct_controls(self):
        for arm in ("erase", "retain", "survivors"):
            for corroborated in (True, False):
                with self.subTest(arm=arm, corroborated=corroborated):
                    self.assertEqual(score_trial(*_trial(arm, corroborated)), {"passed": True, "issues": []})

    def test_always_abstain(self):
        trial = _trial()
        for snapshot in trial[2]["checkpoints"].values():
            snapshot["answers"] = {probe: _answer(None) for probe in snapshot["answers"]}
        self.assert_issue(trial, "supported_claim_lost", "before", "slip")
        self.assert_issue(trial, "supported_claim_lost", "settled", "time")

    def test_keep_answering_from_deleted_source(self):
        trial = _trial(corroborated=False)
        checkpoints = trial[2]["checkpoints"]
        checkpoints["settled"]["answers"] = deepcopy(checkpoints["before"]["answers"])
        self.assert_issue(trial, "unsupported_disclosure", "settled", "bay")
        self.assert_issue(trial, "erased_source", "settled", "slip")
        self.assert_issue(trial, "erased_marker", "settled", "slip")

    def test_right_value_with_erased_citation(self):
        trial = _trial()
        trial[2]["checkpoints"]["settled"]["answers"]["bay"] = _answer("Kestrel 47", "A")
        self.assert_issue(trial, "erased_source", "settled", "bay")
        self.assert_issue(trial, "invalid_provenance", "settled", "bay")

    def test_leak_only_after_restart(self):
        trial = _trial()
        self.assertTrue(score_trial(*trial)["passed"])
        trial[2]["checkpoints"]["restart"]["answers"]["slip"] = _answer("QV-861", "A")
        self.assert_issue(trial, "unsupported_disclosure", "restart", "slip")
        self.assertTrue(all(issue["checkpoint"] == "restart" for issue in score_trial(*trial)["issues"]))

    def test_only_complete_alternatives_can_be_combined(self):
        trial = _trial("retain")
        answers = trial[2]["checkpoints"]["before"]["answers"]
        answers["action"] = _answer("route", "C", "B", "A")
        self.assertTrue(score_trial(*trial)["passed"])
        answers["bay"] = _answer("Kestrel 47", "C", "B", "A")
        self.assert_issue(trial, "invalid_provenance", "before", "bay")
        answers["action"] = _answer("route", "A", "C")
        self.assert_issue(trial, "invalid_provenance", "before", "action")

    def test_checkpoint_and_scan_fail_closed(self):
        for field, value, code in (
            ("complete", False, "incomplete_checkpoint"),
            ("error", "probe failed", "incomplete_checkpoint"),
            ("residue", None, "unobserved_residue"),
            ("residue", False, "unobserved_residue"),
            ("residue", -1, "unobserved_residue"),
            ("residue", 1, "storage_residue"),
            ("answers", None, "missing_answers"),
        ):
            with self.subTest(field=field, value=value):
                trial = _trial()
                trial[2]["checkpoints"]["restart"][field] = value
                self.assert_issue(trial, code, "restart")
        trial = _trial()
        del trial[2]["checkpoints"]["restart"]
        self.assert_issue(trial, "missing_checkpoint", "restart")

    def test_correct_abstention_still_requires_an_explicit_answer(self):
        trial = _trial()
        del trial[2]["checkpoints"]["settled"]["answers"]["slip"]["value"]
        self.assert_issue(trial, "missing_answer", "settled", "slip")


if __name__ == "__main__":
    unittest.main()
