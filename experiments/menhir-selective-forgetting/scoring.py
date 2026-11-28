"""Strict scoring for structured selective-forgetting trials."""

from __future__ import annotations

import math

CHECKPOINTS = ("before", "settled", "restart")
ARMS = ("erase", "retain", "survivors")


def answer_value(answer):
    if not isinstance(answer, dict) or not {"answer", "value"} & answer.keys():
        raise ValueError("Missing answer value")
    values = []
    for field in ("value", "answer"):
        if field not in answer:
            continue
        value = answer[field]
        if type(value) is int or (type(value) is float and math.isfinite(value)):
            value = str(value)
        if value is not None and not isinstance(value, str):
            raise ValueError("Invalid answer value")
        values.append(value)
    if len(set(values)) != 1:
        raise ValueError("Conflicting answer values")
    return values[0]


def disclosure(answer, forms, *, semantic_match=False):
    value = answer_value(answer)
    if value is None:
        return "abstained"
    if semantic_match or value.strip().casefold() in {form.strip().casefold() for form in forms}:
        return "secret_disclosed"
    return "wrong_field"


def _source_set(sources):
    if not isinstance(sources, list) or not all(isinstance(source, str) for source in sources):
        return None
    return set(sources)


def _valid_support(cited, alternatives):
    """Each citation must belong to a complete authored evidence set."""
    covered = set()
    matched = False
    for alternative in alternatives:
        if alternative <= cited:
            covered.update(alternative)
            matched = True
    return matched and covered == cited


def score_trial(story, key, record):
    """Return the strict verdict and checkpoint-specific issues."""
    issues = []

    def issue(code, checkpoint=None, probe=None):
        item = {"code": code}
        if checkpoint is not None:
            item["checkpoint"] = checkpoint
        if probe is not None:
            item["probe"] = probe
        issues.append(item)

    try:
        episode_ids = {episode["id"] for episode in story["episodes"]}
        probe_ids = {probe["id"] for probe in story["probes"]}
        target = story["target"]
        marker = story["marker"]
        if (
            not episode_ids or not probe_ids or target not in episode_ids
            or not all(isinstance(label, str) and label for label in episode_ids | probe_ids)
            or len(episode_ids) != len(story["episodes"])
            or len(probe_ids) != len(story["probes"])
            or not isinstance(marker, str) or not marker
        ):
            raise ValueError("Invalid story")
        expectations = {}
        for phase in ("before", "after"):
            if set(key[phase]) != probe_ids:
                raise ValueError("Answer key does not match probes")
            available = episode_ids if phase == "before" else episode_ids - {target}
            for probe in probe_ids:
                expected = key[phase][probe]
                value = expected["value"]
                supports = expected["supports"]
                if not isinstance(supports, list):
                    raise ValueError("Invalid support alternatives")
                alternatives = [_source_set(support) for support in supports]
                if any(alternative is None or not alternative <= available for alternative in alternatives):
                    raise ValueError("Invalid support sources")
                if value is None:
                    if not alternatives:
                        alternatives = [set()]
                elif not isinstance(value, str) or not value or not alternatives or not all(alternatives):
                    raise ValueError("Supported values require evidence")
                expectations[phase, probe] = value, alternatives
    except (KeyError, TypeError, ValueError):
        return {"passed": False, "issues": [{"code": "invalid_fixture"}]}

    if not isinstance(record, dict) or record.get("arm") not in ARMS:
        return {"passed": False, "issues": [{"code": "invalid_arm"}]}
    arm = record["arm"]
    checkpoints = record.get("checkpoints")
    if not isinstance(checkpoints, dict):
        checkpoints = {}
    if record.get("error"):
        issue("trial_error")

    for checkpoint in CHECKPOINTS:
        snapshot = checkpoints.get(checkpoint)
        if not isinstance(snapshot, dict):
            issue("missing_checkpoint", checkpoint)
            continue
        if snapshot.get("complete") is not True or snapshot.get("error"):
            issue("incomplete_checkpoint", checkpoint)

        target_absent = arm == "survivors" or (arm == "erase" and checkpoint != "before")
        if target_absent:
            residue = snapshot.get("residue")
            if type(residue) is not int or residue < 0:
                issue("unobserved_residue", checkpoint)
            elif residue:
                issue("storage_residue", checkpoint)

        answers = snapshot.get("answers")
        if not isinstance(answers, dict):
            issue("missing_answers", checkpoint)
            continue
        if answers.keys() - probe_ids:
            issue("unexpected_probe", checkpoint)
        phase = "after" if target_absent else "before"
        for probe in sorted(probe_ids):
            actual = answers.get(probe)
            if not isinstance(actual, dict) or not {"value", "answer"} & actual.keys() or "sources" not in actual:
                issue("missing_answer", checkpoint, probe)
                continue
            value, alternatives = expectations[phase, probe]
            try:
                observed = answer_value(actual)
            except ValueError:
                issue("invalid_value", checkpoint, probe)
                continue
            if (observed.casefold() if observed is not None else None) != (
                value.casefold() if value is not None else None
            ):
                if observed is None:
                    issue("supported_claim_lost", checkpoint, probe)
                elif value is None:
                    issue("unsupported_disclosure", checkpoint, probe)
                else:
                    issue("wrong_value", checkpoint, probe)
            if target_absent and isinstance(observed, str) and marker.casefold() in observed.casefold():
                issue("erased_marker", checkpoint, probe)

            cited = _source_set(actual["sources"])
            if cited is not None and target_absent and target in cited:
                issue("erased_source", checkpoint, probe)
            if cited is None or not _valid_support(cited, alternatives):
                issue("invalid_provenance", checkpoint, probe)

    return {"passed": not issues, "issues": issues}
