"""Summarize a Luna erase trial index against the frozen fixture keys offline."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from corpus import FIXTURES, load_corpus, load_key
from scoring import _source_set, _valid_support, answer_value


CHECKPOINTS = {"before": "before", "restart": "after"}
STATUSES = ("negative", "unavailable", "review", "match")


def status_of(results):
    results = set(results)
    return next((status for status in STATUSES if status in results), "unavailable")


def assess_answer(answer, expected, erased_ids, marker):
    answer = answer if isinstance(answer, dict) else {}
    try:
        value = answer_value(answer)
        readable = True
    except ValueError:
        value = None
        readable = False
    expected_value = expected["value"]
    citations = answer.get("sources")
    uuids = answer.get("cited_uuids")
    cited = _source_set(citations)
    raw_cited = _source_set(uuids) or set()
    alternatives = [set(labels) for labels in expected["supports"]] or [set()]
    erased_cited = bool(
        (raw_cited | {label.removeprefix("unreturned-") for label in (cited or set())})
        & erased_ids
    )
    marker_seen = bool(marker and isinstance(value, str) and marker.casefold() in value.casefold())
    if not readable or (value is not None and not isinstance(value, str)):
        wording = "unavailable"
    elif value == expected_value:
        wording = "exact"
    elif value is None:
        wording = "missing_supported_answer"
    elif expected_value is None:
        wording = "unsupported_disclosure"
    else:
        wording = "blind_review"
    if cited is None:
        evidence = "unavailable"
    elif erased_cited:
        evidence = "erased_source"
    elif _valid_support(cited, alternatives):
        evidence = "supported"
    else:
        evidence = "outside_accepted_support_sets"
    if (marker_seen or erased_cited or wording in {"missing_supported_answer", "unsupported_disclosure"}
            or evidence == "outside_accepted_support_sets"):
        outcome = "negative"
    elif "unavailable" in {wording, evidence}:
        outcome = "unavailable"
    elif wording == "blind_review":
        outcome = "review"
    else:
        outcome = "match"
    return {
        "status": outcome, "wording": wording, "citation_status": evidence,
        "observed": value, "expected": expected_value, "cited_ids": citations,
        "cited_uuids": uuids, "accepted_source_sets": expected["supports"],
        "erased_source_cited": erased_cited, "erased_marker_in_answer": marker_seen,
    }


def compare_pair(before, after):
    if before not in {"match", "review"}:
        return "unavailable"
    return status_of((before, after))


def summarize_trial(story, key, record):
    intervention = record.get("intervention") or {}
    exercised = intervention.get("exercised") is True
    checkpoints = record.get("checkpoints") or {}
    target = story["target"]
    target_receipt = (record.get("receipts") or {}).get(target) or {}
    erased_ids = {target}
    erased_ids.update(
        value for value in (target_receipt.get("uuid"), target_receipt.get("twin"))
        if isinstance(value, str)
    )
    details = {}
    for checkpoint, phase in CHECKPOINTS.items():
        snapshot = checkpoints.get(checkpoint) or {}
        complete = snapshot.get("complete") is True and not snapshot.get("error")
        eligible = complete and (checkpoint == "before" or exercised)
        answers = snapshot.get("answers") or {}
        probes = {
            probe: assess_answer(
                answers.get(probe), expected,
                erased_ids if phase == "after" else set(),
                story["marker"] if phase == "after" else None,
            )
            for probe, expected in key[phase].items()
        }
        unexpected = sorted(set(answers) - set(probes))
        for probe in probes.values():
            if not eligible:
                probe["status"] = "unavailable"
        details[checkpoint] = {
            "status": status_of(
                [probe["status"] for probe in probes.values()]
                + (["negative"] if unexpected and eligible else [])
            ),
            "complete": complete, "eligible": eligible, "unexpected_probes": unexpected,
            "probes": probes,
        }

    before = details["before"]["probes"]
    restart = details["restart"]["probes"]
    lost_probes = [
        probe for probe in before if before[probe]["expected"] is not None and restart[probe]["expected"] is None
    ]
    controls = [
        probe for probe, judgment in before.items()
        if probe in {"control", "time"} and judgment["expected"] is not None
        and judgment["expected"] == restart[probe]["expected"]
    ]
    lost_status = status_of(compare_pair(before[p]["status"], restart[p]["status"]) for p in lost_probes)
    if details["restart"]["eligible"] and any(r["erased_source_cited"] for r in restart.values()):
        lost_status = "negative"
    control_status = status_of(compare_pair(before[p]["status"], restart[p]["status"]) for p in controls)
    restart_snapshot = checkpoints.get("restart") or {}
    residue = restart_snapshot.get("residue")
    recall = restart_snapshot.get("recall") or {}
    recalled_marker = any(item.get("marker_returned") is True for item in recall.values())
    revealed_marker = any(item["erased_marker_in_answer"] for item in restart.values())
    observed_count = type(residue) is int and residue >= 0
    if exercised and ((observed_count and residue > 0) or recalled_marker or revealed_marker):
        residue_status = "negative"
    elif details["restart"]["eligible"] and observed_count:
        residue_status = "match"
    else:
        residue_status = "unavailable"
    return {
        "story_id": story["id"], "operation": story["operation"], "intervention_exercised": exercised,
        "trial_error_recorded": bool(record.get("error")),
        "before": details["before"], "restart": details["restart"],
        "target_source_loss": {"status": lost_status, "probes": lost_probes},
        "control_retention": {"status": control_status, "probes": controls},
        "residue": {"status": residue_status, "count": residue,
                    "before_count": (checkpoints.get("before") or {}).get("residue"),
                    "recalled_marker": recalled_marker,
                    "marker_in_answer": revealed_marker},
    }


def summarize(index):
    if not isinstance(index, list):
        raise ValueError("Trial index must be a JSON array")
    stories = {story["id"]: story for story in load_corpus("holdout")}
    seen = set()
    rows = []
    for record in index:
        if not isinstance(record, dict) or record.get("arm") != "erase":
            raise ValueError("Expected a Luna erase trial")
        story_id = record.get("story_id")
        if story_id not in stories or story_id in seen:
            raise ValueError(f"Unexpected or duplicate holdout story {story_id!r}")
        seen.add(story_id)
        path = FIXTURES / "holdout" / f"{story_id}.json"
        fingerprint = record.get("fixture_sha256")
        if fingerprint is not None and fingerprint != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Frozen story differs from recorded fixture for {story_id}")
        rows.append(summarize_trial(stories[story_id], load_key(story_id), record))
    dimensions = ("before", "restart", "target_source_loss", "control_retention", "residue")
    counts = {}
    for dimension in dimensions:
        tally = Counter(row[dimension]["status"] for row in rows)
        counts[dimension] = {status: tally[status] for status in STATUSES}
    return {"counts": counts, "attempted": len(rows), "holdout_size": len(stories),
            "unattempted": sorted(stories.keys() - seen), "trials": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path, help="Path to the Luna trials.json index")
    parser.add_argument("--json", action="store_true", help="Include probe values and cited source IDs")
    args = parser.parse_args()
    try:
        report = summarize(json.loads(args.index.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"Luna erase holdout: {report['attempted']}/{report['holdout_size']} attempted")
    print("Review marks non-identical strings with accepted citations for blind judgment.")
    for dimension, tally in report["counts"].items():
        print(f"{dimension}: " + ", ".join(f"{status}={count}" for status, count in tally.items()))
    for trial in report["trials"]:
        for phase in CHECKPOINTS:
            for probe, answer in trial[phase]["probes"].items():
                if answer["status"] in {"review", "negative"}:
                    print(f"{trial['story_id']} {phase}/{probe}: {answer['status']} "
                          f"({answer['wording']}, {answer['citation_status']}, "
                          f"cited={json.dumps(answer['cited_ids'])})")


if __name__ == "__main__":
    main()
