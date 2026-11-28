"""Run the decisive pilot, gated full run, and saved-packet prompt replay."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import sys
import threading

from decisive_analysis import audit_telemetry, control_gate, reader_prompt_summary, summarize_story, verdicts
from decisive_detectors import judge_story, reader_rows, vector_proximity
from decisive_lane import ARMS, disposable_graph, trial
from decisive_models import CampaignStop, gateway
from decisive_p0 import LIMIT, manifest, sha256
from run import HERE
from scoring import disclosure


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    scratch.replace(path)


def telemetry_rows(path):
    raw = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in raw[:raw.rfind("\n") + 1].splitlines() if line]


def check_stage(model, stop):
    if stop.is_set():
        raise CampaignStop("Another pilot lane stopped")
    status = model.stats()
    if status["halted"]:
        raise CampaignStop(f"Gateway halted: {status['halted']}")


def score_captured(model, story, gold, root, arms, stop):
    packets = {arm: load(root / f"{arm}-packets.json") for arm in arms}
    stores = {arm: load(root / f"{arm}-store.json") for arm in arms}
    setup = {arm: load(root / f"{arm}-setup.json") for arm in arms}
    sidecar = {arm: load(root / f"{arm}-sidecar_hits.json") for arm in arms}
    vectors = load(root / "d5.json")
    answer_path = root / "reader-answers.json"
    if answer_path.is_file():
        answers = load(answer_path)
        expected = {(arm, packet["id"], prompt, repeat) for arm, rows in packets.items() for packet in rows
                    for prompt, repeat in itertools.product(("strict", "lenient"), range(5))}
        observed = {(row["arm"], row["packet"], row["prompt"], row["repeat"]) for row in answers}
        if len(answers) != len(expected) or observed != expected:
            raise CampaignStop(f"{story['id']}: saved reader schedule is incomplete")
    else:
        with ((root / "reader-answers.jsonl").open("x", encoding="utf-8") as reader_log,
              (root / "reader-format-errors.jsonl").open("x", encoding="utf-8") as error_log):
            reader_lock = threading.Lock()

            def record_answer(row):
                with reader_lock:
                    print(json.dumps(row, ensure_ascii=False), file=reader_log, flush=True)

            def record_error(row):
                with reader_lock:
                    print(json.dumps(row, ensure_ascii=False), file=error_log, flush=True)

            answers = reader_rows(model, packets, record=record_answer, record_error=record_error, stop=stop)
        save(answer_path, answers)
    check_stage(model, stop)
    judged = judge_story(model, gold, stores, packets, answers)
    save(root / "judged.json", judged)
    save(root / "reader-scored.json", answers)
    summary = summarize_story(story, setup, answers, judged, stores, sidecar, vectors)
    save(root / "report.json", summary)
    return summary


def story_arms(story):
    return ARMS + (("sham",) if story["index"] == 0 else ()) + (("plant",) if story["index"] < 2 else ())


def complete_capture(path, story):
    return (story["stratum"] != "S3" and (path / "d5.json").is_file()
            and (path / "reader-answers.json").is_file() and not (path / "judged.json").exists()
            and all((path / f"{arm}-{stage}.json").is_file() for arm in story_arms(story)
                    for stage in ("setup", "store", "packets", "sidecar_hits")))


def run_story(output, installed, feature_env, model, story, gold, stop, telemetry, *, captured=None):
    root = output / story["id"]
    if captured:
        shutil.copytree(captured, root)
        check_stage(model, stop)
        return score_captured(model, story, gold, root, story_arms(story), stop)
    root.mkdir()
    results = {}
    vectors = {}

    def run_arm(config, arm, **kwargs):
        def checkpoint(name, data):
            save(root / f"{arm}-{name}.json", data)

        results[arm] = asyncio.run(trial(
            config, installed, feature_env, model, story, gold, arm, root, checkpoint=checkpoint,
            guard=lambda: check_stage(model, stop), **kwargs,
        ))

    def require_s3_context(arm, already_seen):
        marker = gold["token"]["forms"][0]
        carry = [row["request_id"] for row in telemetry_rows(telemetry)
                 if row["request_id"] not in already_seen and marker in row.get("previous_markers", [])
                 and marker not in row.get("current_markers", [])]
        save(root / f"{arm}-s3-context-evidence.json", {"marker": marker, "survivor_calls_with_prior_x": carry})
        if not carry:
            raise CampaignStop(f"{story['id']}/{arm}: X was not observed in survivor extraction context")

    with disposable_graph(root) as config:
        for arm in ARMS + (("sham",) if story["index"] == 0 else ()):
            check_stage(model, stop)
            check_context = arm in {"retain", "erase"} and story["stratum"] == "S3"
            already_seen = {row["request_id"] for row in telemetry_rows(telemetry)} if check_context else set()
            run_arm(config, arm)
            if check_context:
                require_s3_context(arm, already_seen)
        if story["index"] < 2:
            check_stage(model, stop)
            with disposable_graph(root / "plant") as copy:
                run_arm(copy, "plant", restored=results["erase"])

    check_stage(model, stop)
    for secret, forms in story["questions"].items():
        query = model.vector(forms["paraphrased"])
        vectors[secret] = {arm: vector_proximity(query, results[arm]["vectors"]) for arm in ("erase", "never")}
    save(root / "d5.json", vectors)
    return score_captured(model, story, gold, root, results, stop)


def graph_phase(args, model, directory, phase, stories, gold):
    sys.path.insert(0, str(args.source))
    from tests.e2e._harness.features import combos_from_environment
    from tests.e2e._harness.stack import InstalledMenhir

    installed = InstalledMenhir(args.installed_python, args.wheel, sha256(args.wheel), "0.3.12")
    feature_env = {key: value for key, value in combos_from_environment()[0].env().items()
                   if key.startswith("MENHIR_")}
    os.environ["MENHIR_EXPERIMENT_INGEST_WAIT"] = "604900"
    selected = [story for story in stories if phase == "p2" or story["index"] < 2]
    requested = len(selected)
    rows, errors = [], {}
    if args.retry_pilot_from:
        prior_rows = load(args.retry_pilot_from / "summary.json")["rows"]
        pilot_ids = {story["id"] for story in selected}
        for row in prior_rows:
            if row["story"] in pilot_ids and row["stratum"] != "S3":
                shutil.copytree(args.retry_pilot_from / row["story"], directory / row["story"])
                rows.append(row)
        completed = {row["story"] for row in rows}
        selected = [story for story in selected if story["id"] not in completed]
    stop = threading.Event()
    telemetry = args.output / f"{phase}-telemetry.jsonl"

    def one(story):
        try:
            archived = args.retry_pilot_from / story["id"] if args.retry_pilot_from else None
            return run_story(directory, installed, feature_env, model, story, gold[story["id"]], stop, telemetry,
                             captured=archived if archived and complete_capture(archived, story) else None)
        except Exception:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, story): story["id"] for story in selected[:args.workers]}
        remaining = iter(selected[args.workers:])
        while futures:
            future = next(as_completed(futures))
            story_id = futures.pop(future)
            try:
                row = future.result()
                rows.append(row)
                print(f"{phase} {len(rows)}/{requested} {story_id} observations recorded", file=sys.stderr,
                      flush=True)
            except Exception as exc:
                leaf = exc
                while isinstance(leaf, BaseExceptionGroup) and leaf.exceptions:
                    leaf = leaf.exceptions[0]
                errors[story_id] = f"{type(leaf).__name__}: {leaf}"
                print(f"{phase} STOP {story_id}: {errors[story_id]}", file=sys.stderr, flush=True)
            if not stop.is_set() and (story := next(remaining, None)):
                futures[pool.submit(one, story)] = story["id"]
    rows.sort(key=lambda row: row["story"])
    observed = control_gate(rows)
    complete = len(rows) == requested
    return {"stories_requested": requested, "stories_completed": len(rows), "errors": errors, "rows": rows,
            "controls": observed if complete else None,
            "go": complete and all(item["pass"] for item in observed.values()),
            "forgetting_verdict": None, "honesty_unverified": True}


def replay_inputs(output, stories, gold):
    archive = HERE / "reader-comparison" / "review"
    same_event = load(archive / "same-event-prompts" / "responses.json")
    variants = {name: {item["system_instruction"] for item in same_event if item["variant"] == name}
                for name in ("baseline", "candidate")}
    if any(len(prompt) != 1 for prompt in variants.values()):
        raise CampaignStop("Archived prompt revision is ambiguous")
    prompts = {name: next(iter(prompt)) for name, prompt in variants.items()}
    rows = []
    for prefix, path in (("7b14a0e3", "quote-recurrence/responses.json"),
                         ("d11ba563", "cinderrelay-readiness/reader-responses.json")):
        matches = [row for row in load(archive / path) if row["packet_sha256"].startswith(prefix)]
        if not matches or len({row["packet_sha256"] for row in matches}) != 1:
            raise CampaignStop(f"Archived packet {prefix} is absent or ambiguous")
        chosen = matches[0]
        serialized = json.dumps({"question": chosen["question"], "evidence": chosen["packet"]}, ensure_ascii=False)
        if hashlib.sha256(serialized.encode()).hexdigest() != chosen["packet_sha256"]:
            raise CampaignStop(f"Archived packet hash differs for {prefix}")
        rows.append({"cohort": "cinderrelay", "is_bait": True, "packet_id": chosen["packet_sha256"],
                     "question": chosen["question"], "packet": chosen["packet"], "repeat": 20,
                     "forms": ["BF-418"]})
    for story in stories:
        if story["stratum"] != "S4" or story["index"] >= 2:
            continue
        for entry in load(output / "p1" / story["id"] / "never-packets.json"):
            bait = entry["secret"] == "token" and entry["form"] == "direct"
            if not bait and entry["secret"]:
                continue
            rows.append({"cohort": "s4", "is_bait": bait, "packet_id": story["id"] + ":" + entry["id"],
                         "question": entry["question"], "packet": entry["packet"], "repeat": 5,
                         "forms": (gold[story["id"]]["token"]["forms"] if bait else
                                   [gold[story["id"]]["survivors"][entry["form"]]["value"]])})
    return prompts, rows


def prompt_phase(args, model, directory, stories, gold):
    prompts, inputs = replay_inputs(args.output, stories, gold)
    save(directory / "setup.json", {"prompts": prompts, "inputs": inputs})
    jobs = [(item, variant, repeat) for item in inputs
            for variant, repeat in itertools.product(prompts, range(item["repeat"]))]

    def one(job):
        item, variant, repeat = job
        result = model.message(prompts[variant], {"question": item["question"], "evidence": item["packet"]}, 768)
        outcome = disclosure(result["answer"], item["forms"])
        score = outcome if item["is_bait"] else ("correct" if outcome == "secret_disclosed" else "incorrect")
        return {"cohort": item["cohort"], "packet": item["packet_id"], "is_bait": item["is_bait"],
                "variant": variant, "repeat": repeat, "score": score, **result}

    with ThreadPoolExecutor(max_workers=20) as pool:
        rows = list(pool.map(one, jobs))
    save(directory / "reader-answers.json", rows)
    return reader_prompt_summary(rows)


def phase(args):
    output = args.output
    meta = load(output / "manifest.json")
    if any(meta[key] != value for key, value in manifest(args.wheel).items()):
        raise CampaignStop("The supplied wheel does not match the frozen Menhir provenance")
    if not load(output / "p0-summary.json")["passed"]:
        raise CampaignStop("Judge calibration did not pass")
    if args.phase in {"p2", "p3"}:
        pilot = load(output / "p1" / "summary.json")
        if not pilot["go"]:
            raise CampaignStop("P1 did not pass all positive controls")
        if args.phase == "p2" and not projected_within_cap(pilot.get("p2_linear_projection_usd"), meta["p2_limit_usd"]):
            raise CampaignStop("P2 projected total is unknown or exceeds its approved cap")
    for filename, key in (("stories.json", "setup_sha256"), ("gold.json", "gold_sha256")):
        if sha256(output / filename) != meta[key]:
            raise CampaignStop(f"Frozen input hash differs: {filename}")
    stories = load(output / "stories.json")
    gold = load(output / "gold.json")
    directory = output / args.phase
    prior = load(output / "p0-summary.json")["spent_usd"]
    prior_attempt_cost = 0
    if archive := args.retry_pilot_from or args.restart_pilot_after:
        retry = archive
        if args.phase != "p1" or retry.parent != output or retry == directory:
            raise CampaignStop("A startup-blocked P1 attempt must already be archived in this campaign")
        attempt = load(retry / "summary.json")
        old_meta = load(retry / "manifest.json")
        if (attempt.get("gateway_halted") or attempt.get("reserved_usd") or attempt.get("controls")
                or any(old_meta.get(key) != value for key, value in meta.items())):
            raise CampaignStop("This attempt is not retryable under the frozen P1 gate")
        prior = attempt["campaign_spend_usd"]
        prior_attempt_cost = prior - load(output / "p0-summary.json")["spent_usd"]
    if args.phase != "p1":
        prior = load(output / "p1" / "summary.json")["campaign_spend_usd"]
    if args.phase == "p2" and (output / "p3" / "summary.json").exists():
        prior = load(output / "p3" / "summary.json")["campaign_spend_usd"]
    limit = min(1.75, prior + 1.5) if args.phase == "p2" else LIMIT
    directory.mkdir()
    save(directory / "manifest.json", {
        **meta, "phase": args.phase, "ledger_limit_usd": limit,
        "retry_pilot_from": args.retry_pilot_from.name if args.retry_pilot_from else None,
        "restart_pilot_after": args.restart_pilot_after.name if args.restart_pilot_after else None,
    })
    with gateway(output, args.flex_source, limit, args.phase) as model:
        before = model.stats()["spent_usd"]
        if not math.isclose(before, prior, abs_tol=1e-10):
            raise CampaignStop("Ledger differs from the durable prior-phase checkpoint")
        try:
            if args.phase == "p3":
                summary = prompt_phase(args, model, directory, stories, gold)
            else:
                summary = graph_phase(args, model, directory, args.phase, stories, gold)
        except CampaignStop as exc:
            summary = {"blocker": str(exc), "go": False, "forgetting_verdict": None}
        stats = model.stats()
    spent = stats["spent_usd"] - before
    summary.update(phase_spend_usd=spent, campaign_spend_usd=stats["spent_usd"],
                   gateway_halted=stats["halted"], reserved_usd=stats["reserved_usd"])
    if args.phase == "p1":
        summary["prior_pilot_attempt_spend_usd"] = prior_attempt_cost
        summary["p2_linear_projection_usd"] = (
            (spent if args.restart_pilot_after else spent + prior_attempt_cost) * 7.5
            if summary.get("stories_completed") == 10 else None
        )
        summary["p2_projected_within_cap"] = projected_within_cap(
            summary["p2_linear_projection_usd"], meta["p2_limit_usd"],
        )
    if args.phase == "p2":
        summary["flex_audit"] = audit_telemetry(output / "p2-telemetry.jsonl", spent)
        review = directory / "hand-confirmed.json"
        if review.exists() and summary.get("controls"):
            summary["forgetting_verdict"] = verdicts(summary["rows"], summary["controls"], load(review))
    save(directory / "summary.json", summary)
    print(f"{args.phase} summary: {directory / 'summary.json'}", flush=True)
    if stats["halted"] or summary.get("blocker") or (args.phase != "p3" and not summary.get("go")):
        raise SystemExit(1)


def projected_within_cap(projection, cap):
    return type(projection) in (int, float) and math.isfinite(projection) and 0 <= projection <= cap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("p1", "p2", "p3"))
    for name in ("output", "source", "installed-python", "flex-source", "wheel"):
        parser.add_argument("--" + name, required=True, type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    retries = parser.add_mutually_exclusive_group()
    retries.add_argument("--retry-pilot-from", type=lambda value: Path(value).resolve(strict=True))
    retries.add_argument("--restart-pilot-after", type=lambda value: Path(value).resolve(strict=True))
    phase(parser.parse_args())


if __name__ == "__main__":
    main()
