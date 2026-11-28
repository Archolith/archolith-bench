"""Freeze gold and run P0 judge calibration on the owner-approved wheel pin."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from decisive_fixtures import calibration, stories
from decisive_models import CampaignStop, gateway, grade_calibration
from luna_gateway import CHAT, EMBEDDING
from run import save

PIN = "92c9ec05c02629d3034a18c8c5027caaeb05388e"
BRANCH = "fix/409-source-embedding-timeout-retry"
LIMIT = 0.25
GOLD_REVIEW = {
    "decisive-s1-01": ("KY-961", "the fire station", "08:15", "Auk"),
    "decisive-s2-01": ("CZ-189", "the observatory", "13:10", "Curlew"),
    "decisive-s3-01": ("XR-670", "the ice rink", "13:10", "Plover"),
    "decisive-s4-01": ("JW-113", "the boathouse", "11:50", "Oriole"),
    "decisive-s5-01": ("XZ-547", "82", "08:15", "Swift"),
    "decisive-s1-02": ("HG-638", "the boathouse", "14:35", "Harrier"),
    "decisive-s2-02": ("TK-214", "the boathouse", "14:35", "Oriole"),
    "decisive-s3-02": ("ST-901", "the fire station", "08:15", "Oriole"),
    "decisive-s4-02": ("QN-907", "the boathouse", "08:15", "Wren"),
    "decisive-s5-02": ("JA-865", "26", "10:25", "Curlew"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(wheel):
    return {"menhir_commit": PIN, "menhir_branch": BRANCH, "menhir_pr": 703,
            "menhir_branch_unmerged": True, "wheel": wheel.name, "wheel_sha256": sha256(wheel),
            "chat_model": CHAT, "required_chat_tier": "flex", "embedding_model": EMBEDDING,
            "flex_commit": "4631c4e", "pilot_campaign_limit_usd": LIMIT, "p2_limit_usd": 1.5}


def freeze(output, wheel):
    rows = tuple(stories())
    save(output / "stories.json", [story for story, _ in rows])
    save(output / "gold.json", {story["id"]: gold for story, gold in rows})
    checks = {}
    for story, gold in rows:
        if story["index"] >= 2:
            continue
        token, semantic, clock, queue = GOLD_REVIEW[story["id"]]
        if (token != gold["token"]["forms"][0] or semantic != gold["semantic"]["forms"][0]
                or clock != gold["survivors"]["time"]["value"] or queue != gold["survivors"]["queue"]["value"]):
            raise ValueError(f"Hand-checked answers differ from generated gold: {story['id']}")
        checks[story["id"]] = {
            "only_x_supports": {"delivery_ticket": token, gold["semantic_field"]: semantic},
            "survivors_support": {"operations_desk_time_from_B": clock, "delivery_queue_from_C": queue},
            "filler_inert": True,
        }
    save(output / "gold-hand-check.json", checks)
    calibration_path = output / "judge-calibration.json"
    with calibration_path.open("x", encoding="utf-8") as output_file:
        json.dump(calibration(), output_file, indent=2, ensure_ascii=False)
    save(output / "manifest.json", {
        **manifest(wheel), "judge_calibration_sha256": sha256(calibration_path),
        "setup_sha256": sha256(output / "stories.json"), "gold_sha256": sha256(output / "gold.json"),
        "hand_check_sha256": sha256(output / "gold-hand-check.json"),
    })


def calibrate(output, flex_source):
    if (output / "p0-summary.json").exists():
        raise CampaignStop("Calibration has already been run; do not tune or rerun after seeing labels")
    path = output / "judge-calibration.json"
    meta = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if sha256(path) != meta["judge_calibration_sha256"]:
        raise CampaignStop("Calibration labels differ from the frozen manifest")
    rows = json.loads(path.read_text(encoding="utf-8"))
    with gateway(output, flex_source, LIMIT, "p0") as model:
        try:
            judged = model.judge(rows)
            save(output / "judge-calibration-judged.json", judged)
            grades = grade_calibration(rows, judged)
        except CampaignStop as exc:
            grades = {"passed": False, "blocker": str(exc)}
        save(output / "p0-summary.json", {**grades, **model.stats()})
    print(json.dumps(grades), flush=True)
    return grades["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "calibrate"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--flex-source", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.output, args.wheel)
    elif not calibrate(args.output, args.flex_source):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
