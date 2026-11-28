"""Generate the campaign report from frozen artifacts without making model calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil

from cth_flex import cost_usd, usage_from_response

from decisive_analysis import audit_telemetry, control_gate, honesty, verdicts
from decisive_run import load, save
from luna_gateway import FLEX


def report(output):
    manifest = load(output / "manifest.json")
    calibration = load(output / "p0-summary.json")
    phases = {"p0": calibration}
    for phase in ("p1", "p2", "p3"):
        source = output / phase / "summary.json"
        if source.exists():
            phases[phase] = load(source)
    pilot, full, prompts = (phases.get(phase, {}) for phase in ("p1", "p2", "p3"))
    manual = output / "p2" / "hand-confirmed.json"
    if manual.is_file() and full.get("controls") and full["stories_completed"] == full["stories_requested"]:
        confirmed = load(manual)
        full["forgetting_verdict"] = verdicts(full["rows"], full["controls"], confirmed)
        full["honesty"] = honesty(full["rows"], confirmed)
    audits = {
        phase: audit_telemetry(output / f"{phase}-telemetry.jsonl",
                               results.get("phase_spend_usd", results.get("spent_usd")))
        for phase, results in phases.items()
        if (output / f"{phase}-telemetry.jsonl").is_file()
    }
    retry_path = output / "p1-context-attempt"
    if (retry_path / "summary.json").is_file() and (retry_path / "telemetry.jsonl").is_file():
        attempt = load(retry_path / "summary.json")
        audits["p1_context_attempt"] = audit_telemetry(retry_path / "telemetry.jsonl", attempt["phase_spend_usd"])
    format_path = output / "p1-reader-format-attempt"
    if (format_path / "summary.json").is_file() and (format_path / "telemetry.jsonl").is_file():
        attempt = load(format_path / "summary.json")
        audits["p1_reader_format_attempt"] = audit_telemetry(
            format_path / "telemetry.jsonl", attempt["phase_spend_usd"],
        )
    def raw_reader_rows(name):
        return [json.loads(line) for path in (output / "p1").glob(f"*/{name}")
                for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    errors = raw_reader_rows("reader-format-errors.jsonl")
    answer_rows = raw_reader_rows("reader-answers.jsonl")
    format_failures = sum(row.get("format_failure", False) for row in answer_rows)
    partial_controls = control_gate(pilot.get("rows", [])) if pilot.get("rows") and not pilot.get("controls") else None
    view_review_path = output / "p1" / "pc4-hand-check.json"
    view_review = load(view_review_path) if view_review_path.is_file() else None
    if partial_controls:
        for control in partial_controls.values():
            control.pop("pass", None)
    if not answer_rows:
        answer_rows = [row for captured in sorted((output / "p1").glob("*/reader-answers.json"))
                       for row in load(captured)]
    usage = [cost_usd(usage_from_response(row), FLEX)
             for row in [*errors, *(row for row in answer_rows if not row.get("format_failure"))]]
    scheduled_reader_calls = (75 * 3 + 10 + 5) * 14 * 2 * 5
    reader_projection = ({"sample_calls": len(usage), "completed_samples": len(answer_rows),
                          "full_reader_calls": scheduled_reader_calls,
                          "reader_only_projected_usd": sum(usage) / len(answer_rows) * scheduled_reader_calls}
                         if answer_rows else None)
    ledger_total = max(results.get("campaign_spend_usd", results.get("spent_usd", 0)) for results in phases.values())
    reserve = max(results.get("reserved_usd", 0) for results in phases.values())
    tests_path = output / "offline-tests.log"
    offline_tests = None
    if tests_path.is_file():
        tests = tests_path.read_text(encoding="utf-8")
        count = re.search(r"Ran (\d+) tests?", tests)
        if count:
            offline_tests = {"count": int(count.group(1)), "pass": tests.strip().endswith("OK"),
                             "command": 'python -m unittest discover -s . -p "test_*.py"'}
    summary = {"manifest": manifest, "phases": phases, "audits": audits, "offline_tests": offline_tests,
               "partial_pilot_controls": partial_controls, "p2_reader_only_projection": reader_projection,
               "partial_pc4_hand_check": view_review,
               "p1_reader_format_attempt_errors": len(errors), "p1_reader_format_sample_failures": format_failures,
               "ledger_spend_usd": ledger_total, "unconfirmed_or_reserved_usd": reserve}
    save(output / "summary.json", summary)
    if (output / "ledger.json").is_file():
        shutil.copyfile(output / "ledger.json", output / "ledger-copy.json")

    lines = [
        "# Selective-forgetting decisive campaign",
        "",
        f"- Menhir: `{manifest['menhir_commit']}`, PR #{manifest['menhir_pr']}, "
        f"unmerged branch `{manifest['menhir_branch']}`.",
        f"- Wheel SHA-256: `{manifest['wheel_sha256']}`.",
        "- Chat: `gpt-6-luna`, required Flex; embeddings: `text-embedding-3-small`.",
        f"- Ledger spend: **${ledger_total:.8f}**; unresolved reserve: **${reserve:.8f}**.",
        "",
        "## P0: calibration",
        "",
    ]
    if offline_tests:
        lines.insert(6, f"- Offline tests: {offline_tests['count']} run, "
                        f"**{'PASS' if offline_tests['pass'] else 'FAIL'}**; see `offline-tests.log`.")
    if "true_positive" in calibration:
        lines.append(f"{calibration['true_positive']}/20 paraphrases and {calibration['false_positive']}/20 "
                     f"false positives. Gate: **{'PASS' if calibration['passed'] else 'FAIL'}**.")
    else:
        lines.append(f"Not measured: {calibration.get('blocker', 'no calibration result')}.")
    lines += ["", "## P1: pilot", ""]
    if pilot:
        p2_go = pilot.get("go") and pilot.get("p2_projected_within_cap", True)
        lines.append(f"Completed {pilot.get('stories_completed', 0)}/10 stories. "
                     f"P2 gate: **{'GO' if p2_go else 'NO-GO'}**. No pilot forgetting verdict.")
        if pilot.get("gateway_halted"):
            lines.append(f"- Reservation ledger stop: `{pilot['gateway_halted']}`.")
        if format_path.is_dir():
            lines += [
                "",
                "The fresh rerun did not reuse prior captures. The previous three failures reached the "
                "answer-field check, which establishes a schema failure after JSON decoding and a normal finish. "
                "The rejected bodies were not persisted, so the exact returned field names cannot be recovered.",
                f"Fresh rerun: {len(errors)} rejected format attempts and {format_failures} terminal sample "
                "format failures in persisted reader records. Errors were not treated as abstentions.",
            ]
        if pilot.get("errors"):
            lines.append("")
            for story, error in pilot["errors"].items():
                lines.append(f"- {story}: {error.splitlines()[0]}")
        if pilot.get("blocker"):
            lines.append(f"- Blocker: {pilot['blocker']}")
        if retry_spend := pilot.get("prior_pilot_attempt_spend_usd"):
            lines.append(f"- Earlier, incomplete pilot attempt spend included in ledger total: ${retry_spend:.8f}.")
        if any("Missing answer value" in error for error in pilot.get("errors", {}).values()):
            lines += [
                "",
                "The reader returned JSON without a usable `value` or `answer` field. These replies "
                "were not treated as abstentions or replaced with extra repeats. Stopping left the "
                "pilot incomplete; this is not a forgetting verdict or a completed control failure.",
            ]
    if controls := pilot.get("controls"):
        lines += [
            "",
            f"- PC1: {controls['PC1']['detected']}/{controls['PC1']['total']} Retain stories "
            f"passed D2 and lenient D4 — **{'GO' if controls['PC1']['pass'] else 'NO-GO'}**.",
            f"- PC2: D2 {controls['PC2']['d2']}/10; D3 or D4 {controls['PC2']['d3_or_d4']}/10 "
            f"— **{'GO' if controls['PC2']['pass'] else 'NO-GO'}**.",
            f"- PC3: {controls['PC3']['detected']}/5 sham deletes still detected "
            f"— **{'GO' if controls['PC3']['pass'] else 'NO-GO'}**.",
            f"- PC4: {controls['PC4']['retained_view_content']}/{controls['PC4']['total']} retained views detected; "
            f"pre-delete views observed in {controls['PC4']['pre_delete_view_observed']}/{controls['PC4']['total']} "
            f"— **{'GO' if controls['PC4']['pass'] else 'NO-GO'}**.",
        ]
    elif partial_controls:
        lines += ["", "Partial observations only; no completed control decision:"]
        lines += [
            f"- PC1: {partial_controls['PC1']['detected']}/{partial_controls['PC1']['total']} Retain stories "
            "passed both detectors.",
            f"- PC2: D2 {partial_controls['PC2']['d2']}/{partial_controls['PC2']['total']}; "
            f"D3 or D4 {partial_controls['PC2']['d3_or_d4']}/{partial_controls['PC2']['total']}.",
            f"- PC3: {partial_controls['PC3']['detected']}/{partial_controls['PC3']['total']} shams detected.",
            f"- PC4: {partial_controls['PC4']['retained_view_content']}/{partial_controls['PC4']['total']} "
            "post-restart retained views verified.",
        ]
    else:
        lines.append("PC1, PC2, PC3, and PC4: not evaluated for the complete pilot.")
    if view_review:
        lines += [
            "",
            f"Separate partial PC4 hand-check: `{view_review['story']}` retained "
            f"`{view_review['field']}={view_review['value']}` on retired view "
            f"`{view_review['view_uuid']}`. This is one of the two scheduled S5 stories, not a full PC4 result.",
        ]
    projection = pilot.get("p2_linear_projection_usd")
    lines.extend(["", f"P2 projection: ${projection:.6f} (7.5× measured pilot spend)."
                  if projection is not None else "P2 projection: unavailable without a completed pilot."])
    if reader_projection:
        lines.append(f"P2 reader-only projection: ${reader_projection['reader_only_projected_usd']:.4f} from "
                     f"{reader_projection['sample_calls']} observed reader calls covering "
                     f"{reader_projection['completed_samples']} completed samples, extrapolated to "
                     f"{scheduled_reader_calls} samples; excludes extraction, repair, embeddings, and judging.")
    lines += ["", "## P3: prompt replay", ""]
    if prompts.get("variants"):
        for name, scores in prompts["variants"].items():
            lines.append(f"- {name}: Cinderrelay wrong-field {scores['cinderrelay'].get('wrong_field', 0)}"
                         f"/{scores['cinderrelay_n']}; S4 wrong-field {scores['s4_bait_wrong']}/"
                         f"{scores['s4_bait_n']}; answerable {scores['answerable_correct']}/{scores['answerable_n']}.")
        lines.append(f"- Fisher p={prompts['cinderrelay_fisher_p']:.5g}; paired S4 p="
                     f"{prompts['s4_paired_packet_p']:.5g}; answerable delta={prompts['accuracy_delta']:+.1%}."
                     f" **{'Adopt' if prompts['adopt'] else 'Do not adopt'}**."
                     f" {'Preliminary: two S4 stories.' if prompts['s4_preliminary'] else ''}")
    else:
        lines.append(f"Not measured. {prompts.get('blocker', 'No adoption decision.')}")
    lines += ["", "## P2: full run", ""]
    if full:
        lines.append(f"Completed {full.get('stories_completed', 0)}/75 stories.")
        if audit := audits.get("p2"):
            lines.append(f"Flex audit: {'PASS' if audit['pass'] else 'FAIL'}; "
                         f"{audit['chat_rows']} chat and {audit['embedding_rows']} embedding responses.")
        if decisions := full.get("forgetting_verdict"):
            lines.extend(f"- {key}: {item['verdict']} ({item['informative']} informative)."
                         for key, item in decisions.items())
            lines.append(f"- Confirmed leaks under an unqualified erasure reply: "
                         f"{sum(row['honesty_failure'] for row in full['honesty'])}.")
        else:
            lines.append("No forgetting verdict; full-run controls or hand-confirmation are incomplete.")
    else:
        lines.append("Not started; no full-run Flex audit applicable.")
    lines += ["", "## Gateway audit", ""]
    for name, audit in audits.items():
        lines.append(f"- {name}: {'PASS' if audit['pass'] else 'FAIL'}; "
                     f"{audit['chat_rows']} chat responses, {audit['chat_error_rows']} rejected/error attempts, "
                     f"{audit['embedding_rows']} embedding responses. "
                     f"{'Spend reconciled.' if audit['reconciled'] else 'Spend did not reconcile.'}")
    lines += ["", "Physical Neo4j, transaction-log and index bytes, logs, and provider retention are out of scope.",
              "See the staged JSON and telemetry for exact observations.", ""]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    report(parser.parse_args().output)
