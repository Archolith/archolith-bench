"""A large paid LongMemEval run cannot start without the free recall check or a stated reason."""

from __future__ import annotations

import argparse
import json

import pytest

import archolith_bench.cli as cli
from archolith_bench.memory_qa.longmemeval.lib import recall_gate
from archolith_bench.memory_qa.longmemeval.longmemeval import LongMemEvalMemoryAdapter
from archolith_bench.memory_qa.longmemeval.staged import __main__ as staged

STAMP = "2024-03-05T09:15"
FACT = f"- {STAMP}:00Z | said {STAMP}:00Z | user adopted a tortoise named Pebble. | belief: current"
REWORDED = FACT.replace("user adopted", "the user has adopted")
FILLER = "- 2024-03-09T18:40:00Z | said 2024-03-09T18:40:00Z | user repainted the garage door. | belief: current"
IDS = [f"q{i}" for i in range(recall_gate.FREE_LIMIT + 10)]
SETTINGS = {"recall_limit": 20, "source_memories": True, "counted_authority_only": False,
            "namespace_template": "lme-{question_id}"}


def question(qid):
    return {
        "question_id": qid, "question_type": "single-session-user", "question": "What is my tortoise called?",
        "answer": "Pebble", "haystack_dates": ["2024/03/05 (Tue) 09:15"],
        "haystack_sessions": [[{"role": "user", "content": "I adopted a tortoise named Pebble.", "has_answer": True}]],
    }


def write_capture(path, texts, wording="What is my tortoise called?", **settings):
    path.mkdir()
    rows = [{"settings": {**SETTINGS, "menhir_url": "http://localhost:1", **settings}}] + [
        {"arm": "menhir_recall", "task_id": i, "result": {"task_id": i, "question": wording, "recalled": t}}
        for i, t in texts.items()]
    (path / "recall_capture.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """Run the real ``harness`` command line; returns whether the paid part was reached."""
    items = [question(i) for i in IDS]
    monkeypatch.setattr(LongMemEvalMemoryAdapter, "load_items",
                        lambda self, subset, limit, fixture_path=None: items[:limit])
    reached = []

    class Ran(Exception):
        pass

    def paid(*args, **kwargs):
        reached.append(kwargs)
        raise Ran

    monkeypatch.setattr("archolith_bench.harness.run_memory_ab", paid)
    monkeypatch.setattr("archolith_bench.core.targets.assert_not_production", lambda url: None)
    monkeypatch.setattr(cli, "_served_provenance_for", lambda args: {})
    out = tmp_path / "out"

    def run(*extra, scorer="llm-judge", recall_only=True):
        reached.clear()
        argv = ["archolith-bench", "harness", "longmemeval-menhir", "--menhir-url", "http://localhost:18195",
                "--scorer", scorer, "--judge-api-key", "k", "--output-dir", str(out), "--model", "m",
                *(["--recall-only"] if recall_only else ["--confirm-menhir-reset"]), *map(str, extra)]
        monkeypatch.setattr("sys.argv", argv)
        try:
            cli.main()
        except Ran:
            return "paid"
        except SystemExit as exc:
            assert exc.code == 2 and not reached
            return "refused"
        raise AssertionError("neither refused nor ran")

    run.out, run.dir = out, tmp_path
    return run


def write_scored(harness, texts, name=None):
    """A finished run under the checkpoint name this command line would use."""
    args = argparse.Namespace(model="m", scorer="llm-judge", source_memories=True)
    name = name or cli._memory_checkpoint_path(args, LongMemEvalMemoryAdapter(), harness.dir).name
    base = harness.dir / "base"
    base.mkdir()
    rows = [{"arm": "menhir_recall", "task_id": i,
             "result": {"task_id": i, "recalled": t, "response_text": "Pebble", "correct": True}}
            for i, t in texts.items()]
    (base / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return base


def record(harness):
    return read_records(harness.out)[-1]


def read_records(folder):
    rows = [json.loads(line) for line in (folder / recall_gate.RECORD_NAME).read_text(encoding="utf-8").splitlines()]
    assert all(row.pop("at") for row in rows)
    return rows


def test_a_large_judged_run_is_refused_without_the_check(harness, capsys):
    assert harness() == "refused"
    err = capsys.readouterr().err
    assert "capture --menhir-url" in err and "--no-recall-check" in err
    assert not harness.out.exists()


def test_small_runs_pass_untouched(harness):
    assert harness("--limit", recall_gate.FREE_LIMIT) == "paid"
    assert not (harness.out / recall_gate.RECORD_NAME).exists()
    assert harness("--limit", recall_gate.FREE_LIMIT + 1) == "refused"


@pytest.mark.parametrize(("extra", "options"), [
    ((), {"scorer": "containment"}), ((), {"recall_only": False}), (("--arms", "no_memory"), {})])
def test_other_runs_are_not_checked(harness, extra, options):
    assert harness(*extra, **options) == "paid"


def test_a_check_that_would_not_run_is_refused(harness):
    assert harness("--recall-check", "a", "b", scorer="containment") == "refused"
    assert harness("--no-recall-check", "x", scorer="containment") == "paid"  # drivers pass it whatever the scorer


def test_a_stated_reason_is_saved(harness):
    assert harness("--no-recall-check", "first run on this graph") == "paid"
    assert record(harness) == {"skipped": "first run on this graph", "questions_to_score": len(IDS)}
    assert harness("--no-recall-check", "  ") == "refused"
    assert harness("--no-recall-check", "again") == "paid"
    assert [r["skipped"] for r in read_records(harness.out)] == ["first run on this graph", "again"]


def test_the_record_goes_beside_the_result_file(harness):
    assert harness("--no-recall-check", "x", "--out", harness.dir / "mine" / "r.json") == "paid"
    assert read_records(harness.dir / "mine")


def test_the_suggested_capture_uses_this_runs_settings(harness, capsys):
    assert harness("--recall-limit", 7, "--no-source-memories") == "refused"
    err = capsys.readouterr().err
    assert "--recall-limit 7 " in err and "--no-source-memories" in err


def test_a_base_that_covers_too_little_is_refused(harness, capsys):
    new = write_capture(harness.dir / "new", dict.fromkeys(IDS, REWORDED))
    few = write_capture(harness.dir / "few", {IDS[0]: FACT})
    assert harness("--recall-check", few, new) == "refused"
    assert f"lacks {len(IDS) - 1} of the {len(IDS)}" in capsys.readouterr().err
    most = write_capture(harness.dir / "most", dict.fromkeys(IDS[recall_gate.FREE_LIMIT:], FACT))
    assert harness("--recall-check", most, new) == "paid"


def test_a_clean_check_lets_the_run_start_and_is_saved(harness):
    base = write_capture(harness.dir / "a", dict.fromkeys(IDS, FACT))
    new = write_capture(harness.dir / "b", dict.fromkeys(IDS, REWORDED), menhir_url="http://localhost:2")
    assert harness("--recall-check", base, new) == "paid"
    saved = record(harness)
    assert saved["report"]["alarm"] is False and saved["report"]["changed_text"] == len(IDS)


def test_an_alarm_refuses(harness, capsys):
    base = write_capture(harness.dir / "a", dict.fromkeys(IDS, FACT))
    new = write_capture(harness.dir / "b", {**dict.fromkeys(IDS, FACT), **dict.fromkeys(IDS[:8], FILLER)})
    assert harness("--recall-check", base, new) == "refused"
    assert "lost labelled evidence" in capsys.readouterr().err


@pytest.mark.parametrize(("change", "message"), [
    ({"recall_limit": 7}, "recall_limit"),
    ({"source_memories": False}, "source_memories"),
    ({"wording": "What is my turtle called?"}, "worded differently"),
    ({"texts": dict.fromkeys(IDS[:-1], REWORDED)}, "lacks 1"),
])
def test_a_capture_of_something_else_is_refused(harness, capsys, change, message):
    base = write_capture(harness.dir / "a", dict.fromkeys(IDS, FACT))
    new = write_capture(harness.dir / "b", **{"texts": dict.fromkeys(IDS, REWORDED), **change})
    assert harness("--recall-check", base, new) == "refused"
    assert message in capsys.readouterr().err


def test_new_must_be_a_capture_and_not_the_base(harness, capsys):
    scored = write_scored(harness, dict.fromkeys(IDS, FACT))
    capture = write_capture(harness.dir / "a", dict.fromkeys(IDS, FACT))
    assert harness("--recall-check", capture, scored) == "refused"
    assert "not a capture" in capsys.readouterr().err
    assert harness("--recall-check", capture, capture) == "refused"
    assert "same file" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [("--drill-down",), ("--arms", "menhir_recall,menhir_agentic_recall")])
def test_recall_a_capture_cannot_hold_needs_a_reason(harness, extra):
    base = write_capture(harness.dir / "a", dict.fromkeys(IDS, FACT))
    new = write_capture(harness.dir / "b", dict.fromkeys(IDS, REWORDED))
    assert harness("--recall-check", base, new, *extra) == "refused"
    assert harness("--no-recall-check", "agentic arm", *extra) == "paid"


def test_answers_that_can_be_reused_are_not_paid_for_again(harness, capsys):
    from archolith_bench.memory_qa.longmemeval.lib.recall_alarm import main as recall_alarm

    base = write_scored(harness, dict.fromkeys(IDS, FACT))
    new = write_capture(harness.dir / "b", {**dict.fromkeys(IDS, FACT), IDS[0]: REWORDED})
    assert harness("--recall-check", base, new) == "refused"
    assert f"{len(IDS) - 1} of the {len(IDS)} questions recall the same text" in capsys.readouterr().err
    assert recall_alarm(["changed", str(base), str(new), "--reuse-into", str(harness.out)]) == 0
    assert harness("--recall-check", base, new, "--resume") == "paid"
    assert harness("--resume") == "paid"  # one question is left, so no flag is needed


def test_answers_from_another_model_do_not_block(harness):
    base = write_scored(harness, dict.fromkeys(IDS, FACT), name=".checkpoint_other-model.jsonl")
    new = write_capture(harness.dir / "b", dict.fromkeys(IDS, FACT))
    assert harness("--recall-check", base, new) == "paid"


@pytest.fixture
def staged_run(tmp_path, monkeypatch):
    fixture, arm = tmp_path / "f.json", tmp_path / "arm.yaml"
    fixture.write_text(json.dumps([question(i) for i in IDS]), encoding="utf-8")
    recalled = dict.fromkeys(IDS, FACT)
    paid = []

    def search(rundir, arm, items, *args):
        done = rundir.stage("search").done_ids()
        for item in items:
            if item["question_id"] not in done:
                rundir.stage("search").append({
                    "item_id": item["question_id"], "question": item["question"], "context": recalled[item["question_id"]]})

    monkeypatch.setattr(staged, "_search", search)
    monkeypatch.setattr(staged, "_answer", lambda *args: paid.append("answer"))
    monkeypatch.setattr(staged, "_judge", lambda *args: paid.append("judge") or 0)

    def run(*extra, runs="runs", context="legacy"):
        paid.clear()
        arm.write_text(f"name: x\ncontext: {context}\n", encoding="utf-8")
        code = staged.main(["run", "--arm", str(arm), "--fixture", str(fixture), "--runs-dir", str(tmp_path / runs),
                            "--menhir-url", "http://localhost:1", "--menhir-root", str(tmp_path), *map(str, extra)])
        return code, list(paid)

    run.recalled, run.dir = recalled, tmp_path
    return run


def test_staged_run_stops_between_search_and_answer(staged_run, capsys):
    assert staged_run() == (2, [])
    assert "--stages answer,judge" in capsys.readouterr().err
    (saved,) = (staged_run.dir / "runs").iterdir()
    assert len((saved / "search.jsonl").read_text(encoding="utf-8").splitlines()) == len(IDS)

    assert staged_run("--no-recall-check", "first run") == (0, ["answer", "judge"])
    assert read_records(saved)[-1]["skipped"] == "first run"
    assert staged_run("--stages", "search") == (0, [])
    assert staged_run("--limit", "5", runs="small") == (0, ["answer", "judge"])
    assert staged_run(context="none", runs="none") == (0, ["answer", "judge"])


def test_staged_run_compares_its_own_search_rows(staged_run):
    assert staged_run("--stages", "search") == (0, [])
    (base,) = (staged_run.dir / "runs").iterdir()
    assert staged_run("--recall-check", base) == (2, [])  # itself
    assert staged_run("--recall-check", base, runs="same") == (0, ["answer", "judge"])
    staged_run.recalled.update(dict.fromkeys(IDS[:8], FILLER))
    assert staged_run("--recall-check", base, runs="lost") == (2, [])


@pytest.mark.parametrize("flags", [("--no-recall-check", "x"), ("--recall-check", "base")])
def test_staged_run_does_not_answer_saved_rows_it_did_not_select(staged_run, capsys, flags):
    assert staged_run("--stages", "search") == (0, [])
    flags = [staged_run.dir / f if f == "base" else f for f in flags]
    assert staged_run("--limit", 5, *flags) == (2, [])
    assert f"{len(IDS) - 5} unanswered questions outside" in capsys.readouterr().err


def test_staged_check_that_would_not_run_is_refused(staged_run):
    assert staged_run("--stages", "search", "--recall-check", "typo") == (2, [])
    assert staged_run("--recall-check", "typo", context="none") == (2, [])
