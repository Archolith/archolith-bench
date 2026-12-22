"""The recall alarm warns about lost labelled evidence and refuses to judge incomplete input."""

import json

import pytest

from archolith_bench.core import recall_check
from archolith_bench.core.recall_check import loss_p_value
from archolith_bench.memory_qa.longmemeval.lib.recall_alarm import main, read_questions

DATE, STAMP = "2024/03/05 (Tue) 09:15", "2024-03-05T09:15"
OTHER_DATE, OTHER_STAMP = "2024/03/09 (Sat) 18:40", "2024-03-09T18:40"
FACT = f"- {STAMP}:00Z | said {STAMP}:00Z | user adopted a tortoise named Pebble. | belief: current"
FILLER = f"- {OTHER_STAMP}:00Z | said {OTHER_STAMP}:00Z | user repainted the garage door. | belief: current"


def question(qid="q0", turns=None, kind="single-session-user"):
    turns = turns or [(DATE, "Thanks for the tips. I adopted a tortoise named Pebble.")]
    return {
        "question_id": qid, "question_type": kind, "question": "What is my tortoise called?", "answer": "Pebble",
        "haystack_dates": [d for d, _ in turns],
        "haystack_sessions": [[{"role": "user", "content": c, "has_answer": True}] for _, c in turns],
    }


def message(text, stamp=STAMP):
    return f"Source memories (raw episodes, oldest first):\n  - {stamp}:00Z | {text}"


def compare_runs(base, new, fixture):
    return recall_check.compare_runs(*({i: {"recalled": t} for i, t in run.items()} for run in (base, new)),
                                     read_questions(fixture))


def lost(base, new, fixture=None):
    return compare_runs({"q0": base}, {"q0": new}, fixture or [question()])["cuts"]["0.6"]["lost"]


def test_a_derived_fact_covers_the_turn():
    assert lost(FACT, FACT) == 0
    assert lost(FACT, FILLER) == 1


def test_a_message_spanning_lines_covers_the_turn():
    text = message("Hello there.\n\nI adopted a tortoise\nnamed Pebble.")
    assert lost(text, text) == 0
    assert compare_runs({"q0": text}, {"q0": text}, [question()])["fully_covered"] == {"base": 1, "new": 1}


def test_the_same_words_from_another_conversation_do_not_count():
    assert lost(FACT, FACT.replace(STAMP, OTHER_STAMP)) == 1


def test_losing_one_of_two_turns_counts_as_a_loss():
    two = question(turns=[(DATE, "I adopted a tortoise named Pebble."), (OTHER_DATE, "Pebble moved into a cedar enclosure.")])
    both = FACT + "\n" + message("Pebble moved into a cedar enclosure.", OTHER_STAMP)
    report = compare_runs({"q0": both}, {"q0": FACT}, [two])
    assert report["fully_covered"] == {"base": 1, "new": 0}
    assert report["lost_ids"] == ["q0"]


def test_sign_test():
    assert loss_p_value(0, 0) == 1.0
    assert loss_p_value(5, 0) == pytest.approx(1 / 32)
    assert loss_p_value(26, 16) == pytest.approx(0.082, abs=0.001)


def write_run(path, texts, arm="menhir_recall", tail=""):
    rows = [json.dumps({"arm": arm, "task_id": i, "result": {"recalled": t}}) for i, t in texts]
    path.write_text("\n".join(rows) + "\n" + tail, encoding="utf-8")
    return str(path)


@pytest.fixture
def compare(tmp_path):
    ids = [f"q{i}" for i in range(12)]
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps([question(i) for i in ids] + [question("q99_abs")]), encoding="utf-8")

    def run(base, new, **kwargs):
        a = write_run(tmp_path / "base.jsonl", base if isinstance(base, list) else [(i, base) for i in ids])
        b = write_run(tmp_path / "new.jsonl", new, **kwargs)
        return main(["compare", a, b, "--fixture", str(fixture), "--json", str(tmp_path / "out.json")])

    run.ids, run.dir, run.fixture = ids, tmp_path, str(fixture)
    return run


@pytest.mark.parametrize(("dropped", "code"), [(4, 0), (5, 1)])
def test_alarm_threshold(compare, capsys, dropped, code):
    new = [(q, FILLER if n < dropped else FACT) for n, q in enumerate(compare.ids)]
    assert compare(FACT, new) == code
    report = json.loads((compare.dir / "out.json").read_text(encoding="utf-8"))
    assert report["alarm"] is bool(code)
    assert report["cuts"]["0.6"]["lost"] == dropped
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("ALARM" if code else "No alarm")


def test_gains_never_alarm(compare):
    assert compare(FILLER, [(q, FACT) for q in compare.ids]) == 0


def test_empty_recall_on_some_questions_is_a_loss_not_an_error(compare):
    assert compare(FACT, [(q, "" if n < 5 else FACT) for n, q in enumerate(compare.ids)]) == 1


def test_abstention_questions_are_skipped(compare):
    good = [(q, FACT) for q in compare.ids]
    assert compare([*good, ("q99_abs", FACT)], good) == 0


def test_last_row_wins(compare):
    assert compare(FACT, [(q, FILLER) for q in compare.ids] + [(q, FACT) for q in compare.ids]) == 0


def test_a_partial_run_is_refused(compare, capsys):
    assert compare(FACT, [(q, FACT) for q in compare.ids[:-1]]) == 2
    assert "lacks 1 of 12" in capsys.readouterr().err


def test_a_changed_text_format_is_refused(compare, capsys):
    assert compare(FACT, [(q, "tortoise: Pebble") for q in compare.ids]) == 2
    assert "format" in capsys.readouterr().err


def test_a_missing_arm_is_refused(compare):
    assert compare(FACT, [(q, FACT) for q in compare.ids], arm="no_memory") == 2


def test_only_a_torn_last_line_is_tolerated(compare):
    good = [(q, FACT) for q in compare.ids]
    assert compare(FACT, good, tail='{"arm": "menhir') == 0
    assert compare(FACT, good, tail='{"arm": "menhir\n{"arm": "x"}\n') == 2


def test_a_directory_must_hold_exactly_one_run(compare):
    run = compare.dir / "run"
    run.mkdir()
    args = ["compare", str(run), str(run), "--fixture", compare.fixture]
    assert main(args) == 2
    write_run(run / ".checkpoint_a.jsonl", [(q, FACT) for q in compare.ids])
    assert main(args) == 0
    write_run(run / ".checkpoint_b.jsonl", [(q, FACT) for q in compare.ids])
    assert main(args) == 2


class RecallOnlyClient:
    """Has recall and nothing else, so an ingest or reset would raise."""

    def __init__(self, fail_on=None):
        self.asked, self.fail_on = [], fail_on

    def __call__(self, url, **kwargs):
        self.options = kwargs
        return self

    def recall(self, namespace, query, limit=10):
        if namespace == self.fail_on:
            raise RuntimeError("connection lost")
        self.asked.append((namespace, limit))
        return ["pet: Pebble", FACT]


@pytest.fixture
def capture(compare):
    out = compare.dir / "cap"

    def run(client, *extra, url="http://localhost:18195"):
        return main(["capture", "--menhir-url", url, "--fixture", compare.fixture, "--out", str(out), *extra],
                    client_factory=client)

    run.file, run.out, run.compare = out / "recall_capture.jsonl", str(out), compare
    return run


def test_capture_saves_text_that_compare_accepts(capture):
    client = RecallOnlyClient()
    assert capture(client, "--source-memories") == 0
    assert client.options["source_memories"] is True
    assert client.asked == [(f"lme-{q}", 20) for q in [*capture.compare.ids, "q99_abs"]]
    rows = [json.loads(line) for line in capture.file.read_text(encoding="utf-8").splitlines()]
    assert rows[1]["result"]["recalled"] == "pet: Pebble\n" + FACT
    assert main(["compare", capture.out, capture.out, "--fixture", capture.compare.fixture]) == 0


def test_capture_resumes_after_a_failure_and_a_torn_line(capture):
    assert capture(RecallOnlyClient(fail_on="lme-q3")) == 2
    with capture.file.open("a", encoding="utf-8") as f:
        f.write('{"arm": "menhir_rec')
    client = RecallOnlyClient()
    assert capture(client) == 0
    assert [n for n, _ in client.asked] == [f"lme-{q}" for q in [*capture.compare.ids[3:], "q99_abs"]]
    rows = [json.loads(line) for line in capture.file.read_text(encoding="utf-8").splitlines()]
    assert [r["task_id"] for r in rows[1:]] == [*capture.compare.ids, "q99_abs"]


def test_capture_refuses_to_mix_settings(capture):
    assert capture(RecallOnlyClient(), "--limit", "2") == 0
    before = capture.file.read_bytes()
    client = RecallOnlyClient()
    assert capture(client, "--recall-limit", "5") == 2
    assert client.asked == []
    assert capture.file.read_bytes() == before


def test_capture_refuses_a_target_that_is_not_a_throwaway(capture):
    def never(*args, **kwargs):
        raise AssertionError("client created")

    assert capture(never, url="https://memory.example.com") == 2
    assert not capture.file.exists()


def test_capture_matches_the_paid_harness_default(capture):
    client = RecallOnlyClient()
    assert capture(client) == 0
    assert client.options["source_memories"] is True
    assert client.options["counted_authority_only"] is False


def test_capture_of_nothing_is_not_a_success(capture):
    class Empty(RecallOnlyClient):
        def recall(self, namespace, query, limit=10):
            return []

    assert capture(Empty()) == 2


def test_a_bad_namespace_template_is_refused_before_writing(capture):
    assert capture(RecallOnlyClient(), "--namespace-template", "{question_id}-{x}") == 2
    assert not capture.file.exists()


def test_a_malformed_fixture_is_not_an_alarm(compare):
    rows = json.loads(open(compare.fixture, encoding="utf-8").read())
    rows[0]["haystack_dates"].append(rows[0]["haystack_dates"][0])
    with open(compare.fixture, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    assert compare(FACT, [(q, FACT) for q in compare.ids]) == 2
