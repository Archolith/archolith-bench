"""The recall checks work on any question set, not only LongMemEval, and reuse only answers whose recall is unchanged."""

import json

import pytest

from archolith_bench.core.recall_check import main
from archolith_bench.memory_qa.longmemeval.checkpoint import MemoryCheckpoint

ARM = "menhir_recall"
RUNBOOK = {"text": "The billing service restarts from the blue runbook.", "source": "docs/runbook.md"}


def question(qid, **extra):
    return {"id": qid, "question": "Where is the billing restart described?", "answer": "The blue runbook",
            "evidence": [RUNBOOK], **extra}


def result(text, **extra):
    return {"task_id": "x", "recalled": text, **extra}


@pytest.fixture
def files(tmp_path):
    def write(name, rows):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return str(path)

    def run(name, results):
        return write(name, [{"arm": ARM, "task_id": i, "result": {**r, "task_id": i}} for i, r in results.items()])

    write.run, write.dir = run, tmp_path
    return write


IDS = [f"q{i}" for i in range(6)]


def compare(files, base, new, questions=None):
    q = files("questions.jsonl", questions or [question(i) for i in IDS])
    return main(["compare", files.run("a.jsonl", dict.fromkeys(IDS, base)),
                 files.run("b.jsonl", dict.fromkeys(IDS, new)), "--questions", q])


def from_file(source, text=RUNBOOK["text"]):
    return result(text, items=[{"text": text, "source": source}])


def test_another_system_supplies_its_own_items_and_sources(files):
    good = from_file("docs/runbook.md")
    assert compare(files, good, good) == 0
    assert compare(files, good, from_file("docs/runbook.md", "Lunch is at noon.")) == 1
    assert compare(files, good, from_file("docs/other.md")) == 1


def test_evidence_without_a_source_may_come_from_anywhere(files):
    anywhere = [question(i, evidence=[{"text": RUNBOOK["text"]}]) for i in IDS]
    assert compare(files, from_file("docs/runbook.md"), from_file("docs/other.md"), anywhere) == 0


def test_plain_text_without_items_is_refused(files, capsys):
    assert compare(files, result(RUNBOOK["text"]), result(RUNBOOK["text"])) == 2
    assert "needs its own items" in capsys.readouterr().err


@pytest.mark.parametrize("rows", [
    [{"id": i, "question": "?"} for i in IDS],
    [{"question": "no id"}],
    [question("q0"), question("q0")],
    [question("q0", evidence=[{"source": "no text"}])],
])
def test_unusable_questions_are_refused(files, rows):
    good = from_file("docs/runbook.md")
    assert compare(files, good, good, rows) == 2


def test_capture_uses_each_questions_own_namespace(files):
    asked = []

    class Client:
        def __init__(self, url, **kwargs):
            pass

        def recall(self, namespace, query, limit):
            asked.append(namespace)
            return ["text"]

    q = files("q.jsonl", [question("a", namespace="team-7"), question("b"), {"id": "c", "question": "No evidence?"}])
    assert main(["capture", "--menhir-url", "http://localhost:18195", "--questions", q,
                 "--out", str(files.dir / "cap")], client_factory=Client) == 0
    assert asked == ["team-7", "b", "c"]


def scored(text, correct=True):
    return result(text, response_text="an answer", correct=correct, input_tokens=5)


def test_changed_lists_what_needs_scoring(files, capsys):
    base = files.run("a.jsonl", {"same": scored("x"), "differs": scored("x"), "absent": scored("x")})
    new = files.run("b.jsonl", {"same": result("x"), "differs": result("x "), "extra": result("x")})
    out = files.dir / "ids.txt"
    assert main(["changed", base, new, "--ids-out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").split() == ["differs", "absent"]
    assert "Same recalled text: 1 of 3" in capsys.readouterr().out


def test_a_resumed_run_finds_only_the_reused_answers(files):
    name = ".checkpoint_any_s_model.jsonl"
    files.run(f"old/{name}", {"same": scored("x", correct=False), "differs": scored("x")})
    new = files.run("b.jsonl", {"same": result("x"), "differs": result("y")})
    args = ["changed", str(files.dir / "old"), new, "--reuse-into", str(files.dir / "next")]
    assert main(args) == 0
    checkpoint = MemoryCheckpoint(files.dir / "next" / name)
    assert checkpoint.get(ARM, "same").correct is False
    assert checkpoint.get(ARM, "same").response_text == "an answer"
    assert checkpoint.get(ARM, "differs") is None
    before = (files.dir / "next" / name).read_bytes()
    assert main(args) == 2
    assert (files.dir / "next" / name).read_bytes() == before


def test_a_capture_has_no_answers_to_reuse(files):
    run = files.run("a.jsonl", {"q0": result("x")})
    assert main(["changed", run, run, "--reuse-into", str(files.dir / "next")]) == 2
    assert not (files.dir / "next").exists()


def test_evidence_that_neither_run_can_show_is_refused(files, capsys):
    elsewhere = from_file("docs/other.md")
    assert compare(files, elsewhere, elsewhere) == 2
    assert "neither run covers" in capsys.readouterr().err


@pytest.mark.parametrize(("share", "code"), [(5, 1), (7, 0)])
def test_the_alarm_uses_the_documented_cut(files, share, code):
    """Ten equally rare words: keeping 5 is below the 0.6 cut, keeping 7 is above it."""
    words = "alder birch cedar dogwood elder fir ginkgo hazel ivy juniper".split()
    asked = [question(i, evidence=[{"text": " ".join(words)}]) for i in IDS]

    def run(n):
        return result("x", items=[{"text": " ".join(words[:n])}])

    assert compare(files, run(10), run(share), asked) == code


def test_reuse_keeps_the_no_memory_answers(files):
    name = ".checkpoint_any_s_model.jsonl"
    rows = [{"arm": arm, "task_id": i, "result": {**scored(text), "task_id": i}}
            for i in ("same", "differs") for arm, text in ((ARM, "x"), ("no_memory", ""), ("value_recall", "x"))]
    files(f"old/{name}", rows)
    new = files.run("b.jsonl", {"same": result("x"), "differs": result("y")})
    assert main(["changed", str(files.dir / "old"), new, "--reuse-into", str(files.dir / "next")]) == 0
    kept = [json.loads(line) for line in (files.dir / "next" / name).read_text(encoding="utf-8").splitlines()]
    assert {(r["arm"], r["task_id"]) for r in kept} == {
        (ARM, "same"), ("no_memory", "same"), ("no_memory", "differs")}


def test_answers_to_a_reworded_question_are_not_reused(files):
    base = files.run("a.jsonl", {"q0": {**scored("x"), "question": "Old wording?"}})
    new = files.run("b.jsonl", {"q0": result("x", question="New wording?")})
    assert main(["changed", base, new, "--reuse-into", str(files.dir / "next")]) == 2
    assert not (files.dir / "next").exists()


def test_a_file_error_is_not_an_alarm(files):
    run = files.run("a.jsonl", {"q0": scored("x")})
    assert main(["changed", run, run, "--ids-out", str(files.dir / "missing" / "ids.txt")]) == 2
    (files.dir / "utf16.jsonl").write_text("{}", encoding="utf-16")
    assert main(["changed", str(files.dir / "utf16.jsonl"), run]) == 2
