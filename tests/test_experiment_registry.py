"""The experiment registry: checked-in rows are valid and the README matches them."""

from __future__ import annotations

import pytest

from archolith_bench.core import experiment_registry as registry


def _row(**overrides: str) -> dict[str, str]:
    row = dict.fromkeys(registry.FIELDS, "x")
    row.update(id="an-idea", cost_usd="0.05", date="2026-12-22", area="measurement", outcome="loss", state="off")
    row.update(overrides)
    return row


def test_checked_in_rows_are_valid():
    assert registry.problems(registry.read_rows()) == []


def test_readme_tables_match_the_csv():
    text = registry.README_PATH.read_text(encoding="utf-8")
    assert registry.render_text(registry.read_rows(), text) == text


def test_readme_explains_every_outcome():
    text = registry.README_PATH.read_text(encoding="utf-8")
    assert all(f"| {outcome} |" in text for outcome in registry.OUTCOMES)


@pytest.mark.parametrize(
    "change",
    [
        {"outcome": "success"},
        {"state": "shipped"},
        {"area": "other"},
        {"date": "Dec 2026"},
        {"date": "2026-02-31"},
        {"date": "2026-13"},
        {"cost_usd": "lots"},
        {"evidence": " "},
        {"id": "An Idea"},
        {"outcome": "open", "next": ""},
        {"lesson": "two\nlines"},
    ],
)
def test_a_bad_row_is_reported(change):
    assert registry.problems([_row()]) == []
    assert registry.problems([_row(**change)])


@pytest.mark.parametrize("change", [{"date": "2026-11"}, {"cost_usd": ""}, {"cost_usd": "0"}])
def test_a_month_or_an_unknown_cost_is_allowed(change):
    assert registry.problems([_row(**change)]) == []


def test_check_fails_when_the_readme_is_stale(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text(registry.README_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(registry, "README_PATH", readme)
    assert registry.main(["check"]) == 0
    readme.write_text(readme.read_text(encoding="utf-8").replace("`closest-first-7`", "`other`"), encoding="utf-8")
    assert registry.main(["check"]) != 0


def test_a_repeated_id_is_reported():
    assert registry.problems([_row(), _row()]) == ["an-idea: id is used twice"]


def test_a_row_with_missing_columns_is_refused(tmp_path):
    path = tmp_path / "registry.csv"
    path.write_text(",".join(registry.FIELDS) + "\nonly-an-id\n", encoding="utf-8")
    with pytest.raises(registry.RegistryError, match="entry 1"):
        registry.read_rows(path)


def test_render_keeps_prose_and_escapes_pipes():
    text = f"before\n{registry.BEGIN_MARKER}\nold\n{registry.END_MARKER}\nafter\n"
    rendered = registry.render_text([_row(result="a|b")], text)
    assert rendered.startswith("before\n") and rendered.endswith("\nafter\n")
    assert "old" not in rendered
    assert "a\\|b" in rendered


def test_render_refuses_a_readme_without_markers():
    with pytest.raises(registry.RegistryError):
        registry.render_text([_row()], "no markers")


def test_find_needs_every_word():
    rows = [_row(id="one", idea="Rerank messages"), _row(id="two", idea="Rerank entities")]
    assert [row["id"] for row in registry.find(rows, ["rerank", "ENTITIES"])] == ["two"]
