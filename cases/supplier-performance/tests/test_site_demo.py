"""The site's demo is the Turkish full run's, in English (`site_demo.py`): the same choices, the same cards, the same numbers in every
sentence; and it speaks as the articles do (a gap against Lumoda's habit, no supplier id, no season code)."""

import json
import re

import pytest

import scenarios
import site_demo
import turkish_run


@pytest.fixture(scope="module")
def demo() -> dict:
    return json.loads(scenarios.TARGET.read_text(encoding="utf-8"))


def test_the_file_is_what_the_turkish_run_gives(demo):
    if not site_demo.TR_FILE.exists() or not (turkish_run.TR_CASE / "cikti" / "analiz.json").exists():
        pytest.skip("no Turkish run or demo file")
    assert demo == site_demo.build()  # `build` compares every card and every number with the Turkish site's file


def test_a_changed_number_or_choice_is_caught(demo):
    if not site_demo.TR_FILE.exists():
        pytest.skip("no Turkish demo file")
    tr = json.loads(site_demo.TR_FILE.read_text(encoding="utf-8"))
    site_demo.check(tr, demo)
    key = "Dress|total"

    def broken(change) -> dict:
        x = json.loads(json.dumps(demo))
        change(x)
        return x
    for change, message in ((lambda x: x["results"][key]["summary"].update(purchases_gap_mtry=9.6), "the card differs"),
                            (lambda x: x["results"][key]["summary"].update(repeat_gap_units=-12420.0), "the card differs"),
                            (lambda x: x["results"][key]["verdict"].update(word="Skirt"), "names another category"),
                            (lambda x: x["results"][key]["verdict"].update(note="The median of 3 separate futures."), "numbers in the verdict"),
                            (lambda x: x["parameters"][1].update(start="raw"), "the choices of `rule`"),
                            (lambda x: x["parameters"][0]["values"].reverse(), "the choices of `category`")):
        with pytest.raises(ValueError, match=message):
            site_demo.check(tr, broken(change))


def test_the_form(demo):
    category, rule = demo["parameters"]
    assert (len(category["values"]), tuple(rule["values"])) == (17, tuple(scenarios.RULES))
    assert {p["name"]: p["start"] for p in demo["parameters"]} == scenarios.START
    assert list(demo["results"]) == [f"{c}|{r}" for c in category["values"] for r in rule["values"]]
    for key, r in demo["results"].items():
        assert set(r) == {"summary", "rows", "verdict"} and set(r["verdict"]) == {"word", "name", "note"}, key
        assert list(r["summary"]) == ["purchases_gap_mtry", "revenue_gap_mtry", "gap_after_purchases_mtry", "repeat_gap_units"], key
        assert r["verdict"]["word"] == key.split("|")[0] and r["verdict"]["name"] == scenarios.RULES[key.split("|")[1]], key


def test_the_story_is_on_the_dial(demo):
    """The first article's dresses are the `narrow` rule's: it pays less and sells less still. The headline rule pays less for dresses
    too, but loses far less revenue."""
    narrow, total = (demo["results"][f"Dress|{r}"]["summary"] for r in ("narrow", "total"))
    assert narrow["purchases_gap_mtry"] < 0 and narrow["revenue_gap_mtry"] < narrow["purchases_gap_mtry"] and narrow["gap_after_purchases_mtry"] < 0
    assert narrow["repeat_gap_units"] < 0 < total["gap_after_purchases_mtry"]


def test_it_speaks_as_the_articles_do(demo):
    """Every note names what the gap is against and what was measured; no supplier id, no season code, no year in a sentence."""
    for key, r in demo["results"].items():
        words = " ".join(r["verdict"].values())
        assert not re.search(r"\bSUP\d\d\b|\bT\d\d\b|\b(?:AW|SS)\d\d\b|\b(?:19|20)\d\d\b", words), key
        assert r["verdict"]["note"].endswith(scenarios.CONDITION), key
    assert "against Lumoda's habit" in scenarios.CONDITION and "median of five" in scenarios.CONDITION
