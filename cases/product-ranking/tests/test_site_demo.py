"""The site's demo is the Turkish full run's, in English (`site_demo.py`): the same choices, the same cards, the same numbers in every
sentence; and it speaks as the articles do (no option id, no season code, no year, no claim about money)."""

import json
import re

import pytest

import scenarios
import site_demo
import turkish_run

CARD = ["clicks_100", "click_difference_pct", "top10_sales_pct", "sized_clicks_100"]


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
    key = "Women's Bottoms|zip"

    def broken(change) -> dict:
        x = json.loads(json.dumps(demo))
        change(x)
        return x
    for change, message in ((lambda x: x["results"][key]["summary"].update(clicks_100=143.1), "the card differs"),
                            (lambda x: x["results"][key]["summary"].update(top10_sales_pct=53.0), "the card differs"),
                            (lambda x: x["results"][key]["verdict"].update(word="Men's Bottoms"), "names another list"),
                            (lambda x: x["results"][key]["verdict"].update(note="The median of 3 separate click streams."), "numbers in the verdict"),
                            (lambda x: x["results"]["Women's Bottoms|clicks"]["verdict"].update(name="clicks of the last 14 days"), "numbers in the verdict"),
                            (lambda x: x["parameters"][1].update(start="zip"), "the choices of `rule`"),
                            (lambda x: x["parameters"][0]["values"].reverse(), "the choices of `list`")):
        with pytest.raises(ValueError, match=message):
            site_demo.check(tr, broken(change))


def test_the_form(demo):
    lists, rules = demo["parameters"]
    assert (len(lists["values"]), tuple(rules["values"])) == (11, tuple(scenarios.RULES)) and len(scenarios.RULES) == 6
    assert {p["name"]: p["start"] for p in demo["parameters"]} == scenarios.START
    assert list(demo["results"]) == [f"{l}|{r}" for l in lists["values"] for r in rules["values"]]
    for key, r in demo["results"].items():
        assert set(r) == {"summary", "rows", "verdict"} and set(r["verdict"]) == {"word", "name", "note"}, key
        assert list(r["summary"]) == CARD and r["rows"] == [], key
        assert r["verdict"]["word"] == key.split("|")[0] and r["verdict"]["name"] == scenarios.RULES[key.split("|")[1]], key


def test_the_story_is_on_the_dial(demo):
    """The dial opens on the story's list under Lumoda's rule. Corrected interest brings more clicks and leaves fewer of the sold units
    in the first ten positions; the zip stands between the two on both; putting sizes in stock first brings more clicks on a size
    that can be bought."""
    lumoda, corrected, zipped, sized = (demo["results"][f"Women's Bottoms|{r}"]["summary"] for r in ("lumoda", "corrected", "zip", "zip_sized"))
    assert lumoda["click_difference_pct"] == 0
    assert lumoda["clicks_100"] < zipped["clicks_100"] < corrected["clicks_100"]
    assert corrected["top10_sales_pct"] < zipped["top10_sales_pct"] < lumoda["top10_sales_pct"]
    assert sized["sized_clicks_100"] > zipped["sized_clicks_100"] and sized["clicks_100"] < zipped["clicks_100"]


def test_it_speaks_as_the_articles_do(demo):
    """Every note says over what it was measured and that no money is shown; no option id, no season code, no year in a sentence."""
    for key, r in demo["results"].items():
        words = " ".join(r["verdict"].values())
        assert not re.search(r"\bMDL\d|\b(?:AW|SS)\d\d\b|\b(?:19|20)\d\d\b|—", words), key
        assert r["verdict"]["note"].endswith(scenarios.CONDITION), key
    assert "does not move sales" in scenarios.CONDITION and "median of five" in scenarios.CONDITION
