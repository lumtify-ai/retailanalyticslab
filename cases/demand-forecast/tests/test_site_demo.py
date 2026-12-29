"""The site's demo is the Turkish full run's, in English (`site_demo.py`): the same choices, the same cards, the same numbers in every
sentence; and it speaks as the articles do (no option id, no season code, no year)."""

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
    key = "Skirt|last_sales"

    def broken(change) -> dict:
        x = json.loads(json.dumps(demo))
        change(x)
        return x
    for change, message in ((lambda x: x["results"][key]["summary"].update(leftover_gap_mtry=-11.4), "the card differs"),
                            (lambda x: x["results"][key]["summary"].update(initial_buy_gap_units=-79700.0), "the card differs"),
                            (lambda x: x["results"][key]["verdict"].update(word="Dress"), "names another category"),
                            (lambda x: x["results"][key]["verdict"].update(note="The median of 3 separate streams."), "numbers in the verdict"),
                            (lambda x: x["results"]["Skirt|x110"]["verdict"].update(name="Lumoda's plan, a flat 20% more"), "numbers in the verdict"),
                            (lambda x: x["parameters"][1].update(start="bias"), "the choices of `method`"),
                            (lambda x: x["parameters"][0]["values"].reverse(), "the choices of `category`")):
        with pytest.raises(ValueError, match=message):
            site_demo.check(tr, broken(change))


def test_the_form(demo):
    category, method = demo["parameters"]
    assert (len(category["values"]), tuple(method["values"])) == (17, tuple(scenarios.METHODS))
    assert {p["name"]: p["start"] for p in demo["parameters"]} == scenarios.START
    assert list(demo["results"]) == [f"{c}|{m}" for c in category["values"] for m in method["values"]]
    for key, r in demo["results"].items():
        assert set(r) == {"summary", "rows", "verdict"} and set(r["verdict"]) == {"word", "name", "note"}, key
        assert list(r["summary"]) == ["forecast_gap_pct", "initial_buy_gap_units", "leftover_gap_mtry", "gap_after_purchases_mtry"], key
        assert r["verdict"]["word"] == key.split("|")[0] and r["verdict"]["name"] == scenarios.METHODS[key.split("|")[1]], key


def test_the_story_is_on_the_dial(demo):
    """The dial opens on the story's list: skirts bought by last year's sales. The forecast is far below true demand, far fewer are
    ordered, less is left over, and the money after purchases is still behind. Asking for a flat 10% more orders more skirts."""
    listed, more = (demo["results"][f"Skirt|{m}"]["summary"] for m in ("last_sales", "x110"))
    assert listed["forecast_gap_pct"] < -30 and listed["initial_buy_gap_units"] < 0 and listed["leftover_gap_mtry"] < 0 > listed["gap_after_purchases_mtry"]
    assert more["initial_buy_gap_units"] > 0


def test_it_speaks_as_the_articles_do(demo):
    """Every note says over what it was measured; no option id, no season code, no year in a sentence."""
    for key, r in demo["results"].items():
        words = " ".join(r["verdict"].values())
        assert not re.search(r"\bMDL\d|\b(?:AW|SS)\d\d\b|\b(?:19|20)\d\d\b", words), key
        assert r["verdict"]["note"].endswith(scenarios.CONDITION), key
    assert "three completed seasons" in scenarios.CONDITION and "median of five" in scenarios.CONDITION
