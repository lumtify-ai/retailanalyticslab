"""The site's demo is the Turkish full run's, in English (`site_demo.py`): the same choices, the same cards, the same numbers in every
sentence; and it speaks as the articles do (no year, no season code, no claim that a gift earns anything)."""

import json
import re

import pytest

import scenarios
import site_demo
import turkish_run

CARD = list(scenarios.MEASURES)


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
    key = "premium-full|store|new"

    def broken(change) -> dict:
        x = json.loads(json.dumps(demo))
        change(x)
        return x
    for change, message in ((lambda x: x["results"][key]["summary"].update(remaining_mean_try=4050), "the card differs"),
                            (lambda x: x["results"][key]["summary"].update(absent_pct=21.0), "the card differs"),
                            (lambda x: x["results"][key]["verdict"].update(word="Mid-price product, at full price"), "names another basket"),
                            (lambda x: x["results"][key]["verdict"].update(name="online, came yesterday, we do not know yet"), "names another basket"),
                            (lambda x: x["results"][key]["verdict"].update(note="Remaining value is the contribution of the 365 days after the first day."),
                             "numbers in the verdict"),
                            (lambda x: x["parameters"][0].update(start="premium-full"), "the choices of `basket`"),
                            (lambda x: x["parameters"][2]["values"].reverse(), "the choices of `status`")):
        with pytest.raises(ValueError, match=message):
            site_demo.check(tr, broken(change))


def test_the_form(demo):
    basket, channel, status = demo["parameters"]
    assert (tuple(basket["values"]), tuple(channel["values"]), tuple(status["values"])) == (tuple(scenarios.BASKET), tuple(scenarios.CHANNELS),
                                                                                            tuple(scenarios.STATUSES))
    assert {p["name"]: p["start"] for p in demo["parameters"]} == scenarios.START
    assert list(demo["results"]) == [f"{b}|{c}|{s}" for b in basket["values"] for c in channel["values"] for s in status["values"]]
    assert len(demo["results"]) == 36
    for key, r in demo["results"].items():
        b, c, s = key.split("|")
        assert set(r) == {"summary", "rows", "verdict"} and set(r["verdict"]) == {"word", "name", "note"}, key
        assert list(r["summary"]) == CARD and r["rows"] == [], key
        assert all(isinstance(v, int) for v in r["summary"].values()), key
        assert r["verdict"]["word"].lower() == scenarios.BASKET[b] and r["verdict"]["note"] == scenarios.NOTE[s], key


def test_the_story_is_on_the_dial(demo):
    """The dial opens on a mid-price basket at full price, bought in a store by a customer who came yesterday. The full-price premium
    basket leaves more than any other on the first evening, the discounted entry basket least; a premium customer not seen for a month
    still leaves more than a mid-price customer who came back; and of those not seen for 90 days about half do not come at all."""
    new = {b: demo["results"][f"{b}|store|new"]["summary"] for b in scenarios.BASKET}
    assert max(new, key=lambda b: new[b]["remaining_mean_try"]) == "premium-full"
    assert min(new, key=lambda b: new[b]["remaining_mean_try"]) == "entry-discounted"
    assert new["premium-discounted"]["remaining_mean_try"] > new["mid-full"]["remaining_mean_try"]
    for r in demo["results"].values():
        assert r["summary"]["remaining_median_try"] <= r["summary"]["remaining_mean_try"]
    absent = [demo["results"][f"{b}|{c}|absent"]["summary"]["absent_pct"] for b in scenarios.BASKET for c in scenarios.CHANNELS]
    assert 40 < min(absent) and max(absent) < 60


def test_it_speaks_as_the_articles_do(demo):
    """Every note says what the remaining value covers; no season code, no year, no em dash, and no word that a gift earns money."""
    for key, r in demo["results"].items():
        words = " ".join(r["verdict"].values())
        assert not re.search(r"\bMDL\d|\b(?:AW|SS)\d\d\b|\b(?:19|20)\d\d\b|—|\bearn|\bgain", words), key
        assert "emaining value" in r["verdict"]["note"], key
    assert "the first basket is not in it" in scenarios.NOTE["new"] and "starts on day 91" in scenarios.NOTE["came"]
