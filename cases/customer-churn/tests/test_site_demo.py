"""The site's demo is the Turkish full run's, in English (`site_demo.py`): the same choices, the same cards, the same numbers in every
sentence; and it speaks as the articles do (nobody is "saved", no store id in a sentence, no campaign is claimed)."""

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
    if not site_demo.TR_FILE.exists() or not all((turkish_run.TR_CASE / "cikti" / f).exists() for f in turkish_run.FILES):
        pytest.skip("no Turkish run or demo file")
    assert demo == site_demo.build()  # `build` compares every card and every number with the Turkish site's file


def test_a_changed_number_or_choice_is_caught(demo):
    if not site_demo.TR_FILE.exists():
        pytest.skip("no Turkish demo file")
    tr = json.loads(site_demo.TR_FILE.read_text(encoding="utf-8"))
    site_demo.check(tr, demo)
    key = "silence_x|50000"

    def broken(change) -> dict:
        x = json.loads(json.dumps(demo))
        change(x)
        return x
    for change, message in ((lambda x: x["results"][key]["summary"].update(absent_customers=1), "the card differs"),
                            (lambda x: x["results"][key]["summary"].update(absent_spend_mtry=258), "the card differs"),
                            (lambda x: x["results"][key]["verdict"].update(word="A list of 5,000"), "numbers in the verdict"),
                            (lambda x: x["parameters"][0].update(start="silence_x"), "the choices of `rule`"),
                            (lambda x: x["parameters"][1]["value_labels"].update({"50000": "50 thousand"}), "label's numbers")):
        with pytest.raises(ValueError, match=message):
            site_demo.check(tr, broken(change))


def test_the_form(demo):
    rule, size = demo["parameters"]
    assert (tuple(rule["values"]), size["values"]) == (tuple(scenarios.RULES), ["10000", "20000", "50000", "100000"])
    assert {p["name"]: p["start"] for p in demo["parameters"]} == scenarios.START
    assert list(demo["results"]) == [f"{r}|{n}" for r in rule["values"] for n in size["values"]]
    for key, r in demo["results"].items():
        assert set(r) == {"summary", "rows", "verdict"} and set(r["verdict"]) == {"word", "name", "note"}, key
        s = r["summary"]
        assert list(s) == ["absent_customers", "came_back_customers", "absent_spend_mtry", "median_silence"], key
        assert s["absent_customers"] + s["came_back_customers"] == int(key.split("|")[1]), key      # everyone on the list is one or the other
        assert (key.startswith("knowing_x|")) == (s["came_back_customers"] == 0), key


def test_it_speaks_as_the_articles_do(demo):
    """Nobody is said to be saved or won back, no store id in a sentence, and every note says that nobody was called."""
    for key, r in demo["results"].items():
        words = " ".join(r["verdict"].values())
        assert not re.search(r"sav(e|ed|es|ing)\b|won back|win back|rescu|\b[SM]0\d\d\b", words, re.I), key
        assert r["verdict"]["note"].endswith(scenarios.CONDITION), key
    assert "nobody called and no voucher sent" in scenarios.CONDITION
