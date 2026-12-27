"""The site's demo is the Turkish full run's, in English (`site_demo.py`): the same choices, the same cards, the same numbers in every
sentence; and it speaks as the articles do (the warehouse, no store id in a sentence)."""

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
    key = "S006|value"

    def broken(change) -> dict:
        x = json.loads(json.dumps(demo))
        change(x)
        return x
    for change, message in ((lambda x: x["results"][key]["summary"].update(net_gap_ktry=1), "the card differs"),
                            (lambda x: x["results"][key]["verdict"].update(note="Every figure is the median of 5 scenarios."), "numbers in the verdict"),
                            (lambda x: x["parameters"][0].update(start="S033"), "the choices of `store`"),
                            (lambda x: x["parameters"][0]["value_labels"].update(S006="Istanbul 7 is closing"), "label's numbers")):
        with pytest.raises(ValueError, match=message):
            site_demo.check(tr, broken(change))


def test_the_form(demo):
    store, decision = demo["parameters"]
    assert (len(store["values"]), tuple(decision["values"])) == (8, tuple(scenarios.DECISIONS))
    assert {p["name"]: p["start"] for p in demo["parameters"]} == scenarios.START
    assert list(demo["results"]) == [f"{s}|{d}" for s in store["values"] for d in decision["values"]]
    assert sum("opening" in x for x in store["value_labels"].values()) == sum("closing" in x for x in store["value_labels"].values()) == 4
    for key, r in demo["results"].items():
        assert set(r) == {"summary", "rows", "verdict"} and set(r["verdict"]) == {"word", "name", "note"}, key
        assert all(isinstance(n, int) for n in r["summary"].values()), key
        if key.endswith("|lumoda"):   # Lumoda's own decision is the yardstick: every gap is nought
            assert [n for a, n in r["summary"].items() if a.endswith("_ktry")] == [0, 0, 0, 0], key


def test_it_speaks_as_the_articles_do(demo):
    """The warehouse and not the DC, no store id in a sentence, and every figure said to be the median of five scenarios."""
    for key, r in demo["results"].items():
        words = " ".join(r["verdict"].values())
        assert not re.search(r"\bDC\b|\b[SM]0\d\d\b|donor", words), key
        assert key.endswith("|lumoda") or "Every figure is the median of five scenarios." in r["verdict"]["note"], key
    for p in demo["parameters"]:
        assert not re.search(r"\bDC\b|\b[SM]0\d\d\b", " ".join(p["value_labels"].values()))
