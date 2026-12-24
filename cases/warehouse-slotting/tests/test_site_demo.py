"""The site's demo is the Turkish full run's, translated (`site_demo.py`): the file on disk is what the script writes now, every number is the Turkish file's, the
texts are the ones `scenarios.py` writes, and every card and every level's lines are in the report's DEMO section."""

import json
import re

import pytest

import number_check
import scenarios
import site_demo

DECIMALS = {"metres_walked": 1, "picking_minutes": 1, "minutes_per_order": 2}


@pytest.fixture(scope="module")
def files() -> tuple[dict, dict]:
    if not site_demo.TR_FILE.exists():
        pytest.skip(f"no Turkish demo file: {site_demo.TR_FILE}")
    return tuple(json.loads(p.read_text(encoding="utf-8")) for p in (site_demo.TR_FILE, site_demo.TARGET))


def test_the_file_is_fresh_and_its_numbers_are_the_turkish_ones(files):
    tr, en = files
    assert en == site_demo.build()
    a, b = site_demo.numbers(tr["sonuclar"]), site_demo.numbers(en["results"])
    assert len(a) > 1000 and [(type(x), x) for x in a] == [(type(x), x) for x in b]


def test_the_form_is_what_scenarios_writes(files):
    _, en = files
    assert en["parameters"] == scenarios.parameters()
    assert list(en["results"]) == [f"{m}|{y}" for m in scenarios.METHODS for y in scenarios.SLOTTINGS]
    for key, r in en["results"].items():
        plan = r["plan"]
        assert abs(sum(scenarios._length(t["path"]) for t in plan["tours"]) - r["summary"]["metres_walked"]) < 0.06 * r["summary"]["tour_count"], key
        assert [set(x) for x in plan["levels"]] == [{"lines", "classes"}] * scenarios.LEVEL_COUNT
        assert {len(x["classes"]) for x in plan["levels"]} == {len(plan["aisles"]) * len(plan["bays"]) * scenarios.LEVEL_SLOTS}
        assert plan["shading"]["thresholds"] == list(scenarios.THRESHOLDS)


@pytest.mark.parametrize("change", [
    lambda tr: tr["aciklama"].__setitem__(1, tr["aciklama"][1] + " Yeni."),
    lambda tr: tr["sonuclar"]["tek-tek|yakin"]["plan"].__setitem__("yontem", "Yeni."),
    lambda tr: tr["sonuclar"]["dolu-araba|yakin-alcak"]["plan"].__setitem__("kosul", "Yeni."),
])
def test_a_changed_turkish_sentence_stops_the_script(files, change):
    tr = json.loads(json.dumps(files[0]))
    change(tr)
    with pytest.raises(KeyError):
        site_demo.translate(tr)


def test_every_card_is_in_the_reports_demo_section(files):
    if not number_check.tr_report().exists():
        pytest.skip(f"no Turkish report: {number_check.tr_report()}")
    section = re.search(r"=== DEMO ===\n(.*?)(?=\n=== )", number_check.tr_report().read_text(encoding="utf-8"), re.S).group(1)
    halves = dict(zip(scenarios.METHODS, section.split("\n--- ")[1:], strict=True))
    for key, r in files[1]["results"].items():
        method, slotting = key.split("|")
        code = scenarios.SLOTTINGS[slotting][0].replace("S", "Y")
        [row] = [x.split() for x in halves[method].splitlines() if x.strip().startswith(code + " ")]
        cells = [x.replace(".", "").replace(",", ".") for x in row]
        for name, x in r["summary"].items():
            assert f"{x:.{DECIMALS.get(name, 0)}f}" in cells, (key, name, x, row)
        assert cells[-4:] == [str(x["lines"]) for x in r["plan"]["levels"]], key
