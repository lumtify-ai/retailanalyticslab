"""The site's demo is the Turkish full run's, translated (`site_demo.py`): the file on disk is what the script writes now, every number is the Turkish file's, the
texts are the ones `scenarios.py` writes, and every card is in the report's DEMO section."""

import json
import re

import pytest

import number_check
import scenarios
import site_demo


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
    assert list(en["results"]) == [f"{a}|{r}|{c}" for a in (0, 5, 10, 15) for r in (0, 5, 10, 15) for c in scenarios.CARTONS]
    for key, r in en["results"].items():
        plan, x = r["plan"], r["summary"]
        assert x[next(card for card, name, _ in scenarios.ARRANGEMENTS.values() if scenarios._lower(name) == r["verdict"]["name"].split(" and ")[0])] == min(list(x.values())[:3]), key
        metres = float(re.search(r"items, ([\d,.]+) metres", plan["condition"])[1].replace(",", ""))
        assert abs(sum(scenarios._length(t["path"]) for t in plan["tours"]) - metres) < 0.051, key
        assert ("Longer finding in a large carton" in r["verdict"]["note"]) == key.endswith("large")


def test_the_opening_is_a_tie(files):
    """10 and 10 seconds with a Medium carton: sorting and searching are level and no winner is declared."""
    _, en = files
    key = "|".join(str(p["start"]) for p in en["parameters"])
    assert key == "10|10|medium" and en["results"][key]["verdict"]["word"] == "Tie"


def test_the_two_times_are_called_assumptions(files):
    assert "Neither is a measurement, both are assumptions" in files[1]["notes"][0]


@pytest.mark.parametrize("change", [
    lambda tr: tr["aciklama"].__setitem__(1, tr["aciklama"][1] + " Yeni."),
    lambda tr: tr["sonuclar"]["0|0|orta"]["plan"].__setitem__("yontem", "Yeni."),
    lambda tr: tr["sonuclar"]["5|10|buyuk"]["plan"].__setitem__("kosul", "Yeni."),
    lambda tr: tr["sonuclar"]["10|10|orta"]["plan"].__setitem__("baslik", "Yeni."),
    lambda tr: tr["sonuclar"]["10|10|orta"]["hukum"].__setitem__("not", "Yeni."),
])
def test_a_changed_turkish_sentence_stops_the_script(files, change):
    tr = json.loads(json.dumps(files[0]))
    change(tr)
    with pytest.raises(KeyError):
        site_demo.translate(tr)


def test_every_card_is_in_the_reports_demo_section(files):
    if not number_check.tr_report().exists():
        pytest.skip(f"no Turkish report: {number_check.tr_report()}")
    section = re.search(r"=== DEMO ===\n(.*?)(?=\n--- )", number_check.tr_report().read_text(encoding="utf-8"), re.S).group(1)
    rows = {}
    for line in section.splitlines():
        if m := re.match(r"  (Orta|Büyük)\s+(\d+)\s+(\d+)\s+(.*)", line):
            rows[f"{m[2]}|{m[3]}|{'medium' if m[1] == 'Orta' else 'large'}"] = m[4].replace(".", "").replace("−", "-").split()
    assert rows.keys() == files[1]["results"].keys()
    for key, r in files[1]["results"].items():
        x = [str(v) for v in r["summary"].values()]
        assert rows[key][:3] == x[:3] and [c.lstrip("+") for c in rows[key][-2:]] == x[3:], key
        assert ("berabere" in rows[key]) == (r["verdict"]["word"] == "Tie"), key
