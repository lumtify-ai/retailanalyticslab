"""The site's demo is the Turkish full run's, in English (`site_demo.py`), and it says what the articles promise: two conditions in every result, three
measurements of sales with their own names, no verdict from a single scenario."""

import json
import re

import pytest

import report
import scenarios
import site_demo
import turkish_run

FIRST, *LATER = scenarios.MEASUREMENTS.values()


@pytest.fixture(scope="module")
def demo() -> dict:
    return json.loads(site_demo.TARGET.read_text(encoding="utf-8"))


def texts(x) -> list[str]:
    if isinstance(x, (dict, list)):
        return [t for v in (x.values() if isinstance(x, dict) else x) for t in texts(v)]
    return [x] if isinstance(x, str) else []


def test_the_file_is_what_the_turkish_run_gives(demo):
    if not site_demo.TR_FILE.exists() or not all((turkish_run.TR_CASE / "cikti" / f).exists() for f in ("kosu.json", "hikaye.json", "ayni_mal.json")):
        pytest.skip("no Turkish run or demo file")
    assert demo == site_demo.build()  # `build` compares every number and the map with the Turkish site's file


def test_a_changed_number_or_store_is_caught(demo):
    if not site_demo.TR_FILE.exists():
        pytest.skip("no Turkish demo file")
    tr = json.loads(site_demo.TR_FILE.read_text(encoding="utf-8"))
    site_demo.check(tr, demo)
    key = "adana|load|fast"

    def broken(change) -> dict:
        x = json.loads(json.dumps(demo))
        change(x["results"][key])
        return x
    for change, message in ((lambda r: r["summary"].update(annual_bill_mtry=1.0), "numbers of `results`"),
                            (lambda r: r["sales"]["rows"][0].update(value="+9.99"), "texts of `results`"),
                            (lambda r: r["assignment"].update(stores=r["assignment"]["stores"].replace("T", "t")), "not served")):
        with pytest.raises(ValueError, match=message):
            site_demo.check(tr, broken(change))


def test_the_form(demo):
    assert list(demo["results"]) == [f"{a}|{k}|{m}" for a in scenarios.NETWORKS for k in scenarios.RULES for m in scenarios.ASSIGNMENTS]
    assert tuple(p["start"] for p in demo["parameters"]) == scenarios.START
    assert demo["parameters"][0]["value_labels"]["ankara_cross_dock"] == "+ Ankara cross-dock (our assumption)"
    for r in demo["results"].values():
        assert set(r) - {"sales"} == {"summary", "rows", "verdict", "assignment"} and set(r["verdict"]) == {"word", "name", "note", "condition"}
        assert len(r["assignment"]["stores"]) == len(demo["network"]["stores"]) == 84
    assert len(scenarios.text(demo)) < scenarios.BUDGET


def test_with_gebze_alone_the_assignment_changes_nothing(demo):
    for rule in scenarios.RULES:
        a, b = (demo["results"][f"gebze|{rule}|{m}"] for m in scenarios.ASSIGNMENTS)
        assert a == b and scenarios.ONE_FACILITY in a["verdict"]["note"]
    assert any("With Gebze alone this choice changes nothing" in x for x in demo["notes"])


def test_the_two_conditions_are_in_every_result(demo):
    for key, r in demo["results"].items():
        condition = r["verdict"]["condition"]
        assert scenarios.CONDITION in condition, key
        assert (scenarios.RIVAL in condition) == (not key.startswith("gebze|load|")), key


def test_the_three_measurements_stand_side_by_side_under_their_own_names(demo):
    """One was planned before the result was seen, two were added later; every table says which is which."""
    assert FIRST == "The measurement we planned before seeing the result" and all(x.startswith("Added later: ") for x in LATER) and len(LATER) == 2
    seen = 0
    for key, r in demo["results"].items():
        rows, note = r.get("sales", {}).get("rows", []), r.get("sales", {}).get("note", "")
        if not rows:
            assert ("sales" in r) != key.startswith("gebze|today|")
            continue
        seen += 1
        network, rule, assignment = key.split("|")
        assert [x["name"] for x in rows] == [FIRST, *LATER], key
        dc, single = network in ("ankara_dc", "adana"), (rule, assignment) == ("today", "cheap")
        assert [x["value"].startswith("at most ") for x in rows if x["value"] != "—"] == [dc] * 2 + [False] * (not single), key
        assert (scenarios.AT_MOST in note) == dc, key
        # a tie is explained wherever it is written, and a minus is never left to say that speed lowers profit
        assert (scenarios.TIE_NOTE in note) == (report.TIE in [x["verdict"] for x in rows] or "a tie" in str(r["verdict"])), key
        if any("−" in x["value"] for x in rows):
            assert scenarios.MINUS in note or scenarios.LATER in note, key
        # one scenario gives no verdict
        assert ("no verdict" in r["verdict"]["name"]) == single, key
        if single:
            assert [x["verdict"] for x in rows] == ["no verdict", "no verdict", scenarios.NOT_MEASURED], key
            assert not re.search(r"cheaper|dearer|\btie\b", r["verdict"]["name"] + r["verdict"]["note"]), key
    assert seen == 13  # six networks by load, seven under today's rule (Izmir tied to the cheapest has other days too)


def test_izmir_keeps_its_condition(demo):
    """Izmir gains no days because of the data set's day rule; its sales with a day of one were not measured."""
    for assignment in scenarios.ASSIGNMENTS:
        assert demo["results"][f"izmir|load|{assignment}"]["sales"] == {"rows": [], "note": f"{scenarios.SAME_DAYS} {scenarios.IZMIR_DAY}"}
    assert "we did not measure its sales" in scenarios.IZMIR_DAY and "day rule" in scenarios.IZMIR_DAY


def test_no_verdict_makes_a_facility_cheaper_than_the_corrected_network(demo):
    for key, r in demo["results"].items():
        if not key.startswith("gebze|"):
            assert report.CHEAPER not in r["verdict"]["name"], key
            assert report.CHEAPER not in [x["verdict"] for x in r.get("sales", {}).get("rows", [])], key


def test_no_date_arm_code_or_turkish_on_the_page(demo):
    for x in texts([demo["parameters"], demo["notes"], [(r["verdict"], r.get("sales", {})) for r in demo["results"].values()]]):
        assert not re.search(r"\b(?:19|20)\d{2}\b|\bA\d|path 0|\bS\d{3}\b|[çğıöşüÇĞİÖŞÜ]|\btrucks?\b", x), x


def test_over_the_budget_nothing_is_written(demo, monkeypatch, tmp_path):
    monkeypatch.setattr(scenarios, "BUDGET", 100)
    with pytest.raises(ValueError, match="budget"):
        scenarios.write(demo, tmp_path / "demo.json")
    assert not (tmp_path / "demo.json").exists()
