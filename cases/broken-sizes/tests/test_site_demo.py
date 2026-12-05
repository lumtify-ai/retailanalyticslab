"""The site's demo dial is the Turkish run's, translated (rule B; `site_demo.py`).

    every number   the English file's numeric leaves, in document order, equal the Turkish file's: same values,
                   same types, same count (27 combinations × 4 cards)
    form           what `scenarios.build` would write from an English run: the parameters are
                   `scenarios.PARAMETERS` (names, labels, values, value labels), `twins` empty, the result keys
                   `scenarios.key(...)` in its order, every summary the cards of `scenarios.CARDS` in its order
                   (money and percentages with one decimal, the broken-size gap whole), the rows the path 0 runs
                   `scenarios.measurements` names (one run in a season, both over the two)
    names          every Turkish name through the glossary (parameter, value, measure, run)
    fresh          the file on disk is exactly what `site_demo.py` writes now

Skips when the Turkish site's scenario file or the English one is missing (`LUMODA_TR_SCENARIOS` overrides the
Turkish directory).
"""

import json

import pytest

import scenarios
import site_demo


def _numbers(x) -> list:
    """The numeric leaves of a JSON value in document order (booleans are not numbers)."""
    if isinstance(x, dict):
        return [n for v in x.values() for n in _numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in _numbers(v)]
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [x]
    return []


@pytest.fixture(scope="module")
def files() -> tuple[dict, dict]:
    missing = [str(p) for p in (site_demo.TR_FILE, scenarios.TARGET) if not p.exists()]
    if missing:
        pytest.skip("missing: " + ", ".join(missing) + " (run site_demo.py)")
    return (json.loads(site_demo.TR_FILE.read_text(encoding="utf-8")),
            json.loads(scenarios.TARGET.read_text(encoding="utf-8")))


def test_every_number_equals_the_turkish_file(files):
    tr, en = files
    a, b = _numbers(tr), _numbers(en)
    assert len(a) == len(b) == len(scenarios.ARMS) * len(scenarios.PACKAGES) * len(scenarios.SEASONS) * len(
        scenarios.CARDS)
    assert [(type(x), x) for x in a] == [(type(x), x) for x in b]


def test_the_form_is_what_scenarios_writes(files):
    _, en = files
    assert list(en) == ["version", "parameters", "twins", "results"]
    assert en["version"].startswith("Turkish edition ")
    assert en["parameters"] == scenarios.PARAMETERS
    assert en["twins"] == {}
    keys = [scenarios.key(a, p, s) for a in scenarios.ARMS for p in scenarios.PACKAGES for s in scenarios.SEASONS]
    assert list(en["results"]) == keys
    for arm in scenarios.ARMS:
        for package in scenarios.PACKAGES:
            for season, code in scenarios.SEASONS.items():
                r = en["results"][scenarios.key(arm, package, season)]
                assert list(r) == ["summary", "rows"]
                assert list(r["summary"]) == list(scenarios.CARDS)
                for card, v in r["summary"].items():
                    if card == "broken_size_gap":
                        assert isinstance(v, int), (arm, package, season, card, v)
                    else:
                        assert isinstance(v, float) and v == round(v, 1), (arm, package, season, card, v)
                runs = ([scenarios.run_name(arm, c) for c in ("AW24", "SS25")] if code is None
                        else [scenarios.run_name(arm, code)])
                assert r["rows"] == [{"run": k} for k in runs], (arm, package, season)
            # the broken-size gap and the sell-through do not depend on the package
            for season in scenarios.SEASONS:
                s = [en["results"][scenarios.key(arm, p, season)]["summary"] for p in scenarios.PACKAGES]
                assert len({(x["broken_size_gap"], x["received_sold_pct"], x["incremental_sales_pct"]) for x in s}) == 1
    scenarios.text(en)                                       # within the size budget


def test_names_through_the_glossary(files):
    tr, en = files
    assert [site_demo._name("bs_scenario", q["ad"]) for q in tr["parametreler"]] == \
        [q["name"] for q in en["parameters"]]
    for q_tr, q_en in zip(tr["parametreler"], en["parameters"]):
        assert [site_demo._value(v) for v in q_tr["degerler"]] == q_en["values"]
    assert [site_demo._key(k) for k in tr["sonuclar"]] == list(en["results"])
    for k, r in tr["sonuclar"].items():
        e = en["results"][site_demo._key(k)]
        assert [site_demo._name("measure", m) for m in r["ozet"]] == list(e["summary"])
        assert [site_demo._run(row["kosu"]) for row in r["satirlar"]] == [row["run"] for row in e["rows"]]


def test_run_names_translate_as_the_game_names_them():
    assert site_demo._run("kural_AW24") == "rule_AW24"
    assert site_demo._run("opt_set_SS25") == "opt_set_SS25"
    assert site_demo._run("opt_AW24") == "opt_AW24"
    with pytest.raises(ValueError):
        site_demo._run("lumoda")


def test_the_file_is_what_site_demo_writes(files):
    assert scenarios.TARGET.read_text(encoding="utf-8") == scenarios.text(site_demo.build()) + "\n", \
        f"{scenarios.TARGET} is stale: run site_demo.py"
