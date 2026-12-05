"""The site's demo dial is the Turkish run's, translated (rule B; `site_demo.py`).

    every number   the English file's numeric leaves, in document order, equal the Turkish file's: same
                   values, same types, same count (8 combinations × 5 cards)
    form           what `scenarios.build` would write from an English report: the parameters are
                   `scenarios.PARAMETERS` (names, labels, values, value labels), `twins` empty, the result
                   keys `scenarios.key(...)` in its order, every summary the cards of `scenarios.CARDS` in
                   its order, the rows empty
    names          every Turkish name through the glossary (parameter, value, measure)
    finding        the report's finding stands in the dial: the oracle (E3) has no error but contributes
                   less than today's method (E1)
    site rule      no season code, year or calendar date in the file (it goes into the page's HTML)
    report         every value appears in the Turkish run's `rapor.txt` as printed there (Turkish format)
    fresh          the file on disk is exactly what `site_demo.py` writes now

Skips when the Turkish site's scenario file or the English one is missing (`LUMODA_TR_SCENARIOS` overrides
the Turkish directory); the report check skips when the Turkish report is missing (`LUMODA_TR_LCC_CASE`).
"""

import json
import re
from decimal import ROUND_HALF_UP, Decimal

import pytest

import number_check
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


def _turkish(x: float, decimals: int) -> str:
    """The Turkish report's number format (thousands point, decimal comma, minus `−`)."""
    d = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return f"{d:,.{decimals}f}".replace(",", "_").replace(".", ",").replace("_", ".").replace("-", "−")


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
    assert len(a) == len(b) == len(scenarios.ARMS) * len(scenarios.SEASONS) * len(scenarios.CARDS)
    assert [(type(x), x) for x in a] == [(type(x), x) for x in b]


def test_the_form_is_what_scenarios_writes(files):
    _, en = files
    assert list(en) == ["version", "parameters", "twins", "results"]
    assert en["version"].startswith("Turkish edition ")
    assert en["parameters"] == scenarios.PARAMETERS
    assert en["twins"] == {}
    expected = 1
    for p in en["parameters"]:
        expected *= len(p["values"])
    assert len(en["results"]) == expected
    assert list(en["results"]) == [scenarios.key(a, s) for a in scenarios.ARMS for s in scenarios.SEASONS]
    for k, r in en["results"].items():
        assert list(r) == ["summary", "rows"]
        assert list(r["summary"]) == list(scenarios.CARDS), k
        for card, v in r["summary"].items():
            decimals = scenarios.CARDS[card]["decimals"]
            assert isinstance(v, (int, float)) and v == round(v, decimals), (k, card, v)
        assert r["rows"] == []
    scenarios.text(en)                                       # within the size budget


def test_names_through_the_glossary(files):
    tr, en = files
    assert [site_demo._name("lc_scenario", q["ad"]) for q in tr["parametreler"]] == \
        [q["name"] for q in en["parameters"]]
    for q_tr, q_en in zip(tr["parametreler"], en["parameters"]):
        assert [site_demo._value(v) for v in q_tr["degerler"]] == q_en["values"]
    assert [site_demo._key(k) for k in tr["sonuclar"]] == list(en["results"])
    for k, r in tr["sonuclar"].items():
        e = en["results"][site_demo._key(k)]
        assert [site_demo._name("measure", m) for m in r["ozet"]] == list(e["summary"])


def test_season_values_translate():
    assert site_demo._key("E1|kis") == "E1|winter"
    assert site_demo._key("E2b|yaz") == "E2b|summer"


def test_the_oracle_has_no_error_but_earns_less(files):
    """The report's finding must stand in the demo too: the oracle (E3) has no error by definition (WAPE 0,
    bias 1) but contributes **less** than E1 — the dial shows the contradiction on one screen."""
    _, en = files
    for season in scenarios.SEASONS:
        oracle = en["results"][f"E3|{season}"]["summary"]
        today = en["results"][f"E1|{season}"]["summary"]
        assert oracle["wape"] == 0 and oracle["symmetric_wape"] == 0, oracle
        assert oracle["phase2_bias"] == 1 and oracle["tail_mean"] == 0, oracle
        assert today["wape"] > 0, today
        assert oracle["contribution_mtry"] < today["contribution_mtry"], (season, oracle, today)


def test_no_season_code_or_date():
    """Site writing rule: no season code, year or calendar date in the demo file (it enters the page's
    HTML)."""
    if not scenarios.TARGET.exists():
        pytest.skip(f"missing: {scenarios.TARGET} (run site_demo.py)")
    text = scenarios.TARGET.read_text(encoding="utf-8").replace("Turkish edition", "")
    for banned in ("AW24", "SS25", "AW23", "SS24", "AW", "SS"):
        assert banned not in text, banned
    assert not re.search(r"\b(19|20)\d{2}\b", text), re.search(r"\b(19|20)\d{2}\b", text)


def test_values_are_printed_in_the_turkish_report(files):
    """**Every** demo value appears in the Turkish run's `rapor.txt` as printed there: the demo reads the
    report and computes nothing. A made-up number, or one rounded to other decimals, fails here."""
    report = number_check.tr_report()
    if not report.is_file():
        pytest.skip(f"missing: {report} (the Turkish run's report; LUMODA_TR_LCC_CASE)")
    text = report.read_text(encoding="utf-8")
    _, en = files
    for k, r in en["results"].items():
        for card, value in r["summary"].items():
            printed = _turkish(value, scenarios.CARDS[card]["decimals"])
            assert re.search(rf"(?<![\d,.]){re.escape(printed)}(?![\d,.])", text), f"{k} {card}: {printed}"


def test_the_file_is_what_site_demo_writes(files):
    assert scenarios.TARGET.read_text(encoding="utf-8") == scenarios.text(site_demo.build()) + "\n", \
        f"{scenarios.TARGET} is stale: run site_demo.py"
