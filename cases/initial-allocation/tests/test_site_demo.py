"""The site's demo dial is the Turkish run's, translated (rule B; `site_demo.py`).

    every number   the English file's numeric leaves, in document order, equal the Turkish
                   file's: same values, same types (an int stays an int), same count
    form           what `scenarios.build` would write from an English run: the parameters
                   are `scenarios.PARAMETERS` (names, labels, values, value labels), the result
                   keys `scenarios.key(...)` in its order, every summary the measures of
                   `scenarios.SUMMARY_METRICS` in its order, rounded as it rounds, rows empty
    names          every Turkish name through the glossary (parameter, value, measure)
    fresh          the file on disk is exactly what `site_demo.py` writes now

Skips when the Turkish site's scenario file or the English one is missing
(`LUMODA_TR_SCENARIOS` overrides the Turkish directory).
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
    combinations = len(scenarios.SHARES) * len(scenarios.HOLDS)
    assert len(a) == len(b) == len(scenarios.HOLDS) + combinations * len(scenarios.SUMMARY_METRICS)
    assert [(type(x), x) for x in a] == [(type(x), x) for x in b]


def test_the_form_is_what_scenarios_writes(files):
    _, en = files
    assert list(en) == ["version", "parameters", "results"]
    assert en["version"].startswith("Turkish edition ")
    assert en["parameters"] == scenarios.PARAMETERS
    keys = [scenarios.key(p, t) for p in scenarios.SHARES for t in scenarios.HOLDS]
    assert list(en["results"]) == keys
    for k, r in en["results"].items():
        assert list(r) == ["summary", "rows"] and r["rows"] == [], k
        assert list(r["summary"]) == list(scenarios.SUMMARY_METRICS), k
        for measure, (_, digits) in scenarios.SUMMARY_METRICS.items():
            v = r["summary"][measure]
            assert v == scenarios.round_to(v, digits), (k, measure, v)
            assert isinstance(v, int) if digits == 0 else isinstance(v, float), (k, measure, v)
    scenarios.text(en)                                       # within the size budget


def test_names_through_the_glossary(files):
    tr, en = files
    assert [site_demo._name(site_demo.PARAMETER_KINDS, q["ad"]) for q in tr["parametreler"]] == \
        [q["name"] for q in en["parameters"]]
    for q_tr, q_en in zip(tr["parametreler"], en["parameters"]):
        assert [site_demo._value(v) for v in q_tr["degerler"]] == q_en["values"]
    assert [site_demo._key(k) for k in tr["sonuclar"]] == list(en["results"])
    for k, r in tr["sonuclar"].items():
        assert [site_demo._name(site_demo.MEASURE_KINDS, m) for m in r["ozet"]] == \
            list(en["results"][site_demo._key(k)]["summary"])


def test_the_file_is_what_site_demo_writes(files):
    assert scenarios.TARGET.read_text(encoding="utf-8") == scenarios.text(site_demo.build()) + "\n", \
        f"{scenarios.TARGET} is stale: run site_demo.py"
