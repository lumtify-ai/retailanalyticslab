"""The site's demo dial is the Turkish run's, translated (rule B; `site_demo.py`).

    every number   the English file's numeric leaves, in document order, equal the Turkish
                   file's: same values, same types (an int stays an int), same count
    form           what `scenarios.build` would write from an English run: the parameters
                   are `scenarios.PARAMETERS` (names, labels, values, value labels), the result
                   keys `scenarios.key(...)` in its order, every summary the measures of
                   `scenarios.SUMMARY_METRICS` in its order, rounded as it rounds, the rows
                   numbered from 1 and largest first, the version the content's digest
    names          every Turkish name through the glossary (parameter, measure, row key, the
                   distinctive feature's block, attribute and value)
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
    a, b = _numbers({k: v for k, v in tr.items() if k != "surum"}), _numbers(en)
    rows = sum(len(r["satirlar"]) for r in tr["sonuclar"].values())
    assert len(a) == len(b) == len(scenarios.KS) + 15 * len(scenarios.SUMMARY_METRICS) + 2 * rows
    assert [(type(x), x) for x in a] == [(type(x), x) for x in b]


def test_the_form_is_what_scenarios_writes(files):
    _, en = files
    assert list(en) == ["version", "parameters", "results"]
    assert en["parameters"] == scenarios.PARAMETERS
    assert en["version"] == scenarios._version({"parameters": en["parameters"], "results": en["results"]})
    keys = [scenarios.key(a, k) for a in scenarios.FAMILIES for k in scenarios.KS]
    assert list(en["results"]) == keys
    for k, r in en["results"].items():
        assert list(r) == ["summary", "rows"], k
        assert list(r["summary"]) == list(scenarios.SUMMARY_METRICS), k
        for measure, (_, digits) in scenarios.SUMMARY_METRICS.items():
            v = r["summary"][measure]
            assert v == scenarios.round_to(v, digits), (k, measure, v)
            assert isinstance(v, int) if digits == 0 else isinstance(v, float), (k, measure, v)
        assert [list(x) for x in r["rows"]] == [["cluster", "stores", "distinctive"]] * len(r["rows"]), k
        assert [x["cluster"] for x in r["rows"]] == list(range(1, len(r["rows"]) + 1)), k
        sizes = [x["stores"] for x in r["rows"]]
        assert sizes == sorted(sizes, reverse=True) and min(sizes) == r["summary"]["smallest_cluster"], k
    scenarios.text(en)                                       # within the size budget


def test_names_through_the_glossary(files):
    tr, en = files
    assert [site_demo._parameter(q["ad"]) for q in tr["parametreler"]] == [q["name"] for q in en["parameters"]]
    assert list(tr["sonuclar"]) == list(en["results"])
    for k, r in tr["sonuclar"].items():
        e = en["results"][k]
        assert [site_demo._name("measure", m) for m in r["ozet"]] == list(e["summary"])
        assert [scenarios.feature_name(site_demo.feature_column(x["ayirt_edici"])) for x in r["satirlar"]] == \
            [x["distinctive"] for x in e["rows"]]


def test_feature_texts_read_back_into_columns():
    assert site_demo.feature_column("Basic+NOS · kalıp · oversize") == "mix/Basic+NOS/fit/oversized"
    assert site_demo.feature_column("Collection · fiyat segmenti · giriş") == "mix/Collection/price_segment/entry"
    assert site_demo.feature_column("Basic+NOS · alt kategori · Elbise (stoklu gün başına)") == \
        "mix_in_stock/Basic+NOS/subcategory/Dress"
    assert site_demo.feature_column("beden sırası 3") == "size/3"
    assert site_demo.feature_column("Ağustos payı (stoklu gün başına)") == "season_in_stock/8"
    with pytest.raises(KeyError):
        site_demo.feature_column("günlük ciro")


def test_the_file_is_what_site_demo_writes(files):
    assert scenarios.TARGET.read_text(encoding="utf-8") == scenarios.text(site_demo.build()) + "\n", \
        f"{scenarios.TARGET} is stale: run site_demo.py"
