"""The site's demo dial is the Turkish run's, translated (rule B; `site_demo.py`).

    every number   the English file's numeric leaves, in document order, equal the Turkish file's: same values,
                   same types, same count (5 arms × 2 seasons × 7 cards)
    form           what `scenarios.build` would write from an English story: the parameters are
                   `scenarios.parameters` for the demo subcategory (names, labels, values, value labels), the
                   result keys `<arm>|<season>` in its order, every summary the cards of `report.DEMO_CARDS` in its
                   order, no rows
    names          every Turkish name through the glossary (parameter, value, measure); the subcategory through
                   the glossary's subcategory domain
    fresh          the file on disk is exactly what `site_demo.py` writes now
    slug           the file name is the glossary's series slug (`glossary/site.tsv`)

Skips when the Turkish site's scenario file or the English one is missing (`LUMODA_TR_SCENARIOS` overrides the
Turkish directory).
"""

import json

import pytest
from retail_lab_data import glossary

import report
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
    assert len(a) == len(b) == len(scenarios.ARM_LABELS) * len(scenarios.SEASON_CODES) * len(report.DEMO_CARDS)
    assert [(type(x), x) for x in a] == [(type(x), x) for x in b]


def test_the_form_is_what_scenarios_writes(files):
    tr, en = files
    assert list(en) == ["version", "parameters", "results"]
    assert en["version"] == f"Turkish edition {tr['surum']}"
    arm_tr = next(q for q in tr["parametreler"] if q["ad"] == "kol")
    sub = site_demo.subcategory(arm_tr["etiket"])
    arms = en["parameters"][0]["values"]
    assert en["parameters"] == scenarios.parameters({"demo": {"arms": arms, "subcategory": sub}})
    assert arms == list(scenarios.ARM_LABELS)
    keys = [f"{a}|{s}" for a in arms for s in scenarios.SEASON_CODES]
    assert list(en["results"]) == keys
    for k in keys:
        r = en["results"][k]
        assert list(r) == ["summary", "rows"] and r["rows"] == []
        assert list(r["summary"]) == list(report.DEMO_CARDS), k
    scenarios.text(en)                                       # within the size budget


def test_names_go_through_the_glossary(files):
    tr, en = files
    G = glossary.load()
    names = {}
    for r in G.rows("library.tsv"):
        names.setdefault(r["kind"], {})[r["name_tr"]] = r["name_en"]
    assert [names["sr_scenario"][q["ad"]] for q in tr["parametreler"]] == [p["name"] for p in en["parameters"]]
    for q, p in zip(tr["parametreler"], en["parameters"]):
        assert [names["sr_value"][v] for v in q["degerler"]] == p["values"]
    for (kt, rt), (ke, re_) in zip(tr["sonuclar"].items(), en["results"].items()):
        assert "|".join(names["sr_value"][x] for x in kt.split("|")) == ke
        assert [names["measure"][m] for m in rt["ozet"]] == list(re_["summary"])
    arm_tr = next(q for q in tr["parametreler"] if q["ad"] == "kol")
    turkish_sub = arm_tr["etiket"].removesuffix(site_demo.TR_ARM_LABEL_SUFFIX)
    assert en["parameters"][0]["label"] == scenarios.arm_parameter_label(G.domains["subcategory"][turkish_sub])


def test_the_file_is_fresh(files):
    _, en = files
    assert scenarios.TARGET.read_text(encoding="utf-8") == scenarios.text(site_demo.build()) + "\n"
    assert en == site_demo.build()


def test_the_file_name_is_the_glossary_slug():
    G = glossary.load()
    rows = [r for r in G.rows("site.tsv") if r["kind"] == "algorithm" and r["slug_tr"] == "sku-rasyonalizasyonu"]
    assert len(rows) == 1 and rows[0]["slug_en"] == scenarios.SERIES == scenarios.TARGET.stem
