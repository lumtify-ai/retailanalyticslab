"""The site's demo JSON is the Turkish run's, translated (rule B; `site_demos.py`).

    every number   the English file's numeric leaves, in document order, equal the Turkish
                   file's: same values, same types (an int stays an int), same count
    names          parameter names and values, combination keys (in order), twins, measure
                   names (in the Turkish order), rows (pattern, stores, run, same) against the
                   Turkish file through an explicit expectation of the glossary's names
    labels         the English code's own labels (`scenarios.PARAMETERS`)
    contract       what the site's Demo.astro needs: a label for every value, a result for
                   every combination, a label in Demo.astro for every measure
    fresh          the file on disk is exactly what `site_demos.py` writes now

Skips when the Turkish site's scenario file or the English one is missing
(`LUMODA_TR_SCENARIOS` overrides the Turkish directory).
"""

import json
from pathlib import Path

import pytest

import scenarios
import site_demos

TR_PATH = site_demos.TR_SCENARIOS / site_demos.TR_FILE
TARGET = scenarios.TARGET
DEMO_ASTRO = Path(scenarios.ROOT).parents[1] / "site" / "src" / "components" / "Demo.astro"

PARAMETER = {"paket_tipi": "pack_types", "adet": "pack_size"}
VALUE = {"magaza": "store"}
MEASURE = {"bulunabilirlik_ilk4": "availability_first4", "beden_kayip_payi_ilk4": "size_loss_share_first4",
           "kirik_cift_pay_yuzde_ilk4": "broken_pair_share_pct_first4", "brut_kar_tl": "gross_profit_try"}
ARM = {"p1": "p1", "p2": "p2", "p1_12": "p1_12", "p2_12": "p2_12", "p3_12": "p3_12", "pm_12": "pm_12"}


def _numbers(x) -> list:
    """The numeric leaves of a JSON value in document order (booleans are not numbers)."""
    if isinstance(x, dict):
        return [n for v in x.values() for n in _numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in _numbers(v)]
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [x]
    return []


def _load() -> tuple[dict, dict]:
    missing = [str(p) for p in (TR_PATH, TARGET) if not p.exists()]
    if missing:
        pytest.skip("missing: " + ", ".join(missing) + " (run site_demos.py)")
    return (json.loads(TR_PATH.read_text(encoding="utf-8")), json.loads(TARGET.read_text(encoding="utf-8")))


def _combination(k: str) -> str:
    return "|".join(VALUE.get(p, p) for p in k.split("|"))


def test_every_number_equals_the_turkish_file():
    tr, en = _load()
    a, b = _numbers(tr), _numbers(en)
    assert len(a) == len(b) > 0
    assert [(type(x), x) for x in a] == [(type(x), x) for x in b]


def test_names_through_the_glossary():
    tr, en = _load()
    assert list(en) == ["version", "parameters", "twins", "results"]
    assert en["version"] == f"Turkish edition {tr['surum']}"
    assert [q["name"] for q in en["parameters"]] == [PARAMETER[q["ad"]] for q in tr["parametreler"]]
    assert [q["values"] for q in en["parameters"]] == [[VALUE.get(v, v) for v in q["degerler"]]
                                                      for q in tr["parametreler"]]
    assert en["twins"] == {_combination(k): _combination(v) for k, v in tr["ikizler"].items()}
    assert list(en["results"]) == [_combination(k) for k in tr["sonuclar"]]
    compared = 0
    for k, r_tr in tr["sonuclar"].items():
        r_en = en["results"][_combination(k)]
        assert list(r_en["summary"]) == [MEASURE[m] for m in r_tr["ozet"]]
        assert list(r_en["summary"].values()) == list(r_tr["ozet"].values())
        compared += len(r_tr["ozet"])
        expected = [{"pattern": x["desen"], "stores": x["magaza"], "run": ARM[x["kosu"]],
                     "same": None if x["ayni"] is None else "K = " + VALUE.get(x["ayni"][4:], x["ayni"][4:])}
                    for x in r_tr["satirlar"]]
        assert r_en["rows"] == expected
        compared += len(expected)
    assert compared > 0


def test_labels_are_the_english_codes():
    _, en = _load()
    definitions = {d["name"]: d for d in scenarios.PARAMETERS}
    for q in en["parameters"]:
        d = definitions[q["name"]]
        assert q["label"] == d["label"]
        assert q["value_labels"] == d["value_labels"]
        assert q["values"] == d["values"]


def test_the_site_contract():
    _, en = _load()
    combinations = {f"{a}|{b}" for a in en["parameters"][0]["values"] for b in en["parameters"][1]["values"]}
    assert set(en["results"]) == combinations and len(combinations) == 10
    for q in en["parameters"]:
        assert set(q["value_labels"]) == {str(v) for v in q["values"]}
    assert list(en["results"]["1|7"]["summary"]) == list(scenarios.SUMMARY_METRICS)
    assert TARGET.stat().st_size < scenarios.BUDGET
    if DEMO_ASTRO.exists():
        source = DEMO_ASTRO.read_text(encoding="utf-8")
        for m in scenarios.SUMMARY_METRICS:
            assert f"{m}:" in source, m


def test_the_file_is_what_site_demos_writes():
    _load()
    for target, content in site_demos.build().items():
        assert target.read_text(encoding="utf-8") == scenarios.text(content) + "\n", \
            f"{target} is stale: run site_demos.py"
