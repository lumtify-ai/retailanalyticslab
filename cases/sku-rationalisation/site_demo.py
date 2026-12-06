"""The site's SKU rationalisation demo dial under rule B: the Turkish run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demo.py

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): the English edition makes no full run of this case; its
numbers are the Turkish full run's. So the dial the site draws is the Turkish site's
`site/src/data/senaryolar/sku-rasyonalizasyonu.json` (in the Turkish repository), with every name in English and
every number untouched, in the form `scenarios.py` writes. The file name is the series slug of the glossary
(`glossary/site.tsv`, `algorithm sku-rasyonalizasyonu` → `sku-rationalisation`).

    parameters  `ad` → `name` (glossary `library.tsv`, kind `sr_scenario`: `kol` → `arm`, `sezon` → `season`);
                `etiket` and `deger_etiketleri` → the English `label` and `value_labels` of `scenarios.parameters`
                (the labels the English code writes; the arm axis's label names the demo subcategory, read from
                the Turkish label and translated through the glossary's subcategory domain); `degerler` →
                `values` through the glossary (kind `sr_value`: `kural` → `rule`, `kahin_talep` →
                `oracle_demand`, `kahin_pay` → `oracle_share`, `kis` → `winter`, `yaz` → `summer`)
    results     keys part by part as the values (`kural|kis` → `rule|winter`); `ozet` → `summary` with the
                measure names of the glossary (kind `measure`, as in `report.DEMO_CARDS`), in the Turkish order;
                `satirlar` → `rows` (empty in both editions)
    version     the Turkish file's `surum`, marked as the Turkish edition's

`scenarios.py` (`build`) stays the code that writes the dial from an English story, if one is ever made;
`tests/test_site_demo.py` checks that every number of the English file equals the Turkish file's, in order and
type, that its names and keys are those `scenarios.build` would write, and that the file is what this script
writes. Writes `site/src/data/scenarios/sku-rationalisation.json`. The series' `demo` flag is the owner's to set.
"""

import json
import os
from pathlib import Path

from retail_lab_data import glossary

import scenarios

TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS") or r"C:\Claude\perakendeanalitigi\site\src\data\senaryolar"
               ) / "sku-rasyonalizasyonu.json"
TR_ARM_LABEL_SUFFIX = " option'larında yöntem"      # the Turkish arm axis label: "<subcategory> option'larında yöntem"

_KINDS = ("sr_scenario", "sr_value", "measure")
_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in _KINDS:
        _NAMES.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]


def _name(kind: str, tr: str) -> str:
    try:
        return _NAMES[kind][tr]
    except KeyError:
        raise KeyError(f"no English for the {kind} {tr!r} (glossary/library.tsv)") from None


def _value(v):
    """A dial value or a result-key part: strings through the glossary, numbers as they are."""
    return _name("sr_value", v) if isinstance(v, str) else v


def _key(key: str) -> str:
    return "|".join(str(_value(part)) for part in key.split("|"))


def subcategory(tr_label: str) -> str:
    """The demo subcategory in English, from the Turkish arm axis label."""
    if not tr_label.endswith(TR_ARM_LABEL_SUFFIX):
        raise ValueError(f"the Turkish arm label does not name a subcategory: {tr_label!r}")
    return _G.domains["subcategory"][tr_label[: -len(TR_ARM_LABEL_SUFFIX)]]


def translate(tr: dict) -> dict:
    """The Turkish demo JSON in English (module note)."""
    unknown = set(tr) - {"surum", "parametreler", "sonuclar"}
    if unknown:
        raise ValueError(f"fields with no English: {sorted(unknown)}")
    arm_tr = next(q for q in tr["parametreler"] if q["ad"] == "kol")
    arms = [_value(v) for v in arm_tr["degerler"]]
    definitions = scenarios.parameters({"demo": {"arms": arms, "subcategory": subcategory(arm_tr["etiket"])}})
    by_name = {d["name"]: d for d in definitions}
    parameters = []
    for q in tr["parametreler"]:
        name = _name("sr_scenario", q["ad"])
        d = by_name[name]
        values = [_value(v) for v in q["degerler"]]
        if values != d["values"]:
            raise ValueError(f"{name}: values {values} != the English code's {d['values']}")
        keys = [str(_value(k)) for k in q["deger_etiketleri"]]
        if keys != list(d["value_labels"]):
            raise ValueError(f"{name}: value labels {keys} != the English code's {list(d['value_labels'])}")
        parameters.append({"name": name, "label": d["label"], "values": values,
                           "value_labels": {k: d["value_labels"][k] for k in keys}})
    if [p["name"] for p in parameters] != [d["name"] for d in definitions]:
        raise ValueError(f"parameters {[p['name'] for p in parameters]} != the English code's")
    results = {}
    for key, r in tr["sonuclar"].items():
        unknown = set(r) - {"ozet", "satirlar"}
        if unknown:
            raise ValueError(f"{key}: fields with no English: {sorted(unknown)}")
        if r["satirlar"]:
            raise ValueError(f"{key}: rows in the Turkish file; the English dial has none (scenarios.build)")
        results[_key(key)] = {"summary": {_name("measure", k): v for k, v in r["ozet"].items()}, "rows": []}
    return {"version": f"Turkish edition {tr['surum']}", "parameters": parameters, "results": results}


def build(tr_file: Path = TR_FILE) -> dict:
    return translate(json.loads(Path(tr_file).read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(f"written: {scenarios.write(build())}")
