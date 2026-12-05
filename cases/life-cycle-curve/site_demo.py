"""The site's Life-cycle curve demo dial under rule B: the Turkish run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demo.py

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): the English edition makes no full run of this case;
its numbers are the Turkish full run's. So the dial the site draws is the Turkish site's
`site/src/data/senaryolar/yasam-egrisi.json` (in the Turkish repository), with every name in English and
every number untouched, in the form `scenarios.py` writes:

    parameters  `ad` → `name` (glossary `library.tsv`, kind `lc_scenario`: `kol` → `arm`, `sezon` →
                `season`); `etiket` and `deger_etiketleri` → the English `label` and `value_labels` of
                `scenarios.PARAMETERS` (the labels the English code writes); `degerler` → `values`: the
                season values through the glossary (kind `lc_value`: `kis` → `winter`, `yaz` → `summer`),
                the arm names (`E1`, `E2a`, `E2b`, `E3`) as they are (code names, the same in both editions)
    twins       `ikizler` → `twins` (empty in both editions)
    results     keys part by part as the values (`E1|kis` → `E1|winter`); `ozet` → `summary` with the
                measure names of the glossary (kind `measure`; the names `Demo.astro` labels, as in
                `scenarios.CARDS`), in the Turkish order; `satirlar` → `rows` (empty in both editions)
    version     the Turkish file's `surum`, marked as the Turkish edition's

`scenarios.py` (`build`) stays the code that writes the dial from an English report, if one is ever made;
`tests/test_site_demo.py` checks that every number of the English file equals the Turkish file's, in order
and type, that its names and keys are those `scenarios.build` would write, and that the file is what this
script writes. Writes `site/src/data/scenarios/life-cycle-curve.json`. The series' `demo` flag is the
owner's to set.
"""

import json
import os
from pathlib import Path

from retail_lab_data import glossary

import scenarios

TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS") or r"C:\Claude\perakendeanalitigi\site\src\data\senaryolar"
               ) / "yasam-egrisi.json"

_KINDS = ("lc_scenario", "lc_value", "measure")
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
    """A dial value or a result-key part: an arm name as it is, other strings through the glossary,
    numbers as they are."""
    if not isinstance(v, str):
        return v
    return v if v in scenarios.ARMS else _name("lc_value", v)


def _key(key: str) -> str:
    return "|".join(str(_value(part)) for part in key.split("|"))


def translate(tr: dict, definitions: list[dict] = scenarios.PARAMETERS) -> dict:
    """The Turkish demo JSON in English (module note)."""
    unknown = set(tr) - {"surum", "parametreler", "ikizler", "sonuclar"}
    if unknown:
        raise ValueError(f"fields with no English: {sorted(unknown)}")
    by_name = {d["name"]: d for d in definitions}
    parameters = []
    for q in tr["parametreler"]:
        name = _name("lc_scenario", q["ad"])
        d = by_name[name]
        values = [_value(v) for v in q["degerler"]]
        if values != d["values"]:
            raise ValueError(f"{name}: values {values} != the English code's {d['values']}")
        out = {"name": name, "label": d["label"], "values": values}
        if "deger_etiketleri" in q:
            keys = [str(_value(k)) for k in q["deger_etiketleri"]]
            if keys != list(d.get("value_labels", {})):
                raise ValueError(f"{name}: value labels {keys} != the English code's {list(d.get('value_labels', {}))}")
            out["value_labels"] = {k: d["value_labels"][k] for k in keys}
        parameters.append(out)
    if [p["name"] for p in parameters] != [d["name"] for d in definitions]:
        raise ValueError(f"parameters {[p['name'] for p in parameters]} != the English code's")
    if tr["ikizler"]:
        raise ValueError("the Turkish file has twins; the English dial has none (scenarios.build)")
    results = {}
    for key, r in tr["sonuclar"].items():
        unknown = set(r) - {"ozet", "satirlar"}
        if unknown:
            raise ValueError(f"{key}: fields with no English: {sorted(unknown)}")
        if r["satirlar"]:
            raise ValueError(f"{key}: the Turkish file has rows; the English dial has none (scenarios.results)")
        results[_key(key)] = {"summary": {_name("measure", k): v for k, v in r["ozet"].items()}, "rows": []}
    return {"version": f"Turkish edition {tr['surum']}", "parameters": parameters, "twins": {}, "results": results}


def build(tr_file: Path = TR_FILE) -> dict:
    return translate(json.loads(Path(tr_file).read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(f"written: {scenarios.write(build())}")
