"""The site's Store Grouping demo dial under rule B: the Turkish run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demo.py

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): the English edition makes no full
run of this case; its numbers are the Turkish full run's. So the dial the site draws is the
Turkish site's `site/src/data/senaryolar/magaza-gruplama.json` (in the Turkish repository),
with every name in English and every number untouched, in the form `scenarios.py` writes:

    parameters  `ad` → `name` (glossary `library.tsv`, kind `sc_key`: `aile` → `family`; `k` is
                the same word in both editions); `etiket` and `deger_etiketleri` → the English
                `label` and `value_labels` of `scenarios.PARAMETERS` (the labels the English code
                writes); `degerler` → `values`, as they are (`S1`, `S2`, `S4`; 4 … 8)
    results     keys as they are (`S1|5`); `ozet` → `summary` with the measure names of the
                glossary (kind `measure`; the names `Demo.astro` labels, as in
                `scenarios.SUMMARY_METRICS`), in the Turkish order; `satirlar` → `rows`, each
                row's keys through the glossary (kind `sc_key`: `kume` → `cluster`, `magaza` →
                `stores`, `ayirt_edici` → `distinctive`) and its distinctive feature read back
                into its feature column (block, line group, attribute and value through the
                glossary: kind `sc_block`, the product columns and their value domains) and named
                as `scenarios.feature_name` names it
    version     a digest of the English content (`scenarios._version`), the rule `scenarios.build`
                follows, so that an English run, if one is ever made, writes the same file byte for
                byte; the Turkish file's own `surum` is a digest of its Turkish content

`scenarios.py` (`build`) stays the code that writes the dial from an English full run, if one
is ever made; `tests/test_site_demo.py` checks that every number of the English file equals the
Turkish file's, in order and type, that its names and keys are those `scenarios.build` would
write, and that the file is what this script writes. Writes
`site/src/data/scenarios/store-grouping.json`.
"""

import json
import os
import re
from pathlib import Path

from retail_lab_data import glossary

import scenarios

TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS") or r"C:\Claude\perakendeanalitigi\site\src\data\senaryolar"
               ) / "magaza-gruplama.json"

_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in ("sc_key", "sc_block", "measure"):
        _NAMES.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]

# The Turkish `senaryolar.ozellik_adi` text → the parts of a feature column (its inverse).
_IN_STOCK = " (stoklu gün başına)"
_ATTRIBUTE = {"alt kategori": "alt_kategori", "fiyat segmenti": "fiyat_segmenti", "kalıp": "kalip"}
_DOMAIN = {"alt_kategori": "subcategory", "fiyat_segmenti": "price_segment", "kalip": "fit"}
_PRICE = {"giriş": "giris", "orta": "orta", "üst": "ust"}       # the Turkish text → data value (others as they are)
_MONTHS = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım",
           "Aralık")
_GROUPS = ("Collection", "Basic+NOS")                             # line groups: the same names in both editions


def _name(kind: str, tr: str) -> str:
    try:
        return _NAMES[kind][tr]
    except KeyError:
        raise KeyError(f"no English for the {kind} {tr!r} (glossary/library.tsv)") from None


def _parameter(tr: str) -> str:
    return "k" if tr == "k" else _name("sc_key", tr)


def feature_column(text: str) -> str:
    """A Turkish distinctive-feature text → the English feature column (`Basic+NOS · kalıp · regular` →
    `mix/Basic+NOS/fit/regular`; `Temmuz payı (stoklu gün başına)` → `season_in_stock/7`)."""
    in_stock = text.endswith(_IN_STOCK)
    body = text[:-len(_IN_STOCK)] if in_stock else text
    suffix = "_stoklu" if in_stock else ""
    parts = body.split(" · ")
    if len(parts) == 3 and parts[0] in _GROUPS and parts[1] in _ATTRIBUTE:
        group, attribute, value = parts
        a = _ATTRIBUTE[attribute]
        value = _PRICE.get(value, value) if a == "fiyat_segmenti" else value
        return "/".join([_name("sc_block", f"karisim{suffix}"), group, _G.column("urun", a),
                         _G.domains[_DOMAIN[a]][value]])
    m = re.fullmatch(r"beden sırası (\d+)", body)
    if m:
        return f"{_name('sc_block', f'beden{suffix}')}/{m.group(1)}"
    m = re.fullmatch(r"(\S+) payı", body)
    if m and m.group(1) in _MONTHS:
        return f"{_name('sc_block', f'mevsim{suffix}')}/{_MONTHS.index(m.group(1)) + 1}"
    raise KeyError(f"no feature column for the Turkish text {text!r}")


def _row(tr: dict) -> dict:
    unknown = set(tr) - {"kume", "magaza", "ayirt_edici"}
    if unknown:
        raise ValueError(f"row fields with no English: {sorted(unknown)}")
    return {_name("sc_key", "kume"): tr["kume"], _name("sc_key", "magaza"): tr["magaza"],
            _name("sc_key", "ayirt_edici"): scenarios.feature_name(feature_column(tr["ayirt_edici"]))}


def translate(tr: dict, definitions: list[dict] = scenarios.PARAMETERS) -> dict:
    """The Turkish demo JSON in English (module note)."""
    by_name = {d["name"]: d for d in definitions}
    parameters = []
    for q in tr["parametreler"]:
        name = _parameter(q["ad"])
        d = by_name[name]
        if q["degerler"] != d["values"]:
            raise ValueError(f"{name}: values {q['degerler']} != the English code's {d['values']}")
        keys = list(q.get("deger_etiketleri", {}))
        if keys != list(d.get("value_labels", {})):
            raise ValueError(f"{name}: value labels {keys} != the English code's {list(d.get('value_labels', {}))}")
        parameters.append({"name": name, "label": d["label"], "values": list(q["degerler"]),
                           "value_labels": {k: d["value_labels"][k] for k in keys}})
    if [p["name"] for p in parameters] != [d["name"] for d in definitions]:
        raise ValueError(f"parameters {[p['name'] for p in parameters]} != the English code's")
    results = {}
    for key, r in tr["sonuclar"].items():
        unknown = set(r) - {"ozet", "satirlar"}
        if unknown:
            raise ValueError(f"{key}: fields with no English: {sorted(unknown)}")
        results[key] = {"summary": {_name("measure", k): v for k, v in r["ozet"].items()},
                        "rows": [_row(x) for x in r["satirlar"]]}
    unknown = set(tr) - {"surum", "parametreler", "sonuclar"}
    if unknown:
        raise ValueError(f"fields with no English: {sorted(unknown)}")
    body = {"parameters": parameters, "results": results}
    return {"version": scenarios._version(body), **body}


def build(tr_file: Path = TR_FILE) -> dict:
    return translate(json.loads(Path(tr_file).read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(f"written: {scenarios.write(build())}")
