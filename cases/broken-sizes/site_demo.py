"""The site's Broken-size transfer demo dial under rule B: the Turkish run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demo.py

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): the English edition makes no full run of this case;
its numbers are the Turkish full run's. So the dial the site draws is the Turkish site's
`site/src/data/senaryolar/kiriklik-transferi.json` (in the Turkish repository), with every name in English and
every number untouched, in the form `scenarios.py` writes:

    parameters  `ad` → `name` (glossary `library.tsv`, kind `bs_scenario`: `kol` → `arm`, `paket` →
                `cost_package`, `sezon` → `season`); `etiket` and `deger_etiketleri` → the English `label` and
                `value_labels` of `scenarios.PARAMETERS` (the labels the English code writes); `degerler` →
                `values` through the glossary (kind `bs_value`: `kural` → `rule`, `dusuk` → `low`, `orta` →
                `medium`, `yuksek` → `high`, `kis` → `winter`, `yaz` → `summer`, `toplam` → `total`)
    twins       `ikizler` → `twins` (empty in both editions)
    results     keys part by part as the values (`kural|dusuk|kis` → `rule|low|winter`); `ozet` → `summary`
                with the measure names of the glossary (kind `measure`: `net_fark_mtl` → `net_gap_mtry`,
                `kirik_beden_farki` → `broken_size_gap`, `saha_donus_yuzde` → `received_sold_pct`,
                `etki_donus_yuzde` → `incremental_sales_pct`, as in `scenarios.CARDS`), in the Turkish order;
                `satirlar` → `rows`, each `{"kosu": <run>}` → `{"run": <English run name>}` (`kural_AW24` →
                `rule_AW24`, as `scenarios.run_name` names it)
    version     the Turkish file's `surum`, marked as the Turkish edition's

`scenarios.py` (`build`) stays the code that writes the dial from an English full run, if one is ever made;
`tests/test_site_demo.py` checks that every number of the English file equals the Turkish file's, in order and
type, that its names and keys are those `scenarios.build` would write, and that the file is what this script
writes. Writes `site/src/data/scenarios/broken-size-transfer.json`. The series' `demo` flag is the owner's to set.
"""

import csv
import json
import os
import re
from pathlib import Path

from retail_lab_data import glossary

import scenarios

TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS") or r"C:\Claude\perakendeanalitigi\site\src\data\senaryolar"
               ) / "kiriklik-transferi.json"
STAGED = Path(__file__).resolve().parent / "glossary_rows.tsv"   # rows not yet in library.tsv (while porting)

_KINDS = ("bs_scenario", "bs_value", "measure")
_NAMES: dict[str, dict[str, str]] = {}


def _load() -> None:
    rows = list(glossary.load().rows("library.tsv"))
    if STAGED.is_file():
        with STAGED.open(encoding="utf-8", newline="") as f:
            rows += list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        if r["kind"] in _KINDS:
            _NAMES.setdefault(r["kind"], {})[r["name_tr"]] = r["name_en"]


_load()
_RUN = re.compile(r"^(.+)_((?:AW|SS)\d{2})$")


def _name(kind: str, tr: str) -> str:
    try:
        return _NAMES[kind][tr]
    except KeyError:
        raise KeyError(f"no English for the {kind} {tr!r} (glossary/library.tsv)") from None


def _value(v):
    """A dial value or a result-key part: strings through the glossary, numbers as they are."""
    return _name("bs_value", v) if isinstance(v, str) else v


def _key(key: str) -> str:
    return "|".join(str(_value(part)) for part in key.split("|"))


def _run(name: str) -> str:
    """A path 0 run name in English: `<arm>_<season code>` with the arm through the glossary."""
    m = _RUN.match(name)
    if m is None:
        raise ValueError(f"not a path 0 arm run: {name!r}")
    return scenarios.run_name(_value(m.group(1)), m.group(2))


def translate(tr: dict, definitions: list[dict] = scenarios.PARAMETERS) -> dict:
    """The Turkish demo JSON in English (module note)."""
    unknown = set(tr) - {"surum", "parametreler", "ikizler", "sonuclar"}
    if unknown:
        raise ValueError(f"fields with no English: {sorted(unknown)}")
    by_name = {d["name"]: d for d in definitions}
    parameters = []
    for q in tr["parametreler"]:
        name = _name("bs_scenario", q["ad"])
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
        rows = []
        for row in r["satirlar"]:
            if set(row) != {"kosu"}:
                raise ValueError(f"{key}: row fields with no English: {sorted(set(row) - {'kosu'})}")
            rows.append({"run": _run(row["kosu"])})
        results[_key(key)] = {"summary": {_name("measure", k): v for k, v in r["ozet"].items()}, "rows": rows}
    return {"version": f"Turkish edition {tr['surum']}", "parameters": parameters, "twins": {}, "results": results}


def build(tr_file: Path = TR_FILE) -> dict:
    return translate(json.loads(Path(tr_file).read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(f"written: {scenarios.write(build())}")
