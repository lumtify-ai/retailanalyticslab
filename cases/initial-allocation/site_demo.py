"""The site's Initial Allocation demo dial under rule B: the Turkish run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demo.py

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): the English edition makes no full
run of this case; its numbers are the Turkish full run's. So the dial the site draws is the
Turkish site's `site/src/data/senaryolar/ilk-sevkiyat.json` (in the Turkish repository),
with every name in English and every number untouched, in the form `scenarios.py` writes:

    parameters  `ad` → `name` (glossary `library.tsv`, kind `ia_key`: `pay` → `share`,
                `tutma` → `hold`); `etiket` and `deger_etiketleri` → the English `label`
                and `value_labels` of `scenarios.PARAMETERS` (the labels the English code
                writes); `degerler` → `values`, the strings through the glossary (kind
                `ia_arm`: `esit` → `equal`, `benzer` → `lookalike`, `tahmin` → `forecast`;
                `lumoda`, the run of Lumoda's own rule, kind `ia_run`), numbers as they are
    results     keys part by part as the values (`benzer|15` → `lookalike|15`); `ozet` →
                `summary` with the measure names of the glossary (kind `measure`; the names
                `Demo.astro` labels, as in `scenarios.SUMMARY_METRICS`), in the Turkish
                order; `satirlar` → `rows`
    version     the Turkish file's `surum`, marked as the Turkish edition's

The Turkish full run made on this machine (2026-12-05, docs/STATUS.md) skipped its
`senaryolar.py` step, so the Turkish site's tracked file was not rewritten; that run's report
checks the file against its own runs (its DEMO section: "the file on the site = the report's
combinations").

`scenarios.py` (`build`) stays the code that writes the dial from an English full run, if one
is ever made; `tests/test_site_demo.py` checks that every number of the English file equals the
Turkish file's, in order and type, that its names and keys are those `scenarios.build` would
write, and that the file is what this script writes. Writes
`site/src/data/scenarios/initial-allocation.json`.
"""

import json
import os
from pathlib import Path

from retail_lab_data import glossary

import scenarios

TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS") or r"C:\Claude\perakendeanalitigi\site\src\data\senaryolar"
               ) / "ilk-sevkiyat.json"

# The glossary kinds a dial name is looked up in, in this order: a parameter name; a value
# (an arm, else a run: `lumoda`); a result measure.
PARAMETER_KINDS = ("ia_key",)
VALUE_KINDS = ("ia_arm", "ia_run")
MEASURE_KINDS = ("measure",)

_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in (*PARAMETER_KINDS, *VALUE_KINDS, *MEASURE_KINDS):
        _NAMES.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]


def _name(kinds: tuple[str, ...], tr: str) -> str:
    for kind in kinds:
        if tr in _NAMES.get(kind, {}):
            return _NAMES[kind][tr]
    raise KeyError(f"no English for {tr!r} in the kinds {list(kinds)} (glossary/library.tsv)")


def _value(v):
    """A dial value or a result-key part: strings through the glossary, numbers as they are."""
    return _name(VALUE_KINDS, v) if isinstance(v, str) and not v.lstrip("-").isdigit() else v


def _key(key: str) -> str:
    return "|".join(str(_value(part)) for part in key.split("|"))


def translate(tr: dict, definitions: list[dict] = scenarios.PARAMETERS) -> dict:
    """The Turkish demo JSON in English (module note)."""
    unknown = set(tr) - {"surum", "parametreler", "sonuclar"}
    if unknown:
        raise ValueError(f"fields with no English: {sorted(unknown)}")
    by_name = {d["name"]: d for d in definitions}
    parameters = []
    for q in tr["parametreler"]:
        unknown = set(q) - {"ad", "etiket", "degerler", "deger_etiketleri"}
        if unknown:
            raise ValueError(f"{q['ad']}: fields with no English: {sorted(unknown)}")
        name = _name(PARAMETER_KINDS, q["ad"])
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
    results = {}
    for key, r in tr["sonuclar"].items():
        unknown = set(r) - {"ozet", "satirlar"}
        if unknown:
            raise ValueError(f"{key}: fields with no English: {sorted(unknown)}")
        results[_key(key)] = {"summary": {_name(MEASURE_KINDS, k): v for k, v in r["ozet"].items()},
                              "rows": r["satirlar"]}
    return {"version": f"Turkish edition {tr['surum']}", "parameters": parameters, "results": results}


def build(tr_file: Path = TR_FILE) -> dict:
    return translate(json.loads(Path(tr_file).read_text(encoding="utf-8")))


if __name__ == "__main__":
    print(f"written: {scenarios.write(build())}")
