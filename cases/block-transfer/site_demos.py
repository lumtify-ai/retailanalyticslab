"""The site's two Block Transfer demos under rule B: the Turkish run's files, translated.

    ..\\..\\.venv\\Scripts\\python site_demos.py

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): the English edition makes no full
run of this case; its numbers are the Turkish full run's. So the demo JSONs the site draws
are the Turkish site's (`site/src/data/senaryolar/blok-transfer.json`,
`transfer-getirisi.json` in the Turkish repository), with every name in English and every
number untouched:

    parameters  `ad` → `name` (glossary `library.tsv`, kind `key`); `etiket` and
                `deger_etiketleri` → this case's own English `label` and `value_labels`
                (`scenarios.PARAMETERS`, `profit.parameters`: the labels the English code
                writes); `degerler` → `values`, the strings through the glossary
                (`dusuk` → `low`), numbers as they are
    results     keys part by part as the values; `ozet` → `summary` with the measure names
                of the glossary (kind `measure`; the names `Demo.astro` labels), in the
                Turkish order; `durum` → `status`; `bosluk_yuzde` → `gap_pct`;
                `satirlar` → `rows`
    measured    (transfer-profit) keys through the glossary
    version     the Turkish file's `surum`, marked as the Turkish edition's

The solve times (`solve_time_s`) are the Turkish run's too. `tests/test_site_demos.py` checks
that every number of each English file equals the Turkish file's, in order and type, and
that the files are what this script writes. Writes
`site/src/data/scenarios/block-transfer.json` and `transfer-profit.json`.
"""

import json
import os
from pathlib import Path

from retail_lab_data import glossary

import profit
import scenarios

TR_SCENARIOS = Path(os.environ.get("LUMODA_TR_SCENARIOS")
                    or r"C:\Claude\perakendeanalitigi\site\src\data\senaryolar")
# Turkish file → (English file, the English code's parameter definitions)
FILES = {
    "blok-transfer.json": (scenarios.TARGET, scenarios.PARAMETERS),
    "transfer-getirisi.json": (profit.TARGET, profit.parameters(0.5, 0.1)),
}

_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {}
for _r in _G.rows("library.tsv"):
    if _r["note"].startswith("block transfer"):
        _NAMES.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]


def _name(kind: str, tr: str) -> str:
    try:
        return _NAMES[kind][tr]
    except KeyError:
        raise KeyError(f"no English for the {kind} {tr!r} (glossary/library.tsv, block transfer)") from None


def _value(v):
    """A dial value or a result-key part: strings through the glossary, numbers as they are."""
    return _name("value", v) if isinstance(v, str) and not v.lstrip("-").isdigit() else v


def _key(key: str) -> str:
    return "|".join(str(_value(part)) for part in key.split("|"))


def translate(tr: dict, definitions: list[dict]) -> dict:
    """One Turkish demo JSON in English (see the module docstring)."""
    by_name = {d["name"]: d for d in definitions}
    parameters = []
    for q in tr["parametreler"]:
        name = _name("key", q["ad"])
        d = by_name[name]
        out = {"name": name, "label": d["label"], "values": [_value(v) for v in q["degerler"]]}
        if "deger_etiketleri" in q:
            keys = [str(_value(k)) for k in q["deger_etiketleri"]]
            if sorted(keys) != sorted(d.get("value_labels", {})):
                raise ValueError(f"{name}: value labels {keys} != the English code's "
                                 f"{sorted(d.get('value_labels', {}))}")
            out["value_labels"] = {k: d["value_labels"][k] for k in keys}
        parameters.append(out)
    results = {}
    for key, r in tr["sonuclar"].items():
        result = {"summary": {_name("measure", k): v for k, v in r["ozet"].items()}}
        if "durum" in r:
            result["status"] = _name("value", r["durum"])
        result["rows"] = r["satirlar"]
        if "bosluk_yuzde" in r:
            result["gap_pct"] = r["bosluk_yuzde"]
        unknown = set(r) - {"ozet", "durum", "satirlar", "bosluk_yuzde"}
        if unknown:
            raise ValueError(f"{key}: fields with no English: {sorted(unknown)}")
        results[_key(key)] = result
    out = {"version": f"Turkish edition {tr['surum']}", "parameters": parameters}
    if "olculen" in tr:
        out["measured"] = {_name("key", k): v for k, v in tr["olculen"].items()}
    out["results"] = results
    unknown = set(tr) - {"surum", "parametreler", "olculen", "sonuclar"}
    if unknown:
        raise ValueError(f"fields with no English: {sorted(unknown)}")
    return out


def build(tr_dir: Path = TR_SCENARIOS) -> dict[Path, dict]:
    """English target path → English content, for both files."""
    return {target: translate(json.loads((Path(tr_dir) / name).read_text(encoding="utf-8")), d)
            for name, (target, d) in FILES.items()}


if __name__ == "__main__":
    for target, content in build().items():
        scenarios.write(content, target)
        print(f"written: {target}")
