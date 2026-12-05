"""The site's Size and pack demo under rule B: the Turkish run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demos.py

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): the English edition makes no full run
of this case; its numbers are the Turkish full run's. So the demo JSON the site draws is the
Turkish site's (`site/src/data/senaryolar/beden-koli.json` in the Turkish repository), with
every name in English and every number untouched:

    keys        every key through the glossary (`glossary/library.tsv`, kind `sp_key`:
                `surum` → `version`, `parametreler` → `parameters`, `ikizler` → `twins`,
                `sonuclar` → `results`, `ozet` → `summary`, `satirlar` → `rows`, `desen` →
                `pattern`, `magaza` → `stores`, `kosu` → `run`, `ayni` → `same`, …)
    parameters  `ad` and the string `degerler` through kind `sp_demo` (`paket_tipi` →
                `pack_types`, `adet` → `pack_size`, `magaza` → `store`), numbers as they are;
                `etiket` and `deger_etiketleri` → this case's own English `label` and
                `value_labels` (`scenarios.PARAMETERS`: the labels the English code writes)
    results     combination keys part by part as the values; the summary's measure names
                through kind `measure` (the names `Demo.astro` labels), in the Turkish order;
                a row's run through kind `sp_arm`; `same` ("K = 2") keeps its text, its K
                translated as a value
    twins       keys and values part by part as the combination keys
    version     the Turkish file's `surum`, marked as the Turkish edition's

`tests/test_site_demos.py` checks that every number of the English file equals the Turkish
file's, in order and type, and that the file is what this script writes. Writes
`site/src/data/scenarios/size-and-pack.json` (`scenarios.write`).

`LUMODA_TR_SCENARIOS` overrides the Turkish scenario folder; `LUMODA_GLOSSARY_DIR` reads the
glossary from another folder (a development aid: a copy of `glossary/` with rows not yet merged).
"""

import json
import os
from pathlib import Path

from retail_lab_data import glossary

import scenarios

TR_SCENARIOS = Path(os.environ.get("LUMODA_TR_SCENARIOS")
                    or r"C:\Claude\perakendeanalitigi\site\src\data\senaryolar")
TR_FILE = "beden-koli.json"
FILES = {TR_FILE: (scenarios.TARGET, scenarios.PARAMETERS)}

_G = glossary.load(Path(os.environ["LUMODA_GLOSSARY_DIR"])) if os.environ.get("LUMODA_GLOSSARY_DIR") \
    else glossary.load()
_KINDS = ("sp_key", "sp_demo", "sp_arm", "measure")
_NAMES: dict[str, dict[str, str]] = {k: {} for k in _KINDS}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in _KINDS and (_r["kind"] != "measure" or _r["note"].startswith("size and pack")):
        _NAMES[_r["kind"]][_r["name_tr"]] = _r["name_en"]
_SAME_PREFIX = "K = "


def _name(kind: str, tr: str) -> str:
    try:
        return _NAMES[kind][tr]
    except KeyError:
        raise KeyError(f"no English for the {kind} {tr!r} (glossary/library.tsv, size and pack)") from None


def _key(tr: str) -> str:
    return _name("sp_key", tr)


def _value(v):
    """A dial value or a combination-key part: strings through the glossary, numbers as they are."""
    return _name("sp_demo", v) if isinstance(v, str) and not v.lstrip("-").isdigit() else v


def _combination(key: str) -> str:
    return "|".join(str(_value(part)) for part in key.split("|"))


def _same(v):
    if v is None:
        return None
    if not v.startswith(_SAME_PREFIX):
        raise ValueError(f"a twin note with no English: {v!r}")
    return _SAME_PREFIX + str(_value(v[len(_SAME_PREFIX):]))


def _row(r: dict) -> dict:
    unknown = set(r) - {"desen", "magaza", "kosu", "ayni"}
    if unknown:
        raise ValueError(f"row fields with no English: {sorted(unknown)}")
    return {_key("desen"): r["desen"], _key("magaza"): r["magaza"], _key("kosu"): _name("sp_arm", r["kosu"]),
            _key("ayni"): _same(r["ayni"])}


def translate(tr: dict, definitions: list[dict]) -> dict:
    """The Turkish demo JSON in English (see the module docstring)."""
    by_name = {d["name"]: d for d in definitions}
    parameters = []
    for q in tr["parametreler"]:
        unknown = set(q) - {"ad", "etiket", "degerler", "deger_etiketleri"}
        if unknown:
            raise ValueError(f"parameter fields with no English: {sorted(unknown)}")
        name = _name("sp_demo", q["ad"])
        d = by_name[name]
        out = {_key("ad"): name, _key("etiket"): d["label"], _key("degerler"): [_value(v) for v in q["degerler"]]}
        if "deger_etiketleri" in q:
            keys = [str(_value(k)) for k in q["deger_etiketleri"]]
            if sorted(keys) != sorted(d.get("value_labels", {})):
                raise ValueError(f"{name}: value labels {keys} != the English code's "
                                 f"{sorted(d.get('value_labels', {}))}")
            out[_key("deger_etiketleri")] = {k: d["value_labels"][k] for k in keys}
        parameters.append(out)
    results = {}
    for key, r in tr["sonuclar"].items():
        unknown = set(r) - {"ozet", "satirlar"}
        if unknown:
            raise ValueError(f"{key}: fields with no English: {sorted(unknown)}")
        results[_combination(key)] = {_key("ozet"): {_name("measure", k): v for k, v in r["ozet"].items()},
                                      _key("satirlar"): [_row(x) for x in r["satirlar"]]}
    unknown = set(tr) - {"surum", "parametreler", "ikizler", "sonuclar"}
    if unknown:
        raise ValueError(f"fields with no English: {sorted(unknown)}")
    return {_key("surum"): f"Turkish edition {tr['surum']}", _key("parametreler"): parameters,
            _key("ikizler"): {_combination(k): _combination(v) for k, v in tr["ikizler"].items()},
            _key("sonuclar"): results}


def build(tr_dir: Path = TR_SCENARIOS) -> dict[Path, dict]:
    """English target path → English content."""
    return {target: translate(json.loads((Path(tr_dir) / name).read_text(encoding="utf-8")), d)
            for name, (target, d) in FILES.items()}


if __name__ == "__main__":
    for target, content in build().items():
        scenarios.write(content, target)
        print(f"written: {target}")
