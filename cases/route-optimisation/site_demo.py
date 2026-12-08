"""The site's Route Optimisation demo map under rule B: the Turkish run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demo.py

Rule B (owner, 2026-12-04; CLAUDE.md "Source of truth"): the English edition makes no full run of this case; its
numbers are the Turkish full run's. So the demo the site draws is the Turkish site's
`site/src/data/senaryolar/rota-optimizasyonu.json` (in the Turkish repository), with every name in English and
every number untouched. The file name is the series slug of the glossary (`glossary/site.tsv`, `demo
rota-optimizasyonu` → `route-optimisation`).

    parameters  one axis, the arm that builds the plan: `ad` → `name` (glossary `library.tsv`, kind
                `ro_scenario`: `kol` → `arm`); `degerler` → `values` (kind `ro_value`; the arms' demo keys
                `lumoda`, `k2`, `k5` are already English and stay); `etiket` and `deger_etiketleri` → the
                English labels below, checked against the Turkish ones so a changed Turkish label stops the script
    notes       `aciklama` → `notes`, each Turkish sentence through `NOTES` (the sentences the Turkish
                `senaryolar.py` writes); a sentence with no English stops the script
    results     `ozet` → `summary` with the measure names of the glossary (kind `measure`), in the Turkish order;
                `satirlar` → `rows` (empty in both editions); `harita` → `map`: `depo` → `dc`, `magazalar` →
                `stores`, `seferler` → `trips` (`tip` → `type` through the glossary's `vehicle_type` domain,
                `kiralik` → `hired`, `noktalar` → `points`), `parsiyel` → `part_load`; points as they are
    version     the Turkish file's `surum`, marked as the Turkish edition's

The owner decided this series gets no new tests (2026-12-08); `check` below compares every number of the English
file with the Turkish file's and is run on every write. Writes `site/src/data/scenarios/route-optimisation.json`.
"""

import json
import os
from pathlib import Path

from retail_lab_data import glossary

TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS") or r"C:\Claude\perakendeanalitigi\site\src\data\senaryolar"
               ) / "rota-optimizasyonu.json"
TARGET = Path(__file__).resolve().parents[2] / "site" / "src" / "data" / "scenarios" / "route-optimisation.json"
BUDGET = 500 * 1024

# The arm axis: Turkish label → English label (the Turkish `senaryolar.PARAMETRELER`).
AXIS_LABEL = ("Planı kuran", "Plan built by")
ARM_LABELS = {
    "lumoda": ("Lumoda'nın planı", "Lumoda's plan"),
    "k2": ("Pencere yöntemi", "Window method"),
    "k5": ("Yerel arama", "Local search"),
}

# The sentences under the map (the Turkish `senaryolar.SIRADAN_CUMLESI` and `K2_CUMLESI`).
NOTES = {
    "Kartlar ve harita sıradan bir pazartesinin seferlerini gösterir.":
        "The cards and the map show the trips of an ordinary Monday.",
    "Pencere yöntemi Lumoda'nın seferlerini korur: aynı araçlar aynı mağazalara gider, değişen kalkış saati ve "
    "sefer içindeki durak sırasıdır. Bu yüzden haritası Lumoda'nınkine çok benzer; fark kartlarda.":
        "The window method keeps Lumoda's trips: the same vehicles go to the same stores; what changes is the "
        "departure time and the order of stops within a trip. So its map looks very like Lumoda's; the "
        "difference is in the cards.",
}

_KINDS = ("ro_scenario", "ro_value", "measure")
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


def _vehicle(tr: str) -> str:
    return _G.domains["vehicle_type"][tr]


def _fields(d: dict, known: set, where: str) -> None:
    unknown = set(d) - known
    if unknown:
        raise ValueError(f"{where}: fields with no English: {sorted(unknown)}")


def _map(h: dict) -> dict:
    _fields(h, {"depo", "magazalar", "seferler", "parsiyel"}, "harita")
    trips = []
    for sf in h["seferler"]:
        _fields(sf, {"tip", "kiralik", "noktalar"}, "sefer")
        trips.append({"type": _vehicle(sf["tip"]), "hired": sf["kiralik"], "points": sf["noktalar"]})
    return {"dc": h["depo"], "stores": h["magazalar"], "trips": trips, "part_load": h["parsiyel"]}


def translate(tr: dict) -> dict:
    """The Turkish demo JSON in English (module note)."""
    _fields(tr, {"surum", "parametreler", "aciklama", "sonuclar"}, "file")
    parameters = []
    for q in tr["parametreler"]:
        if q["etiket"] != AXIS_LABEL[0]:
            raise ValueError(f"the Turkish axis label changed: {q['etiket']!r}")
        values = [_name("ro_value", v) for v in q["degerler"]]
        labels = {}
        for v_tr, label_tr in q["deger_etiketleri"].items():
            v = _name("ro_value", v_tr)
            if ARM_LABELS[v][0] != label_tr:
                raise ValueError(f"the Turkish label of {v_tr} changed: {label_tr!r}")
            labels[v] = ARM_LABELS[v][1]
        parameters.append({"name": _name("ro_scenario", q["ad"]), "label": AXIS_LABEL[1], "values": values,
                           "value_labels": labels})
    try:
        notes = [NOTES[s] for s in tr.get("aciklama", [])]
    except KeyError as e:
        raise KeyError(f"a sentence under the map has no English: {e.args[0]!r}") from None
    results = {}
    for key, r in tr["sonuclar"].items():
        _fields(r, {"ozet", "satirlar", "harita"}, key)
        if r["satirlar"]:
            raise ValueError(f"{key}: rows in the Turkish file; the English demo has none")
        out = {"summary": {_name("measure", k): v for k, v in r["ozet"].items()}, "rows": []}
        if "harita" in r:
            out["map"] = _map(r["harita"])
        results["|".join(_name("ro_value", p) for p in key.split("|"))] = out
    return {"version": f"Turkish edition {tr['surum']}", "parameters": parameters, "notes": notes,
            "results": results}


def _numbers(x) -> list:
    """Every number (and boolean) of a JSON value, in order."""
    if isinstance(x, dict):
        return [n for v in x.values() for n in _numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in _numbers(v)]
    return [x] if isinstance(x, (int, float)) else []


def check(tr: dict, en: dict) -> None:
    """Relabelling changes no number: the English file's numbers equal the Turkish file's, in order and type."""
    a, b = _numbers(tr["sonuclar"]), _numbers(en["results"])
    if len(a) != len(b) or any(type(x) is not type(y) or x != y for x, y in zip(a, b)):
        raise ValueError("the English demo's numbers differ from the Turkish file's")


def build(tr_file: Path = TR_FILE) -> dict:
    tr = json.loads(Path(tr_file).read_text(encoding="utf-8"))
    en = translate(tr)
    check(tr, en)
    return en


def write(content: dict, path: Path = TARGET) -> Path:
    text = json.dumps(content, ensure_ascii=False, indent=1)
    if len(text.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the demo file exceeds the budget: {len(text.encode('utf-8'))} bytes")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    print(f"written: {write(build())}")
