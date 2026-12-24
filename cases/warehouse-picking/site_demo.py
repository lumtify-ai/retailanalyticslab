"""The site's Warehouse Picking demo: the Turkish full run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demo.py

The English edition makes no full run of this case; its numbers are the Turkish full run's (CLAUDE.md, "Source of truth").
So the demo the site draws is the Turkish site's `site/src/data/senaryolar/depo-toplama.json` (in the Turkish repository;
`LUMODA_TR_SCENARIOS` overrides its folder), with every name in English and every number untouched. The names come from the
glossary (`library.tsv`, kinds `measure`, `wp_value`, `wp_plan_key`); the sentences are the ones `scenarios.py` writes, each
matched with the Turkish sentence it stands for, so a Turkish text that changed stops the script.

`check` compares every number of the two files, in order, on every write. Writes
`site/src/data/scenarios/warehouse-picking.json`.
"""

import json
import os
import re
from pathlib import Path

import scenarios
from retail_lab_data import glossary

ROOT = Path(__file__).resolve().parents[2]
TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS")
               or ROOT.parent / "perakendeanalitigi" / "site" / "src" / "data" / "senaryolar") / "depo-toplama.json"
TARGET = ROOT / "site" / "src" / "data" / "scenarios" / "warehouse-picking.json"

QUESTION = ("Siparişler nasıl toplanıyor?", "How are the orders picked?")
# Turkish label and description of an arm → the arm of `scenarios.METHODS`
METHODS = {
    ("Tek tek (Lumoda)", "Lumoda'da her sipariş için bir toplayıcı yola çıkar, malı raftaki yerinden, yani gözünden alır ve sevk "
     "alanına döner."): "K0",
    ("Geliş sırasıyla gruplar", "Siparişler düştükleri sırayla gruplanır; toplayıcı bir grubu tek turda toplar. Gözlerin birbirine "
     "yakın olup olmadığına bakılmaz."): "K2",
    ("Hepsi birlikte", "Gözleri birbirine yakın siparişler aynı arabaya konur, gruplar kesim saatine göre kapanır. Sonra siparişlerin "
     "grupları değiştirilir ve süreyi kısaltan her değişiklik tutulur."): "K5",
}
CONDITIONS = {
    "Bu yöntem dizinin koşulunu tuttu: aynı günler beş kez, her seferinde biraz farklı koşullarla ölçüldü ve hiçbirinde Lumoda'dan daha "
    "çok iş geciktirmedi.": scenarios.CONDITION_HELD,
}
HOUR = (re.compile(r"Kartlar ve plan, sıradan bir hafta içi günde saat (\d\d:00) ile (\d\d:00) arasında toplanmaya hazır olan online "
                   r"siparişleri gösterir\."), scenarios.HOUR_NOTE)
NOTES = {
    "Gruplanan sipariş, grubu kapanınca toplanmaya hazır olur; bu yüzden üç sonuç tam aynı siparişleri göstermez. Karşılaştırırken "
    "sipariş başına süreye bakın: gruplama yürüyüşü kısaltabilir ama siparişleri ayırma işi ekler, süre ikisini de sayar.":
        scenarios.ORDER_NOTE,
    "Geliş sırasıyla gruplar üçerlidir, üçüncü düzende ise bir arabaya yirmiye kadar sipariş konur; iki yılın ölçümünde aradaki farkın "
    "çoğu yakınlıktan değil, dolu arabalardan ve kesim takviminden gelir.": scenarios.FILL_NOTE,
}

_NAMES: dict[str, dict[str, str]] = {}
for _r in glossary.load().rows("library.tsv"):
    if _r["kind"] in ("measure", "wp_value", "wp_plan_key"):
        _NAMES.setdefault(_r["kind"], {})[_r["name_tr"]] = _r["name_en"]


def _keys(kind: str, d: dict) -> dict:
    """The dict with its keys in English; a key with no English is a `KeyError`."""
    return {_NAMES[kind][k]: v for k, v in d.items()}


def _value(tr: str) -> str:
    return _NAMES["wp_value"][tr].replace("_", "-")


def _note(tr: str) -> str:
    if m := HOUR[0].fullmatch(tr):
        return HOUR[1].format(*m.groups())
    return NOTES[tr]


def translate(tr: dict) -> dict:
    """The Turkish demo file in English (module note)."""
    if set(tr) != {"surum", "parametreler", "aciklama", "sonuclar"}:
        raise ValueError(f"unexpected fields: {sorted(tr)}")
    [p] = tr["parametreler"]
    if (p["ad"], p["etiket"]) != ("yontem", QUESTION[0]) or list(tr["sonuclar"]) != p["degerler"]:
        raise ValueError("the Turkish parameter changed")
    results, labels = {}, {}
    for key, r in tr["sonuclar"].items():
        if set(r) != {"ozet", "satirlar", "plan"} or r["satirlar"]:
            raise ValueError(f"{key}: unexpected fields or rows")
        plan = _keys("wp_plan_key", r["plan"])
        label, method = scenarios.METHODS[METHODS[p["deger_etiketleri"][key], plan["method"]]]
        plan |= {"method": method, "condition": plan["condition"] and CONDITIONS[plan["condition"]],
                 "tours": [_keys("wp_plan_key", t) for t in plan["tours"]]}
        labels[_value(key)] = label
        results[_value(key)] = {"summary": _keys("measure", r["ozet"]), "rows": [], "plan": plan}
    return {"version": f"Turkish edition {tr['surum']}",
            "parameters": [{"name": "method", "label": QUESTION[1], "values": list(results), "value_labels": labels}],
            "notes": [_note(x) for x in tr["aciklama"]], "results": results}


def numbers(x) -> list:
    """Every number of a JSON value, in document order."""
    if isinstance(x, dict):
        return [n for v in x.values() for n in numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in numbers(v)]
    return [x] if isinstance(x, (int, float)) else []


def check(tr: dict, en: dict) -> None:
    """Relabelling changes no number: same values, same types, same order."""
    a, b = numbers(tr["sonuclar"]), numbers(en["results"])
    if [(type(x), x) for x in a] != [(type(x), x) for x in b]:
        raise ValueError("the English demo's numbers differ from the Turkish file's")


def build(tr_file: Path = TR_FILE) -> dict:
    tr = json.loads(Path(tr_file).read_text(encoding="utf-8"))
    en = translate(tr)
    check(tr, en)
    return en


if __name__ == "__main__":
    print(f"written: {scenarios.write(build(), TARGET)}")
