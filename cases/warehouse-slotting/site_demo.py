"""The site's Warehouse Slotting demo: the Turkish full run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demo.py

The English edition makes no full run of this case; its numbers are the Turkish full run's (CLAUDE.md, "Source of truth"). So the demo the site draws is the
Turkish site's `site/src/data/senaryolar/depo-yerlesimi.json` (in the Turkish repository; `LUMODA_TR_SCENARIOS` overrides its folder), with every name in
English and every number untouched. The names come from the glossary (`library.tsv`, kinds `measure`, `wp_value`, `ws_value`, `wp_plan_key`, `ws_plan_key`);
the sentences are the ones `scenarios.py` writes, each matched with the Turkish sentence it stands for, so a Turkish text that changed stops the script.

`check` compares every number of the two files, in order, on every write. Writes `site/src/data/scenarios/warehouse-slotting.json`.
"""

import json
import os
import re
from pathlib import Path

import scenarios
from retail_lab_data import glossary

ROOT = Path(__file__).resolve().parents[2]
TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS")
               or ROOT.parent / "perakendeanalitigi" / "site" / "src" / "data" / "senaryolar") / "depo-yerlesimi.json"
TARGET = ROOT / "site" / "src" / "data" / "scenarios" / "warehouse-slotting.json"

# What the Turkish file must say, in the order of `scenarios.METHODS` and `scenarios.SLOTTINGS`: key, button, description
PARAMETERS = (("yontem", "Siparişler nasıl toplanıyor?"), ("yerlesim", "Ürünler nerede duruyor?"))
METHODS = (
    ("tek-tek", "Tek tek", "Her sipariş için bir toplayıcı yola çıkar, malı raftaki yerinden, yani gözünden alır ve sevk alanına döner."),
    ("dolu-araba", "Dolu araba", "Bir arabaya geliş sırasıyla yirmiye kadar sipariş konur; toplayıcı hepsini tek turda, malı raftaki yerinden, yani gözünden alarak toplar."),
)
SLOTTINGS = (
    ("lumoda", "Lumoda", "Lumoda ürünleri sezon başında kategori ve ürün kodu sırasıyla dizer, ne kadar istendiklerine bakmaz."),
    ("yakin", "Yakın", "Çok istenmesi beklenen ürün sevk alanına yakın göze konur; gözün hangi katta olduğuna bakılmaz."),
    ("yakin-alcak", "Yakın ve alçak", "Çok istenmesi beklenen ürün için gözün hem sevk alanına yakınlığı hem alçaklığı tartılır."),
)
LONGER_WALK = re.compile(r" Bu saatte yakın yerleşimden daha çok yürünüyor \((\S+) metre; orada (\S+)\) ama toplama daha kısa sürüyor \((\S+) dakika; orada (\S+)\): "
                         r"alçaktaki malı bulmak daha az zaman alıyor\.")
CONDITIONS = {
    "Bu yerleşim dizinin koşulunu tuttu: aynı günler beş kez, her seferinde biraz farklı koşullarla ölçüldü ve hiçbirinde Lumoda'nın yerleşiminden daha çok iş "
    "geciktirmedi.": scenarios.CONDITION_HELD,
    "Bu yerleşim dizinin koşulunu tutmadı: aynı günler beş kez, her seferinde biraz farklı koşullarla ölçüldü ve hiçbirinde Lumoda'nın yerleşiminden daha çok iş "
    "geciktirmemesi gerekiyordu.": scenarios.CONDITION_FAILED,
}
WEEKDAYS = dict(zip(("pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar"), scenarios.report.DAYS))
NUMBER_WORDS = {"bir": "one", "iki": "two", "üç": "three", "dört": "four"}
NOTES = (
    (re.compile(r"Bir (\w+) günü öğleden sonra, saat (\d\d):00 ile \d\d:00 arasında toplanmaya hazır olan online siparişler\. Bu tek bir saatin örneğidir ve yalnız toplamayı "
                r"gösterir; ürünleri yeni gözlerine taşımanın süresi burada yok\. Buradaki farkı dizinin ölçtüğü kazanç diye okumayın\.")),
    (re.compile(r"Bir toplama yönteminin içinde üç yerleşim aynı siparişleri toplar; bu yüzden yerleşimleri aynı yöntemin içinde karşılaştırın\. İki yöntemin siparişleri ise "
                r"aynı değildir: dolu arabada sipariş, arabası kapanınca toplanmaya hazır olur\.")),
    (re.compile(r"Dört küçük plan, rafın dört katını ayrı ayrı gösterir; sevk alanı altta, küçük karededir\. Çizgi, gözdeki ürün önceki (\w+) haftada ne kadar çok istendiyse o "
                r"kadar kalın ve belirgindir\. Mağazalara giden mal da sayılır\. Satır, bir siparişteki tek bir üründür\. Yerleşim sezon başında o güne kadar bilinenlerle kurulur, "
                r"çizgiler ise önceki \1 haftayı gösterir; sonradan daha çok ya da daha az istenen bir ürün bu yüzden beklenmedik bir yerde görünebilir\.")),
)

_NAMES: dict[str, dict[str, str]] = {}
for _r in glossary.load().rows("library.tsv"):
    if _r["kind"] in ("measure", "wp_value", "ws_value", "wp_plan_key", "ws_plan_key"):
        _NAMES.setdefault(_r["kind"].removeprefix("wp_").removeprefix("ws_"), {})[_r["name_tr"]] = _r["name_en"]


def _keys(kind: str, d: dict) -> dict:
    """The dict with its keys in English; a key with no English is a `KeyError`."""
    return {_NAMES[kind][k]: v for k, v in d.items()}


def _value(tr: str) -> str:
    return _NAMES["value"][tr].replace("_", "-")


def _notes(tr: list[str]) -> list[str]:
    m = [pattern.fullmatch(x) for pattern, x in zip(NOTES, tr, strict=True)]
    if not all(m):
        raise KeyError(f"no English for the Turkish note {m.index(None) + 1}")
    return scenarios.notes(WEEKDAYS[m[0][1]], int(m[0][2]), NUMBER_WORDS[m[2][1]])


def _number(tr: str) -> str:
    return tr.translate(str.maketrans(".,", ",."))


def _description(tr: str, i: int, j: int) -> str:
    """The Turkish description of method `i` and slotting `j` in English."""
    start = f"{METHODS[i][2]} {SLOTTINGS[j][2]}"
    if not tr.startswith(start):
        raise KeyError(f"no English for the Turkish description: {tr!r}")
    en = f"{list(scenarios.METHODS.values())[i][2]} {list(scenarios.SLOTTINGS.values())[j][2]}"
    if not (rest := tr[len(start):]):
        return en
    if not (m := LONGER_WALK.fullmatch(rest)):
        raise KeyError(f"no English for the Turkish description: {rest!r}")
    return en + scenarios.LONGER_WALK.format(*map(_number, m.groups()))


def translate(tr: dict) -> dict:
    """The Turkish demo file in English (module note)."""
    if set(tr) != {"surum", "parametreler", "aciklama", "sonuclar"}:
        raise ValueError(f"unexpected fields: {sorted(tr)}")
    expected = [{"ad": name, "etiket": question, "degerler": [k for k, *_ in x], "deger_etiketleri": {k: label for k, label, _ in x}}
                for (name, question), x in zip(PARAMETERS, (METHODS, SLOTTINGS))]
    if tr["parametreler"] != expected:
        raise ValueError("the Turkish parameters changed")
    pairs = {f"{m[0]}|{y[0]}": (i, j) for i, m in enumerate(METHODS) for j, y in enumerate(SLOTTINGS)}
    if list(tr["sonuclar"]) != list(pairs):
        raise ValueError("the Turkish results changed")
    results = {}
    for key, r in tr["sonuclar"].items():
        if set(r) != {"ozet", "satirlar", "plan"} or r["satirlar"]:
            raise ValueError(f"{key}: unexpected fields or rows")
        plan = _keys("plan_key", r["plan"])
        plan |= {"method": _description(plan["method"], *pairs[key]), "condition": plan["condition"] and CONDITIONS[plan["condition"]],
                 "tours": [_keys("plan_key", t) for t in plan["tours"]], "levels": [_keys("plan_key", x) for x in plan["levels"]],
                 "shading": _keys("plan_key", plan["shading"])}
        results["|".join(map(_value, key.split("|")))] = {"summary": _keys("measure", r["ozet"]), "rows": [], "plan": plan}
    return {"version": f"Turkish edition {tr['surum']}", "parameters": scenarios.parameters(), "notes": _notes(tr["aciklama"]), "results": results}


def numbers(x) -> list:
    """Every number of a JSON value, in document order; the shading classes, a string of digits, are one."""
    if isinstance(x, dict):
        return [n for v in x.values() for n in numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in numbers(v)]
    return [x] if isinstance(x, (int, float)) or (isinstance(x, str) and x.isdigit()) else []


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
