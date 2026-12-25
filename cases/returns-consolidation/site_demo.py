"""The site's Returns Consolidation demo: the Turkish full run's file, translated.

    ..\\..\\.venv\\Scripts\\python site_demo.py

The English edition makes no full run of this case; its numbers are the Turkish full run's (CLAUDE.md, "Source of truth"). So the demo the site draws is the
Turkish site's `site/src/data/senaryolar/iade-kolileme.json` (in the Turkish repository; `LUMODA_TR_SCENARIOS` overrides its folder), with every name in
English and every number untouched. The names come from the glossary (`library.tsv`, kinds `measure`, `rc_value`, `rc_verdict_key`, `wp_plan_key`,
`rc_plan_key`); the sentences are the ones `scenarios.py` writes, each matched with the Turkish sentence it stands for, so a Turkish text that changed stops
the script.

`check` compares every number of the two files, in order, on every write; the numbers inside the sentences are compared sentence by sentence. Writes
`site/src/data/scenarios/returns-consolidation.json`.
"""

import json
import os
import re
from collections import Counter
from pathlib import Path

import scenarios
from retail_lab_data import glossary

ROOT = Path(__file__).resolve().parents[2]
TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS")
               or ROOT.parent / "perakendeanalitigi" / "site" / "src" / "data" / "senaryolar") / "iade-kolileme.json"
TARGET = ROOT / "site" / "src" / "data" / "scenarios" / "returns-consolidation.json"

NUMBER = r"[−+]?\d(?:[\d.,×:]*\d)?"


def _pattern(text: str) -> re.Pattern:
    """A Turkish sentence whose numbers stand as `{name}`; the same name twice is the same number."""
    seen, out = set(), []
    for i, part in enumerate(re.split(r"\{(\w+)\}", text)):
        if i % 2 == 0:
            out.append(re.escape(part))
        elif part in seen:
            out.append(f"(?P={part})")
        else:
            seen.add(part)
            out.append(f"(?P<{part}>{NUMBER})")
    return re.compile("".join(out))


# What the Turkish file must say
SECONDS = {"degerler": [0, 5, 10, 15], "deger_etiketleri": {"0": "0 sn", "5": "5 sn", "10": "10 sn", "15": "15 sn"}}
PARAMETERS = [
    {"ad": "ayirma", "etiket": "Masada ayırmanın ek süresi, ürün başına (tek açık koliye koymaya göre)", **SECONDS, "baslangic": 10},
    {"ad": "arama", "etiket": "Rafta aramanın ek süresi, ürün başına (tek açık kolide bulmaya göre)", **SECONDS, "baslangic": 10},
    {"ad": "koli", "etiket": "Koli", "degerler": ["orta", "buyuk"], "deger_etiketleri": {"orta": "Orta", "buyuk": "Büyük"}, "baslangic": "orta"},
]
# arm of `scenarios.ARRANGEMENTS` → the arrangement in words
METHODS = {
    "R2": _pattern("Ayırmadan taşımak: ürünler geliş sırasıyla tek açık koliye girer. Araba dolu kolileri masadan doğrudan raflara götürür ve teker teker boşaltır."),
    "R3": _pattern("Rafta aramak: ürünler yine geliş sırasıyla tek açık koliye girer. Arabada ise bütün koliler açıktır; her rafta o rafın ürünleri hepsinde aranır, araba depoyu bir kez dolaşır."),
    "R4": _pattern("Masada ayırmak: depo {K} bölgeye bölünür ve her ürün kendi bölgesinin açık kolisine girer. Araba kolileri teker teker boşaltır; bir kolinin ürünleri birbirine yakın raflardadır."),
}
NAMES = {"ayırmadan taşımak": "R2", "rafta aramak": "R3", "masada ayırmak": "R4"}
SHOWN = {"ayırmadan taşımayı": "R2", "rafta aramayı": "R3", "masada ayırmayı": "R4"}  # the same names as objects
CONDITION = _pattern("Örnek partinin ilk arabası: {cartons} koli, {units} ürün, {metres} metre, {minutes} dakika yürüyüş. Partinin bütün ürünleri için {carts} araba, {batch_metres} metre, "
                     "{batch_minutes} dakika yürüyüş.")
TITLE = "Depo planında bir arabanın turu: {cartons} koli, {units} ürün, {metres} metre. Noktalar ürünlerin bırakıldığı raflar. "
TITLES = {True: _pattern(TITLE + "Geniş soluk çizgiler kolilerin yürüyüşü, ince keskin çizgi ilk boşaltılan kolininki."),
          False: _pattern(TITLE + "Koliler birlikte boşaltılıyor; çizgi arabanın tek yürüyüşü.")}
LARGE = " Büyük kolide bir ürünü bulmanın uzaması bu saatlere katılmadı."
TIE = re.compile(rf"Aralarında ({NUMBER}) saat var; bu, toplamın yüzde ({NUMBER})'sinden az\. Plan, saati az olan (.+?) gösterir\.(.*)")
BEHIND = re.compile(rf"İkinci sıradaki (.+?) ({NUMBER}) saat geride\.(.*)")
LARGE_WINS = _pattern(" İki ek süre de {sec} saniyeyken Büyük koliyle ayırmadan taşımak, Orta kolideki üç düzenden de az sürer: {large_hours} saat. Görmek için Büyük'ü seçin.")
NOTES = tuple(map(_pattern, (
    "Ek süre, işin tek açık koliyle yapılışına göre fazlasıdır. Masada ayıran kişi ürünü açık kolilerden doğru olanına koyar; soru, bunun tek açık koliye koymaktan kaç saniye uzun sürdüğüdür. "
    "Rafta arayan kişinin önünde arabanın bütün kolileri açıktır; soru, ürünü bulmanın tek açık kolide bulmaktan kaç saniye uzun sürdüğüdür. İkisi de ölçüm değil, varsayımdır. Kendi deponuzda "
    "ölçüp en yakın değeri seçin.",
    "Orta koli {medium} santimetre, dış hacmi {medium_litres} litre; Büyük koli {large} santimetre, dış hacmi {large_litres} litre. Ürünler ayrılmadan doldurulduğunda kapanan kolinin ortanca "
    "ağırlığı Orta'da {medium_kg}, Büyük'te {large_kg} kilogramdır.",
    "Kartlar tek bir arabanın değil, dizinin ölçtüğü bütün dönemin saatleridir: yayımlanan veride {days} gün, {returns} iade. Saate ayıklama, koliyi kapama, yürüyüş ve seçtiğiniz ek süreler "
    "girer. İki fark kartında eksi, daha az saat demektir. Lumoda'nın bugünkü düzeni {lumoda} saat sürüyor: Orta koliler tek tek rezerve, yani yedek malın durduğu yere, oradan da raflara taşınır. "
    "Dolu araba, aynı kolileri arabayla taşımaktır: {cart} saat. İki fark kartı da her zaman Orta kolili düzenlere göredir. Büyük'ü seçtiğinizde farkın bir bölümü kolinin kendisinden gelir: dolu "
    "arabada Orta yerine Büyük koli kullanmak, tek başına {large_gap} saat fark eder (büyük kolide ürünü bulmanın uzaması sayılmadan). İlk iki düzenin arası toplamın yüzde {share}'sinden azsa "
    "kazanan yoktur, berabere yazar.",
    "Büyük koliye daha çok ürün girer, bu yüzden aranan ürünü kolinin içinde bulmak uzayabilir. Bu uzama saatlerde sayılmaz. Ayırmadan taşırken büyük kolinin Orta koliye üstünlüğü, bir ürünü "
    "bulmak {find_unsorted} saniye uzarsa biter. Ek {sec} saniyeyle masada ayıran Orta koliye üstünlüğü ise {find_sorted} saniye uzarsa biter.",
    "Plan, depoya üstten bakıştır: {aisles} koridor ve aralarındaki raflar. İade masası sağ alttaki karedir; araba oradan çıkar, oraya döner. Her nokta bir ürünün bırakıldığı raf. Geniş soluk "
    "çizgilerin her biri bir kolinin yürüyüşüdür; aynı yerden ne kadar çok koli geçerse çizgi o kadar belirginleşir. İnce keskin çizgi ilk boşaltılan kolinindir. Rafta aramada koliler birlikte "
    "boşaltıldığından tek yürüyüş vardır. Sağdaki kesikli çerçeve rezervin başladığı yerdir.",
    "Örnek parti, saat {time} kargosuyla gelen {units} iadedir. Düzenlerin sonucu karşılaştırılmadan seçildi: ayırmadan taşınan ilk arabasının yolu, ilk arabası dolu olan partilerin ortancasına "
    "en yakın olan parti. İlk araba her düzende başka ürünler taşır; düzenleri karşılaştırırken partinin bütün arabalarına bakın. Dakikalar yalnız yürüyüştür, ek süreler içinde değildir.",
)))

_NAMES: dict[str, dict[str, str]] = {}
for _r in glossary.load().rows("library.tsv"):
    if _r["kind"] in ("measure", "rc_value", "wp_plan_key", "rc_plan_key"):
        _NAMES.setdefault(_r["kind"].removeprefix("wp_").removeprefix("rc_"), {})[_r["name_tr"]] = _r["name_en"]


def _keys(kind: str, d: dict) -> dict:
    """The dict with its keys in English; a key with no English is a `KeyError`."""
    return {_NAMES[kind][k]: v for k, v in d.items()}


def _number(tr: str) -> str:
    return tr.translate(str.maketrans(".,", ",."))


def _numbers_of(pattern: re.Pattern, text: str) -> dict[str, str]:
    """The numbers of a Turkish sentence in English format; `KeyError` if it is not the sentence we know."""
    if not (m := pattern.fullmatch(text)):
        raise KeyError(f"no English for the Turkish text: {text!r}")
    return {k: _number(v) for k, v in m.groupdict().items()}


def _notes(tr: list[str]) -> list[str]:
    if len(tr) != len(NOTES):
        raise KeyError(f"{len(tr)} Turkish notes, {len(NOTES)} known")
    n, tr = {"large_hours": None}, list(tr)
    if m := re.search(r" İki ek süre de .*", tr[3]):
        tr[3], n = tr[3][:m.start()], n | _numbers_of(LARGE_WINS, m[0])
    for pattern, text in zip(NOTES, tr):
        found = _numbers_of(pattern, text)
        if any(n.get(k, v) != v for k, v in found.items()):
            raise KeyError(f"the Turkish notes contradict each other: {text!r}")
        n |= found
    return scenarios.notes(**n)


def _verdict(tr: dict, carton: str) -> dict:
    if set(tr) != {"soz", "ad", "not"}:
        raise ValueError(f"unexpected fields in the verdict: {sorted(tr)}")
    if tr["soz"] == "Berabere" and (m := TIE.fullmatch(tr["not"])):
        first, second = (NAMES[x] for x in tr["ad"].split(" ile "))
        lead, share, shown, rest = m.groups()
        if SHOWN[shown] != first:
            raise KeyError(f"the plan of the tie is not the first one's: {tr!r}")
    elif tr["soz"] == "En az saatli düzen" and (m := BEHIND.fullmatch(tr["not"])):
        first, (second, lead, rest), share = NAMES[tr["ad"]], m.groups(), None
        second = NAMES[second]
    else:
        raise KeyError(f"no English for the Turkish verdict: {tr!r}")
    if rest != (LARGE if carton == "buyuk" else ""):
        raise KeyError(f"no English for the Turkish verdict: {rest!r}")
    return scenarios.verdict_text(first, second, _number(lead), share, carton == "buyuk")


def _plan(tr: dict) -> dict:
    plan = _keys("plan_key", tr)
    [method] = [scenarios.ARRANGEMENTS[arm][2].format(**_numbers_of(p, plan["method"])) for arm, p in METHODS.items() if p.fullmatch(plan["method"])] or [None]
    if method is None:
        raise KeyError(f"no English for the Turkish description: {plan['method']!r}")
    if plan["desk"]["ad"] != "İade masası":
        raise KeyError(f"no English for the desk: {plan['desk']!r}")
    separate = len(plan["tours"]) > 1
    return plan | {"method": method, "condition": scenarios.condition(**_numbers_of(CONDITION, plan["condition"])),
                   "title": scenarios.title(**_numbers_of(TITLES[separate], plan["title"]), separate=separate),
                   "desk": _keys("plan_key", plan["desk"]) | {"name": "Returns desk"}, "tours": [_keys("plan_key", t) for t in plan["tours"]]}


def translate(tr: dict) -> dict:
    """The Turkish demo file in English (module note)."""
    if set(tr) != {"surum", "parametreler", "aciklama", "sonuclar"}:
        raise ValueError(f"unexpected fields: {sorted(tr)}")
    if tr["parametreler"] != PARAMETERS:
        raise ValueError("the Turkish parameters changed")
    if list(tr["sonuclar"]) != [f"{a}|{r}|{k}" for a in SECONDS["degerler"] for r in SECONDS["degerler"] for k in ("orta", "buyuk")]:
        raise ValueError("the Turkish results changed")
    results = {}
    for key, r in tr["sonuclar"].items():
        if set(r) != {"ozet", "satirlar", "hukum", "plan"} or r["satirlar"]:
            raise ValueError(f"{key}: unexpected fields or rows")
        a, b, carton = key.split("|")
        results[f"{a}|{b}|{_NAMES['value'][carton]}"] = {"summary": _keys("measure", r["ozet"]), "rows": [], "verdict": _verdict(r["hukum"], carton), "plan": _plan(r["plan"])}
    return {"version": f"Turkish edition {tr['surum']}", "parameters": scenarios.parameters(), "notes": _notes(tr["aciklama"]), "results": results}


def numbers(x) -> list:
    """Every number of a JSON value, in document order."""
    if isinstance(x, dict):
        return [n for v in x.values() for n in numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in numbers(v)]
    return [x] if isinstance(x, (int, float)) else []


def text_numbers(x, turkish: bool) -> list[Counter]:
    """The numbers inside every text of a JSON value, text by text."""
    if isinstance(x, (dict, list)):
        return [n for v in (x.values() if isinstance(x, dict) else x) for n in text_numbers(v, turkish)]
    return [Counter(_number(n) if turkish else n for n in re.findall(NUMBER, x))] if isinstance(x, str) else []


def check(tr: dict, en: dict) -> None:
    """Relabelling changes no number: same values, same types, same order; in the texts the same numbers."""
    a, b = numbers(tr["sonuclar"]), numbers(en["results"])
    if [(type(x), x) for x in a] != [(type(x), x) for x in b]:
        raise ValueError("the English demo's numbers differ from the Turkish file's")
    for x, y in ((tr["sonuclar"], en["results"]), (tr["aciklama"], en["notes"])):
        if text_numbers(x, True) != text_numbers(y, False):
            raise ValueError("the numbers in the English demo's texts differ from the Turkish file's")


def build(tr_file: Path = TR_FILE) -> dict:
    tr = json.loads(Path(tr_file).read_text(encoding="utf-8"))
    en = translate(tr)
    check(tr, en)
    return en


if __name__ == "__main__":
    print(f"written: {scenarios.write(build(), TARGET)}")
