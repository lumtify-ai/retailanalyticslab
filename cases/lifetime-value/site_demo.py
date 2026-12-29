"""The site's Lifetime value demo: the Turkish full run's, in English.

    ..\\..\\.venv\\Scripts\\python site_demo.py

The English edition makes no full run of this case; its numbers are the Turkish full run's (CLAUDE.md, "Source of truth").
`turkish_run.py` puts that run's result in this case's names, `report.read` reads it and `scenarios.build` writes the demo from it, as
it would from a run of its own. The result is then compared with the demo of the Turkish site
(`site/src/data/senaryolar/yasam-boyu-deger.json` in the Turkish repository; `LUMODA_TR_SCENARIOS` overrides its folder): the
same choices in the same order with the same one selected at the start, the same numbers on the cards, the same basket named in
every verdict, and in every sentence the same numbers. A difference stops the script before anything is written.

Writes `site/src/data/scenarios/lifetime-value.json`.
"""

import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import report
import scenarios
import turkish_run

ROOT = Path(__file__).resolve().parents[2]
TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS")
               or ROOT.parent / "perakendeanalitigi" / "site" / "src" / "data" / "senaryolar") / "yasam-boyu-deger.json"
NUMBER = re.compile(r"\d(?:[\d.,]*\d)?")


def text_numbers(text: str, turkish: bool) -> Counter:
    """The numbers of a sentence in comparison form (`50.000` in Turkish and `50,000` in English are the same number)."""
    return Counter((n.translate(str.maketrans(".,", ",.")) if turkish else n).replace(",", "") for n in NUMBER.findall(text))


def check(tr: dict, en: dict) -> None:
    """The two demos: the same choices in the same places, the same card for every combination, the same numbers in the texts."""
    if set(tr) != {"surum", "parametreler", "sonuclar"}:
        raise ValueError(f"unexpected fields in the Turkish demo: {sorted(tr)}")
    for p, q in zip(tr["parametreler"], en["parameters"], strict=True):
        values = [turkish_run.key(x) for x in p["degerler"]]
        if (turkish_run.key(p["ad"]) != q["name"] or values != q["values"] or turkish_run.key(p["baslangic"]) != q["start"]
                or set(q["value_labels"]) != set(values)):
            raise ValueError(f"the choices of `{q['name']}` differ from the Turkish demo's")
        for x in p["degerler"]:
            if text_numbers(p["deger_etiketleri"][x], True) != text_numbers(q["value_labels"][turkish_run.key(x)], False):
                raise ValueError(f"{x}: the label's numbers differ from the Turkish demo's")
    if [turkish_run.key(k) for k in tr["sonuclar"]] != list(en["results"]):
        raise ValueError("the combinations differ from the Turkish demo's")
    labels = {p["ad"]: p["deger_etiketleri"] for p in tr["parametreler"]}
    for k, x in tr["sonuclar"].items():
        y = en["results"][turkish_run.key(k)]
        card = [(turkish_run.key(a), type(n), n) for a, n in x["ozet"].items()]
        if card != [(a, type(n), n) for a, n in y["summary"].items()] or x["satirlar"] != y["rows"]:
            raise ValueError(f"{k}: the card differs from the Turkish demo's")
        if set(x["hukum"]) != {"soz", "ad", "not"} or set(y["verdict"]) != {"word", "name", "note"}:
            raise ValueError(f"{k}: unexpected fields in the verdict")
        basket, channel, status = k.split("|")
        b, c, s = turkish_run.key(k).split("|")
        if (x["hukum"]["soz"].lower() != labels["sepet"][basket].lower() or y["verdict"]["word"].lower() != scenarios.BASKET[b].lower()
                or x["hukum"]["ad"] != f"{labels['kanal'][channel]}, {labels['durum'][status]}"
                or y["verdict"]["name"] != f"{scenarios.CHANNELS[c]}, {scenarios.STATUSES[s]}"):
            raise ValueError(f"{k}: the verdict names another basket, channel or state than the Turkish demo's")
        for a in x["hukum"]:
            if text_numbers(x["hukum"][a], True) != text_numbers(y["verdict"][turkish_run.key(a)], False):
                raise ValueError(f"{k}: the numbers in the verdict's `{a}` differ from the Turkish demo's")


def build(case: Path = turkish_run.TR_CASE, tr_file: Path = TR_FILE) -> dict:
    tr = json.loads(tr_file.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        en = scenarios.build(report.read(turkish_run.convert(case / "cikti", Path(folder))), version=f"Turkish edition {tr['surum']}")
    check(tr, en)
    return en


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(f"written: {scenarios.write(build())}")
