"""The site's Network Design demo: the Turkish full run's, in English.

    ..\\..\\.venv\\Scripts\\python site_demo.py

The English edition makes no full run of this case; its numbers are the Turkish full run's (CLAUDE.md, "Source of truth"). `turkish_run.py` puts that run's
outputs in this case's names, `report.read` reads them and `scenarios.build` writes the demo from them, as it would from a run of its own. The result is
then compared with the demo of the Turkish site (`site/src/data/senaryolar/ag-tasarimi.json` in the Turkish repository; `LUMODA_TR_SCENARIOS` overrides its
folder): the same choices in the same order, the same map, the same numbers on the cards, and in every sentence the same numbers.

Writes `site/src/data/scenarios/network-design.json`.
"""

import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import scenarios
import turkish_run

ROOT = Path(__file__).resolve().parents[2]
TR_FILE = Path(os.environ.get("LUMODA_TR_SCENARIOS")
               or ROOT.parent / "perakendeanalitigi" / "site" / "src" / "data" / "senaryolar") / "ag-tasarimi.json"
TARGET = ROOT / "site" / "src" / "data" / "scenarios" / "network-design.json"
NUMBER = re.compile(r"[−+]?\d(?:[\d.,]*\d)?")
# the way a store is served: by truck and by part load from Gebze, then from the second facility
SERVED = str.maketrans("kpKP-", "tpTP-")


def _number(tr: str) -> str:
    return tr.translate(str.maketrans(".,", ",."))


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
    return [Counter(_number(n) if turkish else n for n in NUMBER.findall(x))] if isinstance(x, str) else []


def check(tr: dict, en: dict) -> None:
    """The two demos: the same shape, the same map, the same numbers in the same places. The texts are compared by the numbers in them."""
    parts = (("parametreler", "parameters"), ("aciklama", "notes"), ("ag", "network"), ("sonuclar", "results"))
    if set(tr) != {"surum", *(a for a, _ in parts)}:
        raise ValueError(f"unexpected fields in the Turkish demo: {sorted(tr)}")
    for a, b in parts:
        if [(type(x), x) for x in numbers(tr[a])] != [(type(x), x) for x in numbers(en[b])]:
            raise ValueError(f"the numbers of `{b}` differ from the Turkish demo's")
        if text_numbers(tr[a], True) != text_numbers(en[b], False):
            raise ValueError(f"the numbers in the texts of `{b}` differ from the Turkish demo's")
    if [len(p["degerler"]) for p in tr["parametreler"]] != [len(p["values"]) for p in en["parameters"]] or len(tr["sonuclar"]) != len(en["results"]):
        raise ValueError("the choices differ from the Turkish demo's")
    for (key_tr, x), (key, y) in zip(tr["sonuclar"].items(), en["results"].items()):
        same_place = [p["degerler"].index(k) for p, k in zip(tr["parametreler"], key_tr.split("|"))] == [p["values"].index(k) for p, k in zip(en["parameters"], key.split("|"))]
        if not same_place or x["dagitim"].get("tesis") != y["assignment"].get("facility") or x["dagitim"]["magaza"].translate(SERVED) != y["assignment"]["stores"]:
            raise ValueError(f"{key}: the stores are not served as in the Turkish demo")


def build(case: Path = turkish_run.TR_CASE, tr_file: Path = TR_FILE) -> dict:
    tr = json.loads(tr_file.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as folder:
        en = scenarios.build(scenarios.read(turkish_run.convert(case / "cikti", Path(folder))), scenarios.nodes(), version=f"Turkish edition {tr['surum']}")
    check(tr, en)
    return en


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(f"written: {scenarios.write(build(), TARGET)}")
