"""The Turkish edition's full run, put in this case's names.

    ..\\..\\.venv\\Scripts\\python turkish_run.py     # writes output/turkish_run/analysis.json
    ..\\..\\.venv\\Scripts\\python report.py --run output/turkish_run

The English edition makes no full run of this case (ninety runs of the chain); its numbers are the Turkish full run's (CLAUDE.md,
"Source of truth"). This script reads that run's result (`cikti/analiz.json` of the Turkish case; `LUMODA_TR_SUP_CASE` overrides the
case folder) and writes it again with English keys, arm names, supplier names, origins and subcategories. No number is touched.
`report.py` and `scenarios.py` then read it as they would read a run of their own.

The names come from the glossary: `library.tsv`, kinds `sup_key` and `sup_value`, and the published names of suppliers, origins,
subcategories and ids. A name with no English stops the script.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from retail_lab_data import glossary

CASE = Path(__file__).resolve().parent
TR_CASE = Path(os.environ.get("LUMODA_TR_SUP_CASE") or CASE.parents[2] / "perakendeanalitigi" / "vakalar" / "tedarikci-performans")
TARGET = CASE / "output" / "turkish_run"
FILES = {"analiz.json": "analysis.json"}

_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {"sup_key": {}, "sup_value": {}}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in _NAMES:
        _NAMES[_r["kind"]][_r["name_tr"]] = _r["name_en"]
#: The published columns whose values name things in a run: an origin, a subcategory, a supplier.
_PUBLISHED = (("origin", "tedarikci", "mense"), ("subcategory", "urun", "alt_kategori"))
_SUPPLIERS = {r["name_tr"] for r in _G.rows("names.tsv") if r["kind"] == "supplier"}
_IDS = ((re.compile(r"T\d{2}"), "tedarikci", "tedarikci_id"), (re.compile(r"MDL\d{4}"), "urun", "model_kodu"))
_SEASON = re.compile(r"(AW|SS)\d{2}")
#: The keys under which a text is a name of the run; a text anywhere else stops the script.
_NAMED = {"ad", "mense", "tedarikci_id", "eski", "yeni", "alt", "ana_kategori", "kol", "model", "kopru", "tek_tedarikcili", "sezon"}


def value(tr: str) -> str:
    """A text of the run in English; `MissingEnglish` if the glossary has none."""
    if tr in _NAMES["sup_value"]:
        return _NAMES["sup_value"][tr]
    for domain, table, column in _PUBLISHED:
        if tr in _G.domains[domain]:
            return _G.value(table, column, tr)
    if tr in _SUPPLIERS:
        return _G.value("tedarikci", "ad", tr)
    for pattern, table, column in _IDS:
        if pattern.fullmatch(tr):
            return _G.value(table, column, tr)
    if _SEASON.fullmatch(tr):
        return tr
    raise glossary.MissingEnglish(f"supplier performance run: {tr!r}")


def key(tr: str) -> str:
    names = _NAMES["sup_key"]
    if tr in names:
        return names[tr]
    if tr.isdigit():
        return tr
    for mark in ("|", ">"):                                         # two arms, a category and an arm, or origin to origin
        if mark in tr:
            return mark.join(key(x) for x in tr.split(mark))
    return value(tr)


def translate(x, under: str | None = None):
    """A JSON value of the Turkish run in English names; numbers stay as they are."""
    if isinstance(x, dict):
        out = {key(k): translate(v, k) for k, v in x.items()}
        if len(out) != len(x):
            raise ValueError(f"two keys became one: {sorted(x)}")
        return out
    if isinstance(x, list):
        return [translate(v, under) for v in x]
    if isinstance(x, str):
        if under not in _NAMED:
            raise glossary.MissingEnglish(f"supplier performance run: text {x!r} under {under!r}")
        return key(x) if under == "kol" else value(x)
    return x


def convert(source: Path, target: Path) -> Path:
    """The file `report.py` reads, from the Turkish run's folder `source` to `target`; returns `target`."""
    target.mkdir(parents=True, exist_ok=True)
    for tr, en in FILES.items():
        x = translate(json.loads((source / tr).read_text(encoding="utf-8")))
        (target / en).write_text(json.dumps(x, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return target


def main() -> int:
    source = TR_CASE / "cikti"
    if not all((source / f).exists() for f in FILES):
        print(f"Missing: no Turkish run at {source} (LUMODA_TR_SUP_CASE)", file=sys.stderr)
        return 1
    print(f"written: {convert(source, TARGET)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
