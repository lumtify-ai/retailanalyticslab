"""The Turkish edition's full run, put in this case's names.

    ..\\..\\.venv\\Scripts\\python turkish_run.py     # writes output/turkish_run/analysis.json
    ..\\..\\.venv\\Scripts\\python report.py --run output/turkish_run

The English edition makes no full run of this case (seventy-five runs of the chain); its numbers are the Turkish full run's
(CLAUDE.md, "Source of truth"). This script reads that run's result (`cikti/analiz.json` of the Turkish case; `LUMODA_TR_DF_CASE`
overrides the case folder) and writes it again with English keys, arm names, subcategories and option ids. No number is touched.
`report.py` and `scenarios.py` then read it as they would read a run of their own.

The names come from the glossary: `library.tsv`, kinds `df_key`, `df_budget_key` and `df_value`, and the published names of
subcategories, model names, colours and ids. A name with no English stops the script.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from retail_lab_data import glossary

CASE = Path(__file__).resolve().parent
TR_CASE = Path(os.environ.get("LUMODA_TR_DF_CASE") or CASE.parents[2] / "perakendeanalitigi" / "vakalar" / "talep-tahmini")
TARGET = CASE / "output" / "turkish_run"
FILES = {"analiz.json": "analysis.json"}

_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {"df_key": {}, "df_budget_key": {}, "df_value": {}}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in _NAMES:
        _NAMES[_r["kind"]][_r["name_tr"]] = _r["name_en"]
#: The published columns whose values name things in a run: a subcategory, a model name, a colour.
_PUBLISHED = (("subcategory", "urun", "alt_kategori"), ("model_name", "urun", "model_adi"), ("colour", "urun", "renk"))
_OPTION = re.compile(r"MDL\d{4}-[A-Z]{3}")
_SEASON = re.compile(r"(AW|SS)\d{2}")
_MONTH = re.compile(r"\d{4}-\d{2}")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
#: The keys under which a text is a name of the run; a text anywhere else stops the script.
_NAMED = {"ad", "option_id", "T", "en_az", "en_cok", "yogun"}
BUDGET = "butce"                        # under this key `gercek` is the sales that happened, not the hidden demand


def value(tr: str) -> str:
    """A text of the run in English; `MissingEnglish` if the glossary has none."""
    if tr in _NAMES["df_value"]:
        return _NAMES["df_value"][tr]
    for domain, table, column in _PUBLISHED:
        if tr in _G.domains[domain]:
            return _G.value(table, column, tr)
    if _OPTION.fullmatch(tr):
        return _G.value("urun", "option_id", tr)
    if _SEASON.fullmatch(tr) or _DATE.fullmatch(tr):
        return tr
    if " / " in tr:                                                 # the example's name: model / colour / subcategory
        return " / ".join(value(x) for x in tr.split(" / "))
    raise glossary.MissingEnglish(f"demand forecast run: {tr!r}")


def key(tr: str, budget: bool = False) -> str:
    if budget and tr in _NAMES["df_budget_key"]:
        return _NAMES["df_budget_key"][tr]
    names = _NAMES["df_key"]
    if tr in names:
        return names[tr]
    if tr.isdigit() or _MONTH.fullmatch(tr):
        return tr
    for mark in ("|", "-"):                                         # a category and an arm, or two arms
        if mark in tr and all(x in names or mark == "|" for x in tr.split(mark)):
            return mark.join(key(x) for x in tr.split(mark))
    return value(tr)


def translate(x, under: str | None = None, budget: bool = False):
    """A JSON value of the Turkish run in English names; numbers stay as they are."""
    if isinstance(x, dict):
        out = {key(k, budget): translate(v, k, budget or k == BUDGET) for k, v in x.items()}
        if len(out) != len(x):
            raise ValueError(f"two keys became one: {sorted(x)}")
        return out
    if isinstance(x, list):
        return [translate(v, under, budget) for v in x]
    if isinstance(x, str):
        if under not in _NAMED and not (under in _NAMES["df_key"] and _G.domains["subcategory"].get(x)):
            raise glossary.MissingEnglish(f"demand forecast run: text {x!r} under {under!r}")
        return value(x)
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
        print(f"Missing: no Turkish run at {source} (LUMODA_TR_DF_CASE)", file=sys.stderr)
        return 1
    print(f"written: {convert(source, TARGET)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
