"""The Turkish edition's full run, put in this case's names.

    ..\\..\\.venv\\Scripts\\python turkish_run.py     # writes output/turkish_run/analysis.json
    ..\\..\\.venv\\Scripts\\python report.py --run output/turkish_run

The English edition makes no full run of this case (the referee alone reruns the CRM generator); its numbers are the Turkish full
run's (CLAUDE.md, "Source of truth"). This script reads that run's result (`cikti/analiz.json` of the Turkish case;
`LUMODA_TR_CC_CASE` overrides the case folder) and writes it again with English keys, list names, group names, store ids and city
names. No number is touched. `report.py` and `scenarios.py` then read it as they would read a run of their own.

The names come from the glossary: `library.tsv`, kinds `cc_key` and `cc_value`, and the city and store codes. A name with no English
stops the script.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from retail_lab_data import glossary

CASE = Path(__file__).resolve().parent
TR_CASE = Path(os.environ.get("LUMODA_TR_CC_CASE") or CASE.parents[2] / "perakendeanalitigi" / "vakalar" / "musteri-terk")
TARGET = CASE / "output" / "turkish_run"
FILES = {"analiz.json": "analysis.json"}

_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {"cc_key": {}, "cc_value": {}}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in _NAMES:
        _NAMES[_r["kind"]][_r["name_tr"]] = _r["name_en"]
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
#: The keys under which a text is a name of the run (a group of a closure, a city); anywhere else a text is a date.
_NAMED = {"grup", "sehir"}


def value(tr: str) -> str:
    """A text of the run in English; `MissingEnglish` if the glossary has none."""
    if tr in _NAMES["cc_value"]:
        return _NAMES["cc_value"][tr]
    if re.fullmatch(r"M\d{3}", tr):
        return _G.id("store_id", tr)
    if tr in _G.domains["city"]:
        return _G.domains["city"][tr]
    if "|" in tr:                                                   # a demo combination: list and size
        return "|".join(key(x) for x in tr.split("|"))
    raise glossary.MissingEnglish(f"customer churn run: {tr!r}")


def key(tr: str) -> str:
    names = _NAMES["cc_key"]
    if tr in names:
        return names[tr]
    if tr.isdigit() or tr in ("True", "False"):
        return tr
    if ", " in tr:                                                  # two lists, or the things held fixed
        return ", ".join(key(x) for x in tr.split(", "))
    return value(tr)


def translate(x, under: str | None = None):
    """A JSON value of the Turkish run in English names; numbers and dates stay as they are."""
    if isinstance(x, dict):
        out = {key(k): translate(v, k) for k, v in x.items()}
        if len(out) != len(x):
            raise ValueError(f"two keys became one: {sorted(x)}")
        return out
    if isinstance(x, list):
        return [translate(v, under) for v in x]
    if isinstance(x, str):
        if under in _NAMED:
            return value(x)
        if not _DATE.fullmatch(x):
            raise glossary.MissingEnglish(f"customer churn run: text {x!r} under {under!r}")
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
        print(f"Missing: no Turkish run at {source} (LUMODA_TR_CC_CASE)", file=sys.stderr)
        return 1
    print(f"written: {convert(source, TARGET)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
