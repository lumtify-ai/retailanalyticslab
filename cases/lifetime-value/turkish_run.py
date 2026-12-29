"""The Turkish edition's full run, put in this case's names.

    ..\\..\\.venv\\Scripts\\python turkish_run.py     # writes output/turkish_run/analysis.json
    ..\\..\\.venv\\Scripts\\python report.py --run output/turkish_run

The English edition makes no full run of this case (it needs the hidden record of a full CRM simulation); its numbers are the Turkish
full run's (CLAUDE.md, "Source of truth"). This script reads that run's result (`cikti/analiz.json` of the Turkish case) and writes it
again with English keys and English names of arms, cells, archetypes and states. No number is touched. `report.py` and `scenarios.py`
then read it as they would read a run of their own.

The Turkish case folder is `LUMODA_TR_LTV_CASE`. Its default is `../perakendeanalitigi/vakalar/ltv` next to this repo; where that
checkout holds no run, the Turkish worktree the run was made in (`../pa-ltv`) is taken instead.

The names come from the glossary: `library.tsv`, kind `ltv_key`. A name with no English stops the script.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from retail_lab_data import glossary

CASE = Path(__file__).resolve().parent
_NEXT = CASE.parents[2]


def _turkish_case() -> Path:
    if os.environ.get("LUMODA_TR_LTV_CASE"):
        return Path(os.environ["LUMODA_TR_LTV_CASE"])
    main = _NEXT / "perakendeanalitigi" / "vakalar" / "ltv"
    worktree = _NEXT / "pa-ltv" / "vakalar" / "ltv"
    return worktree if not (main / "cikti" / "analiz.json").exists() and (worktree / "cikti" / "analiz.json").exists() else main


TR_CASE = _turkish_case()
TARGET = CASE / "output" / "turkish_run"
FILES = {"analiz.json": "analysis.json"}

_NAMES = {r["name_tr"]: r["name_en"] for r in glossary.load().rows("library.tsv") if r["kind"] == "ltv_key"}
PAIR = " − "
#: The keys under which a text is a name of the run (a cell, a channel, a state); a text anywhere else stops the script.
_NAMED = {"sepet", "kanal", "durum"}


def key(tr: str) -> str:
    """A key or a name of the run in English; `MissingEnglish` if the glossary has none."""
    if tr in _NAMES:
        return _NAMES[tr]
    if tr.isdigit():
        return tr
    for mark in (PAIR, "|", "-"):                                   # two arms; a cell, or a combination of the demo; a cell of the demo
        if mark in tr:
            return mark.join(key(x) for x in tr.split(mark))
    raise glossary.MissingEnglish(f"lifetime value run: {tr!r}")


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
            raise glossary.MissingEnglish(f"lifetime value run: text {x!r} under {under!r}")
        return key(x)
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
        print(f"Missing: no Turkish run at {source} (LUMODA_TR_LTV_CASE)", file=sys.stderr)
        return 1
    print(f"written: {convert(source, TARGET)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
