"""The Turkish edition's full run, put in this case's names.

    ..\\..\\.venv\\Scripts\\python turkish_run.py     # writes output/turkish_run/
    ..\\..\\.venv\\Scripts\\python report.py --run output/turkish_run

The English edition makes no full run of this case (332 runs of the whole chain); its numbers are the Turkish full run's (CLAUDE.md,
"Source of truth"). This script reads that run's four result files (the Turkish case's `cikti/`; `LUMODA_TR_OC_CASE` overrides the
case folder) and writes them again with English keys, arm names, store ids and store names. No number is touched. `report.py` and
`scenarios.py` then read them as they would read a run of their own.

    sonuc.json   → result.json        the measured rows (arm − Lumoda), one per event, arm and path
    analiz.json  → analysis.json      the decision moments
    adres.json   → other_end.json     who gave, who received
    lumoda.json  → lumoda.json        Lumoda's own unmet demand and transfer

The names come from the glossary: `library.tsv`, kinds `oc_key` and `oc_value`, and the city and store codes. A name with no English
stops the script.

The code digest written is this code's own: the parity tests show that the two editions compute the same numbers, so the run is what
this code would have written. The Turkish digest is kept beside it (`turkish_code`), and the report prints that one.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from retail_lab_data import glossary

from opening_closing import simulation as sim

CASE = Path(__file__).resolve().parent
TR_CASE = Path(os.environ.get("LUMODA_TR_OC_CASE") or CASE.parents[2] / "perakendeanalitigi" / "vakalar" / "acma-kapama")
TARGET = CASE / "output" / "turkish_run"
FILES = {"sonuc.json": "result.json", "analiz.json": "analysis.json", "adres.json": "other_end.json", "lumoda.json": "lumoda.json"}

_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {"oc_key": {}, "oc_value": {}}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in _NAMES:
        _NAMES[_r["kind"]][_r["name_tr"]] = _r["name_en"]


def value(tr: str) -> str:
    """A text of the run in English; `MissingEnglish` if the glossary has none."""
    names = _NAMES["oc_value"]
    if tr in names:
        return names[tr]
    if re.fullmatch(r"M\d{3}", tr):
        return _G.id("store_id", tr)
    if m := re.fullmatch(r"(\w+)_(ufuk|rota)_(\d+)", tr):          # a sensitivity arm: the headline arm, the setting, its value
        return f"{value(m[1])}_{names[m[2]]}_{m[3]}"
    if (m := re.fullmatch(r"(\D+) (\d+)", tr)) and m[1] in _G.domains["city"]:      # a store's name: its city and a number
        return f"{_G.domains['city'][m[1]]} {m[2]}"
    if "|" in tr:                                                   # a demo combination: store and decision
        return "|".join(map(value, tr.split("|")))
    if re.fullmatch(r"[0-9a-f]{64}", tr):                           # a digest
        return tr
    raise glossary.MissingEnglish(f"opening and closing transfers run: {tr!r}")


def key(tr: str) -> str:
    names = _NAMES["oc_key"]
    return names[tr] if tr in names else tr if tr.isdigit() else value(tr)


def translate(x):
    """A JSON value of the Turkish run in English names; numbers stay as they are."""
    if isinstance(x, dict):
        out = {key(k): translate(v) for k, v in x.items()}
        if len(out) != len(x):
            raise ValueError(f"two keys became one: {sorted(x)}")
        return out
    if isinstance(x, list):
        return [translate(v) for v in x]
    return value(x) if isinstance(x, str) else x


def convert(source: Path, target: Path) -> Path:
    """The four files `report.py` reads, from the Turkish run's folder `source` to `target`; returns `target`."""
    target.mkdir(parents=True, exist_ok=True)
    now = sim.code_digest()
    for tr, en in FILES.items():
        x = translate(json.loads((source / tr).read_text(encoding="utf-8")))
        if "code" in x:
            x = {"code": now, "turkish_code": x["code"]} | {k: v for k, v in x.items() if k != "code"}
        (target / en).write_text(json.dumps(x, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return target


def main() -> int:
    source = TR_CASE / "cikti"
    if not all((source / f).exists() for f in FILES):
        print(f"Missing: no Turkish run at {source} (LUMODA_TR_OC_CASE)", file=sys.stderr)
        return 1
    print(f"written: {convert(source, TARGET)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
