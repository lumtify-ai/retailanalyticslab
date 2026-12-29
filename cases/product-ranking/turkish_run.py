"""The Turkish edition's full run, put in this case's names.

    ..\\..\\.venv\\Scripts\\python turkish_run.py     # writes output/turkish_run/analysis.json
    ..\\..\\.venv\\Scripts\\python report.py --run output/turkish_run
    ..\\..\\.venv\\Scripts\\python turkish_run.py --world     # writes output/world.pkl from the Turkish run's hidden world record

The English edition makes no full run of this case (the hidden world record alone takes most of an hour); its numbers are the Turkish
full run's (CLAUDE.md, "Source of truth"). This script reads that run's result (`cikti/analiz.json` of the Turkish case) and writes it
again with English keys, arm names, list names, product names and option ids. No number is touched. `report.py` and `scenarios.py`
then read it as they would read a run of their own.

The Turkish case folder is `LUMODA_TR_PR_CASE`. Its default is `../perakendeanalitigi/vakalar/urun-siralama` next to this repo; the
run's output is not committed there, so where that checkout holds none, the Turkish worktree the run was made in (`../pa-siralama`)
is taken instead.

`--world` does the same for the hidden world record (`cikti/dunya.pkl` → `output/world.pkl`, through `world_build.english`: the
keys, the option ids and the list names; no array is touched), so that the engine can be tried on the published English tables
(`pytest -m data`) without the hour of simulation that `python -m product_ranking.world_build` takes. The parity tests show the two
ways give the same record.

The names come from the glossary: `library.tsv`, kinds `pr_key`, `pr_scene_key` and `pr_value`, and the published names of lists,
lines, products, colours and ids. A name with no English stops the script.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from retail_lab_data import glossary

CASE = Path(__file__).resolve().parent
_NEXT = CASE.parents[2]


def _turkish_case() -> Path:
    if os.environ.get("LUMODA_TR_PR_CASE"):
        return Path(os.environ["LUMODA_TR_PR_CASE"])
    main = _NEXT / "perakendeanalitigi" / "vakalar" / "urun-siralama"
    worktree = _NEXT / "pa-siralama" / "vakalar" / "urun-siralama"
    return worktree if not (main / "cikti" / "analiz.json").exists() and (worktree / "cikti" / "analiz.json").exists() else main


TR_CASE = _turkish_case()
TARGET = CASE / "output" / "turkish_run"
FILES = {"analiz.json": "analysis.json"}

_G = glossary.load()
_NAMES: dict[str, dict[str, str]] = {"pr_key": {}, "pr_scene_key": {}, "pr_value": {}}
for _r in _G.rows("library.tsv"):
    if _r["kind"] in _NAMES:
        _NAMES[_r["kind"]][_r["name_tr"]] = _r["name_en"]
_OPTION = re.compile(r"MDL\d{4}-[A-Z]{3}")
_AGES = re.compile(r"\d+-\d+")
_LIST = re.compile(r"(kategori|arama):.+")
_LABEL = re.compile(r"(?P<name>.+) \((?P<colour>[^()]+)\)(?P<mark> \*)?")
PAIR = " − "
SCENE = "sahne"
#: Inside the scene two keys take another English name: of the dicts directly under these keys (`pr_scene_key`).
_SCENE_DICTS = {"sahne": {"urun"}, "gunler": {"gun"}}
#: The keys under which a text is a name of the run; a text anywhere else stops the script.
_NAMED = {"urun", "kategori", "arama", "ad", "option_id", "lumoda", "duzeltilmis", "fermuar"}


def value(tr: str) -> str:
    """A text of the run in English; `MissingEnglish` if the glossary has none."""
    if tr in _NAMES["pr_value"]:
        return _NAMES["pr_value"][tr]
    if _LIST.fullmatch(tr):
        return _G.value("online_liste_gunluk", "liste", tr)
    if _OPTION.fullmatch(tr):
        return _G.value("urun", "option_id", tr)
    m = _LABEL.fullmatch(tr)
    if m:                                                           # a product as the report names it: name (colour), marked or not
        return f"{_G.value('urun', 'ad', m['name'])} ({_G.value('urun', 'renk', m['colour'])}){m['mark'] or ''}"
    for gender in _G.domains["product_gender"]:                     # a category list as the report names it: `Kadın Alt Giyim`
        if tr.startswith(gender + " "):
            import report
            category = tr[len(gender) + 1:].replace(" ve ", " & ")
            return report.list_label(_G.value("online_liste_gunluk", "liste", f"kategori:{category}:{gender}"))
    raise glossary.MissingEnglish(f"product ranking run: {tr!r}")


def key(tr: str, under: str | None = None) -> str:
    if tr in _SCENE_DICTS.get(under, ()):
        return _NAMES["pr_scene_key"][tr]
    names = _NAMES["pr_key"]
    if tr in names:
        return names[tr]
    if tr.isdigit() or _AGES.fullmatch(tr):
        return tr
    if PAIR in tr:                                                  # two arms
        return PAIR.join(names[x] for x in tr.split(PAIR))
    if tr in _G.domains["line"]:
        return _G.value("urun", "line", tr)
    if "|" in tr:                                                   # a combination of the demo: a list as the report names it, and an arm
        label, arm = tr.split("|")
        return f"{value(label)}|{names[arm]}"
    return value(tr)


def translate(x, under: str | None = None, scene: bool = False):
    """A JSON value of the Turkish run in English names; numbers stay as they are."""
    if isinstance(x, dict):
        out = {key(k, under if scene else None): translate(v, k, scene or k == SCENE) for k, v in x.items()}
        if len(out) != len(x):
            raise ValueError(f"two keys became one: {sorted(x)}")
        return out
    if isinstance(x, list):
        return [translate(v, under, scene) for v in x]
    if isinstance(x, str):
        if not scene or under not in _NAMED:
            raise glossary.MissingEnglish(f"product ranking run: text {x!r} under {under!r}")
        return value(x)
    return x


def convert(source: Path, target: Path) -> Path:
    """The file `report.py` reads, from the Turkish run's folder `source` to `target`; returns `target`."""
    target.mkdir(parents=True, exist_ok=True)
    for tr, en in FILES.items():
        x = translate(json.loads((source / tr).read_text(encoding="utf-8")))
        (target / en).write_text(json.dumps(x, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return target


def world(source: Path, target: Path) -> Path:
    """The hidden world record of the Turkish run under this case's names; returns the file written."""
    import pickle

    from product_ranking import world_build
    with open(source / "dunya.pkl", "rb") as f:
        record = world_build.english(pickle.load(f))
    target.mkdir(parents=True, exist_ok=True)
    with open(target / "world.pkl", "wb") as f:
        pickle.dump(record, f, protocol=5)
    return target / "world.pkl"


def main(argv: list[str] | None = None) -> int:
    source = TR_CASE / "cikti"
    if "--world" in (argv or []):
        if not (source / "dunya.pkl").exists():
            print(f"Missing: no hidden world record at {source} (LUMODA_TR_PR_CASE)", file=sys.stderr)
            return 1
        from product_ranking import constants
        print(f"written: {world(source, constants.OUTPUT)}")
        return 0
    if not all((source / f).exists() for f in FILES):
        print(f"Missing: no Turkish run at {source} (LUMODA_TR_PR_CASE)", file=sys.stderr)
        return 1
    print(f"written: {convert(source, TARGET)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
