"""The demo dial's scenarios (run by hand; not part of the build).

    cd cases\\sku-rationalisation
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python scenarios.py               # measures output/story.json again + the site file
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python scenarios.py --from-story  # from the existing output/story.json

Target: `site/src/data/scenarios/sku-rationalisation.json` (`site/src/components/Demo.astro` reads it; a `:has()`
dial, no JavaScript at run time). The series slug is the glossary's (`glossary/site.tsv`: `algorithm
sku-rasyonalizasyonu` → `sku-rationalisation`).

Under rule B the site's file is not written from an English run but translated from the Turkish run's file
(`site_demo.py`); this module stays the code that writes the dial from an English run, and gives the names,
labels and rounding the translation must match.

**The dial has two axes:** `arm` × `season` = 5 × 2 = 10 combinations; the key is `"<arm>|<season>"`. The arms
are `story.DEMO_ARMS` (Lumoda included: the baseline that cuts nothing). The `season` values are not season codes
(`winter`, `summer`): a value stands in the page's HTML as a radio button's value and the page shows no season
code (the site's writing rule).

**Scope** (Ruling R25): a subcategory's Collection options, the subcategory of the story scene's lost option
(`story.json` `demo.subcategory`). Cards: options cut and carried, the cut options' plan units, their demand in the
arm's world, the demand moved to a neighbour and lost, the subcategory's contribution gap (TRY m, two decimals).

**Every value is a cell of the report's DEMO table.** Both come from `report.demo_cards` (this file computes
nothing, it only carries); `version` is a digest of the content: two builds from the same input are byte for byte
the same.
"""

import argparse
import hashlib
import json
from pathlib import Path

import report
from sku_rationalisation import story

ROOT = Path(__file__).resolve().parent
STORY = ROOT / "output" / "story.json"
SERIES = "sku-rationalisation"
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / f"{SERIES}.json"
BUDGET = 500 * 1024

SEASON_CODES = {"winter": "AW24", "summer": "SS25"}
SEASON_LABELS = {"winter": "winter season", "summer": "summer season"}
ARM_LABELS = {
    "lumoda": "Lumoda's plan: cuts none",
    "rule": "rule: cuts the bottom 10% of the chain by plan",
    "model": "model: the carry-or-cut sum",
    "oracle_demand": "oracle: knows the true demand",
    "oracle_share": "oracle: knows the share that moves to a neighbour",
}


def arm_parameter_label(subcategory: str) -> str:
    """The arm axis's label for the demo subcategory."""
    return f"Method in the {subcategory} options"


def parameters(h: dict) -> list[dict]:
    arms = list(h["demo"]["arms"])
    return [
        {"name": "arm", "label": arm_parameter_label(h["demo"]["subcategory"]), "values": arms,
         "value_labels": {k: ARM_LABELS[k] for k in arms}},
        {"name": "season", "label": "Season", "values": list(SEASON_CODES), "value_labels": SEASON_LABELS},
    ]


def _version(body: dict) -> str:
    m = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(m.encode("utf-8")).hexdigest()[:12]


def build(h: dict) -> dict:
    """The demo file's content: `{version, parameters, results}` (`report.demo_cards`; module note)."""
    cards = report.demo_cards(h)
    results = {}
    for arm in h["demo"]["arms"]:
        for sz, code in SEASON_CODES.items():
            summary = {k: (int(x) if report.DEMO_CARDS[k] == 0 else float(x)) for k, x in cards[(arm, code)].items()}
            results[f"{arm}|{sz}"] = {"summary": summary, "rows": []}
    body = {"parameters": parameters(h), "results": results}
    return {"version": _version(body), **body}


def text(content: dict) -> str:
    """The JSON text; `ValueError` if it exceeds the budget (`BUDGET`)."""
    m = json.dumps(content, ensure_ascii=False, indent=1)
    if len(m.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the scenario file exceeds the budget: {len(m.encode('utf-8'))} bytes ≥ {BUDGET}")
    return m


def read_story(path: Path = STORY) -> dict:
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"no {path}: first python -m sku_rationalisation.story")
    return json.loads(path.read_text(encoding="utf-8"))


def write(content: dict | None = None, path: Path = TARGET) -> Path:
    """Writes the demo file (from `output/story.json` if no content is given)."""
    content = build(read_story()) if content is None else content
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(content) + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="scenarios.py", description=__doc__.splitlines()[0])
    p.add_argument("--from-story", action="store_true", help="use output/story.json without measuring again")
    a = p.parse_args(argv)
    if not a.from_story:
        print(f"written: {story.write()}")
    print(f"written: {write(build(read_story()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
