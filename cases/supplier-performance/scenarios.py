"""The demo file: `site/src/data/scenarios/supplier-performance.json` (run by hand; not part of the build).

    ..\\..\\.venv\\Scripts\\python scenarios.py --run output\\turkish_run

The dial: 17 categories × 4 selection rules. Every value is a cell of the report's DEMO table (`report.demo_rows`). The site's file
is written by `site_demo.py`, which also compares it with the Turkish site's demo.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import report

TARGET = Path(__file__).resolve().parents[2] / "site" / "src" / "data" / "scenarios" / "supplier-performance.json"
RULES = {"raw": "lowest average cost price", "narrow": "cheapest for the same product", "total": "lowest total cost",
         "lumoda_no_far_repeat": "same suppliers, no repeat order to the Far East"}
NOTE = {
    "raw": "It looks at the average cost price of everything a supplier makes, and not at what the supplier makes.",
    "narrow": "It looks at what a supplier charges for the same product, at its defective goods and at its delays, and chooses only among the "
              "suppliers proven in that category.",
    "total": "Next to price, defective goods and delay it puts what the repeat order has earned in the past.",
    "lumoda_no_far_repeat": "Lumoda's suppliers stay as they are; only the products that come from the Far East get no repeat order.",
}
CONDITION = "The total of the two completed seasons, the median of five separate futures, against Lumoda's habit."
START = {"category": "Dress", "rule": "total"}


def build(a: dict, version: str | None = None) -> dict:
    rows = report.demo_rows(a)
    subcategories = list(dict.fromkeys(sub for sub, _ in rows))
    body = {
        "parameters": [
            {"name": "category", "label": "Which category?", "values": subcategories, "value_labels": {x: x for x in subcategories},
             "start": START["category"] if START["category"] in subcategories else subcategories[0]},
            {"name": "rule", "label": "How should the supplier be chosen?", "values": list(RULES), "value_labels": RULES, "start": START["rule"]},
        ],
        "results": {f"{sub}|{arm}": {"summary": rows[sub, arm], "rows": [], "verdict": {"word": sub, "name": RULES[arm], "note": f"{NOTE[arm]} {CONDITION}"}}
                    for sub in subcategories for arm in RULES},
    }
    digest = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]
    return {"version": version or digest, **body}


def write(x: dict, target: Path = TARGET) -> Path:
    target.write_text(json.dumps(x, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=report.OUTPUT)
    p.add_argument("--target", type=Path, default=TARGET)
    a = p.parse_args(sys.argv[1:])
    print(write(build(report.read(a.run)), a.target))
