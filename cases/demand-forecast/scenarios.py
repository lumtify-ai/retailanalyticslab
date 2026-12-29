"""The demo file: `site/src/data/scenarios/demand-forecast.json` (run by hand; not part of the build).

    ..\\..\\.venv\\Scripts\\python scenarios.py --run output\\turkish_run

The dial: 17 categories × 4 forecasting methods. Every value is a cell of the report's DEMO table (`report.demo_rows`). The site's
file is written by `site_demo.py`, which also compares it with the Turkish site's demo.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import report

TARGET = Path(__file__).resolve().parents[2] / "site" / "src" / "data" / "scenarios" / "demand-forecast.json"
METHODS = {"last_sales": "last year's sales", "rebuilt": "last year's rebuilt demand, with growth", "bias": "Lumoda's plan, corrected by its measured error",
           "x110": "Lumoda's plan, a flat 10% more"}
NOTE = {
    "last_sales": "It orders the units that sold before the markdown in the same season last year and did not come back.",
    "rebuilt": "It puts back the sales lost while the shelf was empty and adds growth on top: the measured growth where it could be measured, the "
               "target where it could not. It does not take out last year's promotions.",
    "bias": "It takes each category's share from Lumoda's plan. It measures how far the plan fell short in past seasons and scales every category up "
            "by the same ratio.",
    "x110": "It measures nothing and asks for 10% more than Lumoda in every category. If the supplier's capacity is full, the increase comes out smaller.",
}
CONDITION = "The total of the three completed seasons, the median of five separate streams of customers."
START = {"category": "Skirt", "method": "last_sales"}


def build(a: dict, version: str | None = None) -> dict:
    rows = report.demo_rows(a)
    subcategories = list(dict.fromkeys(sub for sub, _ in rows))
    body = {
        "parameters": [
            {"name": "category", "label": "Which category?", "values": subcategories, "value_labels": {x: x for x in subcategories}, "start": START["category"]},
            {"name": "method", "label": "What should the order be based on?", "values": list(METHODS), "value_labels": METHODS, "start": START["method"]},
        ],
        "results": {f"{sub}|{arm}": {"summary": rows[sub, arm], "rows": [], "verdict": {"word": sub, "name": METHODS[arm], "note": f"{NOTE[arm]} {CONDITION}"}}
                    for sub in subcategories for arm in METHODS},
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
