"""The demo file: `site/src/data/scenarios/product-ranking.json` (run by hand; not part of the build).

    ..\\..\\.venv\\Scripts\\python scenarios.py --run output\\turkish_run

The dial: 11 category lists × 6 ranking rules. Every value is a cell of the report's DEMO table (`report.demo`). The site's file is
written by `site_demo.py`, which also compares it with the Turkish site's demo.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import report

TARGET = Path(__file__).resolve().parents[2] / "site" / "src" / "data" / "scenarios" / "product-ranking.json"
RULES = {"lumoda": "sales of the last 7 days (Lumoda)", "clicks": "clicks of the last 7 days", "corrected": "corrected interest",
         "zip": "zip: one best seller, one with most interest", "zip_sized": "zip, sizes in stock first", "multiplied": "interest × sales"}
NOTE = {
    "lumoda": "Whatever sold most online in the last seven days goes to the top. A new product starts at the bottom.",
    "clicks": "Whatever was clicked most in the last seven days goes to the top. The position's share is not taken out.",
    "corrected": "Clicks are divided by impressions and by the share of the position the product stood in. A product that has been seen little "
                 "leans on the average of its category.",
    "zip": "One position goes to a best seller, the next to a product of high corrected interest. A product in both rankings is written once.",
    "zip_sized": "The same as the zip, but a product's interest is multiplied by the share of its sizes that the warehouse holds.",
    "multiplied": "Corrected interest is multiplied by the sales of the last seven days. A product that is good at both rises.",
}
CONDITION = "The average of two years, the median of five separate click streams. The ranking does not move sales, so no money is shown."
START = {"list": "Women's Bottoms", "rule": "lumoda"}


def build(a: dict, version: str | None = None) -> dict:
    cells = {(r["list"], r["arm"]): {k: v for k, v in r.items() if k not in ("list", "arm")} for r in report.demo(a)}
    lists = list(dict.fromkeys(l for l, _ in cells))
    body = {
        "parameters": [
            {"name": "list", "label": "Which list?", "values": lists, "value_labels": {x: x for x in lists}, "start": START["list"]},
            {"name": "rule", "label": "What should the list be ordered by?", "values": list(RULES), "value_labels": RULES, "start": START["rule"]},
        ],
        "results": {f"{l}|{k}": {"summary": cells[l, k], "rows": [], "verdict": {"word": l, "name": RULES[k], "note": f"{NOTE[k]} {CONDITION}"}}
                    for l in lists for k in RULES},
    }
    digest = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]
    return {"version": version or digest, **body}


def write(x: dict, target: Path = TARGET) -> Path:
    target.write_text(json.dumps(x, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=None)
    p.add_argument("--target", type=Path, default=TARGET)
    a = p.parse_args(sys.argv[1:])
    print(write(build(report.read(a.run)), a.target))
