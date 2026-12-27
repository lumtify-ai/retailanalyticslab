"""The demo file: `site/src/data/scenarios/opening-closing-transfer.json` (run by hand; not part of the build).

    ..\\..\\.venv\\Scripts\\python scenarios.py --run output\\turkish_run

The dial: 8 stores (4 opening, 4 closing) × 4 decisions; the median of five paths. Every value is a cell of the report's DEMO table
(`report.demo_rows`). The site's file is written by `site_demo.py`, which also compares it with the Turkish site's demo.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import report

TARGET = Path(__file__).resolve().parents[2] / "site" / "src" / "data" / "scenarios" / "opening-closing-transfer.json"
DECISIONS = {"lumoda": "Lumoda today", "cheap": "set a share aside at the warehouse / reduce replenishment", "rule": "the eight-week rule",
             "value": "unit-by-unit value"}
START = {"store": "S077", "decision": "rule"}


def build(v: report.Data, version: str | None = None) -> dict:
    rows = report.demo_rows(v)
    events = report.OPENINGS + report.CLOSURES
    body = {
        "parameters": [
            {"name": "store", "label": "Store", "values": [e.store for e in events],
             "value_labels": {e.store: f"{e.name} {report.HAPPENING[e.kind]}" for e in events}, "start": START["store"]},
            {"name": "decision", "label": "Decision", "values": list(DECISIONS), "value_labels": DECISIONS,
             "start": START["decision"]},
        ],
        "results": {f"{m}|{k}": {"summary": s["card"], "rows": [], "verdict": s["verdict"]} for (m, k), s in rows.items()},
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
