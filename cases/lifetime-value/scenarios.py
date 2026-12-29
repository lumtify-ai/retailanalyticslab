"""The demo file: `site/src/data/scenarios/lifetime-value.json` (run by hand; not part of the build).

    ..\\..\\.venv\\Scripts\\python scenarios.py --run output\\turkish_run

The dial: first basket × channel × where the customer stands on day 90. Every value is a cell of the report's DEMO table
(`report.demo`). The site's file is written by `site_demo.py`, which also compares it with the Turkish site's demo.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import report

TARGET = Path(__file__).resolve().parents[2] / "site" / "src" / "data" / "scenarios" / "lifetime-value.json"
BASKET = {"entry-full": "entry-price product, at full price", "entry-discounted": "entry-price product, discounted",
          "mid-full": "mid-price product, at full price", "mid-discounted": "mid-price product, discounted",
          "premium-full": "premium product, at full price", "premium-discounted": "premium product, discounted"}
CHANNELS = {"store": "in a store", "online": "online"}
STATUSES = {"new": "came yesterday, we do not know yet", "came": "came again within 90 days", "absent": "not seen for 90 days"}
NOTE = {"new": "Remaining value is the contribution of the 364 days after the first day; the first basket is not in it.",
        "came": "Here remaining value starts on day 91; the money left in the first 90 days is not in it.",
        "absent": "Here remaining value starts on day 91. Roughly half of these customers do not come before the year is out either."}
MEASURES = ("remaining_mean_try", "remaining_median_try", "absent_pct", "top_fifth_pct")
START = {"basket": "mid-full", "channel": "store", "status": "new"}


def build(a: dict, version: str | None = None) -> dict:
    s = {(r["basket"].replace("|", "-"), r["channel"], r["status"]): {k: r[k] for k in MEASURES} for r in report.demo(a)}
    body = {
        "parameters": [
            {"name": "basket", "label": "What was in the first basket?", "values": list(BASKET), "value_labels": BASKET, "start": START["basket"]},
            {"name": "channel", "label": "Where was it bought?", "values": list(CHANNELS), "value_labels": CHANNELS, "start": START["channel"]},
            {"name": "status", "label": "What happened next?", "values": list(STATUSES), "value_labels": STATUSES, "start": START["status"]},
        ],
        "results": {f"{p}|{k}|{d}": {"summary": s[p, k, d], "rows": [],
                                    "verdict": {"word": BASKET[p][0].upper() + BASKET[p][1:], "name": f"{CHANNELS[k]}, {STATUSES[d]}", "note": NOTE[d]}}
                    for p in BASKET for k in CHANNELS for d in STATUSES},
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
