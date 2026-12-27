"""The demo file: `site/src/data/scenarios/customer-churn.json` (run by hand; not part of the build).

    ..\\..\\.venv\\Scripts\\python scenarios.py --run output\\turkish_run

The dial: 5 list rules × 4 list sizes. Every value is a cell of the report's DEMO table (`report.demo_rows`). The site's file is
written by `site_demo.py`, which also compares it with the Turkish site's demo.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import report
from customer_churn.constants import LISTS

TARGET = Path(__file__).resolve().parents[2] / "site" / "src" / "data" / "scenarios" / "customer-churn.json"
RULES = {"rule_longest": "silent the longest", "rule_spend": "not seen for 180 days, biggest spender first",
         "silence_x": "silence × spend", "tree_x": "probability of leaving × spend", "knowing_x": "knowing the future"}
NOTE = {
    "rule_longest": "Customers who have not come for at least 180 days, starting with the one who has been away longest.",
    "rule_spend": "Customers who have not come for at least 180 days, starting with the one who spent most last year.",
    "silence_x": "The number of days since the last visit is multiplied by last year's spend; the largest product comes first.",
    "tree_x": "The probability of not coming given by the decision trees is multiplied by last year's spend.",
    "knowing_x": "The list that knows in advance who will not come the next year. It cannot be built in practice; it shows the upper limit.",
}
CONDITION = "It shows what happened the next year with nobody called and no voucher sent to anyone."
START = {"rule": "rule_spend", "size": "50000"}


def build(a: dict, version: str | None = None) -> dict:
    rows = report.demo_rows(a)
    body = {
        "parameters": [
            {"name": "rule", "label": "How should the list be chosen?", "values": list(RULES), "value_labels": RULES,
             "start": START["rule"]},
            {"name": "size", "label": "How many customers on the list?", "values": [str(n) for n in LISTS],
             "value_labels": {str(n): report.number(n) for n in LISTS}, "start": START["size"]},
        ],
        "results": {f"{y}|{n}": {"summary": rows[y, n], "rows": [],
                                 "verdict": {"word": f"A list of {report.number(n)}", "name": RULES[y], "note": f"{NOTE[y]} {CONDITION}"}}
                    for y in RULES for n in LISTS},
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
