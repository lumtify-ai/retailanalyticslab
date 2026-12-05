"""The demo dial's scenarios (run by hand; not part of the build).

    cd cases\\life-cycle-curve
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python scenarios.py    # site/src/data/scenarios/life-cycle-curve.json

**The dial has two axes:** `arm` (the curve method) × `season` = 4 × 2 = 8 combinations; the key is
`"<arm>|<season>"`.

`arm` takes the **money arms** (`constants.MONEY_ARMS`: E1, E2a, E2b, E3). E0 (raw sales) is not in the
demo: the money grid does not run E0 (the naive route, not a recommendation to publish), so the report has
**no** contribution card for it and the demo must print the same set of cards in every cell. E0's accuracy
numbers stay in the articles and the report.

The `season` values are not season codes (`winter`, `summer`): a value stands in the page's HTML as a radio
button's value and the page shows no season code (site writing rule); the labels are relative to the season
of the year.

**Every value is read from `output/report.txt`.** This file runs no simulation, reads no data and computes
nothing: it parses the cells of the tables the report prints and carries them as they are. If a card is not
printed in the report, `RuntimeError`. The decimals are the report's too (measure ratios three decimals,
money two): `tests/test_scenarios.py` checks that every value appears in the report **as printed**.

Cards (`CARDS`): four accuracy cards (`WAPE`, `symmetric WAPE`, phase 2 bias, tail mean — from the report's
`arm × measure` table, path 0) and one money card (`opt` contribution, path 0). The fourth accuracy card is
the tail row: the two correction candidates are not ranked the same way by every measure, and the demo
prints the measures **side by side** to show that on one screen (the report's rule).

Under rule B the site's file is not written from an English run but translated from the Turkish run's file
(`site_demo.py`); this module stays the code that writes the dial from an English report, and gives the
names, labels and decimals the translation must match.

`version` is a digest of the content (no date, no commit): two builds from the same input are byte for byte
the same.
"""

import argparse
import hashlib
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "output" / "report.txt"
SERIES = "life-cycle-curve"
TARGET = ROOT.parents[1] / "site" / "src" / "data" / "scenarios" / f"{SERIES}.json"
BUDGET = 500 * 1024

ARMS = ("E1", "E2a", "E2b", "E3")
# demo value → the report's season heading (the heading carries the season code, the demo file does not)
SEASONS = {"winter": "AW24 (winter)", "summer": "SS25 (summer)"}
MAIN_PATH = "path 0"

PARAMETERS = [
    {"name": "arm", "label": "Curve method", "values": list(ARMS),
     "value_labels": {"E1": "today's method", "E2a": "stratified link",
                      "E2b": "regression cleaning", "E3": "oracle: the true curve"}},
    {"name": "season", "label": "Season", "values": list(SEASONS),
     "value_labels": {"winter": "winter season", "summer": "summer season"}},
]

# card → the report's block, the **heading** of the column in that block and the printed decimals. The
# column is found by its heading, not its position (`cell`): if a column is added to the report's table, a
# card does not silently read a shifted cell; a missing heading is a `RuntimeError`.
CARDS = {
    "wape": {"block": "arm × measure", "column": "WAPE", "decimals": 3},
    "symmetric_wape": {"block": "arm × measure", "column": "symmetric WAPE", "decimals": 3},
    "phase2_bias": {"block": "arm × measure", "column": "phase 2 bias", "decimals": 3},
    "tail_mean": {"block": "arm × measure", "column": "tail mean |c÷t−1|", "decimals": 3},
    "contribution_mtry": {"block": "`opt` contribution (TRY m)", "column": MAIN_PATH, "decimals": 2},
}

NUMBER = re.compile(r"^[+−-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?$")
# A table cell: a single space may be inside a column name, two spaces separate columns (`report.table`)
CELL = re.compile(r"[^ ](?:[^ ]| (?! ))*")


def key(arm: str, season: str) -> str:
    return f"{arm}|{season}"


def _rnd(x: float, decimals: int) -> Decimal:
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def english(x: float, decimals: int) -> str:
    """The report's number format: thousands comma, decimal point, minus sign `−` (`report.s`)."""
    return f"{_rnd(x, decimals):,.{decimals}f}".replace("-", "−")


def number(text: str) -> float:
    """Reads a number the report printed (thousands commas dropped)."""
    return float(text.replace("−", "-").replace(",", ""))


def block(report_text: str, prefix: str) -> str:
    """The block opened by `--- <prefix>…` (up to the next `---` or `===` heading); it must be unique."""
    found = []
    current = None
    for line in report_text.splitlines():
        if line.startswith("--- ") or line.startswith("=== "):
            if current is not None:
                found.append("\n".join(current))
            current = [line] if line.startswith(f"--- {prefix}") else None
            continue
        if current is not None:
            current.append(line)
    if current is not None:
        found.append("\n".join(current))
    if len(found) != 1:
        raise RuntimeError(f"the report has the `{prefix}` block {len(found)} times (exactly one expected)")
    return found[0]


def _columns(block_text: str, first_column: str) -> tuple[list[tuple[str, int]], str]:
    """(heading, start position) pairs and the data line opened by `first_column`. Table cells are
    left-aligned by `report.table` and separated by two spaces: a heading's position is its column's."""
    heading = data = None
    for line in block_text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if heading is None and line.startswith("  ") and parts[0] == "arm":
            heading = line
        elif heading is not None and parts[0] == first_column and line.startswith("  "):
            data = line
            break
    if heading is None or data is None:
        raise RuntimeError(f"the block has no `arm` heading or no `{first_column}` line:\n{block_text}")
    return [(m.group(0), m.start()) for m in CELL.finditer(heading)], data


def cell(block_text: str, first_column: str, column_heading: str) -> str:
    """The `column_heading` cell of the block's `first_column` line, as the report printed it."""
    columns, data = _columns(block_text, first_column)
    names = [name for name, _p in columns]
    if names.count(column_heading) != 1:
        raise RuntimeError(f"the `{column_heading}` column is in the heading {names.count(column_heading)} "
                           f"times: {names}")
    i = names.index(column_heading)
    end = columns[i + 1][1] if i + 1 < len(columns) else len(data)
    value = data[columns[i][1]:end].strip()
    if not NUMBER.match(value):
        raise RuntimeError(f"the `{first_column}` / `{column_heading}` cell is not a number: {value!r}")
    return value


def summary(report_text: str, arm: str, season: str) -> dict:
    """A combination's cards; every value is the cell the report printed (with the report's decimals)."""
    out = {}
    for card, d in CARDS.items():
        prefix = f"{d['block']} — {SEASONS[season]}"
        printed = cell(block(report_text, prefix), arm, d["column"])
        value = number(printed)
        if english(value, d["decimals"]) != printed:
            raise RuntimeError(f"{arm}|{season} {card}: the report's `{printed}` is rebuilt with "
                               f"{d['decimals']} decimals as `{english(value, d['decimals'])}`")
        out[card] = value
    return out


def results(report_text: str) -> dict:
    """`{"<arm>|<season>": {"summary": {...}, "rows": []}}`, in `PARAMETERS` order."""
    return {key(arm, season): {"summary": summary(report_text, arm, season), "rows": []}
            for arm in ARMS for season in SEASONS}


def _version(body: dict) -> str:
    m = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(m.encode("utf-8")).hexdigest()[:12]


def read_report(path: Path = REPORT) -> str:
    """`output/report.txt`; missing or a draft is a `RuntimeError` (a draft is no source for the articles)."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"no {path}: first `python report.py`")
    text = path.read_text(encoding="utf-8")
    if "DRAFT" in text or "[missing:" in text:
        raise RuntimeError(f"{path} is a draft: the demo file is written only from a final report")
    if "checks held" not in text:
        raise RuntimeError(f"{path} carries no conservation count: not a final report")
    return text


def build(report_text: str | None = None) -> dict:
    """The demo file's content: `{version, parameters, twins, results}`."""
    report_text = read_report() if report_text is None else report_text
    body = {"parameters": PARAMETERS, "twins": {}, "results": results(report_text)}
    return {"version": _version(body), **body}


def text(content: dict) -> str:
    """The JSON text; `ValueError` if it exceeds the budget (`BUDGET`)."""
    m = json.dumps(content, ensure_ascii=False, indent=1)
    if len(m.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the scenario file exceeds the budget: {len(m.encode('utf-8'))} bytes ≥ {BUDGET}")
    return m


def write(content: dict | None = None, path: Path = TARGET) -> Path:
    """Writes the demo file (built from the report if no content is given)."""
    content = build() if content is None else content
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(content) + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="scenarios.py", description=__doc__.splitlines()[0])
    p.add_argument("--report", default=str(REPORT), help="the report to read (default output/report.txt)")
    a = p.parse_args(argv)
    print(f"written: {write(build(read_report(Path(a.report))))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
