"""The demo file from an English run (run by hand; not part of the build).

    cd cases/warehouse-slotting
    python scenarios.py output/demo-site.json

The site's demo is the Turkish full run's, translated by `site_demo.py`; this file builds the same content from `output/demo.json` of an English run and
holds the English texts both use.

Two parameters: how the orders are picked (one by one, full cart) and where the products stand (Lumoda, near, near and low).

**From the run only.** The input is `output/demo.json`, read like the report's with the freshness keys (`report.read`: exit code 1 if stale). This file
reads no data and runs no arm. The day of the demo does not go to the site, only which weekday it was.

The cards and the lines taken per level are the numbers of the report's DEMO tables, with the same rounding. Each result carries a `plan` (WarehousePlan.astro
draws it as SVG at build time): the warehouse dimensions, the path walked on each tour, and `levels`. A level is one of the four of the shelf, from the
floor up: `lines` are those taken from it in that hour, `classes` the shading of its slots, one digit per slot (in the order aisle, bay, slot; 0 a slot
without lines or empty, n one that passes the n-th of `THRESHOLDS`). If the length of the drawn path is not the measured one, the build of the file stops.
"""

from __future__ import annotations

import json
import subprocess
import sys
from bisect import bisect_right
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

import report
from warehouse_picking.story import demo_total

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
BUDGET = 500 * 1024
FIELDS = ("tours", "late", "passed", "lines")
METRE_TOLERANCE = 0.051  # metres have one decimal in the demo file
LEVEL_COUNT, LEVEL_SLOTS = 4, 2
THRESHOLDS = (1, 50, 200)  # lines of the slot's product in the weeks before: wanted a little, moderately, a lot

# The key on the page → (the code in the run, the name on the button, the description). The code does not go to the page.
METHODS = {
    "one-by-one": ("O", "One by one", "A picker sets out for each order, takes the goods from their place on the shelf, the slot, and returns to the dispatch area."),
    "full-cart": ("F", "Full cart", "Up to twenty orders go on one cart in the sequence they arrive; the picker collects them all on a single tour, taking the goods "
                  "from their place on the shelf, the slot."),
}
SLOTTINGS = {
    "lumoda": ("S0", "Lumoda", "Lumoda arranges the products by category and product code at the start of the season and does not look at how much they are wanted."),
    "near": ("S1", "Near", "A product expected to be wanted a lot goes in a slot near the dispatch area, whichever level the slot is on."),
    "near-and-low": ("S2", "Near and low", "For a product expected to be wanted a lot, both how near the slot is to the dispatch area and how low it is are weighed."),
}
METHOD_QUESTION, SLOTTING_QUESTION = "How are the orders picked?", "Where do the products stand?"
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four"}
CONDITION_HELD = ("This slotting met the series' condition: the same days were measured five times, each time in slightly different circumstances, and in none of them "
                  "did it make more work late than Lumoda's slotting.")
CONDITION_FAILED = ("This slotting did not meet the series' condition: the same days were measured five times, each time in slightly different circumstances, and in none of "
                    "them should it have made more work late than Lumoda's slotting.")
LONGER_WALK = (" In this hour the walk is longer than with the near slotting ({} metres; {} there) but picking takes less time ({} minutes; {} there): finding goods "
               "on a low level takes less time.")
HOUR_NOTE = ("The online orders that became ready to pick on a {} afternoon, between {} and {}. This is the example of a single hour and shows picking only; the time it "
             "takes to move the products to their new slots is not here. Do not read the difference here as the saving the series measured.")
ORDER_NOTE = ("Within a picking method the three slottings pick the same orders, so compare the slottings within the same method. The orders of the two methods are not "
              "the same: with a full cart, an order becomes ready to pick when its cart closes.")
LEVEL_NOTE = ("The four small plans show the four levels of the shelf separately; the dispatch area is the small square at the bottom. The more the product in the slot was "
              "wanted in the {0} weeks before, the thicker and stronger the line. Goods that go to the stores are counted too. A line of an order is a single product on it. "
              "The slotting is set at the start of the season with what is known by that day, while the drawing shows the {0} weeks before; a product that came to be wanted "
              "more or less since then can therefore appear in an unexpected place.")


def _rnd(x: float, decimals: int) -> float:
    """The rounding of `report.s` (half up)."""
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def summary(arm: dict) -> dict:
    t = demo_total(arm["tours"])
    return {"tour_count": t["tour"], "orders_picked": t["order_count"], "metres_walked": _rnd(t["metres"], 1),
            "picking_minutes": _rnd(t["minutes"], 1), "minutes_per_order": _rnd(t["minutes"] / t["order_count"], 2), "late_orders": int(arm["late"])}


def path(dc: dict, slots: list[list[float]]) -> list[list[float]]:
    """Corners of the shortest walk that leaves dispatch, visits the slots in order and returns (the rule of the picking case's demo): when changing aisles it
    uses the front or back cross-aisle, whichever is shorter (the front on ties); dispatch is reached from the front only."""
    size, (sx, sy) = dc["size"], dc["dispatch"]
    d = [[sx, sy], [sx, 0.0]]
    for x, y in [*slots, [sx, 0.0]]:
        x0, y0 = d[-1]
        if x != x0:
            cross = 0.0 if y0 + y <= 2 * size - y0 - y else size
            d += [[x0, cross], [x, cross]]
        d.append([x, y])
    d.append([sx, sy])
    return [p for i, p in enumerate(d) if i == 0 or p != d[i - 1]]


def _length(d: list[list[float]]) -> float:
    return sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(d, d[1:]))


def levels(arm: dict) -> list[dict]:
    """The four levels from the floor up: the lines taken in that hour and the shading classes of the slots."""
    taken = [s for t in arm["tours"] for stop in t["s"] for s in stop]
    x = []
    for level in range(LEVEL_COUNT):
        slots = [n for i, n in enumerate(arm["lines"]) if i // LEVEL_SLOTS % LEVEL_COUNT == level]
        x.append({"lines": taken.count(level + 1), "classes": "".join(str(bisect_right(THRESHOLDS, n)) for n in slots)})
    return x


def plan(name: str, arm: dict, demo: dict) -> dict:
    dc = demo["dc"]
    x, y = dc["aisle_x"], dc["bay_y"]
    tours = []
    for t in arm["tours"]:
        slots = [[x[g // len(y)], y[g % len(y)]] for g in t["g"]]
        d = path(dc, slots)
        if abs(_length(d) - t["m"]) > METRE_TOLERANCE:
            raise RuntimeError(f"{name}: drawn path {_length(d):.1f} m, measured {t['m']} m (slots {t['g']})")
        tours.append({"path": d, "slots": slots})
    ordered = sorted(range(len(tours)), key=lambda i: (arm["tours"][i]["m"], i))
    return {"aisles": x, "bays": y, "size": dc["size"], "dispatch": dc["dispatch"], "tours": tours, "example": ordered[(len(ordered) - 1) // 2],
            "levels": levels(arm), "shading": {"weeks": demo["weeks"], "thresholds": list(THRESHOLDS)}}


def longer_walk(near: dict, low: dict) -> str:
    """If the near and low slotting walks more than the near one and takes less time, the sentence that says so; otherwise empty."""
    if low["metres_walked"] <= near["metres_walked"] or low["picking_minutes"] >= near["picking_minutes"]:
        return ""
    return LONGER_WALK.format(*(report.s(x[a], 1) for a in ("metres_walked", "picking_minutes") for x in (low, near)))


def check_demo(demo: dict) -> None:
    """Methods and slottings, fields, slot layout; `report.Missing` if something is not there."""
    codes = [code for code, *_ in SLOTTINGS.values()]
    for y, *_ in METHODS.values():
        if list(demo["arms"].get(y, ())) != codes:
            raise report.Missing(f"demo.json {y}: expected {', '.join(codes)}; found: {', '.join(demo['arms'].get(y, ()))}")
        for name, arm in demo["arms"][y].items():
            if missing := [a for a in FIELDS if a not in arm]:
                raise report.Missing(f"demo.json {y} {name}: no {', '.join(missing)} field; first: python -m warehouse_slotting.runner measure")
            if not arm["tours"]:
                raise report.Missing(f"demo.json {y} {name}: no tours in the chosen hour, the demo cannot compare")
    dc = demo["dc"]
    if dc["slot_layout"] != [len(dc["aisle_x"]), len(dc["bay_y"]), LEVEL_COUNT, LEVEL_SLOTS]:
        raise report.Missing(f"demo.json: slot_layout {dc['slot_layout']}; expected aisles, bays, {LEVEL_COUNT} levels, {LEVEL_SLOTS} slots")


def notes(weekday: str, hour: int, weeks: str) -> list[str]:
    """The paragraphs under the demo."""
    return [HOUR_NOTE.format(weekday, f"{hour:02d}:00", f"{hour + 1:02d}:00"), ORDER_NOTE, LEVEL_NOTE.format(weeks)]


def parameters() -> list[dict]:
    return [{"name": name, "label": label, "values": list(x), "value_labels": {a: d[1] for a, d in x.items()}}
            for name, label, x in (("method", METHOD_QUESTION, METHODS), ("slotting", SLOTTING_QUESTION, SLOTTINGS))]


def build(demo: dict, version: str | None = None) -> dict:
    """Content of the demo file: `{version, parameters, notes, results}` (`demo`: output/demo.json)."""
    check_demo(demo)
    results = {}
    for method, (y, _, method_text) in METHODS.items():
        summaries = {name: summary(arm) for name, arm in demo["arms"][y].items()}
        for slotting, (name, _, slotting_text) in SLOTTINGS.items():
            key, arm = f"{method}|{slotting}", demo["arms"][y][name]
            text_ = f"{method_text} {slotting_text}" + (longer_walk(summaries["S1"], summaries["S2"]) if name == "S2" else "")
            condition = None if name == "S0" else CONDITION_HELD if arm["passed"] else CONDITION_FAILED
            results[key] = {"summary": summaries[name], "rows": [], "plan": {"method": text_, "condition": condition} | plan(key, arm, demo)}
    return {"version": version if version is not None else _version(), "parameters": parameters(),
            "notes": notes(report.DAYS[pd.Timestamp(demo["day"]).dayofweek], demo["hour"], NUMBER_WORDS[demo["weeks"]]), "results": results}


def _version() -> str:
    """Version of the code: the short hash of HEAD (no date: two builds at the same commit are byte for byte the same)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001 — without git, local
        return "local"


def text(content: dict) -> str:
    """The JSON text; `ValueError` above the budget (`BUDGET`)."""
    m = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    if len(m.encode("utf-8")) >= BUDGET:
        raise ValueError(f"the scenario file exceeds the budget: {len(m.encode('utf-8'))} bytes ≥ {BUDGET}")
    return m


def write(content: dict, destination: Path) -> Path:
    destination.write_text(text(content) + "\n", encoding="utf-8", newline="\n")
    return destination


def main() -> int:
    try:
        content = build(report.read(report.RUN).demo)
    except report.Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT / "demo-site.json"
    print(f"written: {write(content, target)}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
