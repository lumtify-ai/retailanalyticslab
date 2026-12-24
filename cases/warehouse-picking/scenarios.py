"""The demo file from an English run (run by hand; not part of the build).

    cd cases/warehouse-picking
    python scenarios.py output/demo-site.json

The site's demo is the Turkish full run's, translated by `site_demo.py`; this file builds the same content from
`output/demo.json` of an English run and holds the English texts both use.

A single parameter, how the orders are picked: Lumoda (K0), batches in arrival order (K2) and the third arm the run chose
for the demo (`story.demo`: the headline arm; K5 if the headline is K2 or there is none). The name and description of the
third result come from the run; nothing has to be corrected by hand when the headline changes.

**From the run only.** The input is `output/demo.json`, read like the report's with the freshness keys (`report.read`:
exit code 1 if stale). This file reads no data and runs no arm. Besides `tours` it wants three fields per arm: `late` (late
orders among that hour's), `headline_late` (`store`, `online`: the whole headline window on path 0) and `passed` (did the
condition hold on all five paths).

The cards are the numbers of the report's DEMO lines, with the same rounding. Each result also carries a `plan`
(WarehousePlan.astro draws it as SVG at build time): the warehouse dimensions and the path walked on each tour (metres; a
polyline from dispatch and back). If the length of the drawn path is not the measured one, the build of the file stops.
"""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import report

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
BUDGET = 500 * 1024
FIELDS = ("tours", "late", "headline_late", "passed")
METRE_TOLERANCE = 0.051  # metres have one decimal in the demo file

# Arm → (name on the button, one-sentence description). The keys of the results are KEYS, in order; the arm's code does not go to the page.
KEYS = ("one-by-one", "arrival-order", "chosen")
METHODS = {
    "K0": ("One by one (Lumoda)", "At Lumoda a picker sets out for each online order, takes the goods from their place on the shelf, the slot, and returns to the "
           "dispatch area."),
    "K1": ("One by one, shortest walk", "Each order is still a tour of its own; the picker visits the tour's slots on the shortest walk."),
    "K2": ("Batches in arrival order", "Orders are batched in the sequence they arrive; the picker collects a batch on a single tour. "
           "Whether the slots are close to one another is not considered."),
    "K3": ("Nearby slots together", "The waiting orders are looked at together at set intervals; those with slots close to one another go on the same "
           "cart."),
    "K4": ("Nearby slots and the cutoff", "Orders with slots close to one another go on the same cart. When a batch closes, and which "
           "job is picked first, are set by the cutoff time."),
    "K5": ("Everything together", "Orders with slots close to one another go on the same cart, and batches close according to the cutoff time. Then "
           "orders are moved between batches, and every change that shortens the time is kept."),
}

HOUR_NOTE = "The cards and the plan show the online orders that become ready to pick between {} and {} on an ordinary weekday."
ORDER_NOTE = ("A batched order is ready to pick when its batch closes, so the three results do not show exactly the same orders. "
              "Compare them by time per order: batching can shorten the walk but adds the work of sorting the orders, and the time "
              "counts both.")
# K2's chosen setting is 3 and the order limit 20; the last sentence is the measurement of the two years (WHERE THE SAVING COMES FROM).
FILL_NOTE = ("Batches in arrival order hold three orders, while in the third method a cart takes up to twenty; in the measurement of the two years "
             "most of the difference comes not from proximity but from full carts and the cutoff schedule.")
CONDITION_HELD = ("This method met the series' condition: the same days were measured five times, each time in slightly different circumstances, and in none of them "
                  "did it make more work late than Lumoda.")
CONDITION_FAILED = ("This method did not meet the series' condition: the same days were measured five times, each time in slightly different circumstances, and in none of them "
                    "should it have made more work late than Lumoda.")
ON_ANOTHER_PATH = "In this first measurement there is no excess; the excess is in at least one of the other four."


def _rnd(x: float, decimals: int) -> float:
    """The rounding of `report.s` (half up)."""
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def summary(arm: dict) -> dict:
    t = report.story.demo_total(arm["tours"])
    return {"tour_count": t["tour"], "orders_picked": t["order_count"], "metres_walked": _rnd(t["metres"], 1),
            "picking_minutes": _rnd(t["minutes"], 1), "metres_per_order": _rnd(t["metres"] / t["order_count"], 1),
            "minutes_per_order": _rnd(t["minutes"] / t["order_count"], 2), "late_orders": int(arm["late"])}


def path(dc: dict, slots: list[list[float]]) -> list[list[float]]:
    """Corners of the shortest walk that leaves dispatch, visits the slots in order and returns: when changing aisles it uses the
    front or back cross aisle, whichever is shorter (the front on ties); dispatch is reached from the front only."""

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


def condition(arm: dict, lumoda: dict) -> str:
    if arm["passed"]:
        return CONDITION_HELD
    a, b = arm["headline_late"], lumoda["headline_late"]
    sentences = [CONDITION_FAILED, "The late counts are for the whole measured period, not for the hour in the cards: "
                 f"in the first of the five measurements {report.s(a['online'])} online orders and {report.s(a['store'])} store orders were late; "
                 f"at Lumoda these numbers are {report.s(b['online'])} and {report.s(b['store'])}."]
    if a["online"] <= b["online"] and a["store"] <= b["store"]:
        sentences.append(ON_ANOTHER_PATH)
    return " ".join(sentences)


def plan(name: str, arm: dict, dc: dict) -> dict:
    x, y = dc["aisle_x"], dc["bay_y"]
    tours = []
    for t in arm["tours"]:
        slots = [[x[g // len(y)], y[g % len(y)]] for g in t["g"]]
        d = path(dc, slots)
        if abs(_length(d) - t["m"]) > METRE_TOLERANCE:
            raise RuntimeError(f"{name}: drawn path {_length(d):.1f} m, measured {t['m']} m (slots {t['g']})")
        tours.append({"path": d, "slots": slots})
    ordered = sorted(range(len(tours)), key=lambda i: (arm["tours"][i]["m"], i))
    return {"method": METHODS[name][1], "condition": None, "aisles": x, "bays": y, "size": dc["size"], "dispatch": dc["dispatch"],
            "tours": tours, "example": ordered[(len(ordered) - 1) // 2]}


def check_demo(demo: dict) -> list[str]:
    """The demo's three arms; a missing arm or field is a `report.Missing`."""
    arms = list(demo["arms"])
    if len(arms) != 3 or arms[:2] != ["K0", "K2"] or arms[2] not in METHODS:
        raise report.Missing(f"demo.json should hold K0, K2 and one more arm; it has: {', '.join(arms)}")
    for name, arm in demo["arms"].items():
        if missing := [a for a in FIELDS if a not in arm]:
            raise report.Missing(f"demo.json {name}: no {', '.join(missing)} field; first: python -m warehouse_picking.runner measure")
        if not arm["tours"]:
            raise report.Missing(f"demo.json {name}: no tours in the chosen hour, the demo cannot compare")
    return arms


def build(demo: dict, version: str | None = None) -> dict:
    """Content of the demo file: `{version, parameters, notes, results}` (`demo`: output/demo.json)."""
    arms = check_demo(demo)
    results = {}
    for key, name in zip(KEYS, arms, strict=True):
        arm = demo["arms"][name]
        p = plan(name, arm, demo["dc"])
        if name != "K0":
            p["condition"] = condition(arm, demo["arms"]["K0"])
        results[key] = {"summary": summary(arm), "rows": [], "plan": p}
    hours = demo["hours"]
    notes = [HOUR_NOTE.format(f"{hours:02d}:00", f"{hours + 1:02d}:00"), ORDER_NOTE, *([FILL_NOTE] if arms[2] == "K5" else [])]
    return {"version": version if version is not None else _version(),
            "parameters": [{"name": "method", "label": "How are the orders picked?", "values": list(KEYS),
                            "value_labels": {a: METHODS[name][0] for a, name in zip(KEYS, arms)}}],
            "notes": notes, "results": results}


def _version() -> str:
    """Version of the code: the short hash of HEAD (no date: two builds at the same commit are byte for byte the same)."""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=ROOT).stdout.strip()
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
