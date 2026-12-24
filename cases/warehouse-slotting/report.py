"""ALL the numbers of the Warehouse Slotting series (6 articles) are printed here.

    cd cases/warehouse-slotting
    python -m warehouse_slotting.runner search calibrate headline measure
    python report.py > output/report.txt

The published articles take their numbers from the Turkish edition's full run of the same case (its `cikti/rapor.txt`); this report prints the same
sections from an English run. The input is only `output/run.json` and `output/demo.json` (`runner.block_measure`): this file reads no data and runs no arm.
If the files are missing, were written with other code or data, or conservation breaks, not a line goes to stdout; the message goes to stderr, exit code 1.

Definitions:
- **O** one by one (Lumoda's picking rule today), **F** full cart. Every number belongs to one of them; their savings are never added up. Only the section
  WHICH FIRST puts the two together, as separate states measured from the same baseline (O, Lumoda's slotting).
- **Total hours**: picking hours (the engine's picker hours) + moving hours. Every line and table that states a saving states the moving too.
- **Path median**: the number of the articles. Path 0 is the published world.
- **Gap**: the arm's value minus that of Lumoda's slotting under the same method on the same path; paired per path, then the median. So it may not exactly
  equal the difference of the medians or the sum of the medians of its parts. Minus is a saving.
- **Condition**: on each of the five paths, late store orders and late online orders, separately, do not exceed Lumoda's.
- **Headline**: among S1–S5 that pass the condition, the one with the fewest median total hours, separately per method. The comparison arms are not candidates.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import statistics
import sys
from collections.abc import Callable, Mapping
from decimal import ROUND_HALF_UP, Decimal
from functools import cached_property
from pathlib import Path

import pandas as pd

from warehouse_picking.constants import MAX_ORDERS, SORTING_SEC
from warehouse_picking.engine import CART_VOLUME_DM3, SEARCH_SEC
from warehouse_picking.measure import Condition
from warehouse_slotting import calibration as calibration_rule
from warehouse_slotting import constants as sb
from warehouse_slotting import engine as ls
from warehouse_slotting import measure, moving, runner, story

RUN = Path(__file__).resolve().parent / "output" / "run.json"
LADDER, COMPARISON = sb.ARM_ORDER, sb.COMPARISON
ARMS = LADDER + COMPARISON
NAMES = {"S0": "S0 Lumoda", "S1": "S1 Near", "S2": "S2 Near and low", "S3": "S3 Worth moving", "S4": "S4 In-season moves", "S5": "S5 Together",
         "no_moves": "No-moves Lumoda", "level_only": "Level only", "foresight": "Foresight", runner.UNLIMITED: "S5, no limit on swaps"}
METHOD = {"O": "O, one by one", "F": "F, full cart"}
HOURS, WORK = "picker_hours", "uncongested_hours"
LATE_S, LATE_O = "missed_cutoff_store", "missed_cutoff_online"
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
REFILL_LIMIT = 5  # %
Field = str | Callable[[Mapping], float]


class Missing(Exception):
    """The input the report rests on is missing or stale (stderr, exit code 1)."""


# ---------------------------------------------------------------------------
# Format (the rules of the picking case's report)
# ---------------------------------------------------------------------------


def _none(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _is_zero(text: str) -> bool:
    return not text.strip("−-+0.,%")


def s(x, decimals: int = 0) -> str:
    """An English number, half up: 1,234,567 · 0.55 · −3.2 (a negative that rounds to zero has no sign)."""
    if _none(x):
        return "—"
    x = Decimal(repr(float(x)) if isinstance(x, float) else str(x)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    text = f"{x:,.{decimals}f}"
    return text.lstrip("-") if _is_zero(text) else text.replace("-", "−")


def pct(x, decimals: int = 1) -> str:
    """A percentage, x already a percentage: 1.234 → 1.2%; negative → −3.2%."""
    return "—" if _none(x) else s(x, decimals) + "%"


def _plus(text: str) -> str:
    return text if text[0] in "−—" or _is_zero(text) else "+" + text


def signed(x, decimals: int = 0) -> str:
    return _plus(s(x, decimals))


def signed_pct(x, decimals: int = 1) -> str:
    return _plus(pct(x, decimals))


def dated(identity: str) -> str:
    k = str(identity).replace("-", "")
    return f"{k[:4]}-{k[4:6]}-{k[6:]}"


def ordinal(n: int) -> str:
    return s(n) + ("th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th"))


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def subheading(text: str) -> None:
    print(f"\n--- {text} ---")


def table(headers: list[str], rows: list[list[str]]) -> None:
    widths = [max(map(len, column)) for column in zip(headers, *rows, strict=True)]
    for r in (headers, *rows):
        print("  " + "  ".join(c.ljust(g) for c, g in zip(r, widths)).rstrip())


# ---------------------------------------------------------------------------
# Calculations (from run.json only)
# ---------------------------------------------------------------------------


mid = measure.median_


def congestion(k: Mapping) -> float:
    return k[HOURS] - k[WORK]


PARTS: tuple[tuple[str, Field], ...] = (("walking", "walk_hours"), ("search and picking", "search_pick_hours"), ("sorting", "sorting_hours"),
                                        ("congestion", congestion))


class Measured:
    """An arm measured under one method (the whole window or one year)."""

    def __init__(self, x: Mapping, year: str | None = None):
        def paths(d):
            return {int(y): o for y, o in d.items()}
        k = x if year is None else x["years"][year]
        nights, decisions = measure.night_table(x["nights"]), x["decisions"]
        if year is not None:
            nights = nights[nights.date.dt.year == int(year)].reset_index(drop=True)
            decisions = [o for o in decisions if o["date"][:4] == year]
        self.x, self.result = x, measure.Result(paths(k["breakdown"]), paths(k["working"]), nights, decisions, x["digest"])

    @property
    def nights(self) -> pd.DataFrame:
        return self.result.nights

    @cached_property
    def moving(self) -> float:
        return moving.hours(self.nights)

    def total(self, minutes: float = sb.MOVE_MIN) -> dict[int, float]:
        return measure.totals(self.result, minutes)

    def get(self, field: Field) -> dict[int, float]:
        """A field of the breakdown per path, or a calculation from it."""
        return {y: k[field] if isinstance(field, str) else field(k) for y, k in self.result.breakdown.items()}

    def med(self, field: Field) -> float:
        return mid(self.get(field))

    def working(self, field: str) -> dict[int, float]:
        return {y: c[field] for y, c in self.result.working.items()}


def field_gap(o: Measured, base: Measured, field: Field) -> float:
    return mid(measure.gap(o.get(field), base.get(field)))


def hours_gap(o: Measured, base: Measured, minutes: float = sb.MOVE_MIN) -> dict[int, float]:
    return measure.gap(o.total(minutes), base.total(minutes))


def ratio(share: Mapping[int, float], denominator: Mapping[int, float]) -> float:
    """The median of the percentage shares per path; NaN if a path has a zero denominator."""
    return statistics.median(100 * share[y] / denominator[y] for y in denominator) if all(denominator.values()) else float("nan")


def condition_of(o: Measured, s0: Measured) -> Condition:
    return measure.condition(o.result.breakdown, s0.result.breakdown)


def condition_text(k: Condition) -> str:
    if k.passed:
        return "the condition holds on all five paths"
    excess = [f"excess of late {name} orders " + ", ".join(f"path {y} +{s(n)}" for y, n in a.items())
              for name, a in (("store", k.excess_store), ("online", k.excess_online)) if a]
    return f"the condition holds on {k.paths_held}/{len(sb.PATHS)} paths; " + "; ".join(excess)


PATH_WORDS = dict(enumerate(("no", "one", "two", "three", "four", "five")))


def direction(f: Mapping[int, float]) -> str:
    """The sign of the gap on the paths."""
    minus, plus = sum(x < 0 for x in f.values()), sum(x > 0 for x in f.values())
    if max(minus, plus) == len(f):
        return f"{'minus (a saving)' if minus else 'plus (a loss)'} on all {PATH_WORDS.get(len(f), s(len(f)))} paths"
    return f"the sign changes with the path: minus on {minus} paths, plus on {plus} paths"


def gap_text(o: Measured, base: Measured, percent_base: Measured | None = None) -> str:
    """The one way a saving is written: the gap in total hours and its percentage (of `percent_base`, by default of `base`), picking and moving."""
    f = hours_gap(o, base)
    return (f"{signed(mid(f))} hours ({signed_pct(ratio(f, (percent_base or base).total()))}); picking {signed(field_gap(o, base, HOURS))}, "
            f"moving {signed(o.moving - base.moving)}")


def by_path(f: Mapping[int, float]) -> str:
    return ", ".join(f"path {y} {signed(x)}" for y, x in f.items())


def parts_text(o: Measured, base: Measured) -> str:
    return ", ".join(f"{name} {signed(field_gap(o, base, a))}" for name, a in PARTS)


class Data:
    def __init__(self, k: dict, demo: dict):
        self.k, self.demo = k, demo
        self.years = sorted(k["arms"]["O"]["S0"]["years"])
        self.o = {y: {name: Measured(k["arms"][y][name]) for name in ARMS} for y in sb.METHODS}
        self.year = {(y, year): {name: Measured(k["arms"][y][name], year) for name in ARMS} for y in sb.METHODS for year in self.years}
        self.condition = {y: {name: condition_of(x[name], x["S0"]) for name in ARMS} for y, x in self.o.items()}
        self.arm, self.passing = {}, {}
        for y, x in self.o.items():
            self.arm[y], self.passing[y] = measure.headline_arm({name: a.result for name, a in x.items()})
        self.told = {y: arm or "S4" for y, arm in self.arm.items()}  # without a headline, the shares and the sensitivity describe S4
        self.days = k["window"]["headline"]["days"]


def read(path: Path) -> Data:
    demo_path = path.with_name("demo.json")
    for y in (path, demo_path):
        if not y.exists():
            raise Missing(f"{y} is missing; first: python -m warehouse_slotting.runner {' '.join(runner.BLOCKS)}")
    k, d = (json.loads(y.read_text(encoding="utf-8")) for y in (path, demo_path))
    r = runner.Runner(path.parent)
    old = [name for name, x in r.keys.items() if k["keys"].get(name) != x]
    old += [name for name, x in (("run", k), ("search", k["search"]), ("calibration", k["calibration"])) if x["key"] != r._json_key(name)]
    if d.get("key") != k["key"]:
        old.append("demo")
    if old:
        raise Missing(f"{path} is stale: its {', '.join(old)} key differs from today's")
    return Data(k, d)


def methods(v: Data):
    """(method, its arms, S0); every section writes the two methods under separate headings."""
    for y in sb.METHODS:
        subheading(METHOD[y])
        yield y, v.o[y], v.o[y]["S0"]


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def discovery(v: Data) -> None:
    heading("DISCOVERY")
    x, p, d = v.o["O"]["S0"].result.breakdown[0], v.k["window"]["headline"], v.k["dc"]
    online = 100 * x["lines_online"] / x["lines"]
    print(f"  headline window {sb.HEADLINE[0]} … {sb.HEADLINE[1]}, {s(p['days'])} days, {len(sb.PATHS)} paths; no setting was tried on this window")
    print(f"  {s(x['order'])} orders in the window ({s(x['orders_online'])} online orders, {s(x['orders_store'])} store orders), {s(p['lines'])} pick lines; "
          f"{s(x['orders_online'] / p['days'])} online orders and {s(p['lines'] / p['days'])} lines a day")
    print(f"  share of online orders in the pick lines {pct(online)}, share of store orders {pct(100 - online)}")
    print(f"  {s(d['slots'])} pick slots in the warehouse: {s(d['aisles'])} aisles, {s(d['bays'])} bays per aisle, {s(d['levels'])} levels per bay, {s(d['slots_per_level'])} slots per level; one product per slot, one slot per product")
    print(f"  calibration window {sb.CAL[0]} … {sb.CAL[1]}, path 0 only; history window {sb.HISTORY[0]} … {sb.HISTORY[1]}, only read")
    table(["period", "days", "products in the slotting"], [[f"{dated(a['start'])} … {dated(a['end'])}", s(a["days"]), s(a["products"])] for a in d["periods"]])


def lumoda(v: Data) -> None:
    heading("LUMODA")
    ip, g = v.k["scene"]["top_share"], v.o["O"]["S0"].nights
    print("  S0 = Lumoda's published slotting: at the start of every season all products are placed again by subcategory and product code, without looking at the rate of sale")
    share = v.o["O"]["S0"].x["spread"]["level"]
    print("  share of the lines on each shelf level under Lumoda: " + ", ".join(f"level {i} {pct(100 * a)}" for i, a in enumerate(share, 1)) + " (1 is the floor, 4 the top shelf)")
    print(f"  share of the lines of the {s(100 * story.TOP_SHARE)}% of products wanted most, by period: " + ", ".join(pct(100 * a) for a in ip["periods"]))
    first, *others = v.k["dc"]["periods"]
    short = bool(others) and first["days"] < min(a["days"] for a in others)
    enlarges = bool(others) and ip["without_lines"][0] > 0 and ip["periods"][0] > max(ip["periods"][1:])
    print(f"  the earliest of these shares is from {'a short period' if short else 'the first period of the window'}: {s(first['days'])} days; "
          f"of the {s(first['products'])} products on its list, {s(ip['without_lines'][0])} have no line at all in those days{', which also makes the share larger' if enlarges else ''}. "
          "Products without a line, by period: " + ", ".join(map(s, ip["without_lines"])))
    print(f"  share of the lines of the {s(100 * story.TOP_SHARE)}% of products wanted most, over the whole window: {pct(100 * ip['window'])}")
    print(f"  the levels on which Lumoda keeps the lines of the {s(100 * story.TOP_SHARE)}% of products wanted most: " + ", ".join(f"level {i} {pct(100 * a)}" for i, a in enumerate(ip["level"], 1)))
    print(f"  Lumoda places the products again at {len(g)} season starts in the window, products moved: " + "; ".join(f"{t:%Y-%m-%d} {s(n)}" for t, n in zip(g.date, g.products))
          + f"; moving in total {s(v.o['O']['S0'].moving, 1)} hours")
    print("  Lumoda has no transition night in the headline window (it does not change its slotting on the first day); closed loops in its moves: " + s(int(g.loops.sum())))
    for y, _, s0 in methods(v):
        x = s0.result.breakdown[0]
        print(f"  under Lumoda's slotting {s(mid(s0.total()))} hours in total: picking {s(s0.med(HOURS))} ({s(s0.med(HOURS) / v.days, 1)} a day), moving {s(s0.moving, 1)}")
        print("  shares of the picking hours: " + ", ".join(f"{name} {pct(ratio(s0.get(a), s0.get(HOURS)))} ({s(s0.med(a))} hours)" for name, a in PARTS))
        print(f"  {s(x['tour'])} tours, {s(x['lines'] / x['tour'], 1)} lines per tour ({s(x['lines_online'] / x['tours_online'], 1)} lines and "
              f"{s(x['orders_online'] / x['tours_online'], 1)} orders on an online tour); walking {s(x['walk_m'] / 1000)} km, {s(x['walk_m'] / x['lines'], 1)} m per line")
        print(f"  late store orders {s(s0.med(LATE_S))}, late online orders {s(s0.med(LATE_O))} (path median)")


def slot_cost(v: Data) -> None:
    heading("THE COST OF A SLOT")
    e, m, alpha = v.k["search"]["estimate"], v.k["dc"]["round_trip_m"], {y: v.k["calibration"]["chosen"][y]["alpha"] for y in sb.METHODS}
    sec = e["level_sec"]
    print("  cost = alpha × time from the dispatch area to the slot and back + search time on that level; seconds per line")
    print("  search time was estimated from the warehouse's own tour records, per line: " + ", ".join(f"level {i} {s(x, 2)} sec" for i, x in enumerate(sec, 1)))
    print("  the same times with one decimal: " + ", ".join(f"level {i} {s(x, 1)} sec" for i, x in enumerate(sec, 1)))
    print(f"  estimate: {s(e['tour'])} tours, r² {s(e['r2'], 3)}; walking {s(e['walk_sec_m'], 2)} sec per metre, picking {s(e['unit_sec'], 2)} sec per unit")
    print(f"  the search for a line on the top shelf is {s(sec[3] - sec[0], 1)} sec longer than on the floor, {s(sec[3] / sec[0], 1)} times as long")
    print("  the engine's true median, for comparison only (the methods do not see it, and the estimate was not corrected with it): "
          + ", ".join(f"level {i} {s(x, 1)} sec" for i, x in sorted(SEARCH_SEC.items()) if i <= story.TOP_LEVEL))
    print(f"  from the dispatch area to a slot and back: shortest {s(m['shortest'], 1)} m, median {s(m['median'], 1)} m, longest {s(m['longest'], 1)} m")
    walk = {name: x * e["walk_sec_m"] for name, x in m.items()}
    print(f"  a single-line tour pays the whole distance: {s(walk['shortest'], 1)} sec at the nearest slot, {s(walk['longest'], 1)} sec at the farthest, a range of {s(walk['longest'] - walk['shortest'], 1)} sec")
    rows = []
    for name, a in (("single-line tour", 1.0), *((f"{METHOD[y]}, chosen alpha", alpha[y]) for y in sb.METHODS)):
        range_ = a * (walk["longest"] - walk["shortest"])
        rows.append([name, s(a, 2), *(s(a * walk[u] + sec[i], 1) for u, i in (("shortest", 0), ("shortest", 3), ("longest", 0), ("longest", 3))),
                     s(range_, 1), s(sec[3] - sec[0], 1), s(range_ / (sec[3] - sec[0]), 1)])
    print("  the cost of a line (sec) at the four extreme slots, the most that distance and height change per line (sec), and the ratio of the two. "
          "It is the ratio of the extremes of the formula, not of a measured saving:")
    table(["", "alpha", "nearest, floor", "nearest, top", "farthest, floor", "farthest, top", "range of distance", "range of height", "distance / height"], rows)
    for y in sb.METHODS:
        x = v.o[y]["S0"].result.breakdown[0]
        print(f"  {METHOD[y]}: chosen alpha {s(alpha[y], 1)}, the cost formula charges a line {s(100 * alpha[y])}% of the round trip. Calibration chose this weight, it is not a measurement; "
              f"under Lumoda's slotting the measured share is {pct(measured_share(v.o[y]['S0']))}. A tour there has {s(x['lines'] / x['tour'], 1)} lines on average")
    subheading("How far from the door and on which level the lines are, by arm")
    print("  mean round trip per line: the distance (m) of the product's slot from the dispatch area and back, weighted by lines; the level columns are the shares of the lines")
    table(["method", "arm", "mean round trip m", *(f"level {i}" for i in range(1, 5))],
          [[y, NAMES[name], s(d["round_trip_m"], 1), *(pct(100 * a) for a in d["level"])] for y in sb.METHODS for name, o in v.o[y].items()
           for d in (o.x["spread"],)])
    print("  how much of the round trip a line walks, measured share = metres walked per line / mean round trip per line (path median):")
    table(["method", "arm", "m walked per line", "measured share"],
          [[y, NAMES[name], s(o.med(lambda k: k["walk_m"] / k["lines"]), 1), pct(measured_share(o))] for y in sb.METHODS for name, o in v.o[y].items()])


def measured_share(o: Measured) -> float:
    """Metres walked per line / mean round trip per line, as a percentage, path median."""
    return 100 * o.med(lambda k: k["walk_m"] / k["lines"]) / o.x["spread"]["round_trip_m"]


def _value(x) -> str:
    if isinstance(x, (list, tuple)):
        return ", ".join(map(_value, x))
    return x if isinstance(x, str) else s(x, 0 if float(x).is_integer() else 2)


def _h(h) -> str:
    return f"{s(h)} days" if h else "end of period"


def _not_tried_more_often(v: Data, y: str) -> bool:
    k = v.k["calibration"]
    return "p" in k["at_the_edge"][y] and k["chosen"][y]["p"] == min(sb.P_GRID)


def parameters(v: Data) -> None:
    heading("PARAMETERS")
    for name, x in v.k["parameters"].items():
        print(f"  {name}: {_value(x)}" + (" (0: end of period)" if name == "H_GRID" else ""))
    for y in sb.METHODS:
        a, edge = v.k["calibration"]["chosen"][y], v.k["calibration"]["at_the_edge"][y]
        print(f"  chosen setting, {METHOD[y]}: alpha {s(a['alpha'], 2)}, p {s(a['p'])} (a moving night every {s(a['p'])} weeks within the season), h {_h(a['h'])} (the horizon of those nights); "
              + (f"at the edge of the grid: {', '.join(edge)}" if edge else "no value at the edge of the grid"))
        if _not_tried_more_often(v, y):
            print(f"  {METHOD[y]}: moving more often was not tried; p is the first value of the grid, and moving more than once a week may be better")
    print(f"  rate-of-sale window W: {s(v.k['search']['w'])} weeks, the same in every arm and both methods")
    print(f"  moving: {s(sb.MOVE_MIN)} minutes per product + the walk between the two slots ({s(ls.WALK_SPEED, 1)} m/sec); {s(sb.MOVE_MIN)} minutes more per closed loop; "
          f"the {s(sb.MOVE_MIN)} minutes are an assumption, not a measurement")
    print(f"  full cart: carts of at most {s(MAX_ORDERS)} orders in order of arrival, the earliest cutoff first; cart {s(CART_VOLUME_DM3)} dm³, sorting {s(SORTING_SEC)} sec per line")
    print(f"  S5 makes at most {s(sb.MAX_SWAPS)} swaps in one night")


def calibration(v: Data) -> None:
    heading("CALIBRATION")
    k, a = v.k["calibration"], v.k["search"]
    print(f"  {sb.CAL[0]} … {sb.CAL[1]}, path 0 only. Rule: of the settings whose two late counts do not exceed Lumoda's, the one with the fewest total hours (picking + moving); "
          "if there is none, the one whose larger ratio is the smallest. Alpha is chosen on S2, p and h on S4; the other arms use the same")
    headers = ["arm", "alpha", "p", "h", "picking", "moving", "total", "gap", "late store", "late online", "condition"]
    for y in sb.METHODS:
        s0 = k["s0"][y]
        ts = s0["picking_hours"] + s0["moving_hours"]
        subheading(f"{METHOD[y]}: choice of the setting")
        print(f"  Lumoda: {s(ts)} hours in total (picking {s(s0['picking_hours'])}, moving {s(s0['moving_hours'], 1)}), late store {s(s0['late_store'])}, late online {s(s0['late_online'])}")

        def row(name: str, r: Mapping, ts=ts) -> list[str]:
            fields = runner.FIELDS_READ.get(name, ())
            return [NAMES[name], s(r["alpha"], 2) if "alpha" in fields else "", *((s(r["p"]), _h(r["h"])) if "p" in fields else ("", "")),
                    s(r["picking_hours"]), s(r["moving_hours"], 1), s(r["hours"]), signed_pct(100 * (r["hours"] / ts - 1)), s(r["late_store"]), s(r["late_online"]),
                    "yes" if r["passed"] else "no"]
        for name, block in (("S2", k["alpha"][y]), ("S4", k["ph"][y])):
            table([*headers, ""], [[*row(name, r), "chosen" if i == block["position"] else ""] for i, r in enumerate(block["table"])])
            if not block["held"]:
                print(f"  {name}: the condition did not hold")
        print("  after the choice, for information, with the same setting:")
        b = k["info"][y]
        table([*headers, "swaps", "most swaps in one night"], [[*row(name, r), s(r["swaps"]), s(r["most_swaps"])] for name, r in b.items()])
        e, f = b["S5"], b[runner.UNLIMITED]
        print(f"  {y}, does the limit on swaps hide the result of S5: with the limit {s(e['hours'])} hours in total (moving {s(e['moving_hours'])}), without it "
              f"{s(f['hours'])} hours (moving {s(f['moving_hours'])}); without − with {signed(f['hours'] - e['hours'])}")
    subheading("The rate-of-sale window W")
    print("  every Monday, the error of predicting the lines of the next 28 days with the mean of the last W weeks (Σ|expected − actual| / Σ actual); only this table chooses W")
    table(["W weeks", "error", ""], [[s(r["w"]), pct(100 * r["error"]), "chosen" if r["w"] == a["w"] else ""] for r in a["w_table"]])
    print(f"  the same measure at the start of the season, from the night of {sb.CAL[0]} to {sb.CAL[1]}; it chooses nothing:")
    classes, start = {"with_history": "with a history", "new": "new", "other": "other"}, {(r["w"], r["class"]): r["error"] for r in a["season_start"]}

    def h(x):
        return pct(None if x is None else 100 * x)
    table(["W weeks", *(f"{classes[c]}, error" for c in measure.CLASSES)], [[s(w), *(h(start[w, c]) for c in measure.CLASSES)] for w in sorted({w for w, _ in start})])
    print("  over the next 28 days, with the chosen W: " + "; ".join(f"error of products {classes[r['class']]} {h(r['error'])}" for r in a["four_weeks"]))
    best = min((w for w, c in start if c == "with_history"), key=lambda w: start[w, "with_history"])
    print(f"  over the long horizon (start of the season) W = {s(best)} weeks gives the least error ({h(start[best, 'with_history'])}); the chosen W = {s(a['w'])} gives {h(start[a['w'], 'with_history'])}. "
          "The rule was written beforehand, so W was not changed")


MAIN_HEADERS = ["arm", "picking", "moving", "total", "gap hours", "gap", "walking", "search and picking", "sorting", "congestion", "km", "tours", "products moved",
                "late store", "late online", "paths held", "hours after the shift"]


def main_row(name: str, o: Measured, s0: Measured) -> list[str]:
    f = hours_gap(o, s0)
    return [name, s(o.med(HOURS)), s(o.moving, 1), s(mid(o.total())), signed(mid(f)), signed_pct(ratio(f, s0.total())), *(s(o.med(a)) for _, a in PARTS),
            s(o.med("walk_m") / 1000), s(o.med("tour")), s(int(o.nights.products.sum())), s(o.med(LATE_S)), s(o.med(LATE_O)),
            f"{condition_of(o, s0).paths_held}/{len(sb.PATHS)}", s(mid(o.working("worked_after_hours")))]


def main_table(v: Data) -> None:
    heading("MAIN TABLE")
    print("  headline window, path median. Total = picking + moving; the gap is to Lumoda's slotting under the same method, paired per path. O and F are read separately")
    for y, x, s0 in methods(v):
        table(MAIN_HEADERS, [main_row(NAMES[name], o, s0) for name, o in x.items()])
        print("  the ladder is S0–S5; the last three are comparison arms, not candidates for the headline")
        for name in ARMS[1:]:
            print(f"  {y}, {NAMES[name]}: gap to Lumoda {gap_text(x[name], s0)}; {condition_text(v.condition[y][name])}")


def paths(v: Data) -> None:
    heading("PATHS")
    for y, x, s0 in methods(v):
        base = s0.total()
        for name, o in x.items():
            t, f = o.total(), hours_gap(o, s0)
            print(f"  {y}, {NAMES[name]}:")
            table(["path", "picking", "moving", "total", "gap hours", "gap", "late store", "late online"],
                  [[str(i), s(k[HOURS]), s(o.moving, 1), s(t[i]), signed(f[i]), signed_pct(100 * f[i] / base[i]), s(k[LATE_S]), s(k[LATE_O])] for i, k in o.result.breakdown.items()])


def headline(v: Data) -> None:
    heading("HEADLINE")
    print("  of the ladder arms (S1–S5) that pass the condition, the one with the fewest median total hours, separately per method")
    for y, x, s0 in methods(v):
        if (arm := v.arm[y]) is None:
            print(f"  {y}: no arm passes the condition: no saving under this condition")
            continue
        o, order = x[arm], v.passing[y]
        f = hours_gap(o, s0)
        print(f"  {y} headline arm: {NAMES[arm]}; {s(mid(o.total()))} hours in total (picking {s(o.med(HOURS))}, moving {s(o.moving, 1)}), Lumoda {s(mid(s0.total()))}")
        print(f"  {y} headline gap: {gap_text(o, s0)}; {s(mid(f) / v.days, 1)} hours a day after the moving is paid for")
        print(f"  parts of the picking gap: {parts_text(o, s0)} hours (moving separately {signed(o.moving - s0.moving)})")
        print(f"  total gap path by path (moving included): {by_path(f)}; {direction(f)}")
        print(f"  late store {s(o.med(LATE_S))} (Lumoda {s(s0.med(LATE_S))}), late online {s(o.med(LATE_O))} (Lumoda {s(s0.med(LATE_O))})")
        print(f"  arms that pass the condition, fewest total hours first: {', '.join(NAMES[name] for name in order)}")
        if len(order) > 1:
            print(f"  {y}, between the headline arm and the second ({NAMES[order[1]]}): {gap_text(o, x[order[1]], s0)}; {direction(hours_gap(o, x[order[1]]))}")


def years(v: Data) -> None:
    heading("YEARS")
    for y in sb.METHODS:
        arm, best = v.told[y], []
        for year in v.years:
            x = v.year[y, year]
            s0 = x["S0"]
            best.append(min(LADDER[1:], key=lambda name, x=x: mid(x[name].total())))
            subheading(f"{METHOD[y]}, {year}")
            table(["arm", "picking", "moving", "total", "gap hours", "gap", "late store", "late online", "paths held"],
                  [[NAMES[name], s(o.med(HOURS)), s(o.moving, 1), s(mid(o.total())), signed(mid(f)), signed_pct(ratio(f, s0.total())),
                    s(o.med(LATE_S)), s(o.med(LATE_O)), f"{condition_of(o, s0).paths_held}/{len(sb.PATHS)}"] for name, o in x.items() for f in (hours_gap(o, s0),)])
            print(f"  {y} {year}, {NAMES[arm]}: {gap_text(x[arm], s0)}; {condition_text(condition_of(x[arm], s0))}")
            for a, b in STEPS:
                print(f"  {y} {year}, {b} − {a}: {gap_text(x[b], x[a], s0)}; {direction(hours_gap(x[b], x[a]))}")
        print(f"  {y}: the ladder arm with the fewest total hours (moving included), year by year: " + ", ".join(f"{year} {NAMES[name]}" for year, name in zip(v.years, best))
              + ("; the same" if len(set(best)) == 1 else "; it changes from year to year"))


STEPS = tuple(zip(LADDER, LADDER[1:]))
STEP_WORDS = {"S1": "bringing the best sellers near the door", "S2": "counting the height of the shelf too", "S3": "leaving a product in place at the start of the season if the move is not worth it",
              "S4": "moving within the season too", "S5": "putting products wanted together side by side"}


def steps(v: Data) -> None:
    heading("S1–S5")
    print("  step: the arm minus the arm before it, paired per path, then the median; moving hours are included. Share: the step as a ratio of the headline arm's gap to Lumoda: "
          "a negative share says the step reduces the saving; a step after the headline arm is not part of its saving (—). Median shares may not add up to exactly 100")
    for y, x, s0 in methods(v):
        arm = v.told[y]
        saving, rows = hours_gap(x[arm], s0), []
        for a, b in STEPS:
            f = hours_gap(x[b], x[a])
            rows.append([f"{b} − {a}", signed(mid(f)), signed_pct(ratio(f, s0.total())), signed(field_gap(x[b], x[a], HOURS)), signed(x[b].moving - x[a].moving),
                         pct(ratio(f, saving)) if LADDER.index(b) <= LADDER.index(arm) else "—", *(signed(f[i]) for i in f)])
        table(["step", "gap hours", "% of Lumoda", "picking gap", "moving gap", f"share of the saving of {arm}", *(f"path {i}" for i in sb.PATHS)], rows)
        for a, b in STEPS:
            print(f"  {y}, {b} − {a} ({STEP_WORDS[b]}): {gap_text(x[b], x[a], s0)}; {direction(hours_gap(x[b], x[a]))}")
            print(f"    {y}, {b} − {a}, parts of the picking gap: {parts_text(x[b], x[a])}; moving separately {signed(x[b].moving - x[a].moving)}; walking "
                  f"{signed(field_gap(x[b], x[a], 'walk_m') / 1000)} km")


def distance_or_height(v: Data) -> None:
    heading("DISTANCE OR HEIGHT")
    print("  the parts of the picking hours: walking changes with distance, search and picking with height; congestion falls when fewer people are in the warehouse. "
          "The level-only arm changes neither aisle nor bay: it is the clean lower bound of the share of height")
    for y, x, s0 in methods(v):
        arm, rows = v.told[y], []
        for a, b in dict.fromkeys((("S1", "S0"), ("S2", "S1"), ("S2", "S0"), ("level_only", "S0"), (arm, "S0"))):
            f = hours_gap(x[a], x[b])
            rows.append([f"{NAMES[a]} − {NAMES[b]}", *(signed(field_gap(x[a], x[b], p)) for _, p in PARTS), signed(field_gap(x[a], x[b], HOURS)),
                         signed(x[a].moving - x[b].moving), signed(mid(f)), signed_pct(ratio(f, s0.total()))])
        table(["gap, hours", *(name for name, _ in PARTS), "picking", "moving", "total", "% of Lumoda"], rows)
        for name in dict.fromkeys(("S1", "S2", "level_only", arm)):
            walk, search_, work = (measure.gap(x[name].get(a), s0.get(a)) for a in ("walk_hours", "search_pick_hours", WORK))
            print(f"  {y}, {NAMES[name]} − Lumoda, uncongested work {signed(mid(work))} hours: share of walking {pct(ratio(walk, work))}, share of search and picking {pct(ratio(search_, work))} "
                  f"(moving separately {signed(x[name].moving - s0.moving)}); " + ("the larger part is walking" if mid(walk) < mid(search_) else "the larger part is search and picking"))
        print(f"  {y}, level only: {gap_text(x['level_only'], s0)}; {direction(hours_gap(x['level_only'], s0))}; {condition_text(v.condition[y]['level_only'])}")


def comparison(v: Data) -> None:
    heading("COMPARISON ARMS")
    print("  no-moves Lumoda: a product that stays keeps its place, a new product enters the empty slots in Lumoda's order; it knows nothing of the rate of sale. Foresight: S2 knowing the actual "
          "lines of the period in advance; it is not an upper bound")
    for y, x, s0 in methods(v):
        arm = v.told[y]
        for words, a, b in (("not placing everything again each season, no moves − Lumoda", "no_moves", "S0"), (f"placing by rate of sale and moving, {NAMES[arm]} − no moves", arm, "no_moves"),
                            ("a better forecast at the start of the season, foresight − S2", "foresight", "S2"), ("foresight − Lumoda", "foresight", "S0"), (f"{NAMES[arm]} − foresight", arm, "foresight"),
                            ("level only − Lumoda", "level_only", "S0")):
            print(f"  {y}, {words}: {gap_text(x[a], x[b], s0)}; {direction(hours_gap(x[a], x[b]))}")
        for name in COMPARISON:
            print(f"  {y}, {NAMES[name]}: {condition_text(v.condition[y][name])}")
    print("  foresight − S2 also depends on the chosen W: at the start of the season a longer rate-of-sale window had less error (CALIBRATION)")


def sensitivity(v: Data) -> None:
    heading("SENSITIVITY TO MOVING")
    print("  the minutes per move change, the plans stay the same (the walk and the closed loops are always counted); the gap is the path median, the break-even is linear between two neighbouring points")
    minutes = sb.MOVE_GRID
    for y, x, s0 in methods(v):
        arm = v.told[y]
        three = (("S4 − S3 (moving within the season)", x["S4"], x["S3"]), (f"{arm} − Lumoda", x[arm], s0), (f"{arm} − no-moves Lumoda", x[arm], x["no_moves"]))
        gaps = [{d: mid(hours_gap(a, b, d)) for d in minutes} for _, a, b in three]
        table(["gap hours (picking + moving)", *(f"{s(d)} min" for d in minutes)], [[name, *(signed(f[d]) for d in minutes)] for (name, _, _), f in zip(three, gaps)])
        for (name, _, _), f in zip(three, gaps):
            even = measure.break_even(f)
            print(f"  {y}, {name}: " + (f"break-even at {s(even, 1)} minutes of moving per product" if even is not None else
                                        f"no zero crossing, from {s(minutes[0])} to {s(minutes[-1])} minutes the gap is always {'minus (a saving)' if f[minutes[0]] < 0 else 'plus (a loss)'}"))
        passing = v.passing[y] or list(LADDER[1:])
        print(f"  {y}: with the same plans, the arm with the fewest total hours among those {'that pass the condition' if v.passing[y] else 'on the ladder'}, by minutes per move: "
              + ", ".join(f"{s(d)} min {NAMES[min(passing, key=lambda name, d=d: mid(x[name].total(d)))]}" for d in minutes))
        o, f0, f2 = x[arm], hours_gap(x[arm], s0, 0), hours_gap(x[arm], s0)
        print(f"  {y}, {NAMES[arm]} − Lumoda: {signed(mid(f0))} hours with 0 minutes of moving per product, {signed(mid(f2))} hours with {s(sb.MOVE_MIN)} minutes")
        less = o.moving - s0.moving
        print(f"  {y}, {NAMES[arm]} moves {s(int(o.nights.products.sum()))} products in the window, Lumoda {s(int(s0.nights.products.sum()))}; moving hours {s(o.moving, 1)} and {s(s0.moving, 1)}. "
              + (f"Share of the saving that comes from moving less {pct(ratio({i: less for i in f2}, f2))}" if less < 0 else
                 "No part of the saving comes from moving less: it moves more than Lumoda, and all of the saving is in picking"))


def moving_nights(v: Data) -> None:
    heading("MOVING NIGHTS")
    limits_ = {dated(a["start"]) for a in v.k["dc"]["periods"][1:]}
    print("  transition night: the first night of the window, from Lumoda's slotting to the arm's own arrangement. Season starts: the period boundaries in the window. Closed loop: "
          "moves that come back to occupied slots (like two products swapping), which need one extra move")
    for y, x, _ in methods(v):
        rows = []
        for name, o in x.items():
            g = o.nights
            boundary = g.date.dt.strftime("%Y-%m-%d").isin(limits_)
            rows.append([NAMES[name], *(h for p in (g[g.transition], g[~g.transition & boundary], g[~g.transition & ~boundary]) for h in (s(int(p.products.sum())), s(moving.hours(p), 1))), s(len(g)),
                         s(int(g.products.sum())), s(int(g.loops.sum())), s(g.walk_m.sum() / 1000), s(o.moving, 1)])
        table(["arm", "transition night products", "transition night hours", "season starts products", "season starts hours", "in-season products", "in-season hours", "moving nights",
               "products moved", "closed loops", "moving km", "moving hours"], rows)
        for name, o in x.items():
            if (d := o.x["transition"])["moved"]:
                print(f"  {y}, {NAMES[name]}, transition night: {s(d['moved'])} products are moved; of the {s(d['listed'])} products on the period's list, {s(d['not_expected'])} have 0 lines expected "
                      f"until the end of the period, and {s(d['moved_not_expected'])} of those moved are among them")
    subheading("Moving as the decision counts it and as measured")
    print("  the arms that price moving (S3–S5) charge every move one by one when they decide; the measurement is the net difference between the night's old and new slotting. "
          "The arm sees its own moving as more expensive than it is")
    rows = []
    for y in sb.METHODS:
        for name in ("S3", "S4", "S5"):
            o = v.o[y][name]
            first = o.x["decisions"][0]
            rows.append([y, NAMES[name], s(o.x["decision_hours"], 1), s(o.moving, 1), s(o.x["decision_hours"] / o.moving, 2) if o.moving else "—",
                         s((first["move_sec"] + first["swap_sec"]) / 3600, 1), s(moving.hours(o.nights[o.nights.transition]), 1)])
    table(["method", "arm", "moving hours as decided", "moving hours measured", "ratio", "transition night, as decided", "transition night, measured"], rows)


def aisles(v: Data) -> None:
    heading("AISLES")
    n = v.k["dc"]["aisles"]
    print(f"  share of all lines in the window that falls in the busiest aisle and in the busiest three; spread evenly over {s(n)} aisles, one would get {pct(100 / n)}. "
          "The engine counts congestion over the whole warehouse and does not know the crowd in an aisle")
    for y, x, s0 in methods(v):
        l_, arm = s0.x["aisle"], v.told[y]
        table(["arm", "busiest aisle", "busiest three aisles", "busiest, from Lumoda (points)", "three aisles, from Lumoda (points)"],
              [[NAMES[name], pct(100 * k["busiest"]), pct(100 * k["busiest_three"]), *(signed(100 * (k[a] - l_[a]), 1) for a in ("busiest", "busiest_three"))]
               for name, o in x.items() for k in (o.x["aisle"],)])
        for field, name in (("busiest", "the busiest aisle"), ("busiest_three", "the busiest three aisles")):
            a, b = x[arm].x["aisle"][field], l_[field]
            print(f"  {y}, {NAMES[arm]}: share of {name} {pct(100 * a)}, under Lumoda {pct(100 * b)}: it gathers {'more' if a > b else 'less'} traffic than Lumoda")


def refill_share(o: Measured, s0: Measured) -> tuple[float, float]:
    """The gap in the refill walk in hours (1 m/sec), and its ratio to the gap in total hours (%, path median)."""
    hours = (o.x["refills"]["km"] - s0.x["refills"]["km"]) * 1000 / ls.WALK_SPEED / 3600
    f = hours_gap(o, s0)
    return hours, ratio({i: hours for i in f}, f)


def refills(v: Data) -> None:
    heading("REFILLS")
    t0 = v.o["O"]["S0"].x["refills"]
    print(f"  the walk to refill the slots from the reserve: a product that exceeds the volume of the slot ({s(ls.PICK_SLOT_DM3)} dm³) in a day is refilled as many times as it exceeds it; the slotting does not change the number of refills, "
          f"only the walk. This walk is in no arm's hours; here it is turned into hours at {s(ls.WALK_SPEED, 1)} m/sec")
    print(f"  number of refills {s(t0['refills'])}, the same in every arm; under Lumoda {s(t0['km'])} km, {s(t0['km'] * 1000 / ls.WALK_SPEED / 3600)} hours of walking")
    for y, x, s0 in methods(v):
        share = {name: refill_share(o, s0) for name, o in x.items() if name != "S0"}
        table(["arm", "refill km", "gap to Lumoda km", "in hours", "moving gap", "total gap hours (without refills)", "refill gap / total gap"],
              [[NAMES[name], s(x[name].x["refills"]["km"]), signed(x[name].x["refills"]["km"] - s0.x["refills"]["km"]), signed(a), signed(x[name].moving - s0.moving),
                signed(mid(hours_gap(x[name], s0))), signed_pct(p)] for name, (a, p) in share.items()])
        print("  last column: plus, the refill gap goes the same way as the total gap (it makes the saving or the loss larger); minus, the other way (it takes that much back)")
        arm = v.told[y]
        a, p = share[arm]
        above = [f"{NAMES[name]} (its refills go the way of {'less walking than Lumoda, a saving' if b < 0 else 'more walking than Lumoda, a loss'})" for name, (b, q) in share.items() if abs(q) > REFILL_LIMIT]
        print(f"  {y}, {NAMES[arm]}: refill walk {signed(a)} hours from Lumoda, {pct(abs(p))} of the total gap (moving included); "
              + ("it exceeds the 5% limit" if abs(p) > REFILL_LIMIT else "it does not exceed the 5% limit") + ("; refills make the saving larger too" if p > 0 else "; they take that much of the saving back"))
        print(f"  {y}, arms above the {REFILL_LIMIT}% limit: {', '.join(above) or 'none'}")


def after_shift(v: Data) -> None:
    heading("WORK AFTER THE LAST SHIFT")
    print("  hours worked after the end of the last shift (tours that start before it and run over included), and hours past the picker's own shift; not part of the condition")
    for _, x, s0 in methods(v):
        rows = []
        for name, o in x.items():
            f = {a: measure.gap(o.working(a), s0.working(a)) for a in ("worked_after_hours", "own_shift_overrun_hours")}
            rows.append([NAMES[name], *(h for a in f for h in (s(mid(o.working(a)), 1), signed(mid(f[a]), 1), signed(max(f[a].values()), 1)))])
        table(["arm", "hours after the last shift", "from Lumoda", "from Lumoda, worst path", "hours past own shift", "from Lumoda", "from Lumoda, worst path"], rows)


def which_first(v: Data) -> None:
    heading("WHICH FIRST")
    o0, f0, o, f_ = v.o["O"]["S0"], v.o["F"]["S0"], v.o["O"][v.told["O"]], v.o["F"][v.told["F"]]
    print("  all are measured from the same baseline: Lumoda's slotting, picking one by one. They are separate states; their savings are not added up. "
          "The condition here is to this baseline too: late work does not exceed that of one by one under Lumoda")
    print(f"  baseline: {s(mid(o0.total()))} hours in total (picking {s(o0.med(HOURS))}, moving {s(o0.moving, 1)})")
    for name, x in (("only picking improves (Lumoda's slotting, full cart)", f0), (f"only slotting improves (one by one, {NAMES[v.told['O']]})", o),
                    (f"both (full cart, {NAMES[v.told['F']]})", f_)):
        print(f"  {name}: {s(mid(x.total()))} hours in total; gap to the baseline {gap_text(x, o0)}; {condition_text(condition_of(x, o0))}")
    print(f"  only slotting − only picking: {gap_text(o, f0, o0)}; "
          + ("on its own, improving picking saves more" if mid(hours_gap(o, f0)) > 0 else "on its own, improving slotting saves more"))
    print("  the saving of the second step is written with two denominators; only percentages with the same denominator are compared:")
    for name, before, start in (("what slotting saves once the full cart is in place", f0, "Lumoda's slotting with the full cart"),
                                ("what the full cart saves once slotting has improved (the slotting is chosen again for the full cart)", o, f"{NAMES[v.told['O']]} picking one by one")):
        f = hours_gap(f_, before)
        print(f"  {name}: {signed(mid(f))} hours, picking {signed(field_gap(f_, before, HOURS))}, moving {signed(f_.moving - before.moving)}; "
              f"of the common baseline {signed_pct(ratio(f, o0.total()))}, of its own start {signed_pct(ratio(f, before.total()))} ({start}, {s(mid(before.total()))} hours)")


def _place(g: Mapping) -> str:
    return f"aisle {s(g['aisle'])}, bay {s(g['bay'])}, level {s(g['level'])}, {s(g['round_trip_m'], 1)} m from the dispatch area and back"


def scene(v: Data) -> None:
    heading("SCENE")
    d, e = v.k["scene"], v.k["search"]["estimate"]
    name, dn, p, g, a, b = d["name"], d["period"], d["window"], d["day"], d["lumoda"], d["near"]
    print("  rule, without looking at the results: the unit is product × period (Lumoda does not move products within a period); of the T-shirts that stay on the top level all period, the one with the most lines in that period")
    if not d["tshirt"]:
        print("  no T-shirt stays on the top level: the same rule was applied to all products, and the product of the story is not a T-shirt")
    print(f"  product: {name['gender']} {name['model_name']}, subcategory {name['subcategory']}, colour {name['colour']}, size {name['size']}, line {name['line']} ({d['product']})")
    print(f"  period {dated(dn['start'])} … {dated(dn['end'])}, {s(dn['days'])} days; {s(d['lines'])} pick lines in that period, {s(d['lines'] / dn['days'], 1)} a day")
    print(f"  {ordinal(d['rank'])} in lines among the {s(dn['products'])} products of the period; {ordinal(d['top_level_rank'])} among those on the top level")
    print(f"  its busiest day in the period {dated(g['busiest_day'])}: {s(g['busiest_lines'])} lines, {ordinal(g['busiest_rank'])} that day; its best daily rank {s(g['best_rank'])}; "
          f"days on which it is the most wanted product {s(g['first'])}, days in the top ten {s(g['top_ten'])}")
    print(f"  over the whole window {s(p['lines'])} lines, {ordinal(p['rank'])} among {s(p['products'])} products; its level under Lumoda, by period: {', '.join(map(s, p['levels']))}")

    def sec(x, alpha):
        return alpha * x["round_trip_m"] * e["walk_sec_m"] + e["level_sec"][x["level"] - 1]
    print(f"  its slot under Lumoda {a['slot']}: {_place(a)}")
    print(f"  the floor-level slot nearest the door {b['slot']}: {_place(b)}")
    print("  if one line of the product is picked alone (estimated, without the picking itself): " + "; ".join(
        f"{words} {s(sec(x, 1), 1)} sec (walking {s(x['round_trip_m'] * e['walk_sec_m'], 1)}, search {s(e['level_sec'][x['level'] - 1], 1)})"
        for words, x in (("at its slot under Lumoda", a), ("on the floor nearest the door", b))))
    for y in sb.METHODS:
        alpha = v.k["calibration"]["chosen"][y]["alpha"]
        print(f"  the same line, at the cost of {METHOD[y]} (alpha {s(alpha, 1)}): {s(sec(a, alpha), 1)} sec at its slot under Lumoda, {s(sec(b, alpha), 1)} sec on the floor nearest the door")
        for arm, x in d["arms"][y].items():
            print(f"  {y}, {NAMES[arm]} puts it here at the start of the period: {_place(x)}")
    b1 = d["first_of_the_day"]
    print(f"  the level on which Lumoda keeps the most wanted product of the day ({s(b1['days'])} days): " + ", ".join(
        f"level {i} {s(n)} days ({pct(100 * n / b1['days'])})" for i, n in enumerate(b1["level"], 1)))
    print(f"  on {s(b1['tied'])} of these days several products share first place, and the one with the smaller product code was counted; on the {s(sum(b1['alone']))} days with a single first: " + ", ".join(
        f"level {i} {s(n)} days" for i, n in enumerate(b1["alone"], 1)))
    top = max(x[-1] / sum(x) for x in (b1["level"], b1["alone"]) if sum(x))  # of the two counts, the one that gives the top level the larger share
    print(f"  spread evenly, each level would get {pct(100 / len(b1['level']), 0)}: " + (
        "these numbers do not show that Lumoda puts the best sellers on the top shelf on purpose" if top <= 1 / len(b1["level"])
        else f"the share of the top level is larger, {pct(100 * top)}") + "; its rule looks at neither sales nor level")
    print("  the shares of the lines by level under Lumoda and the share of the 20% of products wanted most are in the section LUMODA")


def demo(v: Data) -> None:
    heading("DEMO")
    d = v.k["demo"]
    print(f"  day {dated(d['day'])} ({DAYS[pd.Timestamp(d['day']).dayofweek]}), path 0: of the {s(d['day_count'])} days of the window, the one whose picking hours with the full cart under Lumoda's slotting are nearest the median ({s(d['day_hours'], 1)}; median {s(d['median_hours'], 1)})")
    print(f"  hour {d['hour']:02d}:00–{d['hour']:02d}:59: the hour between 10:00–15:00 with the most online orders released that day (" + ", ".join(
        f"{h}:00 {s(n)}" for h, n in d["hourly"].items()) + f"); all online orders released that day {s(d['online_released'])}, picked that day {s(d['online_picked'])} "
          "(one released after the last shift is picked the next day, one of the night before on that day)")
    print("  the tours are the online tours released within that hour; within a method the orders are the same under all three slottings, between the two methods they are not. "
          "It is picking only, there is no moving in a one-hour example; it is not read as a saving")
    for y in sb.METHODS:
        subheading(f"{METHOD[y]}: the tours of that hour")
        table(["arm", "tours", "orders", "walking m", "duration min", "m per order", "min per order", "late", *(f"level {i} lines" for i in range(1, 5))],
              [[NAMES[name], s(x["tour"]), s(x["order_count"]), s(x["metres"], 1), s(x["minutes"], 1), s(x["metres"] / x["order_count"], 1) if x["order_count"] else "—",
                s(x["minutes"] / x["order_count"], 2) if x["order_count"] else "—", s(x["late"]), *map(s, x["level"])] for name, x in d["arms"][y].items()])
    print(f"  the shading of the slots: lines of the slot's product in the {s(v.demo['weeks'])} weeks before (output/demo.json)")


def limits(v: Data) -> None:
    heading("LIMITS")
    denser = {y: v.o[y][v.told[y]].x["aisle"]["busiest"] > v.o[y]["S0"].x["aisle"]["busiest"] for y in sb.METHODS}
    for x in (f"the {s(sb.MOVE_MIN)} minutes to move a product are an assumption, not a measurement; SENSITIVITY TO MOVING gives other values",
              "the search time of a shelf level is a number of this synthetic warehouse; in a real warehouse it must be measured from its own records",
              "congestion is counted over the whole warehouse, not in the aisle: the measurement does not see the cost of piling the best sellers into one aisle. The busiest aisle of the headline arm, against Lumoda's, is "
              + ", ".join(f"{'busier' if f else 'quieter'} for {METHOD[y]}" for y, f in denser.items()),
              "the walk to refill the slots from the reserve is not in the hours; REFILLS gives it per arm",
              "a product is in one slot: splitting a best seller over two was not measured",
              "the period's product list is taken as known at the start of the season (the published slotting); Lumoda uses the same list",
              "moving is done at night and does not slow the pickers down; how many people do it is not modelled, only its hours are counted",
              "the reserved slot of a product whose goods have not arrived changes for free; the goods are assumed to arrive just before the launch, and for some products they arrive earlier. The moving hours of the arms "
              "that move within the season are slightly too low for this reason",
              "the price of changing over once (the transition night) is in the gap: the result is that of a warehouse that changes today, not of one set up this way from the start",
              f"the rate-of-sale window W = {s(v.k['search']['w'])} weeks was chosen on four-week forecasts; over the long horizon at the start of the season a longer window may be better. So the saving of S1–S3 "
              "may look slightly too small, and the gap between foresight and S2 slightly too large",
              *(f"{METHOD[y]}: moving more than once a week was not tried, the chosen p is the first value of the grid" for y in sb.METHODS if _not_tried_more_often(v, y)),
              "calibration is a little over four months and ends before the period does: the moves of the late nights are paid in full, and part of their benefit falls outside the window. The choice "
              "may lean towards rare moves with a short horizon for this reason; chosen: " + ", ".join(
                  f"{METHOD[y]} p {s(a['p'])}, h {_h(a['h'])}" for y, a in v.k["calibration"]["chosen"].items()),
              "the arms that price moving count it as more expensive than it is (MOVING NIGHTS); so S3 − S2 is not only the share of dropping moves that are not worth it",
              "S5's sum for putting products side by side is a stand-in (pair frequency × distance); its real effect was measured with the engine",
              "the hours saved are not money by themselves: shifts and headcount do not change"):
        print(f"  - {x}")


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def _near(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _choice_holds(block: Mapping) -> bool:
    t = pd.DataFrame(block["table"]).fillna({"ratio_store": math.inf, "ratio_online": math.inf})
    return calibration_rule.choice(t) == (block["position"], block["held"])


def checks(v: Data) -> list[tuple[str, bool]]:
    k, all_ = v.k, [(y, name, o) for y, x in v.o.items() for name, o in x.items()]
    breakdowns = [r for _, _, o in all_ for r in o.result.breakdown.values()]
    ref, chosen, da = v.o["O"]["S0"].result.breakdown[0], k["calibration"]["chosen"], k["demo"]["arms"]
    return [
        ("the picking hours of S0 (without moving, path median) are the published numbers of the picking case: " + ", ".join(f"{y} {s(x)}" for y, x in sb.PUBLISHED_HOURS.items()),
         all(round(v.o[y]["S0"].med(HOURS)) == x for y, x in sb.PUBLISHED_HOURS.items())),
        ("in every arm and on every path all days, orders, online orders and lines of the window were picked",
         all([r[a] for a in ("day", "order", "orders_online", "lines")] == [v.days, ref["order"], ref["orders_online"], k["window"]["headline"]["lines"]] for r in breakdowns)
         and all(sorted(o.result.breakdown) == list(sb.PATHS) for _, _, o in all_)),
        ("walking, search and picking, and sorting add up to the uncongested hours; store and online hours to the whole",
         all(_near(sum(r[a] for _, a in PARTS[:3]), r[WORK]) and _near(r["hours_store"] + r["hours_online"], r[HOURS]) for r in breakdowns)),
        ("the years add up to the window: picking hours, late orders and moving, in every arm and on every path",
         all(_near(sum(v.year[y, year][name].result.breakdown[i][a] for year in v.years), r[a]) for y, name, o in all_ for i, r in o.result.breakdown.items() for a in (HOURS, LATE_S, LATE_O))
         and all(_near(sum(v.year[y, year][name].moving for year in v.years), o.moving) for y, name, o in all_)),
        ("the moving hours are those computed from the products moved, closed loops and walk of the nights", all(_near(o.moving, o.x["moving_hours"]) for _, _, o in all_)),
        ("the headline arm and the arms that pass the condition are the runner's", all((k["headline"][y]["arm"], k["headline"][y]["passing"]) == (v.arm[y], v.passing[y]) for y in sb.METHODS)),
        ("the chosen settings are found again from the calibration tables by the rule; the arms ran with them",
         all(_choice_holds(k["calibration"][b][y]) for b in ("alpha", "ph") for y in sb.METHODS)
         and all(k["calibration"][b][y]["table"][k["calibration"][b][y]["position"]][a] == chosen[y][a] for b, x in (("alpha", ("alpha",)), ("ph", ("p", "h"))) for y in sb.METHODS for a in x)
         and all(o.x["setting"][a] == chosen[y][a] for y, name, o in all_ for a in runner.FIELDS_READ.get(name, ()))),
        ("the moving counted by the arms that price it is not less than measured", all(o.x["decision_hours"] is None or o.x["decision_hours"] >= o.moving - 1e-6 for _, _, o in all_)),
        ("Lumoda and the no-moves arm have no transition night; Lumoda's moves have no closed loop",
         all(not o.nights.transition.any() for _, name, o in all_ if name in ("S0", "no_moves")) and not v.o["O"]["S0"].nights.loops.sum()),
        ("the slotting of the arms that read neither setting nor method is the same under both methods", all(v.o["O"][name].result.digest == v.o["F"][name].result.digest for name in ARMS if name not in runner.FIELDS_READ)),
        ("the number of refills is the same in every arm; the level shares add up to one in every arm",
         len({o.x["refills"]["refills"] for _, _, o in all_}) == 1 and all(_near(sum(o.x["spread"]["level"]), 1) for _, _, o in all_)),
        ("the number of slots is aisles × bays × levels × slots per level",
         k["dc"]["slots"] == math.prod(k["dc"][a] for a in ("aisles", "bays", "levels", "slots_per_level"))),
        ("the products moved on the transition night are those of the measured night",
         all(int(o.nights.products[o.nights.transition].sum()) == o.x["transition"]["moved"] for _, _, o in all_)),
        ("the tours in the demo file add up to the DEMO rows; within a method the number of orders is the same under all three slottings",
         all(_near(a, z[field]) for y, x in da.items() for name, z in x.items() for field, a in story.demo_total(v.demo["arms"][y][name]["tours"]).items())
         and all(len({z["order_count"] for z in x.values()}) == 1 for x in da.values())),
        ("the hours day by day add up to the measurement of S0 with the full cart on path 0; the hours of the demo's day are that day's measurement",
         _near(k["demo"]["total_of_the_days"], v.o["F"]["S0"].result.breakdown[0][HOURS]) and abs(da["F"]["S0"]["day_hours"] - k["demo"]["day_hours"]) < 1e-6),
    ]


def conservation(v: Data) -> None:
    heading("CONSERVATION")
    result = checks(v)
    if broken := [name for name, held in result if not held]:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(broken))
    for name, _ in result:
        print(f"  held: {name}")
    print("  tested during the run: in every slotting a product is in one slot and a slot holds one product on a day, pick slots only; every order line of the window is in every arm's plans exactly once "
          "(otherwise the run would have stopped)")


SECTIONS = (discovery, lumoda, slot_cost, parameters, calibration, main_table, paths, headline, years, steps, distance_or_height, comparison, sensitivity,
            moving_nights, aisles, refills, after_shift, which_first, scene, demo, limits, conservation)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, default=RUN)
    a = p.parse_args(argv)
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            v = read(a.run)
            for section in SECTIONS:
                section(v)
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1
    except (Missing, KeyError, TypeError, ValueError, IndexError) as e:
        print(f"Missing: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(buffer.getvalue().lstrip("\n"))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
