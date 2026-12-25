"""ALL the numbers of the Returns Consolidation series (5 articles) are printed here.

    cd cases/returns-consolidation
    python -m returns_consolidation.runner calibrate headline slotting measure
    python report.py > output/report.txt

The published articles take their numbers from the Turkish edition's full run of the same case (its `cikti/rapor.txt`); this report prints the same
sections from an English run. The input is only `output/run.json`: this file reads no data and runs no arm. If the file is missing, was written with other
code or data, or conservation breaks, not a line goes to stdout; the message goes to stderr, exit code 1.

Definitions:
- **Total hours** = checking and packing + closing cartons + walking + sorting at the desk + searching at the shelf. The last two are assumptions about the
  **extra** time per unit; the saving of an arm that pays one of them is never written without that time.
- **Two baselines**: every saving is given against R0 (Lumoda) and R1 (Lumoda with a cart), side by side. Minus is a saving.
- **Hours in play**: the total without checking and packing; no arm touches the checking.
- **Path median**: the percentage of the articles. The paths only change how fast the checking goes; the hours saved are the same on all five.
- **Control arm**: measured, not a candidate. The large carton arms do not count the time to find an item in a fuller carton; their saving is read together
  with the extra seconds at which the lead ends.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import statistics
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from returns_consolidation import constants as sb
from returns_consolidation import engine as ls
from returns_consolidation import measure, runner, selection, story
from returns_consolidation.arms import ARMS
from returns_consolidation.measure import CANDIDATES, Components, Measurement, break_even, finding_break_even, total

RUN = Path(__file__).resolve().parent / "output" / "run.json"
LADDER, LARGE = runner.LADDER, runner.LARGE
CONTROL = tuple(name for name in ARMS if name not in LADDER)
# the pairs of arms that differ only in the cart: (with a cart, without)
CART_PAIRS = tuple((a.name, b.name) for a in ARMS.values() for b in ARMS.values() if a.cart and not b.cart and replace(a, name=b.name, cart=False) == b)
SHORT = {name: name for name in LADDER} | {
    "R2_day": "R2 end of day", "R4_day": "R4 end of day", "R2_no_cart": "R2 without a cart", "R4_no_cart": "R4 without a cart",
    **{name: f"{name[:2]} Large" for name in LARGE}, "R0_extra_large": "R0 Extra Large",
    "both": "sort and search", "density": "R4 zones by density", "in_order": "batch in slot order"}
NAMES = SHORT | {"R0": "R0 Lumoda", "R1": "R1 Cart", "R2": "R2 Straight to shelf", "R3": "R3 Search at the shelf", "R4": "R4 Sort at the desk"}
PLACE_NAMES = {"headline": "Lumoda's slotting", "s2": "the slotting of Warehouse Slotting", "cal": "calibration period"}
TIME_NAMES = {"510": "08:30", "750": "12:30", "960": "16:00"}
CARTONS_MEASURED = ("Medium", "Large", "Extra Large")
DEMO_SEC = (0, 5, 10, 15)
QUIET_SHARE = 0.10  # the rank at which the scene's day is called "quiet": the tenth of the period with the fewest returns
DEMO_CARTONS = {"Medium": "", "Large": "_large"}  # carton size -> suffix of the arm
MAP_SEC = tuple(range(0, 31, 5))


class Missing(Exception):
    """The input the report rests on is missing or stale (stderr, exit code 1)."""


# ---------------------------------------------------------------------------
# Format (the rules of the neighbouring cases' reports)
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


def ranking(t: Mapping[str, float]) -> list[str]:
    return sorted(t, key=lambda name: round(t[name], 9))


# ---------------------------------------------------------------------------
# Calculations (from run.json only)
# ---------------------------------------------------------------------------


def in_play(o: Components, **seconds) -> float:
    return total(o, **seconds) - o.processing_hours


def percent(gap: float, base: float) -> float:
    return 100 * gap / base if base else float("nan")


def extra_hours(o: Components) -> tuple[float, float]:
    """Hours of sorting at the desk and of searching at the shelf, under the headline assumption."""
    return (o.sorted_units or 0) * sb.SORTING_SEC / 3600, o.searched_units * sb.SEARCHING_SEC / 3600


def carton_dm3(kind: str) -> float:
    width, length, height, *_ = ls.CARTON_TYPES[kind]
    return width * length * height / 1000


def cartons_per_cart(kind: str) -> int:
    """The cartons that go on the cart, by outer volume (as `arms.cart_capacity`)."""
    return int((ls.CART_VOLUME_DM3 + sb.EPS) // carton_dm3(kind))


def unit_sec(hours: float, o: Components) -> float:
    return hours * 3600 / o.units


class Data:
    def __init__(self, k: dict):
        self.k, cal = k, k["calibration"]
        self.K, self.arm, self.K_growing = cal["chosen"]["K"], cal["chosen"]["arm"], cal["chosen"]["K_growing"]

        def read(d: Mapping) -> dict[str, Measurement]:
            return {name: Measurement(**x) for name, x in d.items()}
        self.o, self.s2 = read(k["arms"]), read(k["s2"]["arms"])
        self.grid = {int(K): Measurement(**x) for K, x in k["K"].items()}
        self.cal_grid = {int(K): Measurement(**x) for K, x in cal["K"].items()}
        self.cal = read(cal["arms"]) | {"R4": self.cal_grid[self.K]} | read(cal["control"])
        self.s2_k = Measurement(**k["s2"]["K"][str(sb.K_S2)])
        self.processing = {int(y): x for y, x in k["processing_by_path"].items()}
        self.years = sorted(self.o["R0"].yearly)
        self.summary, self.discovery, self.scene = k["story"]["summary"], k["story"]["discovery"], k["story"]["scene"]
        self.places = {"headline": self.o, "s2": self.s2, "cal": self.cal}
        self.priced = {name: total(o) for name, o in self.o.items() if o.sorted_units is not None}

    def median(self, name: str) -> float:
        """The median of the total hours on the five paths."""
        return statistics.median(total(self.o[name], processing=x) for x in self.processing.values())

    def median_pct(self, name: str, base: str) -> float:
        return statistics.median(percent(total(self.o[name], processing=x) - (t := total(self.o[base], processing=x)), t) for x in self.processing.values())


def condition(name: str) -> str:
    """The time assumption the saving of an arm rests on; written in every sentence that states a saving."""
    k, x = ARMS[name], []
    if k.zoned:
        x.append(f"sorting at the desk {s(sb.SORTING_SEC)} sec extra per unit")
    if k.open:
        x.append(f"searching at the shelf {s(sb.SEARCHING_SEC)} sec extra per unit")
    if k.carton != "Medium":
        x.append("longer finding in a full carton not counted")
    return ", ".join(x) or "no extra time assumed"


def both_conditions(a: str, b: str) -> str:
    """The assumptions the gap between two arms rests on."""
    return ", ".join(dict.fromkeys(condition(x) for x in (b, a) if ARMS[x].zoned or ARMS[x].open or ARMS[x].carton != "Medium")) or "no extra time assumed"


def two_baselines(o: Mapping[str, Components], name: str) -> str:
    """The saving against both baselines on path 0 and the assumption it rests on; the only way a saving is written."""
    t = total(o[name])
    return "; ".join(f"vs {SHORT[b]} {signed(t - total(o[b]))} hours ({signed_pct(percent(t - total(o[b]), total(o[b])))}, "
                     f"{signed_pct(percent(t - total(o[b]), in_play(o[b])))} of the hours in play)" for b in ("R0", "R1") if b != name) + f" [{condition(name)}]"


ARM_HEADERS = ["arm", "checking", "closing", "walking", "sorting (extra)", "searching (extra)", "total", "vs R0, hours", "vs R0", "vs R0, of hours in play",
               "vs R1, hours", "vs R1", "vs R1, of hours in play"]


def arm_table(o: Mapping[str, Components], names: Iterable[str], labels: Mapping[str, str] = NAMES) -> None:
    """Hours; the extra times are those of the headline assumption. The gap columns are against the two baselines, side by side."""
    rows = []
    for name in names:
        x, (sorting, searching), t = o[name], extra_hours(o[name]), total(o[name])
        gaps = []
        for b in ("R0", "R1"):
            f, tb = t - total(o[b]), total(o[b])
            gaps += ["", "", ""] if b == name else [signed(f), signed_pct(percent(f, tb)), signed_pct(percent(f, in_play(o[b])))]
        rows.append([labels[name], *map(s, (x.processing_hours, x.closing_hours, x.walk_hours, sorting, searching, t)), *gaps])
    table(ARM_HEADERS, rows)


def carton_table(o: Mapping[str, Measurement], names: Iterable[str]) -> None:
    table(["arm", "cartons", "fill", "carton kg median", "carton kg p95", "trips", "cartons per trip", "km", "stops at slots", "units waiting", "carton cost TRY"],
          [[NAMES[name], s(x.cartons), pct(100 * x.fill), s(x.kg_median, 1), s(x.kg_p95, 1), s(x.trips), s(x.cartons / x.trips, 1), s(x.km), s(x.stops),
            s(x.waiting_units), s(x.carton_try)] for name in names for x in (o[name],)])


def read(path: Path) -> Data:
    if not path.exists():
        raise Missing(f"{path} does not exist; first: python -m returns_consolidation.runner {' '.join(runner.BLOCKS)}")
    k, today = json.loads(path.read_text(encoding="utf-8")), runner.keys()
    stale = [name for name, x in today.items() if k["keys"].get(name) != x]
    stale += [f"{name}.json" for name, d in (("run", k), ("calibration", k["calibration"])) if d.get("key") != today[name]]
    if stale:
        raise Missing(f"{path} is stale: the key of {', '.join(stale)} differs from today's")
    return Data(k)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _aisle_text(d: Mapping[str, int]) -> str:
    return ", ".join(f"{k} occupied aisles on {s(n)} days" for k, n in d.items())


def discovery(v: Data) -> None:
    heading("DISCOVERY")
    x, p, cp = v.discovery, v.k["window"], v.k["calibration"]["window"]
    print(f"  headline window {p['start']} … {p['end']}, {s(p['days'])} days, {s(len(v.processing))} paths; no setting was chosen in this window. Calibration window {cp[0]} … {cp[1]}, path 0 only, "
          f"{s(v.cal['R0'].units)} units returned")
    print(f"  {s(x['units'])} units returned in the window, {s(x['lines'])} return lines, {s(x['products'])} distinct products; {pct(percent(x['single_unit_lines'], x['lines']))} of the lines hold a single unit")
    z = x["with_slot"]
    if z["lines"] == z["lines_arrived"]:
        print(f"  the product of every one of the {s(z['lines_arrived'])} return lines of the window ({s(z['units'])} units) had a pick slot in the slotting on the day it came: no return is left without a shelf (counted from the slotting table)")
    else:
        print(f"  the product of {s(z['lines_arrived'] - z['lines'])} return lines of the window had no pick slot on the day it came (out of {s(z['lines_arrived'])} lines; counted from the slotting table)")
    print(f"  days with returns {s(x['days_with_returns'])}, deliveries {s(x['batches'])}; on a day with returns {s(x['units_per_day']['mean'])} units on average (median {s(x['units_per_day']['median'])}, "
          f"most {s(x['units_per_day']['most'])}); in a delivery a median of {s(x['units_per_batch']['median'])} units, at most {s(x['units_per_batch']['most'])}")
    print("  the carrier comes three times a day, share of the units: " + ", ".join(f"{TIME_NAMES.get(k, k)} {pct(percent(n, x['units']))}" for k, n in x["units_by_time"].items()))
    print(f"  {s(x['online_units'])} of the units are online returns from customers, {s(x['units'] - x['online_units'])} are the stock of closed stores")
    print(f"  the warehouse has {s(x['pick_aisles'])} pick aisles; in Lumoda's slotting {_aisle_text(x['occupied_aisles'])}; in the slotting of Warehouse Slotting {_aisle_text(x['occupied_aisles_s2'])}")


def _parts(v: Data) -> dict[str, float]:
    o, speed = v.o["R0"], ls.WALK_SPEED
    reserve = v.summary["R0"]["desk_reserve_km"] * 1000 / speed / 3600
    return {"checking and packing": o.processing_hours, "closing cartons": o.closing_hours, "walking desk–reserve": reserve, "walking reserve–shelf": o.walk_hours - reserve}


def lumoda(v: Data) -> None:
    heading("LUMODA")
    o, z, days = v.o["R0"], v.summary["R0"], v.k["window"]["days"]
    t = total(o)
    print("  R0: returns go into a single open carton (Medium) in the order they come, whatever the product; a return that does not fit closes the carton. A full carton is taken to reserve on its own, and later walked round the shelves on its own")
    print(f"  in the published data (path 0) {s(t)} hours in all, {s(t / days, 1)} hours a day; the median of the five paths is {s(v.median('R0'))} hours")
    print("  the four parts of the total: " + ", ".join(f"{name} {s(x)} hours ({pct(percent(x, t))})" for name, x in _parts(v).items()))
    print(f"  hours in play (what is left without the checking) {s(in_play(o))}, {pct(percent(in_play(o), t))} of the total; {pct(percent(o.walk_hours, in_play(o)))} of them is walking")
    print(f"  {s(o.cartons)} cartons, {s(o.trips)} trips, {s(o.km)} km; per carton on average {s(o.units / o.cartons, 1)} units, {s(1000 * o.km / o.cartons)} metres, {s(o.walk_hours * 60 / o.cartons, 1)} minutes of walking, "
          f"{s(ls.CLOSING_SEC)} seconds of closing, {s(o.processing_hours * 60 / o.cartons, 1)} minutes of checking and packing")
    capacity = cartons_per_cart("Medium")
    print(f"  {s(capacity)} Medium cartons go on the cart; a Lumoda trip has one carton on it, that is {pct(100 / capacity)} of what the cart can carry. The cartons are {pct(100 * o.fill)} full")
    subheading("One Lumoda carton")
    k, g = z["carton"], z["trip"]
    rows = [("units", k["units"], 0), ("distinct products", k["products"], 0), ("slots", k["slots"], 0), ("aisles", k["aisles"], 0), ("fill %", {a: 100 * x for a, x in k["fill"].items()}, 1), ("kilos", k["kg"], 1),
            ("metres walked", g["m"], 0), ("of which desk–reserve, metres", g["reserve_m"], 0), ("walking, minutes", g["min"], 1)]
    table(["per carton", "median", "mean", "p95"], [[name, s(x["median"], n), s(x["mean"], 1), s(x["p95"], n)] for name, x, n in rows])
    subheading("The way back of a return: seconds per unit")
    print("  path 0, the mean of the period: the hours divided by the units. Sorting and searching are assumptions about extra time; in the large carton arms longer finding in the carton is not counted")
    rows = []
    for name in ("R0", "R1", "R2", "R3", "R4", "R1_large", "R2_large"):
        x, (a, r) = v.o[name], extra_hours(v.o[name])
        rest = [unit_sec(q, x) for q in (x.closing_hours, x.walk_hours, a, r)]
        rows.append([NAMES[name], *(s(q, 1) for q in (unit_sec(x.processing_hours, x), *rest, unit_sec(total(x), x), sum(rest)))])
    table(["arm", "checking and packing", "closing", "walking", "sorting (extra)", "searching (extra)", "total", "without checking"], rows)


def assumptions(v: Data) -> None:
    heading("ASSUMPTIONS")
    p = v.k["parameters"]
    for x in (f"sorting at the desk: putting an item into the right one of two or more open cartons takes {s(p['SORTING_SEC'])} seconds more per unit than putting it into a single open carton. An assumption, not a measurement",
              f"searching at the shelf: finding an item in several open cartons takes {s(p['SEARCHING_SEC'])} seconds more per unit than finding it in a single one. An assumption, not a measurement",
              "with a single open carton both are zero; with a single carton on the cart no searching is counted",
              f"closing a carton takes {s(p['CLOSING_SEC'])} seconds, the walk is {s(p['WALK_SPEED'])} metre a second (the layer's numbers)",
              f"cart {s(p['CART_VOLUME_DM3'])} dm³, by the outer volume of the cartons: " + ", ".join(f"{cartons_per_cart(name)} {name}" for name in CARTONS_MEASURED),
              f"arrangements measured: {len(v.o)}, Lumoda's way of today (R0) among them",
              "cartons: " + ", ".join(f"{name} {width:g}×{length:g}×{height:g} cm, {s(carton_dm3(name))} dm³" for name in CARTONS_MEASURED for width, length, height in (ls.CARTON_TYPES[name][:3],))
              + f"; {s(100 * ls.USABLE_SHARE)}% of the volume is used",
              "Lumoda carries the cartons one at a time: a rule of the engine. A warehouse that already takes its cartons on a cart counts its saving from R1",
              "the time to put an item in a slot and to find the slot is not counted in any arm (SENSITIVITY tries 10 seconds per stop)",
              f"the number of zones K is chosen in calibration from {', '.join(map(s, p['K_GRID']))}; {' and '.join(map(s, p['K_SENSITIVITY']))} are for information only",
              f"tie: when the gap between the best two of R2, R3 and R4 is less than {s(100 * p['TIE_SHARE'])}% of the total, or a sensitivity changes the order",
              "units waiting: returns whose cart leaves in a later delivery than the one they came in. How long they wait in reserve is not known and not counted"):
        print(f"  - {x}")


def calibration(v: Data) -> None:
    heading("CALIBRATION")
    k = v.k["calibration"]
    print(f"  {k['window'][0]} … {k['window'][1]}, path 0, sorting and searching {s(sb.SORTING_SEC)} seconds extra each. K and the headline arm were chosen in this period only; the large carton arms were measured here too but were not candidates")
    arm_table(v.cal, (*LADDER, *LARGE))
    subheading("Choosing the number of zones (R4)")
    table(["K", "closing", "walking", "sorting (extra)", "total", "open cartons, mean", "sorting if it grew with open cartons, sec", "total then", ""],
          [[s(K), s(o.closing_hours), s(o.walk_hours), s(extra_hours(o)[0]), s(total(o)), s(o.open_cartons_mean, 1), s(selection.growing_sorting_sec(o), 1), s(k["K_growing_totals"][str(K)]),
            "chosen" if K == v.K else "chosen if the time grew" if K == v.K_growing else ""] for K, o in v.cal_grid.items()])
    t = k["total"]
    print(f"  chosen K = {s(v.K)}; of R1–R4 the one with the fewest total hours is {NAMES[v.arm]}: that is the headline arm")
    candidates = ranking({name: t[name] for name in selection.ARM_CANDIDATES})
    print("  order of the candidates in calibration, fewest total hours first (extra times included): " + ", ".join(f"{NAMES[name]} {s(t[name])}" for name in candidates))
    everything = {name: total(o) for name, o in v.cal.items()}
    order = ranking(everything)
    print("  order with the large cartons, which were not candidates: " + ", ".join(f"{i}. {SHORT[name]} {s(everything[name])}" for i, name in enumerate(order, 1)))
    print(f"  R2 Large is {ordinal(order.index('R2_large') + 1)} of the {s(len(order))} arms measured in this period too: {s(everything['R2_large'])} hours, {signed(everything['R2_large'] - everything[v.arm])} hours against the headline arm ({SHORT[v.arm]}) [{both_conditions('R2_large', v.arm)}]")
    finding_lines(v, "cal")


def main_table(v: Data) -> None:
    heading("MAIN TABLE")
    print(f"  headline window, path 0, hours. Sorting and searching are assumed to take {s(sb.SORTING_SEC)} seconds extra per unit each; in R4 K = {s(v.K)}. Minus is a saving")
    arm_table(v.o, LADDER)
    print()
    carton_table(v.o, LADDER)
    print("  units waiting: returns whose cart leaves in a later delivery than the one they came in. Carton cost if every carton is bought new; a carton that comes back empty from the shelves can be used again")
    for name in LADDER[1:]:
        print(f"  {NAMES[name]}: {two_baselines(v.o, name)}")


def _tie_sentence(v: Data) -> str:
    t = {name: total(v.o[name]) for name in CANDIDATES}
    first, second, _ = ranking(t)
    gap = f"the gap between {SHORT[first]} and {SHORT[second]} is {s(t[second] - t[first])} hours, {pct(percent(t[second] - t[first], t[first]))} of the total of {SHORT[first]}, with sorting and searching {s(sb.SORTING_SEC)} seconds extra each"
    b = v.k["tie"]
    if not b["tie"]:
        return f"no tie: fewest hours {NAMES[first]}; {gap}; no sensitivity changes the order"
    reasons = [f"the gap is under the {s(100 * sb.TIE_SHARE)}% threshold" if n == selection.SHARE_REASON else f"this sensitivity changes the order: {n}" for n in b["reasons"]]
    return f"A TIE AT THESE SECONDS: {gap}. Reason: {'; '.join(reasons)}. No winner is declared" + ("; none of the sensitivities changes the order" if b["reasons"] == [selection.SHARE_REASON] else "")


def finding_lines(v: Data, place: str) -> None:
    """At how many extra seconds per unit the lead of R2_large over the arms with a Medium carton ends. R4_large is not here: both sides have a large carton, its
    own sentence is in `carton_size`."""
    x = {name: b for name, b in v.k["finding_break_even"][place].items() if ARMS[name].carton == "Medium"}

    def listed(extra: bool) -> str:
        return ", ".join(f"against {SHORT[name]} {'already behind' if b is None else s(b, 1)}" for name, b in x.items() if (ARMS[name].zoned or ARMS[name].open) == extra)
    print(f"  {PLACE_NAMES[place]}: the lead of R2 Large ends if finding an item in a large carton takes this many seconds longer per unit than in a Medium one: "
          f"{listed(False)}; with sorting or searching at {s(sb.SORTING_SEC)} seconds extra per unit, {listed(True)}")


def headline(v: Data) -> None:
    heading("HEADLINE")
    m, o = v.arm, v.o
    print(f"  headline arm: {NAMES[m]}{f', K = {s(v.K)}' if ARMS[m].zoned else ''}. In the calibration period it had the fewest total hours of R1–R4 at {s(sb.SORTING_SEC)} seconds extra each; in this period it was only measured")
    print(f"  median of the five paths: {SHORT[m]} {s(v.median(m))} hours, R0 {s(v.median('R0'))} hours, R1 {s(v.median('R1'))} hours; vs R0 {signed_pct(v.median_pct(m, 'R0'))}, vs R1 {signed_pct(v.median_pct(m, 'R1'))} [{condition(m)}]")
    f0, f1 = (total(o[m]) - total(o[b]) for b in ("R0", "R1"))
    print(f"  the hours of that gap are the same on all five paths: vs R0 {signed(f0)}, vs R1 {signed(f1)} hours; per day {signed(f0 / v.k['window']['days'], 1)} and {signed(f1 / v.k['window']['days'], 1)} hours [{condition(m)}]")
    print(f"  of the hours in play (the same on all five paths): vs R0 {signed_pct(percent(f0, in_play(o['R0'])))}, vs R1 {signed_pct(percent(f1, in_play(o['R1'])))} [{condition(m)}]")
    print(f"  {_tie_sentence(v)}")
    subheading("Median of the five paths, every arrangement")
    print("  sorting and searching at 10 seconds extra each; in the large carton arms longer finding in the carton is not counted. The control arms were not candidates")
    table(["arm", "total", "vs R0", "vs R1", "vs R0, hours", "vs R1, hours", "sorting (extra) sec", "searching (extra) sec", "candidate?"],
          [[NAMES[name], s(v.median(name)), *("" if name == b else signed_pct(v.median_pct(name, b)) for b in ("R0", "R1")), *("" if name == b else signed(total(o[name]) - total(o[b])) for b in ("R0", "R1")),
            s(sb.SORTING_SEC) if ARMS[name].zoned else "0", s(sb.SEARCHING_SEC) if ARMS[name].open else "0", "candidate" if name in selection.ARM_CANDIDATES else "baseline" if name == "R0" else "control"]
           for name in ranking(v.priced)])
    subheading("A better arrangement that was not on the candidate list")
    t = v.priced
    order, handled = ranking(t), ranking({name: x for name, x in t.items() if ARMS[name].carton != "Extra Large"})
    first, by_hand = order[0], handled[0]
    if first in selection.ARM_CANDIDATES:
        print(f"  the arrangement measured with the fewest total hours is one of the candidates: {NAMES[first]}")
        return
    print(f"  of the arrangements measured whose time is known, the one with the fewest total hours was not on our candidate list: {NAMES[first]}, {s(t[first])} hours; the headline arm {SHORT[m]} {s(t[m])} hours")
    if first != by_hand:
        x = o[first]
        end = finding_break_even(x, o["R2_large"])
        print(f"  {SHORT[first]} is Lumoda's rule, a trip still has a single carton; the median carton weighs {s(x.kg_median, 1)} kg, p95 {s(x.kg_p95, 1)} kg, and its long side is {ls.CARTON_TYPES['Extra Large'][0]:g} cm. "
              "Because of that weight it is not recommended: we did not count it as a carton one person works with among the shelves (a decision of the design, not a measurement). It was not measured in the calibration period nor in the other slotting. "
              "Its hours do not count longer finding in a full carton" + ("" if end is None else f"; if finding takes {s(end, 1)} seconds longer per unit than in R2 Large, its lead over that arm ends"))
        print(f"  of the cartons one person works with among the shelves (Medium, Large), the fewest total hours are those of {NAMES[by_hand]}: {s(t[by_hand])} hours; it was not on our candidate list either, and was not made a candidate afterwards")
    x, cal = o[by_hand], {name: total(y) for name, y in v.cal.items()}
    if by_hand in cal:
        sk = ranking(cal)
        print(f"  {SHORT[by_hand]} is also {ordinal(sk.index(by_hand) + 1)} of the {s(len(sk))} arms measured in the calibration period. That measurement was made after the headline result was seen and was used in no choice")
    print(f"  {NAMES[by_hand]}: {two_baselines(o, by_hand)}; by the median of the five paths vs R0 {signed_pct(v.median_pct(by_hand, 'R0'))}, vs R1 {signed_pct(v.median_pct(by_hand, 'R1'))}")
    print(f"  {SHORT[by_hand]} takes {s(t[m] - t[by_hand])} hours fewer than the headline arm {SHORT[m]} [{both_conditions(by_hand, m)}]; its limit: the median carton {s(x.kg_median, 1)} kg, p95 {s(x.kg_p95, 1)} kg (the Medium carton of R2 {s(o['R2'].kg_median, 1)} and {s(o['R2'].kg_p95, 1)})")
    finding_lines(v, "headline")


def paths(v: Data) -> None:
    heading("PATHS")
    print("  the five paths only change how fast the checking goes, and the checking is the same in every arm: the hours saved are the same on all five paths, only the percentage moves. That it holds on all five paths is therefore no proof; "
          f"sorting and searching {s(sb.SORTING_SEC)} seconds extra each")
    table(["path", "checking", *(SHORT[name] for name in LADDER), f"{SHORT[v.arm]} vs R0", f"{SHORT[v.arm]} vs R1", "sorting (extra) sec", "searching (extra) sec"],
          [[str(y), s(i), *(s(t[name]) for name in LADDER), *(signed_pct(percent(t[v.arm] - t[b], t[b])) for b in ("R0", "R1")), s(sb.SORTING_SEC), s(sb.SEARCHING_SEC)]
           for y, i in v.processing.items() for t in ({name: total(v.o[name], processing=i) for name in LADDER},)])


def years(v: Data) -> None:
    heading("YEARS")
    names = (*LADDER, "R1_large", "R2_large")
    order = []
    for year in v.years:
        subheading(year)
        o = {name: Components(**v.o[name].yearly[year]) for name in names}
        arm_table(o, names)
        t = {name: total(o[name]) for name in CANDIDATES}
        order.append(ranking(t))
        first, second, _ = order[-1]
        print(f"  {year}: {SHORT[first]} to {SHORT[second]} {s(t[second] - t[first])} hours ({pct(percent(t[second] - t[first], t[first]))}), sorting and searching {s(sb.SORTING_SEC)} seconds extra each")
    print("  the order of R2, R3 and R4 year by year: " + "; ".join(f"{year} {', '.join(SHORT[name] for name in x)}" for year, x in zip(v.years, order)) + ("; the same" if len(set(map(tuple, order))) == 1 else "; it changes from year to year"))


def weeks(v: Data) -> None:
    heading("WEEKS")
    h = v.k["window"]["full_weeks"]
    print(f"  only weeks with all seven days in the window count: {s(len(h))} full weeks; sorting and searching {s(sb.SORTING_SEC)} seconds extra each, longer finding in a large carton not counted")
    if not h:
        print("  no full week")
        return
    t = {name: {w: total(Components(**v.o[name].weekly[w])) for w in h} for name in (*LADDER, "R1_large", "R2_large")}
    for a, b in (("R1", "R0"), ("R2", "R1"), ("R3", "R0"), ("R3", "R1"), ("R3", "R2"), ("R4", "R0"), ("R4", "R1"), ("R4", "R2"), ("R4", "R3"), ("R1_large", "R1"), ("R2_large", "R0"), ("R2_large", "R1"),
                 ("R2_large", "R2"), ("R2_large", "R4")):
        f = sorted(percent(t[a][w] - t[b][w], t[b][w]) for w in h)
        print(f"  {SHORT[a]} takes fewer hours than {SHORT[b]}: of {s(len(h))} weeks in {s(sum(x < 0 for x in f))}; weekly gap median {signed_pct(statistics.median(f))}, best {signed_pct(f[0])}, worst {signed_pct(f[-1])} [{condition(a)}]")


STEPS = (("Cart (same cartons)", "R1", "R0"), ("Skipping reserve, cartons still closed at the end of the day", "R2_day", "R1"), ("Closing the carton at the end of the delivery", "R2", "R2_day"),
         ("Straight to the shelf, both together", "R2", "R1"), ("Searching at the shelf", "R3", "R2"), ("Sorting at the desk", "R4", "R2"))


def _without_extra(o: Components) -> float:
    return total(o, sorting_sec=0.0, searching_sec=0.0)


def steps_section(v: Data) -> None:
    heading("STEPS")
    o, r0 = v.o, v.o["R0"]
    print(f"  the gap of each step, path 0, hours; first without paying the extra times, then with {s(sb.SORTING_SEC)} seconds extra per unit each. The last two steps are alternatives: both are built on R2 and they do not add up")
    rows = []
    for text, a, b in STEPS:
        x, y = o[a], o[b]
        extra = [p - q for p, q in zip(extra_hours(x), extra_hours(y))]
        f = total(x) - total(y)
        rows.append([text, f"{SHORT[a]} − {SHORT[b]}", *(signed(getattr(x, c) - getattr(y, c)) for c in ("closing_hours", "walk_hours")), signed(_without_extra(x) - _without_extra(y)), *map(signed, extra), signed(f),
                     signed_pct(percent(f, total(r0))), signed_pct(percent(f, in_play(r0)))])
    table(["step", "gap", "closing", "walking", "extra times not paid", "sorting (extra)", "searching (extra)", "extra times paid", "of the R0 total", "of the R0 hours in play"], rows)
    for name in ("R3", "R4"):
        before, extra = _without_extra(o[name]) - _without_extra(o["R2"]), sum(extra_hours(o[name]))
        print(f"  {NAMES[name]}: the walk goes down from the {s(o['R2'].walk_hours)} hours of R2 to {s(o[name].walk_hours)}; without the extra time the saving is {s(-before)} hours, the extra time paid is {s(extra)} hours, "
              f"so {pct(percent(extra, -before))} of the saving is given back and {s(-before - extra)} hours are left [{condition(name)}]")
    shorter, closing = o["R2"].walk_hours - o["R4"].walk_hours, o["R4"].closing_hours - o["R2"].closing_hours
    print(f"  sorting at the desk also makes more cartons to close: of the {s(shorter)} hours of walking saved {s(closing)} go to the extra closing, leaving {s(shorter - closing)} hours before the extra time is paid")
    cart, everything = total(o["R1"]) - total(r0), total(o[v.arm]) - total(r0)
    print(f"  the cart alone gives {signed(cart)} hours: {pct(percent(cart, everything))} of the headline arm's saving against R0 ({signed(everything)} hours); no extra time is assumed in the saving of R1, in the headline arm's it is [{condition(v.arm)}]")
    print(f"  R1 − R0: {s(o['R1'].trips)} trips instead of {s(r0.trips)}, {s(o['R1'].km)} km of walking instead of {s(r0.km)}; the cartons are the same")
    z0, z1 = v.summary["R0"], v.summary["R1"]
    print(f"  the desk–reserve walk is {s(z0['desk_reserve_km'])} km in R0 and {s(z1['desk_reserve_km'])} km in R1; the reserve–shelf walk {s(z0['km'] - z0['desk_reserve_km'])} and {s(z1['km'] - z1['desk_reserve_km'])} km")
    subheading("The price of closing the carton at the end of the delivery")
    for a, b in (("R2", "R2_day"), ("R4", "R4_day")):
        x, y = o[a], o[b]
        print(f"  {SHORT[a]} against itself with the cartons closed at the end of the day {signed(total(x) - total(y))} hours ({signed_pct(percent(total(x) - total(y), total(y)))}): closing {signed(x.closing_hours - y.closing_hours)}, walking "
              f"{signed(x.walk_hours - y.walk_hours)}; {s(x.cartons)} cartons instead of {s(y.cartons)}, {pct(100 * x.fill)} full instead of {pct(100 * y.fill)}. In exchange no return waits for the next delivery; "
              f"closed at the end of the day, {s(y.waiting_units)} units ({pct(percent(y.waiting_units, y.units))}) wait [{condition(a)}]")
    subheading("The warehouse with a cart: first only a larger carton, then skipping reserve")
    table(["step", "closing", "walking", "total", "vs the step before", "vs R0", "vs R1", "cartons", "trips", "carton kg median"],
          [[NAMES[a], s(x.closing_hours), s(x.walk_hours), s(total(x)), "" if b is None else signed(total(x) - total(o[b])), *("" if a == c else signed_pct(percent(total(x) - total(o[c]), total(o[c]))) for c in ("R0", "R1")),
            s(x.cartons), s(x.trips), s(x.kg_median, 1)] for a, b in (("R1", None), ("R1_large", "R1"), ("R2_large", "R1_large")) for x in (o[a],)])
    fb = [finding_break_even(o[a], o["R1"]) for a in ("R1_large", "R2_large")]
    print(f"  this saving ends if finding an item in the large carton takes {s(fb[0], 1)} seconds longer per unit in R1 Large, {s(fb[1], 1)} in R2 Large; it asks for no extra sorting or searching time")
    step = [total(o[a]) - total(o[b]) for a, b in (("R1", "R0"), ("R1_large", "R1"), ("R2_large", "R1_large"), ("R4_large", "R2_large"))]
    limit = break_even(o["R4_large"], o["R2_large"], "sorting_sec")
    print(f"  starting from Lumoda, in order: filling the cart {signed(step[0])}, a larger carton {signed(step[1])}, skipping reserve {signed(step[2])}, and last sorting at the desk {signed(step[3])} hours "
          f"[{condition('R4_large')}]; in this order sorting " + (f"saves only if it takes less than {s(limit, 1)} seconds extra per unit" if limit is not None else "does not save even with no extra time"))


def controls(v: Data) -> None:
    heading("CONTROLS")
    o = v.o
    print(f"  the arms that were not candidates for the headline, path 0; sorting and searching {s(sb.SORTING_SEC)} seconds extra each. The batch in slot order has its own table: its sorting time is not known")
    names = [name for name in CONTROL if name != "in_order"]
    arm_table(o, names)
    print()
    carton_table(o, CONTROL)
    subheading("Without a cart")
    print(f"  without a cart, one at a time from the desk: {SHORT['R2_no_cart']} {s(total(o['R2_no_cart']))} hours, {SHORT['R4_no_cart']} {s(total(o['R4_no_cart']))} hours; with a cart {s(total(o['R2']))} and {s(total(o['R4']))}")
    for a, b, text in (("R4_no_cart", "R2_no_cart", "without a cart"), ("R4", "R2", "with a cart")):
        f = total(o[a]) - total(o[b])
        print(f"  {text} the gap of sorting at the desk is {signed(f)} hours; without the extra time {signed(_without_extra(o[a]) - _without_extra(o[b]))} hours, of which walking {signed(o[a].walk_hours - o[b].walk_hours)} [{condition(a)}]")
    f = {a: total(o[a]) - total(o["R0"]) for a in ("R2_no_cart", "R4_no_cart")}
    print(f"  vs R0, R2 without a cart {signed(f['R2_no_cart'])}, R4 without a cart {signed(f['R4_no_cart'])} hours: skipping reserve alone gives {pct(percent(f['R2_no_cart'], f['R4_no_cart']))} of the gap of R4 without a cart; vs R1 "
          f"{signed(total(o['R2_no_cart']) - total(o['R1']))} and {signed(total(o['R4_no_cart']) - total(o['R1']))} hours [{condition('R4_no_cart')}]")
    print("  " + break_even_sentence(o, "R4_no_cart", "R1", "sorting_sec", "sorting at the desk"))
    gaps = {place: [(a, total(x[a]) - total(x[b])) for a, b in CART_PAIRS if a in x and b in x] for place, x in (("headline", o), ("s2", v.s2))}
    everything = [f for x in gaps.values() for _, f in x]
    print(f"  of the {s(len(everything))} pairs measured with and without a cart, the cart saves in {s(sum(f < 0 for f in everything))}, gap in hours: "
          + "; ".join(f"{PLACE_NAMES[place]}: " + ", ".join(f"{SHORT[a]} {signed(f)}" for a, f in x) for place, x in gaps.items())
          + ". Both sides of a pair pay the same extra time: the gap does not depend on it")
    subheading("Both sorting at the desk and searching at the shelf")
    x = o["both"]
    print(f"  with all the cartons of R4 open on the cart the walk goes down to {s(x.walk_hours)} hours ({s(o['R4'].walk_hours)} in R4), but both extra times are paid: {two_baselines(o, 'both')}")
    subheading("If the returns are laid out in slot order")
    print("  batch in slot order: the returns of the whole delivery are laid out in slot order and then packed. How long that takes is not known; this table counts no sorting time in any arm, its hours are only compared with one another")
    table(["arm", "closing", "walking", "total without sorting", "vs R0, hours", "vs R1, hours"],
          [[NAMES[name], s(y.closing_hours), s(y.walk_hours), s(t), *("" if name == b else signed(t - total(o[b])) for b in ("R0", "R1"))]
           for name in ("R0", "R1", "R2", "R4", "in_order") for y in (o[name],) for t in (measure.total_without_sorting(y),)])
    print(f"  with no sorting time counted the batch in slot order is {signed(measure.total_without_sorting(o['in_order']) - measure.total_without_sorting(o['R4']))} hours against R4; laying it out may take at most "
          f"{s(unit_sec(measure.total_without_sorting(o['R4']) - measure.total_without_sorting(o['in_order']), o['R4']), 1)} seconds per unit more than the sorting of R4, otherwise it cannot beat R4")


def zone_count(v: Data) -> None:
    heading("NUMBER OF ZONES")
    print(f"  R4, headline window, path 0, sorting {s(sb.SORTING_SEC)} seconds extra per unit. This table chooses nothing; the chosen K = {s(v.K)}")
    table(["K", "closing", "walking", "sorting (extra)", "total", "vs R0", "vs R1", "cartons", "fill", "open cartons, mean", "open cartons, most", "sorting if it grew with open cartons, sec", "total then"],
          [[s(K), s(o.closing_hours), s(o.walk_hours), s(extra_hours(o)[0]), s(total(o)), *(signed_pct(percent(total(o) - total(v.o[b]), total(v.o[b]))) for b in ("R0", "R1")), s(o.cartons), pct(100 * o.fill),
            s(o.open_cartons_mean, 1), s(o.open_cartons_max), s(selection.growing_sorting_sec(o), 1), s(total(o, sorting_sec=selection.growing_sorting_sec(o)))] for K, o in v.grid.items()])
    best = min(v.grid, key=lambda K: total(v.grid[K]))
    print(f"  the K with the fewest total hours in this period is {s(best)}" + (", the same as the chosen one" if best == v.K else f"; the chosen K = {s(v.K)} is {s(total(v.grid[v.K]) - total(v.grid[best]))} hours behind it"))
    print("  the limit by number of zones: sorting at the desk takes fewer hours than going straight to the shelf unsorted in a Medium carton (R2) only if the extra time per unit is below this many seconds: "
          + ", ".join(f"K = {s(K)}: {'behind even with no extra time' if (x := break_even(o, v.o['R2'], 'sorting_sec')) is None else s(x, 1)}" for K, o in v.grid.items()))
    r2, r4, z2, z4 = v.o["R2"], v.o["R4"], v.summary["R2"]["carton"], v.summary["R4"]["carton"]
    print(f"  a full carton or the right carton: the carton of R2 is {pct(100 * r2.fill)} full and spreads over a median of {s(z2['aisles']['median'])} aisles and {s(z2['slots']['median'])} slots; that of R4 is {pct(100 * r4.fill)} full, median "
          f"{s(z4['aisles']['median'])} aisles, {s(z4['slots']['median'])} slots. R4 closes {s(r4.cartons - r2.cartons)} cartons more and walks {s(r2.walk_hours - r4.walk_hours)} hours less [{condition('R4')}]")
    print(f"  share of cartons for a single aisle: {pct(percent(v.summary['R2']['single_aisle_cartons'], v.summary['R2']['carton_count']))} in R2, {pct(percent(v.summary['R4']['single_aisle_cartons'], v.summary['R4']['carton_count']))} in R4")
    subheading("If the borders of the zones follow the density of the returns")
    y, zy = v.o["density"], v.summary["density"]
    f = total(y) - total(r4)
    print(f"  with borders that divide the return volume of the {s(sb.DENSITY_DAYS)} days before evenly the total is {signed(f)} hours ({signed_pct(percent(f, total(r4)))}): " + ("worse than equal aisles" if f > 0 else "better than equal aisles")
          + f"; closing {signed(y.closing_hours - r4.closing_hours)}, walking {signed(y.walk_hours - r4.walk_hours)} hours (walking {signed_pct(percent(y.walk_hours - r4.walk_hours, r4.walk_hours))}) [{condition('density')}]")

    def split(z: Mapping) -> str:
        return pct(percent(z["split_aisle_days"], z["aisle_days"]))
    print(f"  the only difference measured is where the borders lie: the share of aisles whose returns fall into more than one zone (day by day) is {split(zy)} with zones by density, {split(v.summary['R4'])} with equal aisles; "
          f"the share of cartons for a single aisle {pct(percent(zy['single_aisle_cartons'], zy['carton_count']))} and {pct(percent(v.summary['R4']['single_aisle_cartons'], v.summary['R4']['carton_count']))}, mean aisles per carton "
          f"{s(zy['carton']['aisles']['mean'], 1)} and {s(z4['aisles']['mean'], 1)}. Whether the whole loss comes from this was not measured separately")
    subheading("Which K if the sorting time grows with the open cartons")
    a, b = v.grid[v.K_growing], v.grid[v.K]
    ta, tb, t3 = total(a, sorting_sec=selection.growing_sorting_sec(a)), total(b, sorting_sec=selection.growing_sorting_sec(b)), total(v.o["R3"])
    kt = sorted(v.k["calibration"]["K_growing_totals"].values())
    print(f"  if sorting took {s(sb.GROWING_SORTING[0])} seconds + {s(sb.GROWING_SORTING[1], 1)} seconds per open carton, calibration would choose K = {s(v.K_growing)} ({s(kt[1] - kt[0], 1)} hours ahead of the next K)")
    print(f"  in the headline period under that assumption: K = {s(v.K_growing)} {s(ta)} hours in all (sorting {s(selection.growing_sorting_sec(a), 1)} sec), K = {s(v.K)} {s(tb)} hours in all (sorting {s(selection.growing_sorting_sec(b), 1)} sec); "
          f"R3 (searching {s(sb.SEARCHING_SEC)} sec) {s(t3)} hours, {signed_pct(percent(t3 - ta, ta))} against the total of K = {s(v.K_growing)}, {signed_pct(percent(t3 - tb, tb))} against that of K = {s(v.K)}")
    print(f"  if sorting is a fixed {s(sb.SORTING_SEC)} seconds, K = {s(v.K_growing)} takes {s(total(a))} hours in all: vs R1 {signed_pct(percent(total(a) - total(v.o['R1']), total(v.o['R1'])))}, vs R0 "
          f"{signed_pct(percent(total(a) - total(v.o['R0']), total(v.o['R0'])))}. The choice depends on how the sorting time grows with the number of cartons")


def carton_size(v: Data) -> None:
    heading("CARTON SIZE")
    o = v.o
    print(f"  the Large carton is a control arm, it was not a candidate. Path 0; sorting and searching {s(sb.SORTING_SEC)} seconds extra each, longer finding in a large carton not counted (its break-even is below)")
    arm_table(o, (*LARGE, "R0_extra_large"))
    print("  the saving of only making the carton larger (Medium → Large), arm by arm:")
    table(["arrangement", "Medium total", "Large total", "gap hours", "gap", "closing", "walking", "sorting (extra) sec", "searching (extra) sec", "break-even, finding sec"],
          [[NAMES[a], s(total(x)), s(total(y)), signed(total(y) - total(x)), signed_pct(percent(total(y) - total(x), total(x))), signed(y.closing_hours - x.closing_hours), signed(y.walk_hours - x.walk_hours),
            s(sb.SORTING_SEC) if ARMS[a].zoned else "0", s(sb.SEARCHING_SEC) if ARMS[a].open else "0", s(finding_break_even(y, x), 1)] for a, b in zip(LADDER, LARGE) for x, y in ((o[a], o[b]),)])
    f0, f1, f2 = (total(o[f"{a}_large"]) - total(o[a]) for a in ("R0", "R1", "R2"))
    print(f"  a larger carton gives {signed(f0)} in the warehouse without a cart, {signed(f1)} in the one with a cart (R1), {signed(f2)} hours when going straight to the shelf; the cart alone gives {signed(total(o['R1']) - total(o['R0']))} hours "
          f"(longer finding in a large carton not counted)")
    subheading("Why the large carton walks less (R2, straight to the shelf)")
    a, b, za, zb = o["R2"], o["R2_large"], v.summary["R2"], v.summary["R2_large"]
    table(["", "Medium", "Large"], [
        ["cartons", s(a.cartons), s(b.cartons)], ["trips", s(a.trips), s(b.trips)], ["cartons per trip, mean", s(a.cartons / a.trips, 1), s(b.cartons / b.trips, 1)], ["units per trip, mean", s(a.units / a.trips, 1), s(b.units / b.trips, 1)],
        *([f"{text} per carton, mean", s(za["carton"][c]["mean"], 1), s(zb["carton"][c]["mean"], 1)] for text, c in (("units", "units"), ("slots", "slots"), ("aisles", "aisles"))),
        ["metres walked per carton", s(1000 * a.km / a.cartons), s(1000 * b.km / b.cartons)], ["metres walked per unit", s(1000 * a.km / a.units, 1), s(1000 * b.km / b.units, 1)],
        ["carton kg median", s(a.kg_median, 1), s(b.kg_median, 1)], ["carton kg p95", s(a.kg_p95, 1), s(b.kg_p95, 1)], ["carton cost TRY, if every carton is bought new", s(a.carton_try), s(b.carton_try)]])
    ratio = {c: zb["carton"][c]["mean"] / za["carton"][c]["mean"] for c in ("units", "aisles")}
    print(f"  in the large carton the units grow {s(ratio['units'], 1)} times, the aisles {s(ratio['aisles'], 1)} times, the metres per carton {s(b.km / b.cartons / (a.km / a.cartons), 1)} times; the volume the cart carries does not change, "
          "but the warehouse is walked once per carton, so it is walked fewer times")
    print(f"  the part of the saving that comes from closing is {s(a.closing_hours - b.closing_hours)}, the part from walking {s(a.walk_hours - b.walk_hours)} hours (longer finding not counted)")
    subheading("The limit of the large carton: finding the item in it")
    print("  the engine does not count searching inside a carton, and a large carton holds more units. The seconds below are an extra time charged to the units of the large carton only: a limit, not an assumption")
    for place in ("cal", "headline", "s2"):
        finding_lines(v, place)
    x = [(text, v.k["finding_break_even"][place]["R4_large"]) for text, place in (("in the calibration period", "cal"), ("in Lumoda's slotting", "headline"), ("in the slotting of Warehouse Slotting", "s2"))]
    x = [(text, y) for text, y in x if y is not None]
    f = total(o["R4_large"]) - total(o["R2_large"])
    print(f"  sorting with the large carton as well: R4 Large is {signed(f)} hours against R2 Large [{condition('R4_large')}]"
          + (". If finding an item in a sorted large carton is shorter than in an unsorted one by, per unit, " + ", ".join(f"{text} {s(y, 1)}" for text, y in x)
             + " seconds, the two are equal: it cannot be said that sorting with a large carton is in vain" if x else ""))
    for a, b, variable, text in (("R4_large", "R2_large", "sorting_sec", "sorting at the desk"), ("R3_large", "R2_large", "searching_sec", "searching at the shelf")):
        print("  " + break_even_sentence(o, a, b, variable, text))


def break_even_sentence(o: Mapping[str, Components], a: str, b: str, variable: str, text: str) -> str:
    """`a` pays the extra time, `b` does not: the second at which they are equal and who takes fewer hours on either side."""
    x = break_even(o[a], o[b], variable)
    if x is None:
        return f"{text}, {SHORT[a]} and {SHORT[b]}: {SHORT[a]} is behind even with no extra time"
    return f"{text}, {SHORT[a]} and {SHORT[b]}: equal at {s(x, 1)} seconds extra per unit; below that {SHORT[a]}, above it {SHORT[b]} takes fewer hours"


PAIRS = (("R4", "R2", "sorting_sec", "sorting at the desk"), ("R4", "R1", "sorting_sec", "sorting at the desk"), ("R4", "R0", "sorting_sec", "sorting at the desk"), ("R4", "R2_large", "sorting_sec", "sorting at the desk"),
         ("R3", "R2", "searching_sec", "searching at the shelf"), ("R3", "R1", "searching_sec", "searching at the shelf"), ("R3", "R0", "searching_sec", "searching at the shelf"), ("R3", "R2_large", "searching_sec", "searching at the shelf"))


def break_evens(o: Mapping[str, Components]) -> None:
    for a, b, variable, text in PAIRS:
        print("  " + break_even_sentence(o, a, b, variable, text) + (" (longer finding in the carton not counted)" if b == "R2_large" else ""))
    equal = [(r, break_even(o["R4"], o["R3"], "sorting_sec", searching_sec=float(r))) for r in (5, 10, 15)]
    print("  between R4 and R3: " + "; ".join(f"if searching at the shelf takes {s(r)} seconds extra, " + (f"R4 takes fewer hours while sorting at the desk is under {s(x, 1)} seconds extra, R3 above it" if x is not None else "R3 takes fewer hours whatever sorting takes") for r, x in equal))


def trio(o: Mapping[str, Components], suffix: str, sorting: float, searching: float) -> dict:
    """R2, R3 and R4 at two extra times (`suffix`: that of the carton size), path 0. `first` takes the fewest hours, the earlier one if equal; `tie`: the gap of the
    best two is less than `TIE_SHARE` of the total of `first`. The gaps are those of `first`; R1 always has the Medium carton."""
    t = {name: total(o[name + suffix], sorting_sec=float(sorting), searching_sec=float(searching)) for name in CANDIDATES}
    first, second, _ = ranking(t)
    return {"total": t, "first": first, "second": second, "lead": t[second] - t[first], "tie": t[second] - t[first] < sb.TIE_SHARE * t[first] - 1e-9,
            "gap": {b: t[first] - total(o[b]) for b in ("R0", "R1")}}


def map_table(o: Mapping[str, Components], sec: Sequence[int]) -> list[list[str]]:
    """Rows sorting at the desk, columns searching at the shelf: the one of R2, R3 and R4 with the fewest hours, with its percentage vs R0 / vs R1; the names of
    both when the best two are a tie."""
    def cell(a: float, r: float) -> str:
        x = trio(o, "", a, r)
        name = f"tie {SHORT[x['first']]}, {SHORT[x['second']]}" if x["tie"] else SHORT[x["first"]]
        return f"{name} " + " / ".join(signed_pct(percent(x["gap"][b], total(o[b]))) for b in ("R0", "R1"))
    return [[f"sorting (extra) {s(a)} sec", *(cell(a, r) for r in sec)] for a in sec]


def _large_carton_count(o: Mapping[str, Components], sec: Sequence[int]) -> int:
    """In how many of the `sec` × `sec` combinations the unsorted large carton takes fewer hours than the best of the three with a Medium carton."""
    return sum(total(o["R2_large"]) < min(trio(o, "", a, r)["total"].values()) for a in sec for r in sec)


def two_seconds(v: Data) -> None:
    heading("TWO SECONDS")
    o = v.o
    print(f"  the total is linear in the two extra times. One extra second per unit: {s(o['R4'].sorted_units / 3600)} hours in sorting at the desk, {s(o['R3'].searched_units / 3600)} in searching at the shelf")
    break_evens(o)
    subheading("The limit of sorting and the walk it saves")
    print("  every row is against taking a carton of the same size straight to the shelf unsorted (R2); the limit is the second above which sorting does not save. Longer finding in a large carton is not counted on either side")
    table(["slotting", "carton", "job", "walk saved, sec per unit", "extra closing, hours", "limit, extra sec"],
          [[PLACE_NAMES[place], carton, text, s(unit_sec(b.walk_hours - x.walk_hours, x), 1), signed(x.closing_hours - b.closing_hours), s(break_even(x, b, variable), 1)]
           for place in ("headline", "s2") for carton, suffix in DEMO_CARTONS.items() for name, variable, text in (("R4", "sorting_sec", "sorting at the desk"), ("R3", "searching_sec", "searching at the shelf"))
           for x, b in ((v.places[place][name + suffix], v.places[place]["R2" + suffix]),)])
    subheading("The map of the two times")
    print(f"  map: at each pair of times the one of R2, R3 and R4 with the fewest hours, with its percentage vs R0 / vs R1 (path 0). tie: the gap of the best two is less than {s(100 * sb.TIE_SHARE)}% of the total; both names are written, the percentage is "
          "that of the one with fewer hours")
    table(["fewest hours (of the three)", *(f"searching (extra) {s(r)} sec" for r in MAP_SEC)], map_table(o, MAP_SEC))
    print(f"  R2 Large ({s(total(o['R2_large']))} hours, longer finding in a full carton not counted) takes fewer hours than the one named in, of {s(len(MAP_SEC) ** 2)} cells, {s(_large_carton_count(o, MAP_SEC))}")


def sensitivity(v: Data) -> None:
    heading("SENSITIVITY")
    print("  each row changes one thing in the headline assumption; K and the arms stay the same, the choice does not change. Except in the last row the time per stop at a slot is zero")
    d = {"headline assumption": {name: total(v.o[name]) for name in LADDER}} | v.k["sensitivities"]
    rows, orders = [], []
    for name, t in d.items():
        order = ranking({a: t[a] for a in CANDIDATES})
        orders.append(order)
        sorting = selection.growing_sorting_sec(v.o["R4"]) if name == selection.GROWING else sb.SORTING_SEC
        rows.append([name, s(sorting, 1), s(sb.SEARCHING_SEC, 1), *(s(t[a]) for a in LADDER), ", ".join(SHORT[a] for a in order), pct(percent(t[order[1]] - t[order[0]], t[order[0]])),
                     *(signed_pct(percent(t[order[0]] - t[b], t[b])) for b in ("R0", "R1"))])
    table(["", "sorting (extra) sec", "searching (extra) sec", *(SHORT[a] for a in LADDER), "order", "gap of the best two", "the best vs R0", "the best vs R1"], rows)
    changed = [name for name, x in zip(d, orders) if x != orders[0]]
    print("  sensitivities that change the order: " + (", ".join(changed) or "none"))
    print(f"  closing in {s(sb.DIRECT_CLOSING_SEC)} sec applies only to a carton that goes straight from the desk to the shelf (it needs no tape and no reserve label); R0 and R1 do not change")


def slotting(v: Data) -> None:
    heading("SLOTTING")
    a, b = v.o, v.s2
    print(f"  the same arms and the same K = {s(v.K)}, in the start-of-season proposal of the Warehouse Slotting series (products in demand in near, low slots); headline window, path 0, sorting and searching {s(sb.SORTING_SEC)} seconds extra each")
    arm_table(b, (*LADDER, *LARGE))
    t = {name: total(x) for name, x in b.items()}
    order = ranking({name: t[name] for name in selection.ARM_CANDIDATES})
    lum = ranking({name: total(a[name]) for name in selection.ARM_CANDIDATES})
    print("  order, fewest total hours first: " + ", ".join(f"{NAMES[name]} {s(t[name])}" for name in order) + "; in Lumoda's slotting " + ", ".join(SHORT[name] for name in lum) + (": the order changes" if order != lum else ": the same order"))
    for name in ("R3", "R4"):
        f = t[name] - t["R1"]
        print(f"  {NAMES[name]} there against the cart alone (R1) {signed(f)} hours ({signed_pct(percent(f, t['R1']))}), against R0 {signed(t[name] - t['R0'])} hours ({signed_pct(percent(t[name] - t['R0'], t['R0']))}): "
              + ("behind the cart" if f > 0 else "ahead of the cart") + f" [{condition(name)}]")
    everything = ranking(t)
    print(f"  with the large cartons the fewest hours: {NAMES[everything[0]]} {s(t[everything[0]])} hours, second {NAMES[everything[1]]} {s(t[everything[1]])}; {two_baselines(b, everything[0])}")
    finding_lines(v, "s2")
    subheading("Why: there is little walking left to save there")
    for name, text in (("R3", "searching at the shelf"), ("R4", "sorting at the desk")):
        k1, k2 = (x["R2"].walk_hours - x[name].walk_hours for x in (a, b))
        print(f"  {text} takes the walk in Lumoda's slotting from {s(a['R2'].walk_hours)} hours down to {s(a[name].walk_hours)} ({s(k1)} hours), in this slotting from {s(b['R2'].walk_hours)} hours down to {s(b[name].walk_hours)} "
              f"({s(k2)} hours); the extra time paid is {s(sum(extra_hours(b[name])))} hours in both")
    k = v.s2_k
    behind = t["R4"] - t["R2"]
    print(f"  that R4 is behind here is not only because K was held: with {s(sb.K_S2)} zones (the number of occupied aisles here) {s(total(k))} hours in all, with K = {s(v.K)} {s(t['R4'])}; behind R2 it goes from {s(behind)} hours "
          f"to {s(total(k) - t['R2'])}, {pct(percent(t['R4'] - total(k), behind))} of the gap closes. The {s(sb.K_S2)} zones are also {signed(total(k) - t['R1'])} hours against R1 [{condition('R4')}]"
          if total(k) > t["R2"] else f"  R4 with {s(sb.K_S2)} zones takes {s(total(k))} hours and goes ahead of R2: the order depends on K [{condition('R4')}]")
    subheading("The break-evens in this slotting")
    break_evens(b)
    subheading("What the slotting alone does to the hours of the returns")
    table(["arm", "Lumoda's slotting", "this slotting", "gap hours", "gap", "sorting (extra) sec", "searching (extra) sec"],
          [[NAMES[name], s(total(a[name])), s(t[name]), signed(t[name] - total(a[name])), signed_pct(percent(t[name] - total(a[name]), total(a[name]))), s(sb.SORTING_SEC) if ARMS[name].zoned else "0", s(sb.SEARCHING_SEC) if ARMS[name].open else "0"]
           for name in (*LADDER, *LARGE)])
    print(f"  Lumoda's own returns rule (R0) when only the slotting changes: {signed(t['R0'] - total(a['R0']))} hours ({signed_pct(percent(t['R0'] - total(a['R0']), total(a['R0'])))}). The published result of the Warehouse Slotting series does not count returns and does not change")


def _batch_name(p) -> str:
    return TIME_NAMES.get(str(p), str(p))


def scene(v: Data) -> None:
    heading("SCENE")
    d, m = v.scene, v.scene["median"]
    print("  the rule, without looking at the results: of the cartons filled above the median of all of Lumoda's cartons, the one whose walk to the shelves is nearest to the median of all the cartons (the first if equal)")
    print(f"  medians: fill {pct(100 * m['fill'])}, walk to the shelves {s(m['redistribution_m'], 1)} metres; of {s(d['cartons'])} cartons {s(d['candidates'])} are fuller than the median")
    print(f"  the carton: {d['date']}, the {ordinal(d['carton_no'] + 1)} carton of that day, closed in the {_batch_name(d['batch'])} delivery; {pct(100 * d['fill'])} full, {s(d['kg'], 1)} kg, {s(d['units'])} units, {s(d['products'])} distinct products")
    print("  inside: " + ", ".join(f"{s(n)} {name}" for name, n in d["subcategories"].items()))
    print("  the delivery the units came in: " + ", ".join(f"{_batch_name(p)} {s(n)} units" for p, n in d["batches"].items()))
    print(f"  from the desk to slot {d['reserve_slot']} in reserve and back {s(d['desk_reserve_m'], 1)} metres; from there to the shelves {s(d['redistribution_m'], 1)} metres: {s(d['slots'])} distinct slots, {s(d['aisles'])} aisles "
          f"(in order {', '.join(map(str, d['aisle_sequence']))})")
    print(f"  {s(d['m'], 1)} metres in all, {s(d['min'], 1)} minutes of walking; {s(d['m'] / d['units'], 1)} metres per unit. The slot of the farthest product in the carton is {s(d['farthest_from_desk_m'], 1)} metres from the desk")
    print(f"  that day Lumoda puts {s(d['day']['units'])} units back with {s(d['day']['cartons'])} cartons and {s(d['day']['m'])} metres of walking; the {s(d['batch_r0']['cartons'])} cartons closed in this delivery {s(d['batch_r0']['m'])} metres")
    subheading("Where the scene stands in the period")
    y = d["standing"]
    rows = [("units of that day", "the median of the days", "day_units", 0), ("metres per carton that day", "the mean of all the cartons", "day_carton_m", 0), ("the desk–reserve walk of the carton, metres", "the median of the cartons", "desk_reserve_m", 1),
            ("the whole walk of the carton, metres", "the median of the cartons", "carton_m", 1), ("units of the delivery", "the median of the deliveries", "batch_units", 0)]
    table(["measure", "scene", "period", "what the period's number is", "share that is equal or smaller"], [[name, s(y[a]["value"], h), s(y[a]["period"], h), text, pct(100 * y[a]["share"])] for name, text, a, h in rows])
    quiet = y["day_units"]["share"] <= QUIET_SHARE + 1e-9
    print(f"  on {pct(100 * y['day_units']['share'])} of the days of the period there are this many returns or fewer. The carton was chosen by the rule and not changed"
          + (f". It is among the quietest {s(100 * QUIET_SHARE)}% of the period, a quiet day: the percentages of the delivery below do not stand for the period" if quiet else ""))
    subheading("The same delivery, with a cart")
    print(f"  the delivery has {s(d['batch_lines'])} return lines, {s(d['batch_units'])} units; at Lumoda the {s(d['batch_r0']['cartons'])} cartons closed in this delivery hold {s(d['batch_r0']['units'])} units (which is why the numbers are not exactly the same). "
          f"In the table walking, closing and extra time are in separate columns and the last column adds them all up; the extra time is at {s(sb.SORTING_SEC)} seconds extra per unit (no searching is counted on a cart with one carton). The minutes written trip by trip below the table are walking only")
    rows = []
    for name, x in d["arms"].items():
        sorting = x["units"] * sb.SORTING_SEC / 60 if ARMS[name].zoned else 0.0
        searching = sum(t["units"] for t in x["trip_list"] if t["cartons"] > 1) * sb.SEARCHING_SEC / 60 if ARMS[name].open else 0.0
        closing = x["cartons"] * ls.CLOSING_SEC / 60
        rows.append([NAMES[name], s(x["cartons"]), s(x["trips"]), s(x["stops"]), s(x["m"], 1), s(x["min"], 1), s(closing, 1), s(sorting, 1), s(searching, 1), s(x["min"] + closing + sorting + searching, 1)])
    table(["arm", "cartons", "trips", "stops at slots", "metres", "walking min", "closing min", "sorting (extra) min", "searching (extra) min", "min without checking"], rows)
    for name, x in d["arms"].items():
        print(f"  {NAMES[name]}, trip by trip: " + "; ".join(f"{s(t['cartons'])} cartons, {s(t['units'])} units, {s(t['slots'])} slots, {s(t['m'], 1)} metres, {s(t['min'], 1)} minutes" for t in x["trip_list"]))


def demo_results(v: Data) -> list[dict]:
    """The combinations of the site's demo (carton size, seconds of sorting and searching): `trio` and `arm`, the name in the run of the one with the fewest hours."""
    return [{"carton": carton, "sorting_sec": a, "searching_sec": r, "arm": x["first"] + suffix, **x} for carton, suffix in DEMO_CARTONS.items() for a in DEMO_SEC for r in DEMO_SEC for x in (trio(v.o, suffix, a, r),)]


def demo(v: Data) -> None:
    heading("DEMO")
    print(f"  the total hours of R2, R3 and R4 in the headline period ({s(v.k['window']['days'])} days, {s(v.discovery['units'])} units returned), path 0, at the demo's values of the carton size and the two extra times; in R4 K = {s(v.K)}")
    print(f"  tie: the gap of the best two is less than {s(100 * sb.TIE_SHARE)}% of the total; no order is declared in that row. The gaps are those of the one with fewer hours: Lumoda (R0) {s(total(v.o['R0']))} hours, the full cart (R1, Medium carton) {s(total(v.o['R1']))} hours")
    table(["carton", "sorting (extra) sec", "searching (extra) sec", *(SHORT[name] for name in CANDIDATES), "fewest hours (of the three)", "lead over the second, hours", "verdict", "vs R0, hours", "vs R1, hours"],
          [[x["carton"], s(x["sorting_sec"]), s(x["searching_sec"]), *(s(x["total"][name]) for name in CANDIDATES), SHORT[x["first"]], s(x["lead"]), "tie" if x["tie"] else "—",
            *(signed(x["gap"][b]) for b in ("R0", "R1"))] for x in demo_results(v)])
    print(f"  R2 Large ({s(total(v.o['R2_large']))} hours, longer finding in a full carton not counted) takes fewer hours than the one named in, of the {s(len(DEMO_SEC) ** 2)} rows with a Medium carton, {s(_large_carton_count(v.o, DEMO_SEC))}")
    print(f"  longer finding in the Large carton is not counted: the lead of R2 with the Large carton ends if finding takes, per unit, {s(v.k['finding_break_even']['headline']['R2'], 1)} seconds longer against the Medium carton of R2, and against the Medium carton (R4) "
          f"sorted at the desk at {s(sb.SORTING_SEC)} seconds extra, {s(v.k['finding_break_even']['headline']['R4'], 1)} seconds longer")
    subheading("The example delivery of the demo")
    d = v.k["story"]["demo"]
    print("  the rule, without comparing the results of the arrangements: of the deliveries whose first cart is completely full in all six arrangements (R2, R3, R4; Medium and Large carton), the one whose first cart tour under R2 (Medium) is nearest to the median of those deliveries (the first if equal)")
    print(f"  of {s(d['batch_count'])} deliveries the first cart of {s(d['candidates'])} is full in all six arrangements; the median of the first tour of R2 in those deliveries is {s(d['median_m'], 1)} metres")
    print(f"  the delivery: {d['date']}, {_batch_name(d['batch'])}; {s(d['lines'])} return lines, {s(d['units'])} units. The minutes below are walking only; closing and extra time are not in them")
    table(["first cart", "cartons", "units", "slots", "metres", "walking min", "carts in the delivery", "metres in the delivery", "walking min in the delivery"],
          [[NAMES[name], *(s(x["first"][a]) for a in ("cartons", "units", "slots")), s(x["first"]["m"], 1), s(x["first"]["min"], 1), s(x["batch"]["trips"]), s(x["batch"]["m"], 1), s(x["batch"]["min"], 1)]
           for name, x in d["arms"].items()])


def limits(v: Data) -> None:
    heading("LIMITS")
    o = v.o
    aisles = {int(k): n for k, n in v.discovery["occupied_aisles"].items()}
    most = max(aisles, key=aisles.get)
    for x in (f"sorting and searching at {s(sb.SORTING_SEC)} seconds extra per unit each are assumptions; the break-even of sorting against R2 is {s(break_even(o['R4'], o['R2'], 'sorting_sec'), 1)}, that of searching {s(break_even(o['R3'], o['R2'], 'searching_sec'), 1)} "
              "seconds, very close to the assumption: \"sort\" cannot be general advice",
              f"the order depends on this warehouse: on {s(aisles[most])} of {s(sum(aisles.values()))} days the stock stands in {s(most)} aisles (fewest {s(min(aisles))}, most {s(max(aisles))}) and an unsorted Medium carton already goes to {s(v.summary['R2']['carton']['aisles']['mean'], 1)} "
              "aisles on average. In a warehouse with many more aisles the share of the large carton may shrink and the limit of sorting may rise; this was not measured",
              "that Lumoda carries its cartons one at a time is a rule of the engine; for a warehouse with a cart the saving is counted from R1",
              f"checking and packing is {pct(percent(o['R0'].processing_hours, total(o['R0'])))} of the total and no arrangement touches it",
              "longer finding in a large carton and the fatigue of working with a heavy carton are not counted; CARTON SIZE gives the limit",
              "the Extra Large carton was measured only with Lumoda's one-at-a-time rule and in the headline period, not with a cart; because of its weight it is not recommended",
              "the engine does not know when a carton waiting in reserve is taken to the shelves: that going straight to the shelf puts the stock on sale sooner was not measured",
              "queues at the returns desk, shifts and meeting the pickers in the same aisle are not counted",
              "the time to put an item in a slot and to find the slot is not counted in any arm",
              "in R0 and R1 the walk to the shelves starts and ends at the reserve slot; the worker's own way from the desk to that slot and back for this walk is not counted (a rule of the engine). The hours of R0 and R1 are therefore a little short",
              "the hours saved are not money by themselves: the layer has no wage for a warehouse worker, hours are not turned into money",
              "the arm, the number of zones and the headline were chosen in the calibration period; the large carton finding was not added to the candidate list afterwards"):
        print(f"  - {x}")


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


ADDED_UP = ("processing_hours", "closing_hours", "walk_hours", "km", "units", "searched_units", "cartons", "trips", "stops")


def checks(v: Data) -> list[tuple[str, bool]]:
    k, o, cal = v.k, v.o, v.k["calibration"]
    everything = [*o.values(), *v.grid.values()]
    first = o["R0"]
    tie = selection.tie(o)
    return [
        (f"the total of R0 is that of the published record: {s(k['published']['published'], 1) if k['published'] else '—'} hours",
         k["published"] is None or (_close(total(first), k["published"]["published"]) and _close(total(first), k["published"]["hours"]))),
        ("every arm has the same returns and the same hours of checking; the checking is value 0 of the paths",
         all(x.units == first.units and _close(x.processing_hours, first.processing_hours) for x in (*everything, *v.s2.values(), v.s2_k)) and _close(v.processing[0], first.processing_hours)
         and v.discovery["units"] == first.units and all(x.units == v.cal["R0"].units for x in v.cal.values())),
        ("the runner's totals come out again from the components", all(_close(k["total"][name], x) for name, x in v.priced.items()) and set(k["total"]) == set(v.priced)),
        ("years and weeks add up to the window, in every arm",
         all(_close(sum(x[a] for x in d.values()), getattr(y, a)) for y in o.values() for d in (y.yearly, y.weekly) for a in ADDED_UP)),
        ("the full weeks are found again from the window", k["window"]["full_weeks"] == runner.full_weeks((k["window"]["start"], k["window"]["end"]))),
        ("K and the headline arm are found again from calibration by the rule; the large carton does not enter the choice",
         v.K == selection.choose_k({K: total(x) for K, x in v.cal_grid.items()}) and v.arm == selection.choose_arm({name: total(v.cal[name]) for name in LADDER})
         and v.K_growing == selection.choose_k({K: total(x, sorting_sec=selection.growing_sorting_sec(x)) for K, x in v.cal_grid.items()}) and set(cal["total"]) == set(LADDER)),
        ("R4 is the chosen K of the table of zones", o["R4"] == v.grid[v.K]),
        ("R0 and R1, and R2 and R3, have the same number of cartons; an arm that goes straight to the shelf waits for no delivery",
         o["R0"].cartons == o["R1"].cartons and o["R2"].cartons == o["R3"].cartons and not any(o[name].waiting_units for name in o if ARMS[name].closing == "batch")),
        ("the verdict of a tie is found again", (k["tie"]["tie"], k["tie"]["reasons"]) == (tie[0], tie[1])),
        ("the break-even seconds of the large carton are found again",
         all((x is None and y is None) or _close(x, y) for place, d in k["finding_break_even"].items() for name, x in d.items() for y in (finding_break_even(v.places[place]["R2_large"], v.places[place][name]),))),
        ("the summaries of cartons and trips have the cartons, trips, units and kilometres of the arms measured",
         all((z["carton_count"], z["trip_count"], z["units"]) == (o[name].cartons, o[name].trips, o[name].units) and _close(z["km"], o[name].km) for name, z in v.summary.items()) and set(v.summary) == set(story.SUMMARY_ARMS)),
        ("the trips of the scene's delivery carry the units of the whole delivery; the walk of the carton adds up from its two parts",
         all(x["units"] == v.scene["batch_units"] and _close(x["m"], sum(t["m"] for t in x["trip_list"])) for x in v.scene["arms"].values())
         and abs(v.scene["m"] - v.scene["desk_reserve_m"] - v.scene["redistribution_m"]) < 1e-5 and sum(v.scene["subcategories"].values()) == v.scene["units"]),
    ]


def conservation(v: Data) -> None:
    heading("CONSERVATION")
    result = checks(v)
    if broken := [name for name, ok in result if not ok]:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(broken))
    for name, _ in result:
        print(f"  held: {name}")
    print("  tested during the run: every return is packed exactly once, no carton goes over its volume and weight, the walk of a trip with one carton is the engine's (the run would have stopped)")


SECTIONS = (discovery, lumoda, assumptions, calibration, main_table, headline, paths, years, weeks, steps_section, controls, zone_count, carton_size, two_seconds, sensitivity, slotting, scene, demo,
            limits, conservation)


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
