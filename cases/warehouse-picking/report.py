"""ALL the numbers of the Warehouse Picking series (6 articles) are printed here.

    cd cases/warehouse-picking
    python -m warehouse_picking.runner calibrate headline sensitivity limit threeyear exact added_later decomposition measure
    python report.py > output/report.txt

The published articles take their numbers from the Turkish edition's full run of the same case (its `cikti/rapor.txt`);
this report prints the same sections from an English run. The input is only `output/run.json` and `output/demo.json`
(`runner.block_measure`): this file reads no data and runs no arm. If the files are missing, were written with other code
or data, or conservation breaks, not a line goes to stdout; the message goes to stderr, exit code 1.

Definitions:
- **Path median**: the number of the articles. Path 0 is the published world, called "in the published data".
- **Gap**: the arm's value minus Lumoda's on the same path; paired per path, then the median. So it may not exactly equal
  the difference of the medians or the sum of the medians of its parts.
- **Condition**: on each of the five paths, late store orders and late online orders, separately, do not exceed Lumoda's.
- **Headline**: among the arms (K1–K5) that pass the condition, the one with the fewest hours.
- **Work / congestion**: uncongested hours (the same tours with nobody else in the warehouse), and the rest of the hours.
- **Hours of tours started after the last shift**: the duration of tours that START at or after the end of the last shift.
  It does not count a tour that starts before the shift ends and runs over; the hours worked after the last shift are in the
  section WORK AFTER THE LAST SHIFT.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import statistics
import sys
from collections.abc import Callable
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from warehouse_picking import decomposition, combination, story, runner, measure
from warehouse_picking import calibration as calibration_rule
from warehouse_picking import constants as sb
from warehouse_picking import engine as ls
from warehouse_picking import added_later as added_later_rule

RUN = Path(__file__).resolve().parent / "output" / "run.json"
ARMS = sb.ARM_ORDER
NAMES = {"K0": "K0 Lumoda", "K1": "K1 Sequence", "K2": "K2 Batching", "K3": "K3 Proximity", "K4": "K4 Cutoff", "K5": "K5 Combined"}
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
HOURS, WORK, AFTER = "picker_hours", "uncongested_hours", "started_after_hours"
AFTER_ABOVE = "the hours of tours started after the last shift exceed Lumoda's"
LATE_S, LATE_O = "missed_cutoff_store", "missed_cutoff_online"
PARTS = (("walking", "walk_hours"), ("search and picking", "search_pick_hours"), ("sorting", "sorting_hours"))
SETTING_FIELDS = {"K2": ("n",), "K3": ("wave_min",), "K4": ("wave_min", "last_min", "evening_wave_min", "defer_evening"),
                  "K5": ("wave_min", "last_min", "evening_wave_min", "defer_evening", "local_rounds")}
RULE_NAMES = {"current": "current", "night_first": "overnight pool first", "plain_cutoff": "plain cutoff"}
PLAN_NAMES = {"K0": NAMES["K0"], "K4": NAMES["K4"], "K5": NAMES["K5"], "plain_cutoff": "K5, plain cutoff", decomposition.FULL: "full cart (arrival order)",
              combination.NAME: "full cart, plain cutoff"}
MEASURE_NAMES = {"worked_after_hours": "hours worked after the last shift", "own_shift_overrun_hours": "hours past the picker's own shift"}
Paths = dict[int, dict]


class Missing(Exception):
    """The input the report rests on is missing or stale (stderr, exit code 1)."""


# ---------------------------------------------------------------------------
# Format (the rules of the route optimisation report)
# ---------------------------------------------------------------------------


def _none(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _is_zero(text: str) -> bool:
    return not text.strip("−-+0.,")


def s(x, decimals: int = 0) -> str:
    """An English number, half up: 1,234,567 · 0.55 · −3.2 (a negative that rounds to zero has no sign)."""
    if _none(x):
        return "—"
    x = Decimal(repr(float(x)) if isinstance(x, float) else str(x)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    text = f"{x:,.{decimals}f}"
    return text.lstrip("-") if _is_zero(text) else text.replace("-", "−")


def pct(x, decimals: int = 2) -> str:
    """A percentage, x already a percentage: 1.234 → 1.23%; negative → −3.20%."""
    if _none(x):
        return "—"
    text = s(x, decimals)
    return text + "%"


def percent(x) -> str:
    """With two decimals and with one: an article uses either."""
    return f"{pct(x)} ≈ {pct(x, 1)}"


def signed(x, decimals: int = 0) -> str:
    text = s(x, decimals)
    return text if text[0] in "−—" or _is_zero(text) else "+" + text


def clock(minutes: float | None) -> str:
    """Minute of the day → "15:03"; one that runs into the next day "next day 00:05"."""
    if _none(minutes):
        return "—"
    day, minutes = divmod(math.floor(minutes), 1440)
    return ("next day " if day == 1 else "previous day " if day == -1 else "") + f"{minutes // 60:02d}:{minutes % 60:02d}"


def dated(identity: str) -> str:
    return f"{identity[:4]}-{identity[4:6]}-{identity[6:]}"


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


def med(o: Paths, f: str | Callable[[dict], float]) -> float:
    """Path median of a field, or of a calculation per path."""
    return statistics.median(x[f] if isinstance(f, str) else f(x) for x in o.values())


def gap(o: Paths, base: Paths, f: str | Callable[[dict], float] = HOURS, percent: bool = False) -> dict[int, float]:
    """Gap paired per path (`percent`: as a percentage of the base)."""
    if set(o) != set(base):
        raise Missing(f"the paths differ: {sorted(o)} ↔ {sorted(base)}")
    get = (lambda x: x[f]) if isinstance(f, str) else f
    return {y: (get(o[y]) - get(base[y])) * (100 / get(base[y]) if percent else 1) for y in o}


def medf(*a, **k) -> float:
    return statistics.median(gap(*a, **k).values())


def congestion(x: dict) -> float:
    return x[HOURS] - x[WORK]


def ratio(share: str, denominator: str, times: float = 1) -> Callable[[dict], float]:
    return lambda x: times * x[share] / x[denominator] if x[denominator] else float("nan")


def break_even(gaps: dict[float, float]) -> float | None:
    """The sorting time (sec/line) at which the gap in hours is zero, linear between two measurements; the first value if
    there is no saving even there, `None` if there is still a saving at the last value."""

    points = sorted(gaps.items())
    if points[0][1] >= 0:
        return points[0][0]
    for (x0, f0), (x1, f1) in zip(points, points[1:]):
        if f1 >= 0:
            return x0 + (x1 - x0) * f0 / (f0 - f1)
    return None


def condition_text(k: measure.Condition) -> str:
    if k.passed:
        return "holds on all five paths"
    excess = [f"excess of late {name} orders: " + ", ".join(f"path {y} +{s(n)}" for y, n in a.items())
              for name, a in (("store", k.excess_store), ("online", k.excess_online)) if a]
    return f"holds on {k.paths_held}/{len(sb.PATHS)} paths; " + "; ".join(excess)


class Data:
    def __init__(self, k: dict, demo: dict):
        def paths(d):
            return {int(y): x for y, x in d.items()}

        self.k, self.demo = k, demo
        self.headline = {name: paths(k["headline"][name]) for name in ARMS}
        self.lum = self.headline["K0"]
        self.years = {year: {name: paths(d[name]) for name in ARMS} for year, d in sorted(k["years"].items())}
        self.year2023 = {name: paths(k["year2023"][name]) for name in ARMS}
        self.sensitivity = {name: {float(x): paths(o) for x, o in d.items()} for name, d in k["sensitivity"].items()}
        self.limit = {int(n): paths(o) for n, o in k["limit"]["measurement"].items()}
        self.condition = {name: measure.condition_on_paths(self.headline[name], self.lum) for name in ARMS[1:]}
        self.arm, self.passing = measure.headline_arm(self.headline)
        self.day = self.lum[0]["day"]
        self.told = self.arm or "K5"  # without a headline, the scene, the late days and the years describe K5
        self.limit_arm = "K5" if self.told == "K1" else self.told  # K1 does not batch, the limit does not touch it
        self.added_later = {name: {year: paths(o) for year, o in sorted(d.items())} for name, d in k["added_later"]["headline"].items()}
        a = k["decomposition"]
        self.full = {year: paths(o) for year, o in sorted(a["full_cart"]["years"].items())}
        self.full_23 = paths(a["full_cart"]["cal"])
        self.working = {name: {"2023": paths(d["cal"]), **{year: paths(o) for year, o in sorted(d["years"].items())}} for name, d in (a["working"] | {combination.NAME: k["combination"]["working"]}).items()}
        self.combination = {year: paths(o) for year, o in sorted(k["combination"]["measurement"]["years"].items())}
        self.combination_23 = paths(k["combination"]["measurement"]["cal"])
        self.day_names = k["late_days"]["day"]
        self.late_days = {name: {"late": paths(d["late"]), "long": paths(d["long"]), "state": d["state"]}
                          for name, d in k["late_days"]["arms"].items()}


def read(path: Path) -> Data:
    demo = path.with_name("demo.json")
    for y in (path, demo):
        if not y.exists():
            raise Missing(f"{y} is missing; first: python -m warehouse_picking.runner {' '.join(runner.BLOCKS)}")
    k = json.loads(path.read_text(encoding="utf-8"))
    old = [name for name, x in runner.keys().items() if k["keys"].get(name) != x]
    if old:
        raise Missing(f"{path} is stale: its {', '.join(old)} key differs from today's")
    return Data(k, json.loads(demo.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def discovery(v: Data) -> None:
    heading("DISCOVERY")
    for name, label in (("cal", "calibration (2023; the setting is chosen on path 0 only)"), ("headline", "headline (2024–2025, paths 0–4)")):
        p = v.k["window"][name]
        print(f"  {label}: {s(p['day'])} days; {s(p['order'])} orders ({s(p['online'])} online, {s(p['order'] - p['online'])} store "
              f"orders), {s(p['lines'])} lines; {s(p['online'] / p['day'])} online orders a day")
    print("  days are picking days: an order released after the last shift is the next day's work")


def lumoda(v: Data) -> None:
    heading("LUMODA")
    o, x = v.lum, v.lum[0]
    print("  K0 = Lumoda's published plan: every order on its own tours. Hours are path medians; units, tours and metres do not depend on the path")
    print(f"  picker hours {s(med(o, HOURS))} ({s(med(o, HOURS) / v.day, 1)} a day); in the published data (path 0) {s(x[HOURS])}")
    print(f"  hours: online {s(med(o, 'hours_online'))} ({percent(med(o, ratio('hours_online', HOURS, 100)))}), store {s(med(o, 'hours_store'))} "
          f"({percent(med(o, ratio('hours_store', HOURS, 100)))})")
    print(f"  share of tours with 1–5 lines in the hours {percent(med(o, ratio('hours_1_5', HOURS, 100)))}")
    print(f"  single-line online orders {s(x['single_line_online'])} ({percent(100 * x['single_line_online'] / x['orders_online'])}); lines per online "
          f"tour {s(x['lines_online'] / x['tours_online'], 2)}")
    print(f"  tours {s(x['tour'])} (online {s(x['tours_online'])}, store {s(x['tours_store'])}); walking {s(x['walk_m'] / 1000)} km, "
          f"{s(x['walk_m'] / 1000 / v.day, 1)} km a day")
    m, t, st = x["walk_m"] - x["walk_m_online"], x["tours_store"], x["lines"] - x["lines_online"]
    table(["walking", "m per tour", "m per line"],
          [["all tours", s(x["walk_m"] / x["tour"], 1), s(x["walk_m"] / x["lines"], 1)],
           ["online", s(x["walk_m_online"] / x["tours_online"], 1), s(x["walk_m_online"] / x["lines_online"], 1)],
           ["store", s(m / t, 1), s(m / st, 1)]])
    print(f"  late store orders {s(med(o, LATE_S))}, late online orders {s(med(o, LATE_O))} (in the published data {s(x[LATE_S])} and {s(x[LATE_O])})")
    subheading("Online orders released by hour of the day")
    print("  by the calendar hour of release, not by picking day")
    table(["hour", "orders", "a day", "share"], [[f"{h:02d}:00", s(n), s(n / v.day, 1), pct(100 * n / x["orders_online"], 1)]
                                                  for h, n in enumerate(x["online_by_hour"])])
    subheading("Days of the week (per day)")
    table(["day", "number of days", "hours", "tours", "online orders", "store orders"],
          [_week(o, [i], name) for i, name in enumerate(DAYS)] + [_week(o, range(1, 7), "not Monday")])


def _week(o: Paths, days, name: str) -> list[str]:
    n = sum(o[0]["week_days"][i] for i in days)

    def f(field_):
        return med(o, lambda x: sum(x[field_][i] for i in days)) / n if n else None
    return [name, s(n), *(s(f(a), 1) for a in ("week_hours", "week_tours", "week_online", "week_store"))]


def parts(v: Data) -> None:
    heading("PARTS OF THE DURATION")
    print("  picker hours = walking + search and picking + sorting + congestion. The first three are uncongested time; congestion is the rest of the hours.")
    print("  path medians; a share is the median of the shares per path. Medians may not add up exactly; they do per path (CONSERVATION)")
    f = [*((name, field_) for name, field_ in PARTS), ("congestion", congestion)]
    lines = []
    for name, o in v.headline.items():
        r = [NAMES[name]]
        for _, a in f:
            share = med(o, lambda x, a=a: 100 * (x[a] if isinstance(a, str) else a(x)) / x[HOURS])
            r.append(f"{s(med(o, a))} ({pct(share, 1)})")
        lines.append([*r, s(med(o, WORK)), s(med(o, HOURS))])
    table(["arm", *(name for name, _ in f), "uncongested", "hours"], lines)
    congestion_reason(v)


def congestion_reason(v: Data) -> None:
    subheading("Why congestion changes")
    print("  active per tour: people on a tour when a tour starts, averaged over tours. It does not measure crowding: with fewer online tours, the "
          "tours of the crowded Monday and of the stores weigh more in the average")
    print("  time average on tour: total tour hours / calendar hours (24 a day), i.e. people on a tour at a random moment. Ratio: congestion hours "
          "added to one uncongested hour of work")
    print("  the reduction has two parts: less work at Lumoda's ratio, and the rest from the change in the ratio (per path, then the median)")

    def ratio_(x):
        return congestion(x) / x[WORK]

    def two(o):
        return {y: ((o[y][WORK] - v.lum[y][WORK]) * ratio_(v.lum[y]), (ratio_(o[y]) - ratio_(v.lum[y])) * o[y][WORK]) for y in o}
    table(["arm", "active per tour", "time avg. on tour", "congestion hours", "ratio", "gap to Lumoda", "from less work", "from the ratio"],
          [[NAMES[name], s(med(o, ratio("active_total", "tour")), 1), s(med(o, ratio(HOURS, "day")) / 24, 1), s(med(o, congestion)), s(med(o, ratio_), 2), signed(medf(o, v.lum, congestion)),
            *(signed(statistics.median(x[i] for x in two(o).values())) for i in (0, 1))] for name, o in v.headline.items()])
    print("  Mondays and the other days, path 0:")
    lines = []
    for name, g in v.late_days.items():
        d = g["state"]
        for label, choice in (("Monday", _mondays(v)), ("other days", [i for i in range(len(v.day_names)) if i not in set(_mondays(v))])):
            tour, hours_, job = (sum(d[a][i] for i in choice) for a in ("tour", "hours", "uncongested"))
            lines.append([NAMES[name], label, s(sum(d["active"][i] for i in choice) / tour, 1), s(hours_ / len(choice) / 24, 1), s(hours_), s(hours_ - job), s((hours_ - job) / job, 2)])
    table(["arm", "days", "active per tour", "time avg. on tour", "hours", "congestion hours", "ratio"], lines)


def _mondays(v: Data) -> list[int]:
    return [i for i, g in enumerate(v.day_names) if date.fromisoformat(g).weekday() == 0]


def _value(x) -> str:
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, list):
        return ", ".join(map(_value, x))
    return x if isinstance(x, str) else str(x) if isinstance(x, int) and x > 10**6 else s(x, 0 if float(x).is_integer() else 2)


def parameters(v: Data) -> None:
    heading("PARAMETERS")
    for name, x in v.k["parameters"].items():
        if name != "EXACT_SEED":
            print(f"  {name}: {_value(x)}")
    subheading("From the data's engine (the generator's logistics layer)")
    print(f"  cart {s(ls.CART_VOLUME_DM3)} dm³; walking {s(ls.WALK_SPEED, 1)} m/sec")
    print("  median search time (level 1 is the floor; each line's own is random around it), sec per line: " + ", ".join(f"level {k} {s(x, 1)}" for k, x in sorted(ls.SEARCH_SEC.items()))
          + f"; picking time {s(ls.UNIT_PICK_SEC, 1)} sec per unit")
    print(f"  cutoff times: online order {clock(ls.ONLINE_CUTOFF_MIN)} (released before it, the same day; after it, the next day); store order "
          f"{clock(ls.DC_READY_MIN)} (released at {clock(ls.STORE_RELEASE_MIN)})")
    print(f"  the carrier collects online orders once a day, at the cutoff ({clock(ls.ONLINE_CUTOFF_MIN)}): an order picked before the cutoff waits until then")


def setting_text(name: str, a: dict) -> str:
    return ", ".join(f"{x} {_value(a[x])}" for x in SETTING_FIELDS.get(name, ())) or "no setting"


def calibration(v: Data) -> None:
    heading("CALIBRATION")
    k, lum = v.k["calibration"]["arms"], v.k["calibration"]["lumoda"]
    print(f"  2023, path 0. Rule: the cheapest of the settings whose two late counts are each at most {pct(100 * sb.LATE_MARGIN, 0)} of Lumoda's; if none, "
          "the one with the smallest larger ratio (margin not held)")
    print(f"  the cost is used only in the choice: hours, with tours started after the last shift counted {s(sb.OVERTIME_FACTOR, 1)} times (a tour that starts before the shift "
          "ends and runs over is not in this measure; the check with the new measure is in WORK AFTER THE LAST SHIFT)")
    print(f"  Lumoda: {s(lum[HOURS])} hours, hours of tours started after the last shift {s(lum[AFTER], 1)}, late store {s(lum[LATE_S])}, late online {s(lum[LATE_O])}")
    for name, d in k.items():
        subheading(NAMES[name])
        select = d["table"][d["position"]]
        print(f"  chosen: {setting_text(name, d['setting'])}; {s(select['hours'])} hours; margin {'held' if d['margin_held'] else 'not held'}"
              + (f"; {AFTER_ABOVE}" if select["after_hours"] > lum[AFTER] else ""))
        table([*SETTING_FIELDS[name], "hours", "started-after hours", "cost", "late store", "ratio", "late online", "ratio", ""],
              [[*(_value(r[x]) for x in SETTING_FIELDS[name]), s(r["hours"]), s(r["after_hours"], 1), s(r["cost"]), s(r["late_store"]), s(r["ratio_store"], 2),
                s(r["late_online"]), s(r["ratio_online"], 2), "chosen" if i == d["position"] else ""] for i, r in enumerate(d["table"])])
        if name == "K3":
            subheading("K3: the parts of the hours as the wave gets longer")
            table(["wave_min", "online tours", "walking hours", "share of hours", "uncongested work", "congestion", "hours"],
                  [[s(x["wave_min"]), s(o["tours_online"]), s(o["walk_hours"]), pct(100 * o["walk_hours"] / o[HOURS], 1), s(o[WORK]), s(congestion(o)), s(o[HOURS])]
                   for x in v.k["waves"] for o in (x["measurement"],)])
            a, b = (v.k["waves"][i]["measurement"] for i in (0, -1))
            print(f"  from the shortest to the longest: walking {signed(b['walk_hours'] - a['walk_hours'])} ({pct(100 * (b['walk_hours'] / a['walk_hours'] - 1), 1)}), uncongested work "
                  f"{signed(b[WORK] - a[WORK])}, congestion {signed(congestion(b) - congestion(a))}, hours {signed(b[HOURS] - a[HOURS])} ({pct(100 * (b[HOURS] / a[HOURS] - 1), 1)})")


def main_row(name: str, o: Paths, lum: Paths) -> list[str]:
    return [name, s(med(o, HOURS)), s(med(o, ratio("walk_m", "day", .001)) * o[0]["day"]), s(med(o, "tour")),
            s(med(o, ratio("orders_online", "tours_online")), 2), s(med(o, ratio("active_total", "tour")), 1), s(med(o, "waiting_hours")), s(med(o, "started_after_tours")),
            s(med(o, "started_after_hours")), s(med(o, LATE_S)), s(med(o, LATE_O)), signed(medf(o, lum)), pct(medf(o, lum, percent=True)),
            f"{measure.condition_on_paths(o, lum).paths_held}/{len(o)}"]


MAIN_HEADER = ["arm", "hours", "walking km", "tours", "orders/tour", "active pickers", "waiting hours", "tours started after", "started-after hours", "late store", "late online",
               "gap hours", "gap", "paths held"]


def remarks(v: Data, name: str) -> str:
    d = v.k["calibration"]["arms"].get(name)
    return "; ".join(x for x, flag in (("margin not held in 2023", d and not d["margin_held"]),
                                       (AFTER_ABOVE, med(v.headline[name], AFTER) > med(v.lum, AFTER))) if flag)


def main_table(v: Data) -> None:
    heading("MAIN TABLE")
    print("  headline window, path medians. started after: a tour that starts at or after the end of the last shift; it does not count one that runs over (WORK AFTER THE LAST SHIFT); orders/tour is for online tours; "
          "waiting is the time a picker stands free from the shift start or their previous tour until their next tour, and is not in the hours; the time after their last tour is not counted")
    print("  active pickers: people on a tour when a tour starts, averaged per tour; it does not measure crowding (Why congestion changes)")
    table([*MAIN_HEADER, "note"], [[*main_row(NAMES[name], o, v.lum), remarks(v, name)] for name, o in v.headline.items()])


def paths_section(v: Data) -> None:
    heading("PATHS")
    for name, o in v.headline.items():
        subheading(NAMES[name])
        f, y = gap(o, v.lum), gap(o, v.lum, percent=True)
        table(["path", "hours", "uncongested", "gap", "gap %", "late store", "late online"],
              [[str(i), s(x[HOURS]), s(x[WORK]), signed(f[i]), pct(y[i]), s(x[LATE_S]), s(x[LATE_O])] for i, x in o.items()])


def split_text(o: Paths, base: Paths) -> str:
    """The work and the congestion in the gap in hours; medians of the gap paired per path."""
    share = statistics.median(100 * (o[y][WORK] - base[y][WORK]) / f if (f := o[y][HOURS] - base[y][HOURS]) else float("nan") for y in o)
    return f"work {signed(medf(o, base, WORK))} hours, congestion {signed(medf(o, base, congestion))} hours; share of work {pct(share, 1)}"


def gap_lines(v: Data, o: Paths, base: Paths) -> None:
    """The gap in hours, split into work and congestion; all medians of the gap paired per path."""
    n = o[0]["day"]
    print(f"  gap {s(medf(o, base))} hours ({percent(medf(o, base, percent=True))}), {s(medf(o, base) / n, 1)} hours a day")
    print(f"  split of the gap: {split_text(o, base)}")
    print("  parts of the work: " + ", ".join(f"{name} {signed(medf(o, base, field_))}" for name, field_ in PARTS) + " hours")


def headline(v: Data) -> None:
    heading("HEADLINE")
    if v.arm:
        o = v.headline[v.arm]
        print(f"  headline arm: {NAMES[v.arm]}; {s(med(o, HOURS))} hours, Lumoda {s(med(v.lum, HOURS))}")
        gap_lines(v, o, v.lum)

        def with_overtime(x):
            return x[HOURS] + (sb.OVERTIME_FACTOR - 1) * x[AFTER]
        print(f"  secondary: if the hours of tours started after the last shift counted {s(sb.OVERTIME_FACTOR, 1)} times, gap {s(medf(o, v.lum, with_overtime))} hours ({percent(medf(o, v.lum, with_overtime, percent=True))})")
        f, y = gap(o, v.lum), gap(o, v.lum, percent=True)
        print("  path by path: " + "; ".join(f"path {i} {signed(f[i])} hours ({pct(y[i])})" for i in f))
        print(f"  in the published data (path 0): {s(o[0][HOURS])} hours, Lumoda {s(v.lum[0][HOURS])}")
        print(f"  arms that pass the condition (fewest hours first): {', '.join(v.passing)}")
    else:
        print("  no arm passes the condition: no saving under this condition")
    for name, k in v.condition.items():
        print(f"  {NAMES[name]}: {condition_text(k)}; gap {signed(medf(v.headline[name], v.lum))} hours ({pct(medf(v.headline[name], v.lum, percent=True))})")


def years(v: Data) -> None:
    heading("YEARS")
    arms = list(dict.fromkeys(("K0", v.told, "K5")))
    for year, d in v.years.items():
        subheading(f"{year} ({s(d['K0'][0]['day'])} days)")
        table(MAIN_HEADER, [main_row(NAMES[name], d[name], d["K0"]) for name in arms])
        for name in arms[1:]:
            print(f"  {NAMES[name]}: {condition_text(measure.condition_on_paths(d[name], d['K0']))}")
            print(f"  {NAMES[name]}, hours of tours started after the last shift against Lumoda: " + "; ".join(
                f"path {y} {signed(o[AFTER] - d['K0'][y][AFTER])}" for y, o in d[name].items()))
        days = [i for i, g in enumerate(v.day_names) if g.startswith(str(year))]
        x = v.late_days[v.told]["state"]
        overtime, last = (sum(x[a][i] or 0 for i in days) for a in ("after_hours", "after_last_wave"))
        print(f"  {NAMES[v.told]}, hours of tours started after the last shift (path 0): {s(overtime)}; of these, {s(last)} hours ({pct(100 * last / overtime if overtime else None, 1)}) are of tours released at the last "
              "close, one minute before the shift ends")


STATE_HEADER = ["day", "", "arm", "late online", "late store", "overnight pool", "late in it", "pool hours", "store hours", "roster hours", "pool's first",
                "pool's last", "store hours before", "daytime orders before", "store tours prioritised"]
STATE_FIELDS = ("late", "late_store", "night", "night_late", "night_hours", "store_hours", "roster_hours", "night_first_start", "night_last_start", "before_store_hours",
                "before_daytime", "priority_share")
LATEST_DAYS, WORST_DAYS = 10, 5  # number of days in the concentration table and in the year gap


def _state_cells(d: dict) -> list[str]:
    extra = {"night_first_start": clock, "night_last_start": clock, "priority_share": lambda x: pct(None if x is None else 100 * x, 0)}
    return [extra[a](d[a]) if a in extra else s(d[a], 1 if a.endswith("hours") else 0) for a in STATE_FIELDS]


def _top(x: list[int], n: int, choice=None) -> list[int]:
    """Positions of the largest `n` values, zeros excluded (the earlier day on ties)."""
    return [i for i in sorted(choice if choice is not None else range(len(x)), key=lambda i: (-x[i], i))[:n] if x[i] > 0]


def _concentration(v: Data, name: str, period: str, choice: list[int]) -> list[str]:
    g = v.late_days[name]
    top = {y: sum(x[i] for i in choice) for y, x in g["late"].items()}
    share = [100 * sum(x[i] for i in _top(x, LATEST_DAYS, choice)) / top[y] if top[y] else float("nan") for y, x in g["late"].items()]
    mondays = set(_mondays(v))
    monday_share = [100 * sum(x[i] for i in choice if i in mondays) / top[y] if top[y] else float("nan") for y, x in g["late"].items()]
    empty = [sum(x[i] == 0 for i in choice) for x in g["late"].values()]
    r = [NAMES[name], period, s(statistics.median(top.values())), pct(statistics.median(share), 1), pct(statistics.median(monday_share), 1), s(statistics.median(empty))]
    if not (best := _top(g["late"][0], 1, choice)):
        return [*r, "—", "—", "—", "—"]
    online = g["state"]["online"]
    return [*r, dated(v.day_names[best[0]]), s(g["late"][0][best[0]]), s(online[best[0]]), s(online[best[0]] / statistics.median(online), 2)]


def late_orders(v: Data) -> None:
    heading("LATE ORDERS")
    arm, n = v.told, len(v.day_names)
    year = {y: [i for i, g in enumerate(v.day_names) if g.startswith(y)] for y in v.years}
    print("  late online orders are counted on the day they are picked; the numbers are per path, then the median. The latest day is from path 0; its multiple is the ratio of that day's "
          "online orders to the median day")
    table(["arm", "period", "late online", f"share of the latest {LATEST_DAYS} days", "share of Mondays", "days with none late", "latest day", "late", "online", "multiple"],
          [_concentration(v, name, d, x) for name in v.late_days for d, x in (("two years", list(range(n))), *year.items())])

    k5, k0 = v.late_days[arm], v.late_days["K0"]
    limit_min = sb.LATE_MIN_EDGES[-1]
    subheading(f"Late orders released more than {limit_min} minutes before the cutoff")
    for name, g in v.late_days.items():
        long_ = statistics.median(map(sum, g["long"].values()))
        first = _top(g["late"][0], LATEST_DAYS)
        u = g["long"][0]
        print(f"  {NAMES[name]}: {s(long_)}; on path 0 {s(sum(u))}, on the latest {LATEST_DAYS} days {s(sum(u[i] for i in first))}; already waiting at opening "
              f"{s(sum(g['state']['night_late']))}")

    days = _top(k5["late"][0], LATEST_DAYS)
    subheading(f"The latest {len(days)} days for {NAMES[arm]}, path 0")
    print(f"  overnight pool: the online orders waiting when the first shift opens. Hours are measured picker hours; the roster is the people-hours on "
          f"shift up to {clock(ls.ONLINE_CUTOFF_MIN)}")
    print("  before: work started before the last of the overnight pool has started. Store tours prioritised: the share of store tours the plan puts ahead of the whole overnight pool")
    lines = [[dated(v.day_names[i]) if name == "K0" else "", DAYS[date.fromisoformat(v.day_names[i]).weekday()] if name == "K0" else "", NAMES[name],
              *_state_cells({a: g["state"][a][i] for a in STATE_FIELDS})] for i in days for name, g in v.late_days.items()]
    others = [i for i in _mondays(v) if i not in days]
    for name, g in v.late_days.items():
        d = {a: statistics.median(x) if (x := [g["state"][a][i] for i in others if g["state"][a][i] is not None]) else None for a in STATE_FIELDS}
        lines.append([f"other {s(len(others))}" if name == "K0" else "", "Mondays, median" if name == "K0" else "", NAMES[name], *_state_cells(d)])
    table(STATE_HEADER, lines)
    d = k5["state"]
    single = sum(d["night_hours"][i] <= d["roster_hours"][i] for i in days)
    together = sum(d["night_hours"][i] + d["store_hours"][i] <= d["roster_hours"][i] for i in days)
    print(f"  {NAMES[arm]}, against the roster up to {clock(ls.ONLINE_CUTOFF_MIN)} (as a total of hours): the overnight pool fits on its own on {single}/{len(days)} days; "
          f"together with the store work it fits on {together}/{len(days)} days")
    print("  total of these days: " + "; ".join(
        f"{NAMES[name]} late online {s(sum(g['state']['late'][i] for i in days))} (from the overnight pool {s(sum(g['state']['night_late'][i] for i in days))}), "
        f"late store {s(sum(g['state']['late_store'][i] for i in days))}" for name, g in v.late_days.items()))

    for y, choice in year.items():
        subheading(f"{y}: which days make the gap between {NAMES[arm]} and Lumoda")
        f = {path: [k5["late"][path][i] - k0["late"][path][i] for i in range(n)] for path in sb.PATHS}
        mid = [statistics.median(f[path][i] for path in sb.PATHS) for i in range(n)]
        worst_, good = _top(mid, WORST_DAYS, choice), _top([-x for x in mid], WORST_DAYS, choice)
        print(f"  gap day by day, path median: the {WORST_DAYS} days on which it falls furthest behind and gets furthest ahead")
        table(["day", "", "K0 late", f"{arm} late", "gap"],
              [[dated(v.day_names[i]), DAYS[date.fromisoformat(v.day_names[i]).weekday()],
                *(s(statistics.median(g["late"][path][i] for path in sb.PATHS)) for g in (k0, k5)), signed(mid[i])] for i in [*worst_, *good]])
        print(f"  path by path: the {len(worst_)} days on which it falls furthest behind, the rest of the year, total")
        table(["path", f"first {len(worst_)} days", "rest of the year", "total"],
              [[str(path), signed(a := sum(x[i] for i in worst_)), signed(sum(x[i] for i in choice) - a), signed(sum(x[i] for i in choice))]
               for path, x in f.items()])


def arm_section(v: Data, name: str) -> None:
    heading(name)
    o, previous = v.headline[name], ARMS[ARMS.index(name) - 1]
    print(f"  {NAMES[name]}: {setting_text(name, v.k['settings'][name])}")
    print(f"  condition: {condition_text(v.condition[name])}")
    for base in dict.fromkeys(("K0", previous)):
        subheading(f"{name} − {NAMES[base]}")
        gap_lines(v, o, v.headline[base])
        t = v.headline[base]
        print(f"  walking {signed(medf(o, t, 'walk_m') / 1000)} km ({pct(medf(o, t, 'walk_m', percent=True))}); tours {signed(medf(o, t, 'tour'))}; "
              f"late store {signed(medf(o, t, LATE_S))}, late online {signed(medf(o, t, LATE_O))}")
    subheading(f"{name}: late online orders")
    for a in ("K0", name):
        late_distribution(v.headline[a], NAMES[a], v.k["fill"]["release"])


def late_distribution(o: Paths, name: str, released: list[int]) -> None:
    print(f"  {name}: {s(med(o, LATE_O))} late; started on their own the minute they were released and still late {s(med(o, 'unavoidable_late'))}")
    limit = sb.LATE_MIN_EDGES
    label = [f"at most {limit[0]} min", *(f"{b} min" if b == a + 1 else f"{a + 1}–{b} min" for a, b in zip(limit, limit[1:])),
             f"more than {limit[-1]} min"]
    n = [med(o, lambda x, i=i: x["late_release_gap"][i]) for i in range(len(label))]
    print("    release to cutoff: " + "; ".join(f"{e} {s(x)}" for e, x in zip(label, n)))
    print("    share late among the orders released in that band: " + "; ".join(f"{e} {pct(100 * x / y if y else None, 1)} (of {s(y)} orders)"
                                                                                for e, x, y in zip(label, n, released)))


def sensitivity(v: Data) -> None:
    heading("SENSITIVITY")
    print("  the sorting time (sec/line) changes, the plans stay the same; break-even is a linear interpolation on the path median of the gap")
    for name, d in v.sensitivity.items():
        subheading(NAMES[name])
        f = {x: medf(o, v.lum) for x, o in d.items()}
        b = break_even(f)
        upper = max(f)
        print("  " + (f"break-even above {s(upper)} sec: even at {s(upper)} sec the gap is {signed(f[upper])} hours" if b is None else
                      "no saving at any value" if f[min(f)] >= 0 else f"break-even: {s(b, 1)} sec per line"))
        table(["sec/line", "hours", "gap hours", "gap", "late store", "late online", "condition"],
              [[s(x), s(med(o, HOURS)), signed(f[x]), percent(medf(o, v.lum, percent=True)), s(med(o, LATE_S)), s(med(o, LATE_O)),
                condition_text(measure.condition_on_paths(o, v.lum))] for x, o in d.items()])


def fill(v: Data) -> None:
    heading("HOW FULL THE CART IS")
    print(f"  online tours by the number of orders they carry; does not depend on the path (at most {sb.MAX_ORDERS} on a tour)")
    for name, n in v.k["fill"].items():
        if name == "release":
            continue
        tour, upper = sum(n), min(v.k["settings"][name]["n"], sb.MAX_ORDERS) if name == "K2" else sb.MAX_ORDERS
        order_count = sum(i * x for i, x in enumerate(n))
        print(f"  {NAMES[name]}: {s(tour)} online tours; with exactly {upper} orders {s(n[upper])} ({percent(100 * n[upper] / tour)} of tours, "
              f"{percent(100 * upper * n[upper] / order_count)} of orders); with fewer {s(tour - n[upper])}, with a single order {s(n[1])}")


def limit(v: Data) -> None:
    heading("LIMIT")
    name = v.k["limit"]["arm"]
    if v.arm == "K1":
        print("  the headline arm K1 does not batch and the order limit does not touch it: the limit was measured on K5")
    print(f"  {NAMES[name]}, planned again with at most this many orders on a tour, everything else the same; it does not select the headline (limit {sb.MAX_ORDERS})")
    table(["at most", *MAIN_HEADER[1:]], [main_row(s(n), o, v.lum) for n, o in v.limit.items()])


def optimality_gap(v: Data) -> None:
    heading("OPTIMALITY GAP")
    t = v.k["exact"]
    o = t["example"]
    n = [r["order_count"] for r in o]
    print(f"  {s(len(o))} small pools from the headline window ({min(n)}–{max(n)} orders), at most 4 orders on a tour; by planned duration, not measured")
    proven = sum(r["optimal"] for r in o)
    print(f"  pools with a proven exact solution {s(proven)}" + ("; for the rest the comparison is with the best solution found" if proven < len(o) else ""))
    for name, label in (("K3", "proximity (K3)"), ("K5", "with local search (K5)")):
        print(f"  {label}: longer than the exact solution by {percent(t['mean'][name])} on average, {percent(t['worst'][name])} at worst; "
              f"the exact solution itself in {s(sum(r[name] < 1e-6 for r in o))} pools")


def scene(v: Data) -> None:
    heading("SCENE")
    d = v.k["scene"]
    print(f"  day: Monday {dated(d['day'])}, path 0; of {s(d['monday'])} Mondays the one whose number of online orders is nearest to the median "
          f"({s(d['online'])}; median {s(d['median_online'], 1)})")
    print(f"  opening {clock(d['shift_start'])}; shifts: "
          + "; ".join(f"{x['shift']} {clock(x['start_min'])}–{clock(x['end_min'])} {s(x['headcount'])} people" for x in d["roster"]))
    print(f"  at opening {s(d['roster_first'])} pickers, {s(d['store_orders'])} store orders, {s(d['waiting_at_opening'])} online orders waiting from the night")
    for name, x in d["arms"].items():
        subheading(f"that day, {NAMES[name]}")
        print(f"  {s(x['tour'])} tours (online {s(x['tours_online'])}, store {s(x['tours_store'])}), {s(x['hours'], 1)} hours (online {s(x['hours_online'], 1)}, "
              f"store {s(x['hours_store'], 1)}), {s(x['metres'] / 1000, 1)} km; {s(x['orders_per_tour'], 2)} orders per online tour")
        print(f"  tours started in the opening minute: store {s(x['opening_store'])}, online {s(x['opening_online'])}; first store tour "
              f"{clock(x['first_store_start'])}, last store tour ends {clock(x['last_store_end'])}")
        print(f"  first online tour {clock(x['first_online_start'])}; the last of those waiting from the night starts {clock(x['night_last_start_min'])}; an order released in the daytime waits "
              f"a median {s(x['daytime_wait_median_min'], 1)} min, at most {s(x['daytime_wait_longest_min'], 1)}, until picking starts")
        print(f"  late store orders {s(x['late_store'])}, late online orders {s(x['late_online'])}")
    o = d["example"]
    subheading("Slots side by side, separate tours")
    if o is None:
        print("  no example that day")
        return
    print(f"  at least three single-line orders released in the same hour, in the same aisle at most {story.NEAR_BAYS} bays apart: that day "
          f"{s(d['example_clusters'])} clusters; the largest has {s(o['cluster_size'])} orders, hour {o['hours']:02d}:00–{o['hours']:02d}:59, aisle {o['aisle']}")
    table(["order", "slot", "bay", "units", "picker", "released", "started", "duration min", "walking m"],
          [[r["order"], r["slot"], s(r["bay"]), s(r["units"]), r["picker"], clock(r["release_min"]), clock(r["start_min"]), s(r["duration_min"], 1), s(r["metres"], 1)]
           for r in o["orders"]])
    n = len(o["orders"])
    print(f"  the table has {'all of them' if n == o['cluster_size'] else f'the first {n} orders by release'}; one tour takes at most {sb.MAX_ORDERS} orders and "
          f"{s(ls.CART_VOLUME_DM3)} dm³")
    print(f"  separately, at Lumoda: {s(o['separate_metres'], 1)} m, {s(o['separate_min'], 1)} min")
    print(f"  these {n} orders on one tour: it starts at {clock(o['together_earliest_min'])} at the earliest (the last one is released then), and the first order waits {s(o['together_first_waits_min'])} min "
          f"for it; {s(o['together_volume'], 1)} dm³ in total, which fits the cart")
    print(f"  the single tour's walk: {s(o['together_metres'], 1)} m on the shortest walk ({s(o['together_walk_sec'])} sec at 1 m/sec), sorting "
          f"{s(o['together_sorting_sec'])} sec; search and picking are the same in both cases and are not here")
    print(f"  over how many separate tours the cluster's {s(o['cluster_size'])} orders are spread: "
          + "; ".join(f"{NAMES[name]} {s(x['tour'])} (at most {s(x['max_orders'])} orders together{'' if x['moment'] is None else f"; released at {s(x['moment'])} different moments"})" for name, x in o["spread"].items()))
    for t in o["headline"]:
        print(f"  {NAMES[d['arm']]}: {s(t['from_example'])} of these orders are on the tour that starts at {clock(t['start_min'])}; the tour has {s(t['order_count'])} orders, {s(t['lines'])} lines, "
              f"{s(t['metres'], 1)} m, {s(t['duration_min'], 1)} min")


def demo(v: Data) -> None:
    heading("DEMO")
    d = v.k["demo"]
    print(f"  day: {dated(d['day'])}, path 0; of {s(d['weekdays'])} weekdays the one whose number of online orders is nearest to the median ({s(d['online'])}; median "
          f"{s(d['median_online'], 1)})")
    print(f"  hour {d['hours']:02d}:00–{d['hours']:02d}:59: of the daytime hours the one whose number of released orders is nearest to the median ({s(d['orders_in_hour'])}; median "
          f"{s(d['hour_median'], 1)}). The tours are the online tours released within that hour")
    table(["arm", "tours", "orders", "walking m", "duration min", "m per order", "min per order", "late"],
          [[NAMES[name], s(x["tour"]), s(x["order_count"]), s(x["metres"], 1), s(x["minutes"], 1), s(x["metres"] / x["order_count"], 1) if x["order_count"] else "—",
            s(x["minutes"] / x["order_count"], 2) if x["order_count"] else "—", s(x["late"])] for name, x in d["arms"].items()])


def three_years(v: Data) -> None:
    heading("THREE YEARS")
    o = {name: {y: measure.add_up([v.year2023[name][y], v.headline[name][y]]) for y in sb.PATHS} for name in ARMS}
    print(f"  the sum of 2023 and the headline ({s(o['K0'][0]['day'])} days), same settings. The settings were chosen in 2023: a secondary line, not the headline")
    print("  the two windows were planned separately: the last day of 2023 leaves no work to the next day")
    table(MAIN_HEADER, [main_row(NAMES[name], x, o["K0"]) for name, x in o.items()])


def added_later(v: Data) -> None:
    heading("ADDED LATER")
    d = v.k["added_later"]["choice"]
    rule, lum23 = d["rule"], v.k["calibration"]["lumoda"]
    print("  tried after the headline had been seen; the rule was chosen in 2023 only; it is not the headline")
    print("  K5's chosen setting and the same tours; only the rule by which a free picker takes the next job changes:")
    print("  - current: earliest cutoff − planned duration first (K5 itself)")
    print("  - overnight pool first: the online orders waiting when the first shift opens come before all other work, the rest as in the current rule")
    print(f"  - plain cutoff: earliest cutoff first; online work whose cutoff is the same day ({clock(ls.ONLINE_CUTOFF_MIN)}) comes before stores "
          f"({clock(ls.DC_READY_MIN)})")
    subheading("2023, path 0: choosing the rule")
    print(f"  the rule of CALIBRATION: the cheapest of those whose two late counts are each at most {pct(100 * sb.LATE_MARGIN, 0)} of Lumoda's. Lumoda: {s(lum23[HOURS])} hours, "
          f"hours of tours started after the last shift {s(lum23[AFTER], 1)}, late store {s(lum23[LATE_S])}, late online {s(lum23[LATE_O])}; margin {'held' if d['margin_held'] else 'not held'}")
    table(["rule", "hours", "started-after hours", "cost", "late store", "ratio", "late online", "ratio", ""],
          [[RULE_NAMES[r["rule"]], s(r["hours"]), s(r["after_hours"], 1), s(r["cost"]), s(r["late_store"]), s(r["ratio_store"], 2), s(r["late_online"]),
            s(r["ratio_online"], 2), "chosen" if r["rule"] == rule else ""] for r in d["table"]])
    if rule == added_later_rule.CURRENT:
        print("  the current rule stayed: there is no new rule to measure in the headline period")
    else:
        own, name = v.added_later[rule], f"K5, {RULE_NAMES[rule]}"
        for label, o, k5, lum in (("headline period", _two_years(own), v.headline["K5"], v.lum),
                                  *((year, own[year], x["K5"], x["K0"]) for year, x in v.years.items())):
            subheading(label)
            table(MAIN_HEADER, [main_row(NAMES["K0"], lum, lum), main_row("K5, current", k5, lum), main_row(name, o, lum)])
            print(f"  {name}: {condition_text(measure.condition_on_paths(o, lum))}")
            print(f"  against the current K5: hours {signed(medf(o, k5))} ({pct(medf(o, k5, percent=True))}), late online {signed(medf(o, k5, LATE_O))} "
                  f"({pct(medf(o, k5, LATE_O, percent=True), 1)}), late store {signed(medf(o, k5, LATE_S))}, hours of tours started after the last shift {signed(medf(o, k5, AFTER))}, "
                  f"tours started after it {signed(medf(o, k5, 'started_after_tours'))}")
            print(f"  split of the gap (against the current K5): {split_text(o, k5)}")
    if rule != (previous := added_later_rule.MEASURED_BEFORE):
        o = _two_years(v.added_later[previous])
        year = "; ".join(f"in {y} late online {s(med(x, LATE_O))}, condition {measure.condition_on_paths(x, v.years[y]['K0']).paths_held}/{len(x)}"
                         for y, x in v.added_later[previous].items())
        print(f"\n  {RULE_NAMES[previous]}: not chosen, but it had been measured once in the headline period before the choice; the result: {s(med(o, HOURS))} hours (from Lumoda "
              f"{pct(medf(o, v.lum, percent=True))}), hours of tours started after the last shift {s(med(o, AFTER))}, late store {s(med(o, LATE_S))}, late online {s(med(o, LATE_O))}, condition "
              f"{measure.condition_on_paths(o, v.lum).paths_held}/{len(o)}; {year}")
    if absent := [RULE_NAMES[r["rule"]] for r in d["table"] if r["rule"] not in (*v.added_later, added_later_rule.CURRENT)]:
        print(f"  not measured in the headline period: {', '.join(absent)}")


def saving(v: Data) -> None:
    heading("WHERE THE SAVING COMES FROM")
    print("  decomposition arm: its setting was not chosen (it is K5's); it is not the headline and shows where the saving comes from")
    print(f"  full cart (arrival order): K5's waves, schedule and queue priority; within a wave, regardless of proximity, orders go in arrival order onto carts of at most {sb.MAX_ORDERS} "
          "orders, and tours take the shortest walk")
    print("  full cart, plain cutoff: the same tours; a free picker takes the job with the earliest cutoff (the rule chosen in ADDED LATER). No choice, not the headline; both were tried after the headline")
    print("  Lumoda → full cart: filling the cart, the order within a tour and the cutoff schedule. Full cart → K5: choosing orders by proximity (K4) and local search (K5)")
    periods = (("headline period", _two_years(v.full), _two_years(v.combination), v.headline), *((year, o, v.combination[year], v.years[year]) for year, o in v.full.items()),
               ("2023, path 0", v.full_23, v.combination_23, {name: {0: o[0]} for name, o in v.year2023.items()}))
    for label, full, plain, d in periods:
        lum, k4, k5 = d["K0"], d["K4"], d["K5"]
        subheading(label)
        table(MAIN_HEADER, [_saving_row(name, o, lum) for name, o in ((NAMES["K0"], lum), (PLAN_NAMES[decomposition.FULL], full), (PLAN_NAMES[combination.NAME], plain),
                                                                      (NAMES["K4"], k4), (NAMES["K5"], k5))])
        if len(full) == len(sb.PATHS):
            print(f"  full cart: {condition_text(measure.condition_on_paths(full, lum))}")
            print(f"  full cart, plain cutoff: {condition_text(measure.condition_on_paths(plain, lum))}")
        print(f"  effect of the plain cutoff on the full cart: hours {signed(medf(plain, full))}, late online {signed(medf(plain, full, LATE_O))}, late store {signed(medf(plain, full, LATE_S))}")

        def share(a, b, full=full, lum=lum, k5=k5):
            return statistics.median(100 * (a[y][HOURS] - b[y][HOURS]) / (k5[y][HOURS] - lum[y][HOURS]) for y in full)
        print(f"  K5's saving {s(medf(k5, lum))} hours ({percent(medf(k5, lum, percent=True))}):")
        for name, a, b in (("full cart and cutoff schedule (full cart − Lumoda)", full, lum), ("proximity and local search (K5 − full cart)", k5, full),
                           ("  of which proximity (K4 − full cart)", k4, full), ("  of which local search (K5 − K4)", k5, k4)):
            print(f"    {name}: {signed(medf(a, b))} hours, {percent(share(a, b))} of the saving; of Lumoda's hours "
                  f"{percent(statistics.median(100 * (a[y][HOURS] - b[y][HOURS]) / lum[y][HOURS] for y in a))}; {split_text(a, b)}")
        if len(full) == len(sb.PATHS):
            print(f"  in the published data (path 0): Lumoda {s(lum[0][HOURS])}, full cart {s(full[0][HOURS])} ({percent(gap(full, lum, percent=True)[0])}), K5 {s(k5[0][HOURS])} "
                  f"({percent(gap(k5, lum, percent=True)[0])}); late online {s(lum[0][LATE_O])}, {s(full[0][LATE_O])}, {s(k5[0][LATE_O])}; late store {s(lum[0][LATE_S])}, "
                  f"{s(full[0][LATE_S])}, {s(k5[0][LATE_S])}")
    subheading("The same in the calibration tables (2023, path 0)")
    cal, lum = v.k["calibration"]["arms"], v.k["calibration"]["lumoda"][HOURS]
    end_, full, near = _chosen_row(cal["K2"]), max(cal["K2"]["table"], key=lambda x: x["n"]), _chosen_row(cal["K3"])
    print("  batching in arrival order (K2) and proximity (K3), without a wave or a cutoff schedule:")
    print(f"  Lumoda {s(lum)}; arrival order in {end_['n']}s {s(end_['hours'])} (from Lumoda {percent(100 * (end_['hours'] / lum - 1))}); arrival order in {full['n']}s "
          f"{s(full['hours'])} ({percent(100 * (full['hours'] / lum - 1))}); proximity, a {near['wave_min']} min wave {s(near['hours'])} ({percent(100 * (near['hours'] / lum - 1))})")
    print(f"  from batches of {full['n']} to proximity: {signed(near['hours'] - full['hours'])} hours ({percent(100 * (near['hours'] / full['hours'] - 1))}), of Lumoda's hours "
          f"{percent(100 * (near['hours'] - full['hours']) / lum)}")


def _chosen_row(d: dict) -> dict:
    return d["table"][d["position"]]


def _saving_row(name: str, o: Paths, lum: Paths) -> list[str]:
    """`main_row`; if not all paths are there (2023, path 0) the condition column is empty."""
    if len(o) == len(sb.PATHS):
        return main_row(name, o, lum)
    exact = main_row(name, {y: o[0] for y in sb.PATHS}, {y: lum[0] for y in sb.PATHS})
    return [*exact[:-1], ""]


def after_shift(v: Data) -> None:
    heading("WORK AFTER THE LAST SHIFT")
    print("  hours of tours started after the last shift: the duration of tours that start at or after the end of the last shift (the column of the other sections)")
    print("  hours worked after the last shift: the part of the tours that falls after the end of the last shift; includes tours that start before the end and run over")
    print("  hours past the picker's own shift: the part of the tours that falls after the end of the picker's own shift (morning work that runs into the afternoon counts too)")
    print("  from the last close: the part of the hours worked after the last shift from tours released in the last wave, one minute before the shift ends")
    lum = v.working["K0"]
    old = {"K0": {"2023": v.year2023["K0"], **{y: d["K0"] for y, d in v.years.items()}}, "K4": {"2023": v.year2023["K4"], **{y: d["K4"] for y, d in v.years.items()}},
           "K5": {"2023": v.year2023["K5"], **{y: d["K5"] for y, d in v.years.items()}}, decomposition.FULL: {"2023": v.full_23, **v.full},
           combination.NAME: {"2023": v.combination_23, **v.combination}, "plain_cutoff": v.added_later.get("plain_cutoff", {})}

    def period(x, years_):
        return None if any(y not in x for y in years_) else {y: decomposition.add_up([{a: b for a, b in x[year][y].items() if a in _WORKING} for year in years_])
                                                             for y in lum[years_[0]]}
    for label, years_ in (("headline period", list(v.years)), *((y, [y]) for y in v.years), ("2023, path 0", ["2023"])):
        subheading(label)
        base, lines = period(lum, years_), []
        for name, d in v.working.items():
            o, e = period(d, years_), period(old[name], years_)
            lines.append([PLAN_NAMES[name], s(med(e, AFTER)) if e else "—", s(med(o, "worked_after_hours")), signed(medf(o, base, "worked_after_hours")), s(med(o, "started_before_hours")),
                          "—" if o[0]["last_wave_hours"] is None else f"{s(med(o, 'last_wave_hours'))} ({pct(med(o, ratio('last_wave_hours', 'worked_after_hours', 100)), 1)})",
                          s(med(o, "own_shift_overrun_hours")), signed(medf(o, base, "own_shift_overrun_hours"))])
        table(["plan", "started-after hours", "worked-after hours", "gap to Lumoda", "started before, ran over", "from the last close", "past own shift", "gap to Lumoda"], lines)
        if len(base) == len(sb.PATHS):
            for name in ("K5", "plain_cutoff", combination.NAME):
                o = period(v.working[name], years_)
                for a, label_2 in MEASURE_NAMES.items():
                    print(f"  {PLAN_NAMES[name]}, {label_2}, against Lumoda: " + "; ".join(f"path {y} {signed(x)}" for y, x in gap(o, base, a).items()))
    o, base = period(v.working["K5"], list(v.years)), period(lum, list(v.years))
    for a, label_2 in MEASURE_NAMES.items():
        def with_overtime(breakdown, c, a=a):
            return {y: {"x": breakdown[y][HOURS] + (sb.OVERTIME_FACTOR - 1) * c[y][a]} for y in breakdown}
        z, t = with_overtime(v.headline["K5"], o), with_overtime(v.lum, base)
        print(f"  K5's gap if the {label_2} counted {s(sb.OVERTIME_FACTOR, 1)} times: {s(medf(z, t, 'x'))} hours ({percent(medf(z, t, 'x', percent=True))})")
    subheading("The choices with the new measures (2023, path 0)")
    print(f"  the settings and the priority rule were chosen with the hours of tours started after the last shift counted {s(sb.OVERTIME_FACTOR, 1)} times. The cost only decides between candidates the lateness rule treats as equal")
    for name, x in v.k["decomposition"]["choice"].items():
        label_ = "priority rule" if name == "rule" else NAMES[name]
        if len(x["candidate"]) == 1:
            print(f"  {label_}: a single candidate, the cost plays no part in the choice")
            continue
        same = all(x[a]["position"] == x["old"]["position"] for a in decomposition.MEASURES)
        print(f"  {label_}: {len(x['candidate'])} candidates; with both new measures the choice {'is the same' if same else 'CHANGES'} (cost of the candidates, with the old measure "
              + " and ".join(map(s, x["old"]["cost"])) + "; " + "; ".join(f"with the {MEASURE_NAMES[a]} " + " and ".join(map(s, x[a]["cost"])) for a in decomposition.MEASURES) + ")")


_WORKING = ("worked_after_hours", "started_before_hours", "last_wave_hours", "own_shift_overrun_hours", AFTER)


def _decomposition_plans(v: Data) -> bool:
    """Every order line is once in the decomposition arm's plan and in the plans measured again; the arm picked all orders of the window."""
    for p, x in v.k["decomposition"]["plans"].items():
        if x["ledger"]["lines"] != v.k["window"][p]["lines"] or not set(x) >= {*decomposition.PLANS, "ledger"} or any(o != x["ledger"] for o in x.values()):
            return False
    if any(x[combination.NAME] != x["ledger"] or x["ledger"] != v.k["decomposition"]["plans"][p]["ledger"] for p, x in v.k["combination"]["plans"].items()):
        return False
    return all((o["day"], o["order"], o["orders_online"], o["lines"]) == tuple(v.k["window"][p][a] for a in ("day", "order", "online", "lines"))
               for p, d in (("cal", v.full_23), ("headline", _two_years(v.full)), ("cal", v.combination_23), ("headline", _two_years(v.combination))) for o in d.values())


def _combination_tours(v: Data) -> bool:
    """The combination picks the full cart's tours: the number of tours and the walking are the same on every path and in every year."""
    pairs_ = [(v.full_23, v.combination_23), *((o, v.combination[year]) for year, o in v.full.items())]
    return all(a[y]["tour"] == b[y]["tour"] and _close(a[y]["walk_m"], b[y]["walk_m"]) for a, b in pairs_ for y in a)


def _working_adds_up(v: Data) -> bool:
    """The hours worked after the last shift are the sum of those started before and after its end; the started-after part is the stored measurement."""
    old = {**{(name, y): v.years[y][name] for name in ("K0", "K4", "K5") for y in v.years}, **{(decomposition.FULL, y): o for y, o in v.full.items()},
           **{(combination.NAME, y): o for y, o in v.combination.items()},
           **{("plain_cutoff", y): o for y, o in v.added_later.get("plain_cutoff", {}).items()}}
    return all(_close(x["worked_after_hours"] - x["started_before_hours"], old[name, y][path][AFTER]) and x["own_shift_overrun_hours"] >= x["worked_after_hours"] - 1e-6
               for name, y in old for path, x in v.working[name][y].items())


def _two_years(o: dict[str, Paths]) -> Paths:
    return {y: measure.add_up([x[y] for x in o.values()]) for y in sb.PATHS}


def _added_later_holds(v: Data) -> bool:
    """The choice follows calibration's rule, the current row is K5's 2023 measurement, the plans are K5's tours, and every order is there once."""
    d, k5 = v.k["added_later"], v.year2023["K5"][0]
    t = d["choice"]["table"]
    i, held_ = calibration_rule.choice(pd.DataFrame(t).fillna({"ratio_store": math.inf, "ratio_online": math.inf}))
    return ((t[i]["rule"], held_) == (d["choice"]["rule"], d["choice"]["margin_held"]) and t[0]["rule"] == added_later_rule.CURRENT
            and _close(t[0]["hours"], k5[HOURS]) and _close(t[0]["after_hours"], k5[AFTER])
            and (t[0]["late_store"], t[0]["late_online"]) == (k5[LATE_S], k5[LATE_O]))


def _added_later_plans(v: Data) -> bool:
    d = v.k["added_later"]
    for p, x in d["plans"].items():
        if x["ledger"]["lines"] != v.k["window"][p]["lines"]:
            return False
        for name in x.keys() - {"ledger"}:
            if any(x[name][a] != x["ledger"][a] for a in ("lines", "line_digest")) or x[name]["tours"] != x[name]["k5_tours"]:
                return False
    return (set(d["plans"]["headline"]) >= set(v.added_later) - {added_later_rule.CURRENT}
            and all((o["day"], o["order"], o["orders_online"], o["lines"]) == tuple(v.k["window"]["headline"][a] for a in ("day", "order", "online", "lines"))
                    for x in v.added_later.values() for o in _two_years(x).values()))


def limits(v: Data) -> None:
    heading("LIMITS")
    for x in ("order picking only: no packing, dispatch or returns processing",
              f"the time to sort a line to its order ({s(sb.SORTING_SEC)} sec per line) is this study's assumption, not the data's; SENSITIVITY measures the other values",
              f"at most {sb.MAX_ORDERS} online orders on a tour is an assumption; LIMIT measures smaller ones",
              "the tours of store orders are Lumoda's; only the order within a tour changes",
              "waiting is not in the hours: delaying a tour lowers congestion and with it the hours; so the gap is split into work and congestion",
              f"counting the hours of tours started after the last shift {s(sb.OVERTIME_FACTOR, 1)} times when choosing a setting is an assumption (overtime at a 50% premium); the headline is raw hours",
              "shifts and roster do not change; the hours saved were not taken off the roster",
              "congestion depends on the number of people on a tour in the whole warehouse at that moment, not on the aisle: carts sent to the same aisle do not slow each other down any further",
              "the numerical values of the settings were chosen only in 2023 and on path 0; the design looked at four weeks of 2024, and the first priority rule (cutoff − planned "
              "duration) was written after looking at two of them"):
        print(f"  - {x}")


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _same(a: dict, b: dict) -> bool:
    """The two breakdowns are the same (decimals may move by the order of summation)."""
    def flat(x):
        return [z for y in x for z in flat(y)] if isinstance(x, list) else [x]
    return a.keys() == b.keys() and all(_close(p, q) for name in a for p, q in zip(flat(a[name]), flat(b[name]), strict=True))


def checks(v: Data) -> list[tuple[str, bool]]:
    k = v.k
    measurements = [x for d in (v.headline, v.year2023, *v.sensitivity.values(), {"": {}} | {n: o for n, o in v.limit.items()}) for o in d.values()
                    for x in o.values()]
    windows = {"cal": v.year2023, "headline": v.headline}
    total = [story.demo_total(v.demo["arms"][name]["tours"]) for name in k["demo"]["arms"]]
    return [
        ("Lumoda's path 0 measurement gives the published table's tours, hours, walking and late counts (two windows)",
         all(_close(k["published"][p][a], d["K0"][0][a]) for p, d in windows.items() for a in ("tour", HOURS, "walk_m", LATE_S, LATE_O))),
        ("every arm picked all orders, online orders and lines of the window on every path",
         all((x["day"], x["order"], x["orders_online"], x["lines"]) == tuple(k["window"][p][a] for a in ("day", "order", "online", "lines"))
             for p, d in windows.items() for o in d.values() for x in o.values())),
        ("walking, search and picking, and sorting add up to uncongested hours; store and online hours to the total",
         all(_close(sum(x[a] for _, a in PARTS), x[WORK]) and _close(x["hours_store"] + x["hours_online"], x[HOURS]) for x in measurements)),
        ("the late distribution adds up to the late count, the hourly and weekly distributions to the orders and the hours",
         all(sum(x["late_release_gap"]) == x[LATE_O] >= x["unavoidable_late"] and sum(x["online_by_hour"]) == sum(x["week_online"]) == x["orders_online"]
             and _close(sum(x["week_hours"]), x[HOURS]) for x in measurements)),
        ("the years add up to the headline (every arm, every path, every number)",
         all(_same(measure.add_up([d[name][y] for d in v.years.values()]), x) for name, o in v.headline.items() for y, x in o.items())),
        (f"the limit of {sb.MAX_ORDERS} orders and {s(sb.SORTING_SEC)} sec of sorting are the headline's measurement",
         all(_same(v.limit[sb.MAX_ORDERS][y], v.headline[k["limit"]["arm"]][y]) for y in sb.PATHS)
         and all(_same(d[sb.SORTING_SEC][y], v.headline[name][y]) for name, d in v.sensitivity.items() for y in sb.PATHS)),
        ("the row calibration chose is the arm's 2023 path 0 measurement",
         all((r := d["table"][d["position"]]) and _close(r["hours"], v.year2023[name][0][HOURS])
             and _close(r["after_hours"], v.year2023[name][0][AFTER]) and r["late_store"] == v.year2023[name][0][LATE_S]
             and r["late_online"] == v.year2023[name][0][LATE_O] for name, d in k["calibration"]["arms"].items())),
        ("the runner's headline arm, limit arm and scene arms are the report's",
         (k["headline_arm"], k["passing"]) == (v.arm, v.passing) and k["limit"]["arm"] == v.limit_arm
         and k["scene"]["arm"] == v.told and list(v.late_days) == ["K0", v.told]),
        ("the hours of the wave rows are K3's calibration table; the days' hours of tours started after the last shift add up to the path 0 measurement",
         all(x["wave_min"] == r["wave_min"] and _close(x["measurement"][HOURS], r["hours"])
             for x, r in zip(k["waves"], k["calibration"]["arms"]["K3"]["table"], strict=True))
         and all(_close(sum(g["state"]["after_hours"]), v.headline[name][0][AFTER]) for name, g in v.late_days.items())),
        ("day by day, late orders add up to the headline's late count on every path; the days' tours, hours, orders and active pickers total the path 0 measurement",
         all(sum(g["late"][y]) == x[LATE_O] and sum(g["long"][y]) == x["late_release_gap"][-1] for name, g in v.late_days.items() for y, x in v.headline[name].items())
         and all(g["state"]["late"] == g["late"][0] and _close(sum(g["state"][a]), v.headline[name][0][b]) for name, g in v.late_days.items()
                 for a, b in (("tour", "tour"), ("hours", HOURS), ("uncongested", WORK), ("online", "orders_online"), ("active", "active_total")))),
        ("added later: calibration's choice on the 2023 path 0 table gives the rule; the current rule is K5's 2023 measurement", _added_later_holds(v)),
        ("added later: every order line is once in the plans of the rules tried; their tours are K5's, only the priority differs", _added_later_plans(v)),
        ("decomposition: every order line is once in the decomposition arm's plan and in the plans measured again", _decomposition_plans(v)),
        ("decomposition: the tours of the full cart with the plain cutoff are the full cart's, only the priority differs", _combination_tours(v)),
        ("decomposition: the started-after part of the hours worked after the last shift is the stored measurement; the hours past the picker's own shift are not less than that", _working_adds_up(v)),
        ("the fill distribution adds up to the online tours and orders; the cluster of the scene is complete in every arm",
         all(sum(n) == v.headline[name][0]["tours_online"] and sum(i * x for i, x in enumerate(n)) == v.headline[name][0]["orders_online"]
             and n[1] == v.headline[name][0]["single_order_tours"] for name, n in k["fill"].items() if name != "release")
         and sum(k["fill"]["release"]) == v.lum[0]["orders_online"]
         and ((o := k["scene"]["example"]) is None or all(x["order_count"] == o["cluster_size"] for x in o["spread"].values()))),
        ("the single tour of the scene fits the cart and the order limit",
         (o := k["scene"]["example"]) is None or (o["together_volume"] <= ls.CART_VOLUME_DM3 and len(o["orders"]) <= sb.MAX_ORDERS)),
        ("the total of the tours in the demo file gives the DEMO lines",
         all(_close(t[a], x[a]) for t, x in zip(total, k["demo"]["arms"].values()) for a in t)),
    ]


def conservation(v: Data) -> None:
    heading("CONSERVATION")
    result = checks(v)
    if broken := [name for name, okay in result if not okay]:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(broken))
    for name, _ in result:
        print(f"  held: {name}")
    print("  during the run: every order line of the window exactly once in every arm's plans (otherwise the run would have stopped)")


def body(v: Data) -> None:
    for f in (discovery, lumoda, parts, parameters, calibration, main_table, paths_section, headline, years, late_orders):
        f(v)
    for name in ARMS[1:]:
        arm_section(v, name)
    for f in (sensitivity, fill, limit, optimality_gap, scene, demo, three_years, added_later, saving, after_shift, limits, conservation):
        f(v)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, default=RUN)
    a = p.parse_args(argv)
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            body(read(a.run))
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
    sys.exit(main())
