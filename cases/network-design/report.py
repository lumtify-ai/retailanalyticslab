"""ALL the numbers of the Network Design series (5 articles) are printed here.

    cd cases/network-design
    python -m network_design.runner calibrate headline mondays sensitivity collect
    python -m network_design.story
    python -m network_design.same_goods_runner
    python report.py > output/report.txt

The published articles take their numbers from the Turkish edition's full run of the same case (its `cikti/rapor.txt`); this report prints
the same sections from an English run. The input is `output/run.json` and `output/story.json`; THE WEAK BASELINE also reads the store tables
of the stored network measurements to split the gap over the cities (`output/measurement/`), and "The day line" of WHAT DOES A DAY COST the
distances and the deliveries of the window from the data set (`day_line.py`). This file runs no arm. If one of them is missing, was written
with other code or data, or conservation breaks, not a line goes to stdout; the message goes to stderr, exit code 1. Without
`output/same_goods.json` (the measurement added after the headline) the section SAME GOODS says "waiting" and the rest is the same; if it is
there but stale, that is exit code 1 too. The 2023 of that measurement is only in its run records (`output/same_goods/`) and is added up from
there.

Definitions:
- **Two baselines**: every comparison is against A0 (today's network) and A2 (today's network with its rule corrected). In cost, plus is dearer.
- **The cost gap** is the median of the paired gaps on ten paths. **The sales gap** is written with its median, lowest, highest and the count
  of signs.
- **The net gap** = cost gap − gross profit gap, path by path. `verdict` judges it (`choice.tie`); an arm whose sales did not run on every
  path has no verdict.
- **Same goods** carries no verdict on its own: the section SAME GOODS puts three measurements side by side and says only what they agree on.
- Every sentence that says "dearer", "cheaper", "a tie" or "covers" is built from the numbers of the moment: if the result turns, so does the
  sentence.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import statistics
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import day_line
from network_design import aggregate, choice, runner, same_goods_runner, story
from network_design import constants as sb
from network_design import engine as ls
from network_design.arms import ARMS, CANDIDATES, CHEAP, CONTROLS, FAST, LADDER
from network_design.sales_engine import CORRECTION_DAYS, START, WARM_UP_START

RUN = Path(__file__).resolve().parent / "output" / "run.json"
WITH_FACILITY = tuple(name for name in LADDER if len(ARMS[name].facilities) > 1)
WEAK = tuple(name for name in CONTROLS if ARMS[name].rule == "lumoda")
MULTI = tuple(name for name in CONTROLS if len(ARMS[name].facilities) > 2)
BOUNDS = {"one_day": "every store in 1 day", "three_days": "every store in 3 days",
          "late_stores": "the late stores one day late, unannounced", "all_late": "every store one day late, unannounced"}
ITEMS = {"annual_last_leg_try": "last leg", "annual_linehaul_try": "linehaul", "annual_handling_try": "handling",
         "annual_fixed_try": "fixed cost", "annual_opening_try": "opening share"}
ASSUMPTION = "our assumption"
DAY_RULE = "under the data set's day rule"  # the Izmir cross-dock gains no day because of this rule (`_day_line`)
CONDITION = "[if part load arrives on the promised day and its tariff stays as it is]"
# The sentence of the Route Optimisation series that is tested, word for word as `vehicle-and-load.mdx` was first published
ROUTE_SENTENCE = "after consolidation there is no big money left to find in the vehicle or in part load, at least on this tariff"
# The sentence of SAME GOODS about the cause; thresholds written before the result came: (the least share of the continuous goods in the
# swing, the most deviation left with the same goods)
CAUSE_MOST, CAUSE_PART = (0.75, 0.5), (0.5, 0.75)
_FACILITY = {"GEBZE": "Gebze", "IZMIR": "Izmir", "ANKARA": "Ankara", "ADANA": "Adana"}
_KIND = {"IZMIR": "cross-dock", "ANKARA": "DC", "ADANA": "DC"}
_METHOD = {"A0": "Lumoda (one city, 830 km)", "A2": "By load (one city)", "K3": "K3 consolidation", "K5": "K5 combined method", "K5_load": "K5 + by load"}
TIE, CHEAPER, DEARER, NO_VERDICT = "a tie", "cheaper", "dearer", "none"


class Missing(Exception):
    """An input the report rests on is missing or stale (stderr, exit code 1)."""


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


def signed(x, decimals: int = 0) -> str:
    text = s(x, decimals)
    return text if text[0] in "−—" or _is_zero(text) else "+" + text


def pct(x, decimals: int = 1) -> str:
    """A percentage, x is a ratio: 0.01234 → 1.2%; negative → −3.2%."""
    return "—" if _none(x) else s(100 * x, decimals) + "%"


def signed_pct(x, decimals: int = 1) -> str:
    text = pct(x, decimals)
    return text if text[0] in "−—" or _is_zero(text) else "+" + text


def m2(x) -> str:
    """The TRY millions of the tables, two decimals."""
    return s(None if _none(x) else x / 1e6, 2)


def im2(x) -> str:
    return signed(None if _none(x) else x / 1e6, 2)


def _decimals(x: float) -> int:
    return 1 if abs(x) >= 0.995e6 else 2


def m(x) -> str:
    """The TRY millions of the sentences: one decimal, two below 1 million."""
    return "—" if _none(x) else s(x / 1e6, _decimals(x))


def im(x) -> str:
    return "—" if _none(x) else signed(x / 1e6, _decimals(x))


def heading(text: str) -> None:
    print(f"\n=== {text} ===")


def subheading(text: str) -> None:
    print(f"\n--- {text} ---")


def say(text: str) -> None:
    print(f"  {text}")


def table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    widths = [max(map(len, column)) for column in zip(headers, *rows, strict=True)]
    for r in (headers, *rows):
        print("  " + "  ".join(c.ljust(g) for c, g in zip(r, widths)).rstrip())


def listed(x: Iterable[str]) -> str:
    """a, b and c"""
    *first, last = x
    return f"{', '.join(first)} and {last}" if first else last


# ---------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------


def facility_name(t: str, cross_dock: bool = False) -> str:
    return f"Ankara cross-dock ({ASSUMPTION})" if cross_dock else f"{_FACILITY[t]} {_KIND[t]}"


def name_(arm: str) -> str:
    """The arm's readable name. The Ankara cross-dock is never written without its label."""
    if arm in BOUNDS:
        return BOUNDS[arm]
    t = ARMS[arm]
    if arm == "hindsight":
        return "Hindsight"
    if len(t.facilities) == 1:
        return {"A0": "A0 Lumoda", "A1": "A1 Limit", "A2": "A2 By load"}[arm]
    if len(t.facilities) > 2:
        return " + ".join(facility_name(x) for x in t.facilities[1:])
    no = arm.split("_")[0].removesuffix("x")
    return f"{no} {facility_name(t.facilities[1], t.cross_dock)}, {'fast' if t.assignment == FAST else 'cheap'}" + (", today's rule" if t.rule == "lumoda" else "")


def has_dc(arm: str) -> bool:
    """An arm with a second facility that holds stock: its sales effect is an upper bound."""
    return arm in ARMS and not ARMS[arm].cross_dock and any(_KIND.get(t) == "DC" for t in ARMS[arm].facilities)


def upper_bound(v: Data, arm: str) -> bool:
    """Whether the sales effect is an upper bound: always written with these words, so that it is not taken for the highest of the paths."""
    return v.upper and has_dc(arm) and not v.same_days(arm)


def upper_(v: Data, arm: str, text: str) -> str:
    return f"{text} (upper bound)" if upper_bound(v, arm) else text


def spread_cell(v: Data, arm: str, d: Mapping) -> str:
    """Table cell: median (lowest … highest of the paths; the number of paths of each sign)."""
    extra = ["upper bound"] * upper_bound(v, arm) + ([f"{im2(d['lowest'])} … {im2(d['highest'])}", f"{s(d['plus'])} plus, {s(d['minus'])} minus"] if len(d["paths"]) > 1 else [])
    return im2(d["median"]) + (f" ({'; '.join(extra)})" if extra else "")


# ---------------------------------------------------------------------------
# Calculations (from run.json and story.json only)
# ---------------------------------------------------------------------------


def _by_path(d: Mapping) -> dict[int, object]:
    """The path numbers, which are text in JSON."""
    return {int(y): x for y, x in d.items()}


class Data:
    def __init__(self, k: dict, h: dict):
        self.k, self.h, cal = k, h, k["calibration"]
        self.paths = tuple(k["parameters"]["PATHS"])
        self.days = k["window"]["days"]
        self.chosen, self.network = cal["chosen"], cal["chosen"]["network"]
        self.summary = {name: _by_path(x["cost"]["summary"]) for name, x in k["arms"].items()}
        self.sales = {name: {**x, **{t: _by_path(x[t]) for t in ("annual", "gross_profit", "dispatch_ratio")}} for name, x in k["sales"].items()}
        self.profit = {name: _by_path(x["gross_profit_gap"]["paths"]) for name, x in k["sales"].items()}
        net_ = {name: aggregate.nets({y: SimpleNamespace(summary=z) for y, z in o.items()},
                                     {"dispatch_ratio": self.sales[name]["dispatch_ratio"], "gross_profit_gap": {"paths": self.profit[name]}}) for name, o in self.summary.items()}
        self.cost = {name: x["cost"] for name, x in net_.items()}
        self.net = {name: x["net"] for name, x in net_.items()}
        self.scaled = [name for name, x in net_.items() if x["scaled"]]
        self.a2 = statistics.median(z["annual_cost_try"] for z in self.summary["A2"].values())
        self.same: dict | None = None  # same_goods.json, with `records` added up from its runs
        self.measured: dict[str, Data] = {}  # the three sales measurements SAME GOODS puts side by side; networks and costs are the same
        self.ran: set[str] = set()  # the identities of the day vectors that ran with the same goods; `measured["same"]` of the others is not read
        self.upper = True  # whether the DCs' sales effect is written as an "upper bound"
        self.measurements: Path | None = None  # the folder of the stored network measurements, headline window
        self._stores: dict[tuple[str, int], pd.DataFrame] = {}
        self._line = None

    def line(self):
        """The tables the day line reads (`day_line.read`), headline window; read when first asked for."""
        if self._line is None:
            try:
                self._line = day_line.read(self.k["window"]["start"], self.k["window"]["end"])
            except FileNotFoundError as e:
                raise Missing(f"the data set is not there ({e}); see data/README.md") from e
        return self._line

    def stores(self, name: str, path: int) -> pd.DataFrame:
        """The arm's stored store table on that path (`measure.Measurement.stores`), in store order; the TRY are period totals."""
        if (name, path) not in self._stores:
            y = self.measurements / runner.network_job(name, path, self.chosen).file
            if not y.exists():
                raise Missing(f"{y} is not there; first: python -m network_design.runner headline")
            self._stores[name, path] = pd.DataFrame(json.loads(y.read_text(encoding="utf-8"))["stores"]).set_index("store_id").sort_index()
        return self._stores[name, path]

    def add_same_goods(self, same: dict) -> None:
        self.same, sold = same, self.k["sales"]
        cal = {name: x | {"gross_profit_gap": aggregate.spread(_cal_profit(self, name))} for name, x in sold.items()}
        # the sales of a network with the same days are the same run: the fast network under today's rule counts as measured too
        ran = {sold[name]["identity"]: x["total"] for name, x in same["sales"].items() if name in sold}
        equal = {name: x | (same["sales"][name]["total"] if name in same["sales"] else ran.get(x["identity"], {})) for name, x in sold.items()}
        self.ran = set(ran)
        self.measured = {name: Data(self.k | {"sales": x}, self.h) for name, x in (("planned", sold), ("cal", cal), ("same", equal))}
        self.measured["same"].upper = False  # there a second bias pushes the other way, the direction of the total is not known

    def median(self, name: str, field: str) -> float:
        return statistics.median(z[field] for z in self.summary[name].values())

    def cost_of(self, name: str) -> float:
        return statistics.median(self.cost[name].values())

    def gap(self, kind: str, a: str, b: str) -> dict:
        """`a` minus `b`, on the paths where both were measured (`aggregate.spread`). `kind`: cost, profit, net."""
        x, y = getattr(self, kind)[a], getattr(self, kind)[b]
        return aggregate.spread({path: x[path] - y[path] for path in x if path in y})

    def days_gained(self, a: str, b: str = "A2") -> float:
        """How much shorter the mean replenishment day is, from the target day."""
        return self.repl_days(b) - self.repl_days(a)

    def repl_days(self, name: str) -> float:
        return {"one_day": 1.0, "three_days": 3.0}.get(name) or self.summary[name][0]["repl_days"]

    def complete(self, name: str) -> bool:
        """Did its sales run on every path?"""
        return set(self.profit[name]) == set(self.paths)

    def verdict(self, a: str, b: str) -> tuple[str, str]:
        """(verdict, reason). The verdict: cheaper, dearer, a tie or none."""
        if not (self.complete(a) and self.complete(b)):
            return NO_VERDICT, "its sales ran on path 0 only"
        tied, reasons = choice.tie([self.net[a][y] for y in self.paths], [self.net[b][y] for y in self.paths], self.a2)
        if tied:
            return TIE, _reason(reasons)
        return (CHEAPER if self.gap("net", a, b)["median"] < 0 else DEARER), ""

    def same_days(self, name: str) -> bool:
        """The arm's days are today's: its sales are the same run."""
        return self.sales[name]["identity"] == self.sales["A0"]["identity"]


def _reason(x: Iterable[str]) -> str:
    """The reason of a tie, by the name the reader knows: `choice`'s "Gebze alone" is A2."""
    return "; ".join(x).replace("of Gebze alone", "of A2's cost")


def signs(d: Mapping) -> str:
    return f"plus on {s(d['plus'])} of {s(len(d['paths']))} paths, minus on {s(d['minus'])}"


def mixed(d: Mapping) -> bool:
    """The gap does not have the same sign on every path: its median cannot be the top or the bottom of a ratio."""
    return max(d["plus"], d["minus"]) < len(d["paths"])


def profit_cell(v: Data, name: str) -> str:
    """The gross profit gap in a table."""
    return im2(0) if v.same_days(name) else spread_cell(v, name, aggregate.spread(v.profit[name]))


def sales_text(v: Data, name: str, d: Mapping | None = None) -> str:
    """The one wording of the gross profit gap: never written without its spread."""
    if name in ARMS and v.same_days(name):
        return "gross profit gap 0 (the days are today's, the sales run is shared)"
    d, bound = d or aggregate.spread(v.profit[name]), "upper bound; " if upper_bound(v, name) else ""
    if len(d["paths"]) == 1:
        return f"gross profit gap TRY {im(d['median'])} million ({bound}path 0 only; a single path, no verdict)"
    return f"gross profit gap TRY {im(d['median'])} million ({bound}median; between {im(d['lowest'])} and {im(d['highest'])} over the paths, {signs(d)})"


def verdict_text(v: Data, a: str, b: str) -> str:
    h, reason = v.verdict(a, b)
    return {NO_VERDICT: f"no verdict ({reason})", TIE: f"A TIE ({reason})"}.get(h, f"{h} than {b}")


def scale_note(v: Data, names: Iterable[str]) -> None:
    if x := [name_(name) for name in names if name in v.scaled]:
        say(f"the total of these networks was corrected in proportion to the units they ship (their items are not corrected): {'; '.join(x)}")


def year_factor(v: Data) -> float:
    return 365 / v.days


def read(path: Path) -> Data:
    beside = path.with_name("story.json")
    for y, command in ((path, f"runner {' '.join(runner.BLOCKS)}"), (beside, "story")):
        if not y.exists():
            raise Missing(f"{y} is not there; first: python -m network_design.{command}")
    (k, h), now = (json.loads(y.read_text(encoding="utf-8")) for y in (path, beside)), runner.keys()
    stale = [name for name, x in now.items() if k["keys"].get(name) != x]
    stale += [f"{name}.json" for name, d in (("run", k), ("calibration", k["calibration"])) if d.get("key") != now[name]]
    stale += ["story.json"] * (h.get("key") != story.key())
    if stale:
        raise Missing(f"{path} is stale: the key of {', '.join(stale)} is not today's")
    v, same = Data(k, h), path.with_name("same_goods.json")
    v.measurements = path.parent / "measurement" / now["measurement"] / "headline"
    if same.exists():
        x, runner_ = json.loads(same.read_text(encoding="utf-8")), SimpleNamespace(keys=now)
        if x.get("key") != same_goods_runner.result_key(runner_):
            raise Missing(f"{same} is stale: its key is not today's; first: python -m network_design.same_goods_runner")
        v.add_same_goods(x | {"records": _records(v, x, path.parent / "same_goods" / same_goods_runner.key(runner_) / x["scope"]["window"][1])})
    return v


def _records(v: Data, same: Mapping, folder: Path) -> dict:
    """From the stored journals of the same-goods runs: run -> slice (`cal`: 2023; `window`: the headline; `all`: from 2023 to the end of the
    headline) -> group -> path -> annual gross profit (`profit`), units sold (`units`, returns taken off), demand not met (`lost`).
    `same_goods.json` carries only the headline. `received`: in A0 and in the engine's "every store in 1 day" the continuous units that have
    reached the DC since the start of the simulation (defects not sorted out); `orders_hold`: A0's orders give the count in
    `same_goods.json`. The path and signature of the record are compared with the requested ones (`identity`)."""
    cal, window = v.k["calibration"]["window"], same["scope"]["window"]
    part = {"cal": cal, "window": window, "all": (cal[0], window[1])}
    days = {name: (pd.Timestamp(b) - pd.Timestamp(a)).days + 1 for name, (a, b) in part.items()}
    totals: dict = {"profit": {}, "units": {}, "lost": {}}
    identity, orders, received, hold = True, set(), {}, True
    last = (pd.Timestamp(window[1]) - pd.Timestamp(WARM_UP_START)).days
    for name in ("A0", *same_goods_runner.REPLAYED, same_goods_runner.ENGINE):
        for path in same["scope"]["paths"]:
            y = folder / f"{name}_{v.k['sales'][name.removesuffix('_engine')]['identity']}_p{path}.json"
            if not y.exists():
                raise Missing(f"{y} is not there: the record of a same-goods run; first: python -m network_design.same_goods_runner")
            x = json.loads(y.read_text(encoding="utf-8"))
            identity &= x["path"] == path and x["signature"] == same["sales"][name]["total"]["signature"]
            if name in ("A0", same_goods_runner.ENGINE):
                received.setdefault(name, {})[path] = sum(sum(z["quantities"]) for z in x["orders"] if z["actual_day"] <= last)
            if name == "A0":
                orders.add(json.dumps(x["orders"]))
                hold &= same["continuous_orders"][str(path)] == {"orders": len(x["orders"]), "units": sum(sum(z["quantities"]) for z in x["orders"])}
            g = pd.DataFrame(x["daily"]).rename(columns={"lost_units": "lost"}).assign(profit=lambda t: t.revenue - t.cost)
            for d, (a, b) in part.items():
                t = g[g.date.between(a, b)].groupby("group")[list(totals)].sum() * 365 / days[d]
                for measure, z in totals.items():
                    for group, value in (("total", t[measure].sum()), ("continuous", t[measure]["continuous"]), ("seasonal", t[measure]["seasonal"])):
                        z.setdefault(name, {}).setdefault(d, {}).setdefault(group, {})[path] = float(value)
    return {**totals, "received": received, "orders_hold": hold, "days": days, "identity": identity, "order_lists": len(orders)}


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def discovery(v: Data) -> None:
    heading("DISCOVERY")
    p, z, a = v.k["window"], v.summary["A0"][0], v.k["details"]
    cal, year = v.k["calibration"]["window"], year_factor(v)
    stores = next(x for x in v.k["demo"] if x["arm"] == "A0")["stores"]
    served = sum(x["stores"] for x in a["city"])
    pallets, units = (sum(t[x] for t in v.k["arms"]["A0"]["cost"]["facilities"]) for x in ("pallets", "units"))
    say(f"headline window {p['start']} … {p['end']}, {s(p['days'])} days, {s(p['days'] // 7)} weeks. The limit, the assignment, the late stores and the headline network were not chosen in this window; "
        f"they were chosen in the calibration window ({cal[0]} … {cal[1]}, path 0)")
    say(f"there are {s(len(stores['store_id']))} stores, goods went to {s(served)} of them in the window; they are in {s(len(a['city']))} cities")
    say(f"a year has {s(z['deliveries'] * year)} deliveries, {s(pallets * year)} pallets, {s(units * year)} units; on average {s(pallets / z['deliveries'], 1)} pallets per delivery, "
        f"{s(units / z['deliveries'])} units per delivery")
    say(f"today {pct(z['day1_share'])} of the goods arrive in 1 day, {pct(z['day2_share'])} in 2 and {pct(z['day3_share'])} in 3 (by units); on average {s(z['mean_target_days'], 2)} days. "
        f"Replenishment goods alone take {s(z['repl_days'], 2)} days on average")
    n = {g: stores["days"].count(g) for g in sorted(set(stores["days"]))}
    say("number of stores by delivery day: " + ", ".join(f"{g} day{'s' * (g > 1)} {s(x)} stores" for g, x in n.items())
        + f". The day comes from the straight-line distance: up to {s(ls.TRANSIT_THRESHOLDS_KM[0])} km 1, up to {s(ls.TRANSIT_THRESHOLDS_KM[1])} km 2, beyond that 3")
    say("all TRY are annual (period total × 365 / days), in millions; two decimals in the tables, one in the sentences (two below 1 million). Where they are not annual it is said on the spot: the weekly bill, the cost of a trip and of a pallet, the period totals of MONDAYS")
    say("medians do not add up: the median of the net gap may not be exactly the median of the cost gap minus the median of the gross profit gap")


def lumoda(v: Data) -> None:
    heading("LUMODA")
    z, a, year = v.summary["A0"], v.k["details"], year_factor(v)
    tl, truck, part_load = v.cost_of("A0"), v.median("A0", "period_truck_try") * year, v.median("A0", "period_part_load_try") * year
    say(f"A0: from Gebze every store up to {s(ls.PART_LOAD_THRESHOLD_KM)} km by road is served by Lumoda's own trucks whatever the load; the ones beyond go by part load. A truck goes to one city")
    say(f"the annual bill is TRY {m(tl)} million: own trucks {m(truck)} million ({pct(truck / tl)}), part load {m(part_load)} million ({pct(part_load / tl)}). There is no other item: "
        "Gebze's own cost is taken to be the same in every network and is not written; that is an assumption, the work it could lose when a second facility opens is not taken off")
    say("in this report \"own trucks\" includes the vehicles hired on the day: every trip that is not part load")
    say(f"a year has {s(z[0]['truck_deliveries'] * year)} deliveries by truck, {s(z[0]['part_load_deliveries'] * year)} by part load")
    k = a["truck"]["A0"]
    say(f"a week has {s(k['trips_week'], 1)} trips ({s(k['hired_trips_week'], 1)} of them with a hired vehicle), {s(k['vehicle_days_week'], 1)} vehicle days; at most {s(k['most'])} vehicles on the road on one day; "
        f"{pct(k['fill'])} of the pallet places are full. This line and the table are from path 0")
    table(["vehicle", "trips/week", "vehicle days/week", "hired trips/week", "most on one day", "pallet places full", "TRY million a year"],
          [[name, s(x["trips_week"], 1), s(x["vehicle_days_week"], 1), s(x["hired_trips_week"], 1), s(x["most"]), pct(x["fill"]), m2(x["cost_try"])] for name, x in k["type"].items()])
    subheading("The cost of a pallet by distance")
    say("the same goods both ways: the truck column is the measured cost per pallet if all the goods went on Lumoda's trips (path 0); the part-load column is the tariff")
    band = [d for d in a["band"] if d["pallets"]]
    table(["road km from Gebze", "stores", "pallets a year", "truck TRY/pallet", "part load TRY/pallet", "share of pallets A2 gives to part load"],
          [[_band(d), s(d["stores"]), s(d["pallets"]), s(d["truck_try_per_pallet"]), s(d["part_load_try_per_pallet"]), pct(d["a2_part_load_pallet_share"])] for d in band])
    for cheap, word in ((True, "part load"), (False, "the own truck")):
        x = [_band(d) for d in band if (d["part_load_try_per_pallet"] < d["truck_try_per_pallet"]) == cheap]
        if x:
            say(f"bands where {word} is cheaper on the band's average: {'; '.join(x)}")
    _truck_cheaper(a["city"], band)
    subheading("Cities")
    say("path 0; the truck cost is as if all the goods went by truck. The bill columns are the city's annual last leg, TRY thousand")
    table(["city", "stores", "km", "pallets a year", "trips a year", "pallet places full", "truck TRY/pallet", "A0 TRY thousand", "A2 TRY thousand", "A2's part-load share (pallets)", "share of trips moved to part load"],
          [[x["city"], s(x["stores"]), s(x["km"]), s(x["pallets"]), s(x["trips"]), pct(x["pallet_fill"]), s(x["all_truck_try"] / x["pallets"]), s(x["a0_try"] / 1e3), s(x["a2_try"] / 1e3),
            pct(x["a2_part_load_pallet_share"]), pct(v.h["headline"]["moved_trip_share"][x["city"]])] for x in sorted(a["city"], key=lambda x: x["km"])])
    back = a["new_part_load"]["taken_back"]
    if x := [f"{y['city']} (TRY {signed((y['a2_try'] - y['a0_try']) / 1e3, 1)} thousand)" for y in a["city"] if y["a2_try"] - y["a0_try"] > 0.5]:
        say(f"cities whose bill rises in A2: {', '.join(x)}. Beyond {s(ls.PART_LOAD_THRESHOLD_KM)} km the rule by load takes {s(back['deliveries'])} deliveries a year from part load onto a truck; it decides before the trip leaves, on the planned cost. "
            f"Those deliveries cost TRY {s(back['a0_try'] / 1e3)} thousand in A0 and, measured, {s(back['a2_try'] / 1e3)} thousand in A2")


def _truck_cheaper(cities: Sequence[Mapping], band: Sequence[Mapping]) -> None:
    """The cities that cost less per pallet than the tariff if all their goods went by truck; the average of the band can hide them."""
    def place(x):
        return next(d for d in band if d["km_from"] < x["km"] and (_none(d["km_to"]) or x["km"] <= d["km_to"]))
    cheap = sorted((x for x in cities if x["all_truck_try"] / x["pallets"] < place(x)["part_load_try_per_pallet"]), key=lambda x: x["city"])
    if not cheap:
        say("on the city average the own truck is not cheaper in any city")
        return
    say(f"cities where the own truck is cheaper on the city average: {listed(x['city'] for x in cheap)}")
    for d in band:
        x = [y for y in cheap if place(y) is d]
        if x and d["part_load_try_per_pallet"] < d["truck_try_per_pallet"]:
            say(f"the average of the band {_band(d)} hides {listed(y['city'] for y in x)}: by truck TRY {' and '.join(s(y['all_truck_try'] / y['pallets']) for y in x)} per pallet, the tariff {s(d['part_load_try_per_pallet'])}. "
                f"They have {pct(sum(y['pallets'] for y in x) / d['pallets'])} of the band's pallets")


def _band(d: Mapping) -> str:
    return f"beyond {s(d['km_from'])} km" if _none(d["km_to"]) else f"{s(d['km_from'])}–{s(d['km_to'])}"


def assumptions(v: Data) -> None:
    heading("ASSUMPTIONS")
    p, a = v.k["parameters"], v.k["parameters"]["ANKARA_CROSS_DOCK"]
    for x in ("a DC holds stock, a cross-dock does not: the goods come at night and are delivered in the morning. Linehaul is the transport between Gebze and the facility; an artic is paid as a whole trip, full or empty",
              f"the annual cost of a facility: fixed cost (rent, management, running) + one {s(ls.FACILITY_LIFE_YEARS)}th of the opening cost + handling per pallet + linehaul",
              f"the Ankara cross-dock is {ASSUMPTION}; in the data set Ankara is a DC with stock. It is the size, staff and capacity of the Izmir cross-dock with Ankara's rent: TRY {m2(a['annual_fixed_cost_try'])} million "
              f"fixed cost a year, {m(a['opening_cost_try'])} million opening, TRY {s(a['handling_cost_per_pallet_try'])} per pallet, {s(a['capacity_pallets_per_week'])} pallets a week",
              "two assignments are measured. Fast: a store goes to the facility it is reached from soonest, on a tie the nearer. Cheap: a city goes to the facility that carried its goods for the least money in the calibration year",
              "the data has no lateness of part load; it is taken to arrive on the promised day. Unannounced lateness is tested in LATENESS, the tariff in TARIFF",
              "the cost of an own truck is trip, kilometres and driver hours: a truck and a driver that do not work are free. THE TRUCK THAT CANNOT BE CUT tests this",
              "in sales the stock of the regional DC is one pool with Gebze's. In reality the stock is split in two: the DCs' sales effect is an upper bound and is written so next to the number",
              "a DC with stock handles the goods a second time (TRY 400 per pallet); the work Gebze loses is not taken off. This is against the DCs" if ls.CANDIDATE_FACILITIES["ANKARA"]["handling_cost_per_pallet_try"] == 400 else
              "a DC with stock handles the goods a second time; the work Gebze loses is not taken off. This is against the DCs",
              f"with a hired vehicle only the fixed trip charge is × {s(ls.HIRE_PREMIUM, 2)}; km and driver cost the same. Extra per trip: "
              + ", ".join(f"{name} TRY {s(x['trip_try'] * (ls.HIRE_PREMIUM - 1))}" for name, x in ls.VEHICLE_TYPES.items()) + f". All the trucks of the second facility are hired. The rule by load does not see this premium. {_premium(v)}",
              f"in cost a path is the luck of traffic and unloading; in sales the luck of demand. The two are independent, the same number is only for pairing. {s(len(p['PATHS']))} paths; path 0 is the published data",
              f"a tie: the net gap of two networks is less than {s(100 * p['TIE_SHARE'])}% of A2's cost, or does not have the same sign on all {s(len(p['PATHS']))} paths. An arm whose sales ran on path 0 only gets no verdict",
              f"the days gained are counted from the target day and from replenishment goods only: the initial allocation leaves by the launch day, a shorter road does not bring it in sooner. A network that gains less than {s(p['DAY_THRESHOLD'], 3)} days counts as gaining no day"):
        say(f"- {x}")
    subheading("Facilities")
    rows = []
    for t, x in ls.CANDIDATE_FACILITIES.items():
        if t != "GEBZE":
            rows.append([f"{_FACILITY[t]} {_KIND[t]}", m2(x["annual_fixed_cost_try"]), m2(x["opening_cost_try"]), s(x["handling_cost_per_pallet_try"]), s(x["capacity_pallets_per_week"]), s(_artic_try(v, t))])
    rows.append([f"Ankara cross-dock ({ASSUMPTION})", m2(a["annual_fixed_cost_try"]), m2(a["opening_cost_try"]), s(a["handling_cost_per_pallet_try"]), s(a["capacity_pallets_per_week"]), s(_artic_try(v, "ANKARA"))])
    table(["facility", "fixed cost/year, TRY million", "opening, TRY million", "handling TRY/pallet", "capacity pallets/week", "one artic trip from Gebze, TRY"], rows)
    subheading("Vehicles and tariff")
    table(["vehicle", "pallets", "trip TRY", "km TRY", "driver hour TRY"], [[name, s(x["pallets"]), s(x["trip_try"]), s(x["km_try"], 1), s(x["driver_hour_try"])] for name, x in ls.VEHICLE_TYPES.items()])
    say("part load, per pallet: " + "; ".join(f"{_band({'km_from': a, 'km_to': None if math.isinf(b) else b})} {'' if math.isinf(b) else 'km '}TRY {s(tl)}" for a, b, tl in ls.PART_LOAD_TARIFF))


def _premium(v: Data) -> str:
    """The measured gap of the rule that sees the premium (`story.premium`)."""
    x = [y["cost_try"] for y in v.h["premium"].values()]
    return (f"If it did, in the calibration year (path 0) the annual cost of the {s(len(x))} candidate networks with a second facility would change by between TRY {signed(min(x) / 1e3)} and {signed(max(x) / 1e3)} thousand. "
            "It was not measured in the networks with several facilities or under today's rule")


def _artic_try(v: Data, facility: str) -> float | None:
    """The cost of one linehaul trip, from the measured networks."""
    for x in v.k["arms"].values():
        for t in x["cost"]["facilities"]:
            if t["facility_id"] == facility and t["linehaul_trips"]:
                return t["linehaul_try"] / t["linehaul_trips"]
    return None


def calibration(v: Data) -> None:
    heading("CALIBRATION")
    cal, chosen = v.k["calibration"], v.chosen
    say(f"{cal['window'][0]} … {cal['window'][1]}, path 0 only. Every choice was made here, the headline window was only measured")
    subheading("A1's distance limit")
    t = {int(km): tl for km, tl in cal["limit_try"].items()}
    best = min(t.values())
    table(["limit km", *map(s, t)], [["TRY million a year", *(m2(x) for x in t.values())], ["against the cheapest", *(signed_pct(x / best - 1) for x in t.values())]])
    say(f"the largest limit within {s(100 * sb.LIMIT_SHARE)}% of the cheapest is chosen: {s(chosen['limit'])} km")
    subheading("The cheap assignment: which cities were tied to the second facility")
    for name, x in cal["assignments"].items():
        t = ARMS[name].facilities[1]
        say(f"{name_(name)}: " + (listed(sorted(x["cities"][t])) if x["opens"] else "no city was tied to it; the network is measured all the same, the cost of the facility standing empty is paid"))
    first = next(iter(cal["assignments"].values()))
    say(f"the {s(len(first['stores_without_deliveries']))} stores with no goods in the calibration year (opened later) are tied with the other stores of their city; "
        + (f"{listed(first['cities_left_to_gebze'])} has no other store and stays with Gebze" if first["cities_left_to_gebze"] else "so no city is left to Gebze"))
    subheading("Candidates")
    a = cal["candidates"]
    table(["network", "cost", "gross profit gap", "net", "days gained"],
          [[name_(name), m2(x["cost"]), upper_(v, name, im2(x["gross_profit_gap"])), m2(x["net"]), s(x["days_gained"], 2)] for name, x in sorted(a.items(), key=lambda y: y[1]["net"])])
    first, second = sorted(a, key=lambda name: a[name]["net"])[:2]
    say(f"the candidate with the lowest net is the headline network: {name_(chosen['network'])}, TRY {m(a[first]['net'])} million; second {name_(second)}, {m(a[second]['net'])} million. A single path: whether it is a tie is judged in the headline window")


def main_table(v: Data) -> None:
    heading("MAIN TABLE")
    say(f"TRY million a year, the median of {s(len(v.paths))} paths; the gaps are the median of the gaps paired path by path, plus is dearer. Sales are not in this table. Every gap to A0 is read with this condition: {CONDITION}")
    scale_note(v, LADDER)
    shipped = {name: [abs(x - 1) for x in v.sales[name]["dispatch_ratio"].values()] for name in LADDER}
    ratio, single = max(abs(statistics.median(v.sales[name]["dispatch_ratio"].values()) - 1) for name in LADDER), max(shipped, key=lambda name: max(shipped[name]))
    say(f"transport is measured with the published deliveries; the units the networks of this table ship in the simulation differ from today's by at most {pct(ratio, 2)} in the median of the paths, {'above' if ratio > sb.DISPATCH_THRESHOLD else 'below'} the threshold of {s(100 * sb.DISPATCH_THRESHOLD)}%; on a single path by at most {pct(max(shipped[single]), 2)} ({name_(single)}). The threshold looks at the median")
    cost_table(v, LADDER)
    print()
    table(["network", "1 day", "2 days", "3 days", "mean days", "replenishment days", "days gained against A2", f"weeks of {s(v.days // 7)} over capacity (path 0)", "pallets in the fullest week"],
          [[name_(name), *(pct(z[f"day{g}_share"]) for g in (1, 2, 3)), s(z["mean_target_days"], 2), s(z["repl_days"], 2), s(v.days_gained(name), 2), *_capacity(v, name)]
           for name in LADDER for z in (v.summary[name][0],)])
    print()
    for name in list(LADDER)[1:]:
        say(f"{name_(name)}: TRY {m(v.cost_of(name))} million a year; {two_baselines(v, name)}")
    f = {name: v.gap("cost", name, "A2") for name in WITH_FACILITY}
    n = sum(x["minus"] == 0 and x["lowest"] > 0 for x in f.values())
    say(f"in cost alone, {'all' if n == len(f) else f'{s(n)}'} of the {s(len(f))} candidates with a second facility are dearer than A2 on all {s(len(v.paths))} paths; over the paths the gap is TRY {im2(min(x['lowest'] for x in f.values()))} … {im2(max(x['highest'] for x in f.values()))} million")
    tied_stores(v)


def _tied(v: Data, name: str) -> tuple[list[str], list[str], int]:
    """(the stores tied to the second facility, their cities by the alphabet, all the stores with goods), headline window."""
    x = next(y for y in v.k["demo"] if y["arm"] == name)["stores"]
    served = [(store, t) for store, t, p in zip(x["store_id"], x["facility_id"], x["part_load"]) if p is not None]
    tied = [store for store, t in served if t != "GEBZE"]
    return tied, sorted({v.h["store"][store] for store in tied}), len(served)


def tied_stores(v: Data) -> None:
    subheading("How many stores and cities are tied to the second facility")
    say("stores with goods in the window. The fast assignment ties a store to the facility it is reached from soonest and does not look at the transport rule; the cheap assignment looks at cost, so it changes with the rule")
    rows = []
    for name in (*WITH_FACILITY, *WEAK):
        tied, cities, n = _tied(v, name)
        rows.append([name_(name) if ARMS[name].rule == "lumoda" else f"{name_(name)}, rule by load", f"{s(len(tied))} / {s(n)}", pct(len(tied) / n, 0), s(len(cities)), listed(cities) if cities else "none"])
    table(["network", "stores tied / all", "share", "cities", "which cities"], rows)


def cost_table(v: Data, names: Iterable[str]) -> None:
    rows = []
    for name in names:
        f0, f2 = (v.gap("cost", name, b) for b in ("A0", "A2"))
        rows.append([name_(name), *(m2(v.median(name, k)) for k in ITEMS), m2(v.cost_of(name)), "" if name == "A0" else im2(f0["median"]), "" if name == "A0" else signed_pct(f0["median"] / v.cost_of("A0")),
                     "" if name == "A2" else im2(f2["median"]), "" if name == "A2" else f"{im2(f2['lowest'])} … {im2(f2['highest'])}"])
    table(["network", *ITEMS.values(), "total", "against A0", "against A0 %", "against A2", "against A2, lowest … highest of the paths"], rows)


def two_baselines(v: Data, name: str) -> str:
    """The cost gap to the two baselines and the condition of the one to A0; the one wording of the part-load saving."""
    x = []
    for b in ("A0", "A2"):
        if b != name:
            f = v.gap("cost", name, b)["median"]
            x.append(f"TRY {im(f)} million against {b} ({signed_pct(f / v.cost_of(b))})")
    return " and ".join(x) + (f" {CONDITION}" if ARMS[name].rule != "lumoda" else "")


def _second(v: Data, name: str) -> list[dict]:
    return [x for x in v.k["arms"][name]["cost"]["facilities"] if x["facility_id"] != "GEBZE"]


def _capacity(v: Data, name: str) -> tuple[str, str]:
    """The weeks over capacity and the fullest week (with the capacity), in the second facilities."""
    t = _second(v, name)
    if not t:
        return "", ""
    return " + ".join(s(x["over_capacity_weeks"]) for x in t), " + ".join(f"{s(x['max_week_pallets'])} (capacity {s(x['capacity_pallets_per_week'])})" for x in t)


def sales(v: Data) -> None:
    heading("SALES")
    y = v.sales["A0"]["annual"]
    revenue, profit = (statistics.median(x) for x in ([z["revenue"] for z in y.values()], v.sales["A0"]["gross_profit"].values()))
    say(f"the sales simulation runs again from start to end; the only thing that changes is the day the DC reaches the store. With today's days TRY {m(revenue)} million of sales a year, {m(profit)} million of gross profit (median of the paths). "
        "Gross profit = revenue − the purchase cost of the units sold, returns taken off, stores and online together")
    say("the gap is against today's days with the same demand seed. A2's days are A0's, so the gap is the same against both baselines" if v.same_days("A2") else "the gap is against A0 with the same demand seed")
    names = [name for name in (*WITH_FACILITY, *BOUNDS) if name not in ARMS or not v.same_days(name)]
    say(f"{DAY_RULE} the networks whose days are today's, so with no effect on sales: {'; '.join(name_(name) for name in CANDIDATES if v.same_days(name))}")
    shown, rows = {}, []
    for name in names:
        shown.setdefault(v.sales[name]["identity"], []).append(name)
    for run in shown.values():
        for name in run:
            d, x = aggregate.spread(v.profit[name]), v.k["sales"][name]
            rows.append([name_(name), upper_(v, name, im2(d["median"])), im2(d["lowest"]), im2(d["highest"]), signs(d) if len(d["paths"]) > 1 else "path 0 only",
                         signed(x["units_gap"]["median"] / 1e3, 1), signed(x["lost_units_gap"]["median"] / 1e3, 1), signed_pct(d["median"] / profit, 2)])
    say("the tables are TRY million a year; units are thousand a year, median of the paths. \"Upper bound\": the stock is not split in two, so a DC looks better than it is and less is to be expected in reality; a cross-dock holds no stock, it has no such bound")
    if shared := [x for x in shown.values() if len(x) > 1]:
        say(f"networks with the same days are one run, their numbers are the same: {'; '.join(' and '.join(map(name_, x)) for x in shared)}")
    table(["days", "gross profit gap, median", "lowest of the paths", "highest of the paths", "sign", "gap in units sold, thousand", "gap in lost demand, thousand", "share of gross profit"], rows)
    subheading("Gross profit gap path by path")
    many = [x for x in shown.values() if len(v.profit[x[0]]) > 1]
    table(["days", *(f"path {y}" for y in v.paths), "standard deviation"], [[name_(name), *(im2(v.profit[name][y]) for y in v.paths), m2(_deviation(v, name))] for x in many for name in x])
    for name in (x for x in WITH_FACILITY if not v.same_days(x)):
        med, dev = statistics.median(v.profit[name].values()), _deviation(v, name)
        say(f"{name_(name)}: {sales_text(v, name)}; the standard deviation of a single path is TRY {m(dev)} million, " + ("more than the median itself" if dev >= abs(med) else f"{pct(dev / abs(med))} of the median"))
    weak = [name for x in many for name in x if _deviation(v, name) >= 0.5 * abs(statistics.median(v.profit[name].values()))]
    say("the deviation is how much the gap swings when the luck of demand changes; " + ("why it swings was not measured. " if v.same is None else "the section SAME GOODS looks at where the swing comes from. ") + (f"Deviation at least half the median: {'; '.join(map(name_, weak))}. These gaps cannot be read from a single path" if weak else "In no run does the deviation reach half the median"))
    _swing_by_year(v, many)


def _cal_profit(v: Data, name: str) -> dict[int, float]:
    """Path -> the gross profit gap of the calibration year against today's days."""
    x, a0 = (_by_path(v.h["cal_gross_profit"][v.sales[k]["identity"]]) for k in (name, "A0"))
    return {y: x[y] - a0[y] for y in v.profit[name]}


def _swing_by_year(v: Data, runs: Sequence[Sequence[str]]) -> None:
    """The distance between the lowest and the highest path, year by year. A measure only: the reason is not written here."""
    subheading("How much the gap swings from year to year")
    year = v.k["calibration"]["window"][0][:4]
    say(f"the same runs in three slices: {year} (the calibration year) and the years of the headline window. Cell: median (lowest … highest of the paths; the number of plus and minus paths), TRY million a year")
    rows, width = [], []
    for x in runs:
        d = [aggregate.spread(y) for y in (_cal_profit(v, x[0]), *_year(v, x[0])[1])]
        width.append([y["highest"] - y["lowest"] for y in d])
        rows += [[name_(name), *(spread_cell(v, name, y) for y in d), *(m2(y) for y in width[-1])] for name in x]
    parts = [year, *(f"year {i} ({end[:4]})" for i, (_, end) in enumerate(v.k["window"]["years"], 1))]
    table(["days", *parts, *(f"range {x}" for x in parts)], rows)
    wider = sum(min(x[1:]) > x[0] for x in width)
    most = [max(x[i] for x in width) for i in range(len(parts))]
    say(f"the range between the lowest and the highest path is wider in every year after {year} than in {year} in " + (f"all {s(len(width))} separate runs" if wider == len(width) else f"{s(wider)} of the {s(len(width))} separate runs")
        + f"; the widest range {', '.join(f'{x} {m(y)}' for x, y in zip(parts, most))} (TRY million). " + ("The reason was not measured in this report" if v.same is None else "Why it widens from year to year was not measured"))


def _deviation(v: Data, name: str) -> float:
    return statistics.stdev(v.profit[name].values())


# --- SAME GOODS ---


def _same_networks(v: Data) -> list[str]:
    return [name for name in WITH_FACILITY if name in v.same["comparison"]]


def _measurement_name(v: Data, measured: str) -> str:
    p = v.k["window"]
    year, period = v.k["calibration"]["window"][0][:4], f"{p['start'][:4]}–{p['end'][:4]}"
    return {"planned": f"measurement written beforehand, {period}", "cal": f"the engine's rule, {year}", "same": f"same goods, {period}"}[measured]


def _three_verdicts(v: Data, name: str) -> dict[str, str]:
    """Measurement -> verdict against A2."""
    return {measured: x.verdict(name, "A2")[0] for measured, x in v.measured.items()}


def _range(d: Mapping) -> float:
    return d["highest"] - d["lowest"]


def same_goods(v: Data) -> None:
    heading("SAME GOODS")
    if v.same is None:
        say("waiting: the result of the same-goods measurement (output/same_goods.json) is not there yet. The other sections do not rest on it. Its run: python -m network_design.same_goods_runner")
        return
    networks, b = _same_networks(v), aggregate.spread(v.profit["one_day"])
    names, label = (*networks, "one_day", "late_stores"), {o: _measurement_name(v, o) for o in v.measured}
    year, dcs = v.k["calibration"]["window"][0][:4], [name_(x) for x in networks if has_dc(x)]
    say("this measurement was added AFTER the headline run. The measurement written beforehand is the one in SALES and NET: neither it nor the tie rule changed, it is read first")
    say(f"why it was added: in SALES the gap swung a lot with the luck of demand. The gap of reaching every store in 1 day was between TRY {im(b['lowest'])} and {im(b['highest'])} million over the paths")
    say("what is held equal: the DC's orders of the continuous products. On every path the orders today's network (A0) places are given to every scenario, on the same day in the same quantity. The rest runs free by the engine's rule: "
        "RPT, first buy, initial allocation, replenishment, demand, returns. So the RPT order of a seasonal product can change from scenario to scenario")
    say("its limit in speed: even if goods that arrive sooner sell more of the continuous products, no extra goods come to the DC. And the replayed orders were placed for A0's own sales and stock, they may not fit a network with other days. "
        "Fast networks may look worse here than they are: the bias is in A2's favour")
    say("its limit in lateness: the direction of the bias is not known. Even when goods arrive late A0's orders keep coming, which makes the loss smaller; an order that does not fit makes it larger")
    say("so this measurement alone supports neither \"dearer than A2\" nor \"lateness costs this much\"; below, three measurements stand side by side. Nor is a sales gap below zero READ as \"fast delivery lowers profit\"")
    say(f"since the continuous goods that enter the DC are the same, the gap is not read as a gain or a loss that comes back every year. The orders have been the same since the start of the simulation ({WARM_UP_START}); so {year} and the total of the whole period are written too")
    say("the check of the method: one-to-one equality with the engine in every table was tested on the full data only on path 0, in the run without lateness; the one with lateness on toy data. On every path the engine's run was compared with the stored sales record day by day, the replayed orders with A0's one by one")
    if dcs:
        say("in the DCs two biases push in opposite ways: the stock taken as one pool shows the sales effect larger, the extra goods that do not come show it smaller. The direction of the total is not known, so \"upper bound\" is not written in the same-goods columns; it is in the columns of the other two measurements: " + "; ".join(dcs))
    say("the product groups are not entirely apart: a customer who does not find what they look for can buy from the other group")
    if zero := [name_(x) for x in ("A1", *WITH_FACILITY) if x not in networks and v.same_days(x)]:
        say(f"{DAY_RULE} the networks whose days are A0's have a sales gap of zero in all three measurements, they did not run here: {'; '.join(zero)}")
    say(f"three measurements: {label['planned']} (the one in SALES); {label['cal']} ({s(len(v.paths))} paths; the order changes with sales); {label['same']}. "
        "The transport cost is the headline's in all three, only the sales change. TRY million a year; cell: median (lowest … highest of the paths; the number of plus and minus paths)")
    _cal_limits(v, label["cal"], b)
    subheading("Gross profit gap, three measurements side by side")
    three = {x: {o: aggregate.spread(z.profit[x]) for o, z in v.measured.items()} for x in names}
    part = {(x, g, d): _same_gap(v, x, d, g) for x in names for g in ("total", "continuous", "seasonal") for d in ("cal", "all")}
    plain, single = v.measured["same"], {}
    for x in names:
        single.setdefault(v.sales[x]["identity"], x)
    table(["days", *label.values(), f"same goods, {year}"], [[name_(x), *(spread_cell(v.measured[o], x, d) for o, d in three[x].items()), spread_cell(plain, x, part[x, "total", "cal"])] for x in names])
    separate = [three[x] for x in single.values()]
    say(f"the {s(len(three))} rows are {s(len(separate))} separate runs. In {s(sum(_range(d['same']) < _range(d['planned']) for d in separate))} of them the distance between the highest and the lowest path is narrower with the same goods than in the measurement written beforehand. Runs whose gap has the same sign on every path: "
        + "; ".join(f"{label[o]}: {s(sum(not mixed(d[o]) for d in separate))}" for o in label))
    subheading("The gap with the same goods, by product group and year")
    years_ = [f"year {i} ({end[:4]})" for i, (_, end) in enumerate(v.k["window"]["years"], 1)]
    days = v.same["records"]["days"]["all"]
    if shared := [f"{name_(single[v.sales[x]['identity']])} for {name_(x)}" for x in names if single[v.sales[x]["identity"]] != x]:
        say(f"networks with the same days are one run, in this table and the next the first is written: {'; '.join(shared)}")
    table(["days", "product", year, *years_, label["same"], f"total of the whole period ({s(days)} days, not annual)"],
          [[name_(x), word, *(spread_cell(plain, x, d) for d in (part[x, g, "cal"], *z["year_gross_profit_gap"], z["gross_profit_gap"], aggregate.spread({y: t * days / 365 for y, t in part[x, g, "all"]["paths"].items()})))]
           for x in single.values() for g, word in (("total", "all"), ("continuous", "continuous"), ("seasonal", "seasonal")) for z in (v.same["sales"][x][g],)])
    say("medians do not add up: the medians of continuous and seasonal may not be exactly the median of all")
    x = [part["one_day", "continuous", "cal"]["median"], *(d["median"] for d in v.same["sales"]["one_day"]["continuous"]["year_gross_profit_gap"])]
    say(f"every store in 1 day, continuous products, median: {', '.join(f'{a} {im(b)}' for a, b in zip([year, *years_], x))} (TRY million). "
        + "Total of the whole period " + _signed_text(aggregate.spread({y: t * days / 365 for y, t in part["one_day", "continuous", "all"]["paths"].items()}), 1e6, "(TRY million)"))
    k23, a23 = three["one_day"]["cal"], part["one_day", "total", "cal"]
    say(f"the same days in {year}: TRY {im(k23['median'])} million by the engine's rule, {im(a23['median'])} million with the same goods (median; sign: {signs(k23)}; {signs(a23)})")
    _why_minus(v, year, list(single.values()))
    _same_net(v, networks)
    _same_weak(v)
    _same_day(v, networks)
    _same_late(v)
    _swing(v)


def _cal_limits(v: Data, name: str, headline: Mapping) -> None:
    """The limits of the second measurement: the year of the choice, borrowed cost, an effect that may not have built up yet."""
    cal = v.k["calibration"]
    say(f"limits of the measurement \"{name}\":")
    for x in (f"{cal['window'][0][:4]} is the calibration year, it is not independent of the choice. The headline network was chosen on that year's net, and the net included path 0's gross profit gap of that year (path 0 is one of the {s(len(v.paths))} paths here). "
              + (f"{name_(v.network)} would have been chosen without counting sales at all, its cost is the lowest too" if min(cal["candidates"], key=lambda name: cal["candidates"][name]["cost"]) == v.network else "On cost alone another network would have been chosen") + "; the late stores were chosen from that year's deliveries as well",
              "the transport cost is not that year's but the headline window's; that year's cost was measured on path 0 only (CALIBRATION)",
              "since orders depend on sales and sales on stock, the effect can build up over time and may not have built up yet that year: the return of speed and the loss from lateness can both look smaller than in later years",
              "the DCs' stock is one pool in this measurement too: the sales effect of the four DC networks is an upper bound in that respect",
              f"paths that lie close together do not make it more right. In the gap of reaching every store in 1 day the distance between the highest and the lowest path is TRY {m(_range(aggregate.spread(_cal_profit(v, 'one_day'))))} million that year, {m(_range(headline))} million in the headline window"):
        say(f"- {x}")


def _signed_text(d: Mapping, unit: float, word: str) -> str:
    return f"{signed(d['median'] / unit, 1)} {word} (median; {signs(d)})"


def _why_minus(v: Data, year: str, names: Sequence[str]) -> None:
    """The gap of the continuous products with the same goods: as much as the records show. The cause itself was not measured."""
    subheading("What happens to the continuous products with the same goods")
    days, engine = v.same["records"]["days"]["all"], same_goods_runner.ENGINE

    def thousand(name: str, measure: str, part: str, group: str) -> dict:
        times = days / 365 if part == "all" else 1
        return aggregate.spread({y: x * times for y, x in _same_gap(v, name, part, group, measure)["paths"].items()})

    def cell(d: Mapping) -> str:
        return f"{signed(d['median'] / 1e3, 1)} ({signed(d['lowest'] / 1e3, 1)} … {signed(d['highest'] / 1e3, 1)}; {s(d['plus'])} plus, {s(d['minus'])} minus)"
    rows = [(name, "same goods", "continuous") for name in names] + [("one_day", "same goods", "seasonal"), (engine, "the engine's rule", "continuous"), (engine, "the engine's rule", "seasonal")]
    say("against A0, thousand units; returns are taken off the units sold, lost demand is the units that could not be met")
    table(["days", "orders", "product", f"units sold, {year}", "units sold, whole period", f"lost demand, {year}", "lost demand, whole period"],
          [[name_("one_day" if name == engine else name), orders, g, *(cell(thousand(name, measure, d, g)) for measure in ("units", "lost") for d in ("cal", "all"))] for name, orders, g in rows])
    sold, lost, first = (thousand("one_day", o, d, "continuous") for o, d in (("units", "all"), ("lost", "all"), ("units", "cal")))
    say(f"every store in 1 day, same goods, continuous products, whole period: units sold {_signed_text(sold, 1e3, 'thousand units')}, lost demand {_signed_text(lost, 1e3, 'thousand units')}")
    n, beyond = len(v.paths), sum(-x > max(first["paths"][y], 0) for y, x in sold["paths"].items())
    if unexplained := 2 * beyond > n:
        say("on most paths this is not explained by the extra sales being eaten from the stock: while the goods entering the DC are the same, eaten stock brings the cumulative gap down to zero at most. "
            f"The record starts at the beginning of {year}; for stock to explain it, the same quantity would have had to be sold extra in the {s((START - WARM_UP_START).days)} days before that. "
            f"On {s(beyond)} of {s(n)} paths this quantity is larger than the whole gain of {year} (in the median {signed(first['median'] / 1e3, 1)} thousand units)" + (f"; on the other {s(n - beyond)} paths eating from the stock cannot be ruled out" if beyond < n else ""))
    m_, seasonal = thousand(engine, "lost", "all", "continuous"), thousand("one_day", "units", "all", "seasonal")
    if lost["median"] > 0 > m_["median"]:
        received = aggregate.spread({y: x - v.same["records"]["received"]["A0"][y] for y, x in v.same["records"]["received"][engine].items()})
        say(f"with the same days, when the engine's rule gives the orders, lost demand in the continuous products is {_signed_text(m_, 1e3, 'thousand units')}. The speed of the two runs is the same, only the continuous orders change: the loss in the same-goods run cannot be read as the result of speed alone")
        say(f"under the engine's rule the continuous goods entering the DC change too: against A0 {_signed_text(received, 1e3, 'thousand units')}; over the paths {signed(received['lowest'] / 1e3, 1)} … {signed(received['highest'] / 1e3, 1)} "
            f"(goods arrived since the start of the simulation, {WARM_UP_START}; defects not sorted out). The gap in lost demand there cannot be read as the result of speed alone either")
    if seasonal["lowest"] > 0:
        say(f"in the same-goods run the seasonal products, whose orders are not replayed, sell more on every path: {_signed_text(seasonal, 1e3, 'thousand units')}")
    if unexplained:
        say("a possible cause: the orders were placed for A0's sales and stock and fit only what happens in A0; in every scenario whose days change they can meet the wrong product or the wrong day. "
            "This was NOT MEASURED: the records do not have the stock at the end of the period or the product on which an order falls short")


def _same_gap(v: Data, name: str, part: str, group: str = "total", measure: str = "profit") -> dict:
    """The annual gap of the same-goods run to A0 (`measure`: profit, units, lost), from the records."""
    x = v.same["records"][measure]
    return aggregate.spread({y: t - x["A0"][part][group][y] for y, t in x[same_goods_runner.SAME_DAYS.get(name, name)][part][group].items()})


def _same_net(v: Data, networks: Sequence[str]) -> None:
    subheading("Net and verdict, three measurements side by side")
    say("against A2, by the same tie rule; plus is dearer. In the first two measurements the DCs' net is at its best as far as the sales effect goes, that effect is counted from its upper bound; with the same goods the direction of the bias is not known")
    plain = v.measured["same"]
    rows = [[name_(name), im2(v.gap("cost", name, "A2")["median"]), *(c for z in v.measured.values() for c in (spread_cell(plain, name, z.gap("net", name, "A2")), z.verdict(name, "A2")[0]))] for name in networks]
    table(["network", "cost gap", *(c for o in v.measured for c in (f"net: {_measurement_name(v, o)}", "verdict"))], rows)
    pattern: dict[tuple[str, ...], list[str]] = {}
    for name in networks:
        pattern.setdefault(tuple(_three_verdicts(v, name).values()), []).append(name_(name))
    for h, x in pattern.items():
        if len(set(h)) == 1:
            say(f"all three measurements say {h[0]} ({s(len(x))} networks): {'; '.join(x)}")
        else:
            say(f"the three measurements DO NOT SAY THE SAME ({s(len(x))} networks): {'; '.join(x)}. " + "; ".join(f"{_measurement_name(v, o)}: {z}" for o, z in zip(v.measured, h)) + ". All three are written together")
    say(_three_summary(v, networks))


def _same_weak(v: Data) -> None:
    """The networks of THE WEAK BASELINE (today's rule), three measurements side by side. One that ran on path 0 only has no verdict; one
    that did not run with the same goods has no number either."""
    subheading("The networks under today's rule, three measurements side by side")
    say("the same facilities, the transport rule is Lumoda's (THE WEAK BASELINE). Only the delivery day acts on sales: with the fast assignment the days are those of the same network under the rule by load, and so is the sales run. "
        "Net and verdict are against the corrected single DC (A2), by the same tie rule; TRY million a year, a plus net is dearer. The limits of the three measurements are as above; in the first two the DCs' net is at its best as far as the sales effect goes")
    rows, pattern = [], {}
    for name in WEAK:
        h = _three_verdicts(v, name)
        cells = []
        for o, z in v.measured.items():
            if o == "same" and v.sales[name]["identity"] not in v.ran:
                cells += ["not run", "", ""]
            else:
                cells += [spread_cell(z, name, z.gap("profit", name, "A2")), spread_cell(v.measured["same"], name, z.gap("net", name, "A2")), h[o] if v.complete(name) else "single path, no verdict"]
        rows.append([name_(name), im2(v.gap("cost", name, "A2")["median"]), *cells])
        if v.complete(name):
            pattern.setdefault(tuple(h.values()), []).append(name_(name))
    table(["network", "cost gap", *(c for o in v.measured for c in (f"gross profit gap: {_measurement_name(v, o)}", "net", "verdict"))], rows)
    for h, x in pattern.items():
        say(f"under today's rule, networks that ran on {s(len(v.paths))} paths ({s(len(x))}): {'; '.join(x)}. " + "; ".join(f"{_measurement_name(v, o)}: {z}" for o, z in zip(v.measured, h)))
    if single := [name_(name) for name in WEAK if not v.complete(name)]:
        say(f"networks whose sales ran on path 0 only, with no verdict ({s(len(single))}): {'; '.join(single)}")


def _direction_note(networks: Sequence[str]) -> str:
    """The bias in speed of the two readings added later: known in direction for a cross-dock, not for a DC."""
    cross, dc = (", ".join(dict.fromkeys(name.split("_")[0] for name in networks if has_dc(name) == x)) for x in (False, True))
    return "; ".join([f"in the cross-docks ({cross}) both readings added later can show the return of speed too small"] * bool(cross)
                     + [f"in the DCs ({dc}) the stock taken as one pool pushes the other way, there the direction of the bias is not known"] * bool(dc))


def _three_summary(v: Data, networks: Sequence[str]) -> str:
    """The common verdict of the three measurements, the paragraph that goes into the articles."""
    n, every = len(networks), [_three_verdicts(v, name) for name in networks]
    tie = "A tie does not mean \"equal\", it means \"could not be told apart\". " if any(TIE in h.values() for h in every) else ""
    dearer = (" \"Dearer\" is the verdict of those two readings themselves, it does not take the place of the verdict written beforehand"
              if any(h["planned"] != DEARER and DEARER in (h["cal"], h["same"]) for h in every) else "")

    def count(o: str) -> str:
        h = [_three_verdicts(v, name)[o] for name in networks]
        return f"all {s(n)} networks {h[0]}" if len(set(h)) == 1 else ", ".join(f"{s(h.count(x))} {x}" for x in (DEARER, TIE, CHEAPER) if x in h)
    cheap = [f"{name_(name)} ({', '.join(_measurement_name(v, o) for o, h in _three_verdicts(v, name).items() if h == CHEAPER)})" for name in networks if CHEAPER in _three_verdicts(v, name).values()]
    same = [name for name in WITH_FACILITY if name not in networks and v.same_days(name)]
    extra = f". {DAY_RULE[0].upper()}{DAY_RULE[1:]} the sales gap is zero in the {s(len(same))} networks that do not change the delivery day, their verdict is NET's in all three: {'; '.join(f'{name_(name)} {v.verdict(name, 'A2')[0]}' for name in same)}" if same else ""
    return ("SUMMARY: " + (f"networks that come out cheaper than A2 in at least one measurement: {'; '.join(cheap)}" if cheap else f"none of the {s(n)} networks with a second facility that change the delivery day is cheaper than A2 in any of the three measurements")
            + f". In the measurement written beforehand {count('planned')}. In the two readings added later: {_measurement_name(v, 'cal')}: {count('cal')}; {_measurement_name(v, 'same')}: {count('same')}. {tie}"
            f"The limit: {_direction_note(networks)}" + (f".{dearer}" if dearer else "") + extra)


def _same_day(v: Data, networks: Sequence[str]) -> None:
    subheading("The price and the value of a day, three measurements side by side")
    cal = v.k["calibration"]["candidates"]
    say("value: gross profit gap ÷ mean replenishment days gained. With the same goods it is not read as a gain that comes back every year. "
        f"The price is divided by the days of the headline window, the value in the column \"{_measurement_name(v, 'cal')}\" by the days of that year: the two are not compared one to one; the count of paths covered comes from the net, without dividing")
    rows, covers = [], []
    for name in (*(x for x in networks if v.days_gained(x) >= sb.DAY_THRESHOLD), "one_day"):
        days = v.days_gained(name)
        days_cal = cal["A2"]["repl_days"] - 1 if name == "one_day" else cal[name]["days_gained"]
        value = [aggregate.spread({y: t / g for y, t in z.profit[name].items()}) if g >= sb.DAY_THRESHOLD else None for o, z in v.measured.items() for g in (days_cal if o == "cal" else days,)]
        price = "not a network that can be built" if name == "one_day" else m2(v.gap("cost", name, "A2")["median"] / days)
        covered = [] if name == "one_day" else [sum(x <= 0 for x in z.gap("net", name, "A2")["paths"].values()) for z in v.measured.values()]
        covers += [covered] * bool(covered)
        rows.append([name_(name), s(days, 2), s(days_cal, 2), price, *("—" if d is None else spread_cell(v.measured[o], name, d) for o, d in zip(v.measured, value)), " / ".join(map(s, covered))])
    p = v.k["window"]
    table(["days", f"days gained, {p['start'][:4]}–{p['end'][:4]}", f"days gained, {v.k['calibration']['window'][0][:4]}", "the price of a day", *(f"value: {_measurement_name(v, o)}" for o in v.measured), f"paths on which it covers its cost, in the same order (of {s(len(v.paths))})"], rows)
    if covers:
        def how_many(x: Sequence[int]) -> str:
            return ("in no network, on no path" if max(x) == 0 else f"in every network on {s(min(x))} paths" if min(x) == max(x) else f"on between {s(min(x))} and {s(max(x))} paths by network")
        networks_, n = [name for name in networks if v.days_gained(name) >= sb.DAY_THRESHOLD], len(v.paths)
        swings = any(0 < x[0] < n for x in covers)
        say(f"SUMMARY: in {s(len(covers))} networks, on how many of the {s(len(v.paths))} paths does the return of a day cover its cost? " + "; ".join(f"{_measurement_name(v, o)}: {how_many(x)}" for o, x in zip(v.measured, zip(*covers))) + ". "
            + ("The paths in the measurement written beforehand do not show that the return is enough, nor that it is not: sales swing from path to path. " if swings else "") + f"The limit: {_direction_note(networks_)}")


BREAK_EVENS = ("tariff_factor", "freed_share", "truck_share")


def _same_late(v: Data) -> None:
    subheading("If part load is one day late, unannounced, three measurements side by side")
    x, n = _late(v), len(v.paths)
    saving = aggregate.spread(_by_path(v.k["part_load"]["saving"]["paths"]))
    say(f"the late stores are always reached one day late. A2's saving over A0 before the lateness is TRY {m(saving['median'])} million {CONDITION}. The last three columns are where the saving ends: the tariff of the goods newly moved to part load, the share of the FREED truck cost that goes on being paid, the share of TODAY'S truck cost that stays fixed. What is left of the saving and the two shares hold if the tariff stays as it is")
    plain = v.measured["planned"]
    table(["measurement", "gross profit gap of the lateness", "what is left of the saving", "tariff", "freed cost", "today's cost"],
          [[_measurement_name(v, o), spread_cell(plain, "late_stores", late), spread_cell(plain, "late_stores", left), *(_break_even_text(b, name) + ("" if stable else " UNSTABLE") for name in BREAK_EVENS)]
           for o, (late, left, b, stable) in x.items()])
    left_ = [k for _, k, _, _ in x.values()]
    say("SUMMARY: if the late stores are always reached one day late, what is left of A2's saving is, " + "; ".join(f"{_measurement_name(v, o)}: TRY {m2(k['median'])} million in the median, a saving is left on {s(k['plus'])} of {s(n)} paths" for o, (_, k, _, _) in x.items())
        + " [if the tariff stays as it is]. " + ("In all three a saving is left on every path" if all(k["lowest"] > 0 for k in left_) else "The median is plus in all three, but a saving left on every path is not seen in all three together: \"lateness does not end the saving\" cannot be said" if all(k["median"] > 0 for k in left_)
                                                 else "The three do not agree: even the median is not plus in every measurement"))
    loss = {o: late["minus"] == n for o, (late, _, _, _) in x.items()}
    say("in all three measurements lateness is a loss on every path" if all(loss.values()) else "is lateness a loss on every path? " + "; ".join(f"{_measurement_name(v, o)}: {'yes' if z else 'no, ' + signs(x[o][0])}" for o, z in loss.items()))
    if not (writable := _writable(v)):
        say("a break-even IS NOT WRITTEN: " + ("it is stable in the same-goods measurement only, and the direction of its bias is not known" if x["same"][3] else "it is not stable in any measurement"))
        return
    say(f"measurements with a stable break-even {s(len(writable))} / {s(len(x))}: {'; '.join(_measurement_name(v, o) for o in writable)}. The values that can be written, saying which measurement they come from and that it was added after the headline:")
    for name, word in zip(BREAK_EVENS, ("the tariff of the goods newly moved to part load", "the freed cost that goes on being paid", "today's cost that stays fixed")):
        say(f"where the saving ends if the late stores are always reached one day late, {word}: " + ", ".join(f"{_break_even_text(b, name)} ({_measurement_name(v, o)})" for o, b in writable.items()) + ("" if name == "tariff_factor" else " [if the tariff stays as it is]"))
    if notes := ["that year the loss from lateness may be smaller than in later years, its break-even may be optimistic"] * ("cal" in writable) + ["with the same goods the direction of the bias is not known"] * ("same" in writable):
        say("the limit of these values: " + "; ".join(notes))


def _shares(v: Data) -> dict[int, tuple[list[float], float, float]]:
    """Path -> the gaps of the continuous options of "every store in 1 day" under the engine's rule: the largest three (annual TRY, by
    absolute value), the share of the largest and of the first three in the absolute total of all the gaps. Since the signs are mixed the
    share is of the absolute total, not of the net gap."""
    out = {}
    for y in v.paths:
        f = sorted((sum(x[str(y)]) * year_factor(v) for x in v.same["continuous_option_gap"][same_goods_runner.ENGINE].values()), key=abs, reverse=True)
        everything = sum(map(abs, f))
        out[y] = f[:3], _ratio(abs(f[0]), everything) or 0.0, _ratio(sum(map(abs, f[:3])), everything) or 0.0
    return out


def _swing(v: Data) -> None:
    """In which products the swing from path to path is; the cause is said only as far as the difference of the two runs goes."""
    subheading("Where the swing from path to path comes from")
    x = {g: _by_path(v.same["sales"][same_goods_runner.ENGINE][g]["gross_profit_gap"]["paths"]) for g in ("total", "continuous", "seasonal")}
    same, shares = v.measured["same"].profit["one_day"], _shares(v)
    say("the run looked at: every store in 1 day. The engine's rule is the run in SALES, there the order of a continuous product can change too. In the same-goods run the days and the demand are the same; the only difference is that the orders of the continuous products are A0's. TRY million a year")
    table(["path", "the engine's rule, all", "continuous", "seasonal", "same goods, all", "largest single continuous option", "second", "share of the largest", "share of the first three"],
          [[f"path {y}", *(im2(x[g][y]) for g in x), im2(same[y]), im2(f[0]), im2(f[1]) if len(f) > 1 else "—", pct(one), pct(three)] for y, (f, one, three) in shares.items()])
    say("the share of an option: the gaps of the continuous options are added up without their sign, the share is of that total")
    t, d = ([x[g][y] for y in v.paths] for g in ("total", "continuous"))
    deviation, left = statistics.stdev(t), statistics.stdev(same.values())
    if deviation <= 1e-9 * statistics.median(v.sales["A0"]["gross_profit"].values()):
        say("under the engine's rule the gap does not swing from path to path: there is no cause to look for")
        return
    share, ratio = statistics.covariance(d, t) / statistics.variance(t), left / deviation
    say(f"{pct(share)} of the swing is in the continuous products, {pct(1 - share)} in the seasonal ones (covariance of the group's gap with the total ÷ variance of the total; the two make 100%)" + ("; the group with a share below zero swings a little, against the other group" if not 0 <= share <= 1 else ""))
    say(f"when the continuous orders are made equal the standard deviation of a single path {'falls' if ratio < 1 else 'rises'} from TRY {m(deviation)} million to {m(left)} million: {pct(ratio)} of what it was")
    rule = f"Lumoda's rule corrects the order of a continuous product with the sales of the last {s(CORRECTION_DAYS)} days; it does not see the sale lost while there was no stock"
    if share >= CAUSE_MOST[0] and ratio <= CAUSE_MOST[1]:
        say(f"in this run most of the swing comes from the order of the continuous products changing too when the delivery day changes. {rule}")
    elif share >= CAUSE_PART[0] and ratio <= CAUSE_PART[1]:
        say(f"in this run part of the swing comes from the order of the continuous products changing too when the delivery day changes; the cause of the rest was not measured. {rule}")
    else:
        say("this measurement DOES NOT SHOW that the swing comes from the order of the continuous products; no cause is written")
    others = {v.sales[name]["identity"]: _deviation(v.measured["same"], name) / x for name in (*_same_networks(v), "late_stores") if (x := _deviation(v, name)) > 1e-9 * statistics.median(v.sales["A0"]["gross_profit"].values())}
    if others:
        say(f"in the other {s(len(others))} separate runs of SALES the share of the continuous products was not measured, only the deviation left is known: with equal orders it is between {pct(min(others.values()))} and {pct(max(others.values()))} of the one in the measurement written beforehand")
    say(f"the thresholds of these words were written before the result came. \"Most\": the share of the continuous products at least {pct(CAUSE_MOST[0], 0)}, the deviation left at most {pct(CAUSE_MOST[1], 0)}. \"Part\": at least {pct(CAUSE_PART[0], 0)} and at most {pct(CAUSE_PART[1], 0)}")
    one, three = ([p[i] for p in shares.values()] for i in (1, 2))
    n = sum(y >= 0.5 for y in one)
    say(f"the share of the largest single option is {pct(statistics.median(one))} in the median of the paths (over the paths {pct(min(one))} … {pct(max(one))}), that of the first three {pct(statistics.median(three))}; a single option reaches half on {s(n)} of {s(len(one))} paths. "
        + ("On most paths the gap gathers in a single option" if n > len(one) / 2 else "That the gap gathers in a single option cannot be said in general" + (f", it is so only on {'that path' if n == 1 else 'those paths'}" if n else "")))


# --- the later sections ---


def net(v: Data) -> None:
    heading("NET")
    say(f"net gap = cost gap − gross profit gap, path by path; TRY million a year, plus is dearer. The condition of the gaps to A0: {CONDITION}. The DCs' net is at its best as far as the sales effect goes: that effect is counted from its upper bound")
    rows = []
    for name in list(LADDER)[1:]:
        n0, n2 = v.gap("net", name, "A0"), v.gap("net", name, "A2")
        rows.append([name_(name), im2(v.gap("cost", name, "A0")["median"]), "" if name == "A2" else im2(v.gap("cost", name, "A2")["median"]), profit_cell(v, name),
                     im2(n0["median"]), verdict_text(v, name, "A0"), *(("", "", "") if name == "A2" else (im2(n2["median"]), f"{im2(n2['lowest'])} … {im2(n2['highest'])}", verdict_text(v, name, "A2")))])
    table(["network", "cost, against A0", "cost, against A2", "gross profit gap", "net, against A0", "verdict", "net, against A2", "lowest … highest of the paths", "verdict (A2)"], rows)
    chosen = v.network
    if chosen == "A2":
        say(f"the headline network was chosen in the calibration: {name_(chosen)}, there is no second facility. TRY {m(v.cost_of(chosen))} million a year, {verdict_text(v, chosen, 'A0')}: {two_baselines(v, chosen)}")
    else:
        say(f"the headline network was chosen in the calibration: {name_(chosen)}. TRY {m(v.cost_of(chosen))} million a year; {two_baselines(v, chosen)}; {sales_text(v, chosen)}")
    middle = {name: statistics.median(v.net[name].values()) for name in CANDIDATES}
    first, second = sorted(CANDIDATES, key=lambda name: middle[name])[:2]
    h, reason = v.verdict(first, second)
    say(f"the candidate with the lowest net in the headline window is {'again' if first == chosen else 'not the chosen network but'} {name_(first)}: TRY {m(middle[first])} million. Second {name_(second)}: {m(middle[second])} million; "
        + (f"the two are A TIE ({reason})" if h == TIE else f"TRY {m(abs(v.gap('net', second, first)['median']))} million apart, not a tie"))
    x = {name: v.verdict(name, "A2")[0] for name in WITH_FACILITY}
    say(f"of the {s(len(x))} candidates with a second facility, net dearer than A2: {s(_count(x, DEARER))}, a tie: {s(_count(x, TIE))}, cheaper: {s(_count(x, CHEAPER))}")
    y = {name: v.verdict(name, "A0")[0] for name in WITH_FACILITY}
    say(f"the same {s(len(y))} candidates against today's network (A0): dearer {s(_count(y, DEARER))}, a tie {s(_count(y, TIE))}, cheaper {s(_count(y, CHEAPER))} {CONDITION}")
    if _count(y, CHEAPER) and not _count(x, CHEAPER):
        say(f"none of the {s(_count(y, CHEAPER))} networks that come out net cheaper than A0 ({'; '.join(name_(name) for name, h in y.items() if h == CHEAPER)}) is cheaper than A2: their saving comes from the corrected rule, not from the facility. For the networks that tie this cannot be said from this net; the comparison in cost is in MAIN TABLE. The rule alone, without a facility, is TRY {im(v.gap('net', 'A2', 'A0')['median'])} million {CONDITION}")
    f = v.gap("cost", "A1", "A2")
    say(f"only bringing the distance limit down to {s(v.chosen['limit'])} km (A1): {two_baselines(v, 'A1')}; verdict: {verdict_text(v, 'A1', 'A2')}, the gap to A2 over the paths TRY {im2(f['lowest'])} … {im2(f['highest'])} million")
    if same := [name_(name) for name in WITH_FACILITY if v.same_days(name)]:
        say(f"the net verdict of the {s(len(same))} networks with a sales gap of zero ({'; '.join(same)}) holds {DAY_RULE} (WHAT DOES A DAY COST, The day line)")
    if v.same is not None:
        networks = _same_networks(v)
        n = sum(len(set(_three_verdicts(v, name).values())) == 1 for name in networks)
        say(f"in {s(n)} of the {s(len(networks))} networks whose days differ from today's the three sales measurements of SAME GOODS give the same verdict" + ("; for the others the verdict of this table is not written alone" if n < len(networks) else "")
            if n else f"in none of the {s(len(networks))} networks whose days differ from today's do the three sales measurements of SAME GOODS give the same verdict: the verdict of this table is not written alone")
        say("a tie does not mean \"equal\", it means \"could not be told apart\"")


def _count(x: Mapping[str, str], h: str) -> int:
    return sum(y == h for y in x.values())


def one_day(v: Data) -> None:
    heading("WHAT DOES A DAY COST")
    say("price: the network's annual cost gap to A2 ÷ the mean replenishment days it gains. Return: the same network's gross profit gap ÷ the same days. Both are for \"one mean day\", TRY million a year")
    most = max(v.days_gained(name) for name in WITH_FACILITY)
    say(f"these networks gain at most {s(most, 2)} days on average" + (", none a whole day: the price is a small gain scaled to a whole day. The smaller the gain the larger the ratio, it is not read alone" if most < 1 else ""))
    rows, priced = [], {}
    for name in WITH_FACILITY:
        f, g = _day_price(v, name)
        if f is None:
            rows.append([name_(name), s(v.days_gained(name), 2), im2(v.gap("cost", name, "A2")["median"]), f"gains no day ({DAY_RULE})", "", "", "", ""])
            continue
        priced[name] = (f, g)
        rows.append([name_(name), s(f["days"], 2), im2(v.gap("cost", name, "A2")["median"]), m2(f["price"]), upper_(v, name, m2(f["return"])), f"{m2(g['lowest'])} … {m2(g['highest'])}", signs(g), "not written: the sign changes" if mixed(g) else pct(f["return"] / f["price"])])
    table(["network", "days gained", "cost against A2", "the price of a day", "gross profit a day brings", "return, lowest … highest of the paths", "sign of the return", "return / price"], rows)
    for name in WITH_FACILITY:
        if name in priced:
            f, g = priced[name]
            say(f"{name_(name)}: gains {s(f['days'], 2)} days on average. A day comes to TRY {m(f['price'])} million a year; the gross profit gap that falls to it is {im(f['return'])} million "
                f"({'upper bound; ' if upper_bound(v, name) else ''}median; between {im(g['lowest'])} and {im(g['highest'])} over the paths, {signs(g)}). {_covers(v, name)}")
        else:
            x = v.days_gained(name)
            say(f"{name_(name)}: {DAY_RULE} it gains no day" + (f", it loses {s(-x, 2)} days on average" if x <= -sb.DAY_THRESHOLD else "") + f"; TRY {im(v.gap('cost', name, 'A2')['median'])} million against A2{_why_no_day(v, name)}")
    if v.same is not None:
        say("the return in this table is only from the measurement written beforehand; the same count with three measurements is in SAME GOODS")
    subheading("The most speed could bring")
    b, days = aggregate.spread(v.profit["one_day"]), v.repl_days("A0") - 1
    say(f"if every store were reached in 1 day (not a network that can be built, a bound): {s(days, 2)} days gained on average, {sales_text(v, 'one_day', b)}; TRY {m(b['median'] / days)} million per day")
    u, lost = v.profit["three_days"][0], 3 - v.repl_days("A0")
    say(f"if every store were reached in 3 days: {s(lost, 2)} days lost on average, {sales_text(v, 'three_days')}; TRY {im(u / lost)} million per day lost")
    if priced:
        cheap = min(priced, key=lambda name: v.gap("cost", name, "A2")["median"])
        fast = max(priced, key=lambda name: v.days_gained(name))
        for name, word in ((cheap, "the cheapest network that gains days"), (fast, "the network that gains the most days")) if cheap != fast else ((cheap, "of the networks that gain days both the cheapest and the fastest"),):
            say(f"{word} is {name_(name)}, TRY {im(v.gap('cost', name, 'A2')['median'])} million against A2. {_bound_enough(v, name)}")
    _day_line(v)


def _line_cases(v: Data) -> dict[tuple[str, int, str], dict]:
    """(network, the days the facility counts from Gebze, tying) -> the summary of the days. Tying: `again` (the fast assignment from the start
    with those days), `same` (the run's)."""
    data, out = v.line(), {}
    facility = day_line.facilities(data)
    for name in WITH_FACILITY:
        t = ARMS[name]
        real = facility[t.facilities[1]]["days"]
        ran = day_line.store_days(data, name, None, None if t.assignment == FAST else v.chosen["assignment"][name])
        for days in (real, 2 if real == 1 else 1):
            if t.assignment == FAST:
                out[name, days, "again"] = day_line.summary(day_line.store_days(data, name, days))
            out[name, days, "same"] = day_line.summary(day_line.store_days(data, name, days, {**v.chosen["assignment"].get(name, {}), **ran.facility_id}))
    return out


def _day_line(v: Data) -> None:
    """Which facility gains days comes from the step the data set turns distance into days with. A calculation: the days are counted again, no
    arm runs."""
    subheading("The day line: the data set's rule decides the day")
    facility, d, (e1, e2) = day_line.facilities(v.line()), _line_cases(v), ls.TRANSIT_THRESHOLDS_KM
    say(f"the rule, by straight-line distance: up to {s(e1)} km 1 day, up to {s(e2)} km 2 days, beyond that 3 days. Through a cross-dock the day is the Gebze–facility day plus the facility–store day minus 1. In a DC the stock stands in the region: the day is only the facility–store day")
    table(["facility", "straight-line km to Gebze", "road km", "days counted", "nearest line"],
          [[_FACILITY[t], s(x["straight_km"]), s(x["km"]), s(x["days"]), f"{s(abs(x['beyond']))} km {'beyond' if x['beyond'] > 0 else 'inside'} {s(x['line'])} km"] for t, x in facility.items()])
    a, i = facility["ANKARA"], facility["IZMIR"]
    if a["days"] != i["days"]:
        say(f"Ankara and Izmir are about as far from Gebze by road ({s(a['km'])} and {s(i['km'])} km), the days they count differ ({s(a['days'])} and {s(i['days'])}): the {s(e1)} km line lies between them. Whether a cross-dock gains days depends on this line")
    say("below, the number of days a facility counts from Gebze was changed and the days were worked out again. It is not a run: sales were not measured, the bill was not measured again")
    rows = []
    for (name, days, tying), x in d.items():
        real, fast = days == facility[ARMS[name].facilities[1]]["days"], ARMS[name].assignment == FAST
        if real and fast and tying == "same":
            continue
        rows.append([name_(name), f"{s(days)}{' (data set)' if real else ''}", "the run's" if real or tying == "same" else "again with the new days", s(x["tied"]), s(x["sooner"]), s(x["later"]), signed(x["gain"], 2)])
    table(["network", "days the facility counts", "tying of the stores", "stores tied", "stores with a shorter day", "stores with a longer day", "mean replenishment days gained"], rows)
    for name in ("A4_fast", "A3_fast"):
        t = ARMS[name].facilities[1]
        real, new = facility[t]["days"], 2 if facility[t]["days"] == 1 else 1
        x, y = d[name, real, "again"], d[name, new, "again"]
        say(f"{name_(name)}: if {_FACILITY[t]} counted as {s(new)} day{'s' * (new > 1)}, the stores with a shorter day would be {s(y['sooner'])} instead of {s(x['sooner'])}, the mean days gained {s(y['gain'], 2)} instead of {s(x['gain'], 2)}; stores tied {s(y['tied'])} instead of {s(x['tied'])}")
    for name in ("A3_fast", "A3_cheap"):
        if i["days"] == 2 and (x := d[name, 1, "same"])["gain"] >= sb.DAY_THRESHOLD:
            tl = v.gap("cost", name, "A2")["median"]
            say(f"{name_(name)}, if Izmir counted as 1 day and the tying of the stores stayed as in the run: the transport plan does not look at the day, the bill stays TRY {im(tl)} million against A2 (but for the luck of traffic on the road). "
                f"{s(x['sooner'])} stores get a shorter day, the price of a day becomes TRY {m(tl / x['gain'])} million. Its sales were not measured: in that case there is no net verdict for Izmir")
    if (x := d["A3_fast", 1, "again"])["tied"] != (y := d["A3_fast", 1, "same"])["tied"]:
        say(f"if Izmir counts as 1 day the fast assignment ties {s(x['tied'])} stores instead of {s(y['tied'])}; the bill of that tying was not measured")
    dcs = [name for name in WITH_FACILITY if has_dc(name)]
    if _dcs_same(d):
        say(f"it does not touch the DCs: when the days the facility counts from Gebze change, the stores tied, the stores with a shorter day and the days gained change in none of the {s(len(dcs))} DC networks")
    if v.same_days("A3_fast") and v.same_days("A3_cheap"):
        say(f"the verdicts \"gains no day\", \"the sales gap is zero\" and \"net dearer than A2\" of the Izmir cross-dock hold {DAY_RULE} everywhere in this report. If your own artic reaches the facility in one night, a cross-dock can gain days; its sales were not measured")


def _dcs_same(d: Mapping) -> bool:
    return all(len({tuple(x.values()) for (name, _, _), x in d.items() if name == dc}) == 1 for dc in WITH_FACILITY if has_dc(dc))


def _line_holds(v: Data, name: str) -> bool:
    """The tying, the days and the gain of the calculation, with the data set's day, are what the run measured."""
    x, b = day_line.store_days(v.line(), name, None, None if ARMS[name].assignment == FAST else v.chosen["assignment"][name]), v.stores(name, 0)
    b = b[b.deliveries > 0]
    return list(x.index) == list(b.index) and list(x.days) == list(b.target_days) and list(x.facility_id) == list(b.facility_id) and abs(day_line.summary(x)["gain"] - v.days_gained(name)) <= 1e-9


def _why_no_day(v: Data, name: str) -> str:
    """Why a cross-dock gains no day: the goods go to the facility first, then to the store (the day: the sum of the two minus 1, the engine's
    rule)."""
    t = ARMS[name].facilities[1]
    a, b = (next(x["stores"] for x in v.k["demo"] if x["arm"] == k) for k in ("A0", name))
    tied = [(m_, x, y) for m_, x, y, place in zip(b["store_id"], a["days"], b["days"], b["facility_id"]) if place == t and x is not None]
    own = {x for m_, x, _ in tied if v.h["store"][m_] == _FACILITY[t]}
    if has_dc(name) or len(own) != 1 or any(x != y for _, x, y in tied):
        return ""
    return (f". The reason: {_FACILITY[t]} is already {s(next(iter(own)))} days from Gebze. A cross-dock first takes the goods there, then delivers to the store; the day is the sum of the two legs minus 1 (the night is spent on the road). "
            f"All {s(len(tied))} stores tied to the facility receive on the same day as today")


def _bound_enough(v: Data, name: str) -> str:
    """The return of reaching every store in 1 day can only say "does not cover": the network itself does not gain that many days."""
    b, f = v.profit["one_day"], v.gap("cost", name, "A2")["paths"]
    n = sum(b[y] >= f[y] for y in f)
    if n == 0:
        return f"Even the TRY {m(statistics.median(b.values()))} million that reaching every store in 1 day would bring does not cover it on any path"
    return (f"The gross profit gap of reaching every store in 1 day (median TRY {im(statistics.median(b.values()))} million) is larger than this money on {s(n)} of {s(len(f))} paths. This is no evidence for the network, it is only not enough to rule it out: "
            f"the network itself gains {s(v.days_gained(name), 2)} days on average, {sales_text(v, name)}")


def _day_price(v: Data, name: str) -> tuple[dict | None, dict | None]:
    days, profit = v.days_gained(name), v.gap("profit", name, "A2")
    f = choice.day_price(v.gap("cost", name, "A2")["median"], profit["median"], days)
    return f, f and aggregate.spread({y: x / days for y, x in profit["paths"].items()})


def _covers(v: Data, name: str) -> str:
    """Path by path: does the gross profit gap of the path cover its cost gap (the return and the price of a day are divided by the same days)."""
    x = v.gap("net", name, "A2")["paths"].values()
    n = sum(y <= 0 for y in x)
    extra = " (with the sales effect at its upper bound)" if n and upper_bound(v, name) else ""
    if n in (0, len(x)):
        return f"Its return {'does not cover its price on any path' if n == 0 else 'covers its price on every path'}{extra}"
    return f"Its return covers its price on {s(n)} of {s(len(x))} paths{extra}: the sign changes from path to path, no verdict"


def paths(v: Data) -> None:
    heading("PATHS")
    say(f"TRY million a year. In cost a path is traffic and unloading, in sales the demand seed. The condition of the gaps to A0: {CONDITION}")
    subheading("Cost")
    table(["network", *(f"path {y}" for y in v.paths)], [[name_(name), *(m2(v.cost[name][y]) for y in v.paths)] for name in LADDER])
    subheading("Net gap, against A2")
    table(["network", *(f"path {y}" for y in v.paths)], [[name_(name), *(im2(x) for x in v.gap("net", name, "A2")["paths"].values())] for name in LADDER if name != "A2"])


def years(v: Data) -> None:
    heading("YEARS")
    d = v.k["window"]["years"]
    say(f"the headline window is {s(len(d))} slices, each 52 weeks: " + "; ".join(f"year {i} {a} … {b}" for i, (a, b) in enumerate(d, 1)) + f". TRY million a year, median of the paths. The condition of the gaps to A0: {CONDITION}")
    if len(d) < 2:
        say("a single slice: the years are not compared")
        return
    rows, verdicts, by_path = [], [], {}
    for name in LADDER:
        tl, profit = _year(v, name)
        t0, _ = _year(v, "A0")
        t2, k2 = _year(v, "A2")
        path_gap = [{y: tl[i][y] - t2[i][y] - (profit[i][y] - k2[i][y]) for y in profit[i]} for i in range(len(d))]
        gap = [statistics.median(x.values()) for x in path_gap]
        if name != "A2":
            by_path[name] = path_gap
        verdicts.append((name, gap))
        rows.append([name_(name), *(m2(statistics.median(x.values())) for x in tl), *("" if name == "A0" else im2(statistics.median(tl[i][y] - t0[i][y] for y in tl[i])) for i in range(len(d))),
                     *("" if v.same_days(name) else upper_(v, name, im2(statistics.median(x.values()))) for x in profit), *("" if name == "A2" else im2(x) for x in gap)])
    label = [f"year {i}" for i in range(1, len(d) + 1)]
    table(["network", *(f"cost {x}" for x in label), *(f"against A0 {x}" for x in label), *(f"gross profit gap {x}" for x in label), *(f"net, against A2 {x}" for x in label)], rows)
    turning = [name_(name) for name, f in verdicts if name != "A2" and min(f) < 0 < max(f)]
    say("how the gross profit gap spreads over the paths year by year is in the section SALES")
    say(f"networks whose median net gap changes sign from year to year: {'; '.join(turning) or 'none'}")
    if x := [f"{e} {s(n)} networks" for i, e in enumerate(label) if (n := sum(mixed(aggregate.spread(f[i])) for f in by_path.values()))]:
        say(f"this does not mean stability: the number of networks whose net gap changes sign from path to path within one year is {', '.join(x)} (of {s(len(by_path))} networks)")
    subheading("The return of a day, year by year")
    for name in (*(x for x in WITH_FACILITY if v.days_gained(x) >= sb.DAY_THRESHOLD), "one_day"):
        profit = [aggregate.spread(x) for x in _year(v, name)[1]]
        days = _year_days(v, name)
        say(f"{name_(name)}: " + "; ".join(f"year {i} {s(g, 2)} days, TRY {im(k['median'])} million, {im(k['median'] / g)} per day ({'upper bound; ' if upper_bound(v, name) else ''}median; over the paths {im(k['lowest'] / g)} … {im(k['highest'] / g)}, {signs(k)}){_year_price(v, name, i - 1)}"
                                           for i, (g, k) in enumerate(zip(days, profit), 1)))


def _year(v: Data, name: str) -> tuple[list[dict], list[dict]]:
    """Per slice path -> cost (arms only; for an arm corrected by units with the window's correction) and path -> gross profit gap."""
    tl = [{y: z + v.cost[name][y] - v.summary[name][y]["annual_cost_try"] for y, z in _by_path(x).items()} for x in v.k["arms"][name]["cost"]["years"]] if name in ARMS else []
    return tl, [_by_path(x["paths"]) for x in v.k["sales"][name]["year_gross_profit_gap"]]


def _year_days(v: Data, name: str) -> list[float]:
    """The replenishment days gained per slice; the networks with one DC have the same days."""
    return [x["days"] for x in v.k["day_value"][name]["years"]] if name in BOUNDS else [x["days_gained"] for x in v.k["comparison"][name]["years"]]


def _year_price(v: Data, name: str, i: int) -> str:
    f = None if name in BOUNDS else v.k["comparison"][name]["years"][i]["day_price"]
    return f", the price of a day {m(f['price'])}" if f else ""


def weeks(v: Data) -> None:
    heading("WEEKS")

    def tl(name: str) -> dict[str, float]:
        h = v.k["arms"][name]["cost"]["weekly"]
        return {w: sum(x) for w, *x in zip(h["week"], h["last_leg_try"], h["linehaul_try"], h["handling_try"])}
    a0, a2 = tl("A0"), tl("A2")
    f = {w: a2[w] / a0[w] - 1 for w in a0}
    say(f"path 0, {s(len(a0))} weeks, only the costs that change (no fixed cost and opening share). A2 is cheaper than A0 in {s(sum(x < 0 for x in f.values()))} of the weeks; "
        f"weekly gap median {signed_pct(statistics.median(f.values()))}, best {signed_pct(min(f.values()))}, worst {signed_pct(max(f.values()))} {CONDITION}")
    say(f"today's weekly bill is TRY {s(statistics.median(a0.values()) / 1e3)} thousand in the median, {s(max(a0.values()) / 1e3)} thousand in the dearest week; in A2 {s(statistics.median(a2.values()) / 1e3)} and {s(max(a2.values()) / 1e3)} thousand")
    over = {name: [t for t in _second(v, name) if t["over_capacity_weeks"]] for name in WITH_FACILITY}
    for name, t in over.items():
        for x in t:
            say(f"capacity, {name_(name)}: exceeded in {s(x['over_capacity_weeks'])} of {s(len(a0))} weeks; the fullest week {s(x['max_week_pallets'])} pallets, the capacity {s(x['capacity_pallets_per_week'])}")
    say(f"networks that exceed their capacity in no week: {'; '.join(name_(name) for name, t in over.items() if not t) or 'none'}. A network that exceeds it was not dropped, nor was the extra cost of such a week counted")


def weak_baseline(v: Data) -> None:
    heading("THE WEAK BASELINE")
    say(f"the same facilities under today's rule (every facility with its own truck up to {s(ls.PART_LOAD_THRESHOLD_KM)} km). The cost is the median of {s(len(v.paths))} paths; TRY million a year, plus is dearer")
    rows = []
    for name in WEAK:
        f0, f2 = v.gap("cost", name, "A0"), v.gap("cost", name, "A2")
        n0, n2 = v.gap("net", name, "A0"), v.gap("net", name, "A2")
        rows.append([name_(name), m2(v.cost_of(name)), im2(f0["median"]), im2(f2["median"]), s(v.summary[name][0]["repl_days"], 2), signed(-v.days_gained(name, "A0"), 2), _long(v, name),
                     profit_cell(v, name), "all" if v.complete(name) else "path 0 only", im2(n0["median"]), verdict_text(v, name, "A0"), im2(n2["median"]), verdict_text(v, name, "A2")])
    table(["network", "cost", "against A0", "against A2", "replenishment days", "gap in days (plus is longer)", "goods arriving later than 3 days", "gross profit gap", "sales paths", "net, against A0", "verdict", "net, against A2", "verdict (A2)"], rows)
    scale_note(v, WEAK)
    cheap = [name for name in WEAK if v.gap("cost", name, "A0")["median"] < 0]
    if not cheap:
        say("under today's rule no facility has a cost below A0's in the median")
    if x := [f"{name_(name)} ({signs(f)})" for name in WEAK if name not in cheap for f in (v.gap("cost", name, "A0"),) if f["minus"]]:
        say(f"dearer in the median but with a sign that changes from path to path: {'; '.join(x)}")
    for name in cheap:
        _looks_cheap(v, name)


def _looks_cheap(v: Data, name: str) -> None:
    """A facility whose cost comes out below A0 under today's rule: on how many paths, where against the threshold of a tie, what against A2.
    It is a "trap" only if it is dearer than A2 on every path."""
    f0, f2, n, days = v.gap("cost", name, "A0"), v.gap("cost", name, "A2"), len(v.paths), -v.days_gained(name, "A0")
    threshold = sb.TIE_SHARE * v.a2
    how = f"looks cheaper on all {n} paths" if f0["minus"] == n else f"looks cheaper on {f0['minus']} of {n} paths, the sign changes from path to path"
    below = f"; the gap is below the threshold of a tie, TRY {m(threshold)} million" if abs(f0["median"]) < threshold else ""
    a2 = "dearer on every path" if f2["minus"] == 0 and f2["lowest"] > 0 else "cheaper on every path" if f2["highest"] < 0 else "the sign changes from path to path"
    say(f"{'the trap' if a2 == 'dearer on every path' else 'looks cheaper under today’s rule'}: {name_(name)}. Its cost {how} against today's network (median TRY {im(f0['median'])} million{below}); "
        f"against the single DC with a corrected rule (A2) TRY {im(f2['median'])} million, {a2} {CONDITION}. "
        + (f"The mean replenishment day gets {s(days, 2)} days longer, " if days >= sb.DAY_THRESHOLD else f"The mean replenishment day changes by {signed(days, 2)}; ") + sales_text(v, name)
        + (". This plus in a network that slows down does not count as a gain: it is a single path and the swing of a single path is larger than it" if days >= sb.DAY_THRESHOLD and not v.complete(name) and (z := single_path_deviation(v)) and 0 < statistics.median(v.profit[name].values()) < z[0] else ""))
    part_load, truck = _longer(v, name)
    if part_load:
        say(f"  cities that go from truck to part load and take longer: {_day_list(part_load)}. Today they are within {s(ls.PART_LOAD_THRESHOLD_KM)} km of Gebze and go by truck; they are further than {s(ls.PART_LOAD_THRESHOLD_KM)} km from the new facility")
        share = [x["a2_part_load_pallet_share"] for x in v.k["details"]["city"] if x["city"] in part_load]
        say(f"  no facility is needed to give the goods to part load: the rule by load (A2), without a facility and without longer days, gives part load {'all of the goods' if min(share) > 1 - 1e-9 else f'at least {pct(min(share), 0)} of the goods'} in each of these cities (by pallets)")
    if truck:
        say(f"  cities that still go by truck and take longer: {_day_list(truck)}")
    _city_share(v, name, list(part_load))


def _by_city(v: Data, name: str, path: int) -> tuple[pd.DataFrame, float]:
    """The annual gap to A0 of a network under today's rule: (city tied to the second facility -> `a0`, `network` last leg, `shared`,
    `pallets`; the last-leg gap of the ones that stay with Gebze). `shared`: the share of linehaul and handling, split over the pallets that
    pass through the facility."""
    a, b, z = v.stores("A0", path), v.stores(name, path), v.summary[name][path]
    t = pd.DataFrame({"city": b.city, "a0": a.last_leg_try * year_factor(v), "network": b.last_leg_try * year_factor(v), "pallets": b.pallets})
    tied = b.facility_id != "GEBZE"
    x = t[tied].groupby("city")[["a0", "network", "pallets"]].sum()
    x = x[x.pallets > 0]
    x["shared"] = (z["annual_linehaul_try"] + z["annual_handling_try"]) * x.pallets / x.pallets.sum()
    x["gap"] = x.network - x.a0 + x.shared
    return x.sort_index(), float((t.network - t.a0)[~tied].sum())


def _city_share(v: Data, name: str, moved: Sequence[str]) -> None:
    """How the gap spreads over the cities (path 0) and the share of the cities that go from truck to part load (every path)."""
    x, rest = _by_city(v, name, 0)
    if x.empty:
        return
    z = v.summary[name][0]
    facility = z["annual_fixed_try"] + z["annual_opening_try"]
    day = {c: _day_range(v, k, x.index) for c, k in (("a0", "A0"), ("network", name))}
    say(f"  which city the gap to A0 comes from: path 0 (the published data), TRY million a year, minus: the network is cheaper. Linehaul and handling were split over the pallets that pass through the facility {CONDITION}")
    rows = [[city, day["a0"][city], day["network"][city], m2(y.a0), m2(y.network), im2(y.network - y.a0), im2(y.shared), im2(y.gap)] for city, y in x.iterrows()]
    rows += [["cities that stay with Gebze", "", "", "", "", im2(rest), "", im2(rest)], ["fixed cost and opening share of the facility", "", "", "", "", "", "", im2(facility)],
             ["total: the network's gap to A0", "", "", "", "", im2((x.network - x.a0).sum() + rest), im2(x.shared.sum()), im2(x.gap.sum() + rest + facility)]]
    table(["city", "days, A0", "days, network", "last leg, A0", "last leg, network", "last-leg gap", "share of linehaul + handling", "net gap"], rows)
    if not (moved := [y for y in moved if y in x.index]):
        return
    artic, last, shared, net_, others, without, least = ls.VEHICLE_PALLETS["artic"], {}, {}, {}, {}, {}, {}
    for path in v.paths:
        t, z = _by_city(v, name, path)[0], v.summary[name][path]
        g, f = t.loc[moved], v.cost[name][path] - v.cost["A0"][path]
        last[path], shared[path], net_[path], without[path] = (g.network - g.a0).sum(), g.shared.sum(), g.gap.sum(), f - g.gap.sum()
        others[path] = t.gap.sum() - g.gap.sum()
        # the most the linehaul could fall: if the goods that remain filled every artic
        trips = min(z["linehaul_trips"], math.ceil((t.pallets.sum() - g.pallets.sum()) / artic))
        least[path] = f - last[path] - z["annual_linehaul_try"] * (1 - trips / z["linehaul_trips"]) - z["annual_handling_try"] * g.pallets.sum() / t.pallets.sum()
    last, shared, net_, others, without, least = map(aggregate.spread, (last, shared, net_, others, without, least))

    def span(d: Mapping) -> str:
        return f"{im2(d['median'])} (over the paths {im2(d['lowest'])} … {im2(d['highest'])})"
    say(f"  {listed(moved)}, which go from truck to part load, median of {s(len(v.paths))} paths, TRY million: last leg {span(last)}, share of linehaul and handling {im2(shared['median'])}, net {span(net_)}; " + (f"net of the other {s(len(x) - len(moved))} cities tied {im2(others['median'])}, " if len(x) > len(moved) else "") + f"the cost of the facility {im2(facility)}; the whole gap of the network {span(v.gap('cost', name, 'A0'))} {CONDITION}")
    word = ("the network would be dearer than today's on every path" if without["lowest"] > 0 and least["lowest"] > 0 else "the network would still be cheaper than today's on every path" if without["highest"] < 0
            else "this calculation cannot say whether the network would be cheaper or dearer than today's")
    say(f"  if {listed(moved)} went from Gebze by truck as today, {word}: against A0, with the share split by pallets, TRY {span(without)} million; even if the goods that remain filled the linehaul artics, at least {im2(least['lowest'])} million. This is a calculation, it was not run {CONDITION}")


def _day_range(v: Data, name: str, cities: Iterable[str]) -> dict[str, str]:
    """City -> the target days of its stores with goods (the lowest and the highest if there are several)."""
    b = v.stores(name, 0)
    g = b[b.pallets > 0].groupby("city").target_days
    return {x: s(a) if a == c else f"{s(a)}–{s(c)}" for x in cities for a, c in ((g.min()[x], g.max()[x]),)}


def _day_list(x: Mapping[str, tuple[int, int]]) -> str:
    return "; ".join(f"{name} from {s(a)} day{'s' * (a > 1)} to {s(b)}" for name, (a, b) in x.items())


def _long(v: Data, name: str) -> str:
    """The share of the goods (units) with a target of 4 days or more: the ones that go by part load after a cross-dock."""
    return pct(max(0.0, 1 - sum(v.summary[name][0][f"day{g}_share"] for g in (1, 2, 3))))


def _longer(v: Data, name: str) -> tuple[dict, dict]:
    """The cities that go by truck from Gebze today and arrive later from the second facility in this network (by the alphabet): the ones that
    move to part load, the ones that stay on a truck. City -> (today's days, the network's days)."""
    today, x = ({m: (t, g, p) for m, t, g, p in zip(*(d["stores"][k] for k in ("store_id", "facility_id", "days", "part_load")))}
                for d in (next(y for y in v.k["demo"] if y["arm"] == k) for k in ("A0", name)))
    out = {True: {}, False: {}}
    for store, (facility, days, part_load) in x.items():
        _, g0, p0 = today[store]
        if facility != "GEBZE" and days > g0 and p0 is False:
            out[part_load][v.h["store"][store]] = (g0, days)
    return tuple({y: z[y] for y in sorted(z)} for z in (out[True], out[False]))


def several(v: Data) -> None:
    heading("SEVERAL FACILITIES")
    scale_note(v, MULTI)
    say("more than one second facility, the rule by load, the fast assignment; Ankara is a DC with stock. A control, not a candidate. The sales effect of the Ankara and Adana DCs is an upper bound")
    table(["network", "cost", "against A0", "against A2", "days gained (A2)", "gross profit gap", "sales paths", "net, against A2", "verdict (A2)"],
          [[name_(name), m2(v.cost_of(name)), im2(v.gap("cost", name, "A0")["median"]), im2(v.gap("cost", name, "A2")["median"]), s(v.days_gained(name), 2), profit_cell(v, name),
            "all" if v.complete(name) else "path 0 only", im2(v.gap("net", name, "A2")["median"]), verdict_text(v, name, "A2")] for name in MULTI])
    say(f"the condition of the gaps to A0: {CONDITION}")
    gain = {name: v.days_gained(name) for name in (*WITH_FACILITY, *MULTI)}
    fast = [name for name, x in gain.items() if x >= max(gain.values()) - 1e-9]
    say(f"the fastest of the measured networks{'' if len(fast) == 1 else ', with the same days'}: " + "; ".join(f"{name_(name)}, TRY {im(v.gap('cost', name, 'A2')['median'])} million against A2" for name in fast)
        + f". Mean replenishment days {s(v.repl_days(fast[0]), 2)}, {s(gain[fast[0]], 2)} days shorter than A2")


def hindsight(v: Data) -> None:
    heading("HINDSIGHT")
    f = v.gap("cost", "hindsight", "A2")
    say("for every trip the way with the lower measured cost is chosen; since it sees the outcome it cannot be used. It gives the most money the rule can miss with the same trips and in the choice between truck and part load only (with the share of the hire premium). Changing the trips, giving a truck several cities for example, is not here; it is in MONDAYS")
    say(f"TRY {m(v.cost_of('hindsight'))} million a year; {im(f['median'])} million against A2 (over the paths {im(f['lowest'])} … {im(f['highest'])}), {pct(abs(f['median']) / v.cost_of('A2'))} of A2's cost. "
        f"{im(v.gap('cost', 'hindsight', 'A0')['median'])} million against A0 {CONDITION}")


def lateness(v: Data) -> None:
    heading("LATENESS")
    n = s(v.days // 7)
    subheading("The own trucks")
    say(f"total of {n} weeks, median of the paths. A delivery that goes by truck and misses the store's window or its day counts as late. The hour of part load is not known, nor whether it is late")
    table(["network", "deliveries", "by truck", "late trucks", "share of truck deliveries", "late by the Route Optimisation series' definition"],
          [[name_(name), s(v.summary[name][0]["deliveries"]), s(k), s(g), pct(g / k), s(v.median(name, "late_routed"))] for name in ("A0", "A1", "A2") for k, g in ((v.median(name, "truck_deliveries"), v.median(name, "late")),)])
    say("in a plan that gives part load the goods Lumoda sends by truck, the Route Optimisation series counted that delivery as late, because its hour is not known. By that definition all goods that move to part load look late; so that series never tried this option")
    (g1, k1), (g2, k2) = ((v.median(name, "late"), v.median(name, "truck_deliveries")) for name in ("A1", "A2"))
    say(f"A2's late trucks are {'more than' if g2 > g1 else 'fewer than' if g2 < g1 else 'no different from'} A1's: {s(g2)} and {s(g1)}; of the truck deliveries {pct(g2 / k2)} and {pct(g1 / k1)}" + (". A2 is cheaper, but in this respect A1 is better" if g2 > g1 and v.cost_of("A2") < v.cost_of("A1") else ""))
    subheading("If part load is one day late, unannounced")
    p, late = v.k["part_load"], v.chosen["late_stores"]
    saving, loss, left = (aggregate.spread(_by_path(p[k]["paths"])) for k in ("saving", "late_gross_profit", "saving_when_late"))
    cal_weeks = ((date.fromisoformat(v.k["calibration"]["window"][1]) - date.fromisoformat(v.k["calibration"]["window"][0])).days + 1) // 7
    share = {name: (sum(x.get(g, 0) for g in late), sum(x.values())) for name, x in (("cal", v.h["cal"]["new_deliveries"]), ("headline", v.h["headline"]["new_deliveries"]))}
    say(f"late stores: the {s(len(late))} stores that saw more than half of their deliveries move from Lumoda's truck to part load in the calibration year. {pct(_ratio(*share['headline']))} of the newly moved deliveries go to them "
        f"(in the {n} weeks of the headline window {s(share['headline'][0])} of {s(share['headline'][1])} deliveries; in the {s(cal_weeks)} weeks of the calibration {pct(_ratio(*share['cal']))}, {s(share['cal'][0])} of {s(share['cal'][1])}); the rest are in stores that are never late")
    say("all the goods of these stores, the part that goes by truck too, arrive one day late every time, unannounced. The opening stock of a new store and the goods that go from the DC to the outlet stay on time")
    say(f"the rule by load (A2) saves TRY {m(saving['median'])} million a year {CONDITION}" if saving["lowest"] > 0 else f"the cost of the rule by load (A2) against A0 is TRY {im(-saving['median'])} million, {'dearer on every path' if saving['highest'] < 0 else 'the sign changes from path to path'} {CONDITION}")
    say(f"if these stores are always reached one day late: {sales_text(v, 'late_stores', loss)}; against A0 TRY {m(left['median'])} million is left (over the paths {m(left['lowest'])} … {m(left['highest'])}): "
        + _left(saving, loss, left) + " [if the tariff stays as it is]")
    if loss["plus"]:
        say(f"on {s(loss['plus'])} of {s(len(loss['paths']))} paths lateness seems to raise gross profit; on those paths what is left comes out larger than the saving without lateness ({m(saving['median'])}). It is not read as lateness bringing profit: the sign turns from path to path, and the {m(left['median'])} above is not written alone{'; the three measurements stand side by side in SAME GOODS' if v.same else ''}")
    say(f"if every store is reached one day late, unannounced: {sales_text(v, 'all_late')}. This run is the lateness not of part load but of all transport")


def _left(saving: Mapping, loss: Mapping, left: Mapping) -> str:
    """What happens to the saving after the lateness, looking at all the paths."""
    if saving["lowest"] <= 0:
        return "before the lateness there was no saving on every path either"
    if left["highest"] <= 0:
        return "the saving ends"
    if left["lowest"] <= 0:
        return "the saving ends on some paths, the sign changes from path to path"
    return "it gets smaller on every path, on none does it end" if loss["highest"] < 0 else "it does not end on any path; the effect of the lateness on sales changes sign from path to path" if loss["lowest"] < 0 else "lateness does not make the saving smaller"


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def tariff(v: Data) -> None:
    heading("TARIFF")
    t = v.k["sensitivity"]["tariff"]
    factor = list(t)
    say("the whole part-load tariff is multiplied, the old and the new part-load goods together; path 0, TRY million a year, no sales. The rule by load decides again at every tariff: as part load gets dearer it takes the goods back onto a truck")
    table(["network", *(f"× {_factor(c)}" for c in factor)], [[name_(name), *(m2(t[c][name]["annual_try"]) for c in factor)] for name in LADDER])
    table(["spending", *(f"× {_factor(c)}" for c in factor)], [[f"{name_(name)}, {word}", *(m2(t[c][name][field]) for c in factor)] for name in ("A0", "A2") for word, field in (("truck", "truck_try"), ("part load", "part_load_try"))])
    for name in ("A1", "A2"):
        f = {c: t[c][name]["annual_try"] - t[c]["A0"]["annual_try"] for c in factor}
        ended = [c for c in factor if f[c] >= 0]
        say(f"{name_(name)}, against A0 at the same tariff: " + ", ".join(f"× {_factor(c)} {im(x)}" for c, x in f.items()) + " (TRY million) [if part load arrives on the promised day]; "
            + (f"at × {_factor(ended[0])} the saving has ended" if ended else f"at the highest tariff measured (× {_factor(factor[-1])}) still cheaper than A0"))
        last, low = factor[-1], max(factor, key=lambda c: f[c])
        if not ended and low != last and t[last][name]["truck_try"] > t[last]["A0"]["truck_try"]:
            say(f"  this is not the same saving: up to × {_factor(low)} it comes down to TRY {m(-f[low])} million, then it grows again. At × {_factor(last)} {name} spends TRY {m(t[last][name]['truck_try'])} million on trucks, A0 {m(t[last]['A0']['truck_try'])}: "
                f"the saving no longer comes from giving goods to part load but from taking onto a truck the goods A0 gives to part load because of the distance. It is not read as \"giving goods to part load pays even if part load gets {_factor(last)} times dearer\"")
    order = {c: min(CANDIDATES, key=lambda name: t[c][name]["annual_try"]) for c in factor}
    say("the candidate with the lowest cost is " + (f"{name_(order[factor[0]])} at every tariff" if len(set(order.values())) == 1 else "different by tariff: " + ", ".join(f"× {_factor(c)} {name_(name)}" for c, name in order.items())) + " (cost only, without counting sales)")
    for c, name in order.items():
        if name != "A2":
            f, over = t[c][name]["annual_try"] - t[c]["A2"]["annual_try"], sum(z["over_capacity_weeks"] for z in _second(v, name))
            say(f"at × {_factor(c)} {name_(name)} is TRY {im(f)} million against A2; {_close_word(f, t[c]['A2']['annual_try'])}" + (f". With today's goods it exceeds its capacity in {s(over)} of {s(v.days // 7)} weeks, the cost of that was not counted" if over else ""))
    subheading("The tariff at which the saving ends, with the plan fixed")
    p, year = v.k["part_load"], year_factor(v)
    say("here A2 does not decide again: its plan stays as built with today's tariff, only the price changes. So the saving ends somewhere; in the table above the rule corrects itself")
    b = p["break_even"]
    say(f"if only the tariff of the goods newly moved to part load (TRY {m(p['new_part_load_try'])} million) rises, the tariff at which the saving ends: {_ends(b['tariff_factor'], True)} [if part load arrives on the promised day]; {_when_late(v, 'tariff_factor')}")
    gap = (v.median("A2", "period_part_load_try") - v.median("A0", "period_part_load_try")) * year
    if gap > 0:
        say(f"if the tariff of all part load rises (A0's part load gets dearer too; A2 pays TRY {m(gap)} million more part load a year), the tariff at which the saving ends: {_ends(1 + p['saving']['median'] / gap, True)} [if part load arrives on the promised day]")


def _close_word(gap: float, base: float) -> str:
    """Where a cost gap measured on a single path stands against the threshold of a tie."""
    return f"the gap is {'less' if abs(gap) < sb.TIE_SHARE * base else 'more'} than {_whole_pct(sb.TIE_SHARE)}{', it counts as a tie' if abs(gap) < sb.TIE_SHARE * base else ''} (path 0, without sales)"


def _whole_pct(x: float) -> str:
    return f"{s(100 * x)}%"


def when_late(v: Data, profit: Mapping[int, float]) -> tuple[dict, dict]:
    """From the gross profit gap of the late stores path by path: what is left of A2's saving and its break-evens (the formulas of
    `aggregate.part_load_saving`). Works with whichever sales measurement it is given."""
    p = v.k["part_load"]
    left = aggregate.spread({y: v.summary["A0"][y]["annual_cost_try"] - v.summary["A2"][y]["annual_cost_try"] + x for y, x in profit.items()})
    return left, choice.break_even(left["median"], p["new_part_load_try"], p["truck_before_try"], p["truck_after_try"])


def _break_even_text(b: Mapping, name: str) -> str:
    return _ends(b[name] if name != "truck_share" or (b["freed_share"] or 0) > 0 else None, name == "tariff_factor")


def _stable(late: Mapping, left: Mapping) -> bool:
    """Whether a break-even can be written: lateness is a loss on every path, a saving is left on every path."""
    return late["minus"] == len(late["paths"]) and left["lowest"] > 0


def _late(v: Data) -> dict[str, tuple[dict, dict, dict, bool]]:
    """Measurement -> (gross profit gap of the lateness, what is left of the saving, break-evens, stable or not)."""
    out = {}
    for measured, x in v.measured.items():
        late = aggregate.spread(x.profit["late_stores"])
        left, b = when_late(v, late["paths"])
        out[measured] = late, left, b, _stable(late, left)
    return out


def _writable(v: Data) -> dict[str, dict]:
    """The measurements whose break-even can be written. With the same goods the direction of the bias in the loss from lateness is not known:
    if it is the only stable one, none is written."""
    x = {measured: b for measured, (_, _, b, stable) in _late(v).items() if stable}
    return {} if set(x) == {"same"} else x


def _elsewhere(v: Data, name: str) -> str:
    """Next to an unstable number, what the other measurements give."""
    if v.same is None:
        return ""
    if not (x := _writable(v)):
        return "; no value to write comes out of the three measurements of SAME GOODS either"
    return "; of the measurements that are stable in SAME GOODS " + ", ".join(f"{_break_even_text(b, name)} ({_measurement_name(v, o)})" for o, b in x.items()) + ("; that year's loss may be smaller than later ones', its limits are there" if "cal" in x else "")


def _when_late(v: Data, name: str) -> str:
    """The sentence of the break-even when late (`name`: a field of `choice.break_even`). If the effect of the lateness or the saving left
    changes sign from path to path, the break-even of the median is unstable and is written so."""
    d = aggregate.spread(v.profit["late_stores"])
    left, b = when_late(v, d["paths"])
    n = len(d["paths"])
    word = f"if the late stores are always reached one day late, from the median {_break_even_text(b, name)}"
    if not mixed(d) and not mixed(left):
        return word
    return (f"{word}, UNSTABLE, not written alone: lateness raises profit on {s(d['plus'])} of {s(n)} paths and lowers it on {s(d['minus'])}; "
            + (f"on {s(n - left['plus'])} paths no saving is left" if left["plus"] < n else "a saving is left on every path") + _elsewhere(v, name))


def _ends(x: float | None, factor: bool = False) -> str:
    """How a break-even reads: words in place of a number if there is no saving or it never ends."""
    if x is None or x <= (1 if factor else 0):
        return "no limit, since no saving is left"
    return f"× {s(x, 2)}" if factor else pct(x) if x <= 1 else "the saving does not end even if all of it is paid"


def _factor(c: str) -> str:
    x = float(c)
    return s(x, 0 if x == int(x) else 2 if round(x * 10) != x * 10 else 1)


def volume(v: Data) -> None:
    heading("VOLUME")
    h = v.k["sensitivity"]["volume"]
    times, with_facility = list(h), [name for name in runner.VOLUME_ARMS if len(ARMS[name].facilities) > 1]
    say("units, volume and weight are multiplied, cartons and pallets are counted again; path 0, TRY million a year, the fast assignment only. The fixed cost and the capacity of the facility do not change. The sales effect is known only at today's volume, it is not here")
    table(["network", *(f"× {c}" for c in times), *(f"× {c} against the baseline" for c in times), *(f"× {c} weeks over capacity" for c in times)],
          [[name_(name), *(m2(h[c][name]["annual_try"]) for c in times), *("" if name in ("A0", "A2") else im2(_volume_gap(h, c, name)) for c in times), *("" if name in ("A0", "A2") else s(h[c][name]["over_capacity_weeks"]) for c in times)]
           for name in runner.VOLUME_ARMS])
    say("the baseline is the single DC with the same rule: A2 for the networks by load, A0 for the ones under today's rule")
    f = [h[c]["A2"]["annual_try"] - h[c]["A0"]["annual_try"] for c in times]
    say("the gap of the rule by load to A0: " + ", ".join(f"× {c} {im(x)} ({signed_pct(x / h[c]['A0']['annual_try'])})" for c, x in zip(times, f)) + f" (TRY million) {CONDITION}")
    for rule, word, base in (("load", "with the rule by load, ", "A2"), ("lumoda", "", "A0")):
        for name in (x for x in with_facility if ARMS[x].rule == rule):
            f = {c: _volume_gap(h, c, name) for c in times}
            tied = [c for c in times if abs(f[c]) < sb.TIE_SHARE * h[c][base]["annual_try"]]
            cheap, x = next((c for c in times if f[c] < 0 and c not in tied), None), list(f.values())
            way = ", it falls with volume" if all(a > b for a, b in zip(x, x[1:])) else ", it rises with volume" if all(a < b for a, b in zip(x, x[1:])) else ""
            say(f"{word}{name_(name)}: the gap to {base} " + ", ".join(f"× {c} {im(z)}" for c, z in f.items()) + f" (TRY million){way}. "
                + (f"The first volume at which it is clearly cheaper than {base} is × {cheap}" if cheap else f"It is not clearly cheaper than {base} at any volume measured")
                + (f"; the first volume that counts as a tie is × {tied[0]} (TRY {im(f[tied[0]])} million, less than {s(100 * sb.TIE_SHARE)}% of {base}'s cost), at that volume the capacity is exceeded in " + (f"{s(n)} of {s(h[tied[0]][name]['weeks'])} weeks" if (n := h[tied[0]][name]["over_capacity_weeks"]) else "no week") if tied else ""))


def _volume_gap(h: Mapping, c: str, name: str) -> float:
    return h[c][name]["annual_try"] - h[c]["A0" if ARMS[name].rule == "lumoda" else "A2"]["annual_try"]


def truck(v: Data) -> None:
    heading("THE TRUCK THAT CANNOT BE CUT")
    p, a = v.k["part_load"], v.k["details"]["truck"]
    before, after, x = p["truck_before_try"], p["truck_after_try"], p["freed"]
    say(f"in A2 the cost of the own trucks falls from TRY {m(before)} million a year to {m(after)} million: {m(before - after)} million is freed. A week has {s(x['trips_week'], 1)} fewer trips and {s(x['vehicle_days_week'], 1)} fewer vehicle days "
        f"({s(x['hired_trips_week'], 1)} of those trips were hired: a hired trip that is given up leaves no cost behind, the part that may be hard to cut is the rest); the most vehicles on the road on one day are {s(a['A2']['most'])} instead of {s(a['A0']['most'])} (trip and vehicle counts are from path 0)")
    b = p["break_even"]
    say(f"first definition, share of the FREED cost: if part of the freed TRY {m(before - after)} million cannot be cut and goes on being paid, the share at which the saving ends: {_ends(b['freed_share'])} {CONDITION}; {_when_late(v, 'freed_share')}")
    say(f"second definition, share of TODAY'S truck cost: if part of today's TRY {m(before)} million had to be paid whether the trucks work or stand still, the share at which the saving ends (A2's remaining truck cost, {m(after)} million, counts inside this fixed share): {_ends(b['truck_share'] if (b['freed_share'] or 0) > 0 else None)} {CONDITION}; {_when_late(v, 'truck_share')}")
    d = v.h["headline"]["unchanged"]
    if d["swinging"]:
        say(f"the cost of the goods whose way did not change swings a little too: in {s(d['swinging'])} of {s(d['deliveries'])} deliveries, in total TRY {signed(-d['cost_try'] / 1e3, 1)} thousand a year (path 0, A2 minus A0). The own vehicles are given to the day's trips in order; "
            "when an earlier trip moves to part load, the vehicle of a later one can be an own one instead of a hired one")
    say("the two percentages are not written in place of each other: one is a share of the cost that falls, the other of the whole truck bill")


def most_cost(v: Data) -> None:
    heading("THE MOST A FACILITY MAY COST")
    say("how much the fixed cost and the opening share of the facility together could be a year at most for the network's net to come down to A2's; TRY million a year. Minus: even if the facility were free the network's net is above A2's. Transport, linehaul and handling stay as measured")
    rows, sentences = [], []
    for name in WITH_FACILITY:
        z, f = v.summary[name][0], v.gap("net", name, "A2")
        cost = z["annual_fixed_try"] + z["annual_opening_try"]
        d = aggregate.spread({y: choice.facility_at_most(cost, x) for y, x in f["paths"].items()})
        rows.append([name_(name), m2(cost), upper_(v, name, im2(d["median"])), f"{im2(d['lowest'])} … {im2(d['highest'])}"])
        sentences.append(f"{name_(name)}: the facility costs TRY {m(cost)} million a year today; {_free(v, name, cost, d)}")
    table(["network", "cost of the facility", "break-even cost", "lowest … highest of the paths"], rows)
    for x in sentences:
        say(x)
    _free_bill(v)
    subheading("How many times over sales would have had to bring it")
    for name in WITH_FACILITY:
        tl, d = v.gap("cost", name, "A2")["median"], v.gap("profit", name, "A2")
        profit = d["median"]
        if v.days_gained(name) < sb.DAY_THRESHOLD:
            say(f"{name_(name)}: {DAY_RULE} it gains no day, it has nothing to expect from sales")
        elif tl <= 0:
            say(f"{name_(name)}: not dearer than A2 even without counting sales")
        elif mixed(d):
            say(f"{name_(name)}: TRY {m(tl)} million of gross profit a year is needed to cover the cost gap; measured {sales_text(v, name)}. The sign changes from path to path: how many times over cannot be said")
        elif profit <= 0:
            say(f"{name_(name)}: the measured gross profit gap is not plus; TRY {m(tl)} million a year would be needed to cover the cost gap")
        else:
            say(f"{name_(name)}: TRY {m(tl)} million of gross profit a year is needed to cover the cost gap; measured {sales_text(v, name)}. Its median is {pct(profit / tl)} of what is needed: to break even the sales effect would have had to be {s(tl / profit, 1)} times the one measured")


def _facility_costs(v: Data, name: str) -> dict[int, float]:
    return {y: z["annual_fixed_try"] + z["annual_opening_try"] for y, z in v.summary[name].items()}


def _free_bill(v: Data) -> None:
    """If the building, the running and the opening of the facility were free, the bill alone: sales are not counted, the tie rule is the
    same."""
    subheading("The bill if the facility were free (without counting sales)")
    threshold, d, h = sb.TIE_SHARE * v.a2, {}, {}
    say(f"the fixed cost and the opening share of the facility are taken as zero; last leg, linehaul and handling remain. Against A2, TRY million a year, plus is dearer. If the gap is less than {m(threshold)} million ({s(100 * sb.TIE_SHARE)}% of A2's cost) or does not have the same sign on every path, a tie")
    for name in WITH_FACILITY:
        cost = _facility_costs(v, name)
        d[name] = aggregate.spread({y: x - cost[y] for y, x in v.gap("cost", name, "A2")["paths"].items()})
        tied, reasons = choice.tie([v.cost[name][y] - cost[y] for y in v.paths], [v.cost["A2"][y] for y in v.paths], v.a2)
        h[name] = f"A TIE ({_reason(reasons)})" if tied else "cheaper than A2" if d[name]["median"] < 0 else "dearer than A2"
    n = len(v.paths)
    table(["network", "cost of the facility", "today against A2", "against A2 if free", "lowest … highest of the paths", f"paths above A2 (of {s(n)})", "verdict"],
          [[name_(name), m2(statistics.median(_facility_costs(v, name).values())), im2(v.gap("cost", name, "A2")["median"]), im2(x["median"]), f"{im2(x['lowest'])} … {im2(x['highest'])}", s(x["plus"]), h[name]] for name, x in d.items()])
    below, tied = [name for name, x in d.items() if x["plus"] < n], [name for name in d if "A TIE" in h[name]]

    def count(kind: str) -> int:
        return sum(kind in x for x in h.values())
    say("SUMMARY: if the fixed cost and the opening of the facility were free, "
        + (f"the bill of {s(len(below))} networks is not above A2's on at least one path: {'; '.join(map(name_, below))}" if below else f"the bill of none of the {s(len(d))} networks comes below A2's on any of the {s(n)} paths")
        + f". Median gap TRY {im2(min(x['median'] for x in d.values()))} … {im2(max(x['median'] for x in d.values()))} million. Dearer than A2: {s(count('dearer'))} networks"
        + (f", cheaper: {s(count('cheaper'))}" if count("cheaper") else "") + (f"; a tie, that is could not be told apart: {s(len(tied))} networks: {'; '.join(map(name_, tied))}" if tied else "") + ". Sales were not counted here, the net is in the table above")


def _free(v: Data, name: str, cost: float, d: Mapping) -> str:
    """The network and A2 if the fixed cost and the opening of the facility were zero: by the report's tie rule. `d`: the paths of
    `facility_at_most`."""
    bound = ", with the sales effect at its upper bound," if upper_bound(v, name) else ""
    span = f"(over the paths {im(-d['highest'])} … {im(-d['lowest'])})"
    if max(abs(d["lowest"]), abs(d["highest"])) < 1:
        return "no goods pass through the second facility; if it were free the network is A2 itself"
    tied, reasons = choice.tie([v.net[name][y] - cost for y in v.paths], [v.net["A2"][y] for y in v.paths], v.a2)
    if tied:
        return f"if it were free{bound} its net is A TIE with A2: median TRY {im(-d['median'])} million {span}; {_reason(reasons)}"
    if d["median"] < 0:
        return f"even if it were free{bound} it is TRY {m(-d['median'])} million dearer than A2 {span}"
    return f"to break even with A2 it would have to cost TRY {upper_(v, name, m(d['median']) + ' million')} a year"


def mondays(v: Data) -> None:
    heading("MONDAYS")
    z, grid = v.k["mondays"], v.k["parameters"]["MONDAY_GRID"]
    cal, head, threshold = z["cal"], z["headline"], z["threshold"]
    say("a check with the methods of the Route Optimisation series: does giving goods to part load pay when a truck can visit several cities too? Mondays only, from Gebze only, no sales")
    say(f"that series' consolidation and combined methods never gave part load the goods within {s(threshold)} km. Here they are given in two ways: the distance limit is brought down ({', '.join(map(s, grid))} km tried, the method's own cheapest taken) "
        "or in K5's finished plan the trips dearer than part load are turned into part load as a whole (K5 + by load). The second is not the best plan built together")
    subheading("Calibration year, period total")
    d = {name: x["paths"]["0"]["period_try"] for name, x in cal.items()}
    n = cal[f"A0_{threshold}"]["mondays"]
    say(f"the total of {s(n)} Mondays, not brought to a year, path 0, TRY million. Only this table is compared with the TRY the Route Optimisation series writes: its headline had 105 Mondays, here {s(head['A0']['mondays'])}. The condition of the gaps to Lumoda: {CONDITION}")
    lines = [("A0", threshold), ("A2", threshold), *((arm, km) for arm in ("K3", "K5", "K5_load") for km in sorted({threshold, z["limit"][arm]}, reverse=True))]
    table(["method", "limit km", "period total", "against Lumoda", "against Lumoda %", "against by load, one city", "late trucks", "truck deliveries", "late by the Route definition"],
          [[_METHOD[arm], "" if arm in ("A0", "A2") else s(km) + (" (chosen)" if km == z["limit"][arm] else ""), m2(x := d[f"{arm}_{km}"]), "" if arm == "A0" else im2(x - d[f"A0_{threshold}"]), "" if arm == "A0" else signed_pct(x / d[f"A0_{threshold}"] - 1),
            "" if arm == "A2" else im2(x - d[f"A2_{threshold}"]), *(s(cal[f"{arm}_{km}"]["paths"]["0"][a]) for a in ("late", "truck_deliveries", "late_routed"))] for arm, km in lines])
    table(["choice of the limit, km", *map(s, grid)], [[_METHOD[arm], *(m2(z["limit_try"][arm][str(km)]) for km in grid)] for arm in ("K3", "K5", "K5_load")])
    old, new, load = d[f"K5_{threshold}"], d[f"K5_{z['limit']['K5']}"], d[f"K5_load_{z['limit']['K5_load']}"]
    cheap = min(new, load)
    say(f"that series' combined method (K5, {s(threshold)} km) is TRY {m(old)} million this year. When the same method is given the part-load option, {m(new)} (limit {s(z['limit']['K5'])} km) and {m(load)} (by load) million: "
        + (f"the best is TRY {m(old - cheap)} million ({pct((old - cheap) / old)}) cheaper {CONDITION}. The answer to the question at the top: " + ("being able to give goods to part load pays when a truck visits several cities too" if old - cheap >= sb.TIE_SHARE * old else "the gap is below the threshold of a tie, it cannot be said to pay") if cheap < old else "neither is cheaper")
        + ". A measurement from a single path (path 0), with the limit chosen on the Mondays of the same year")
    say(f"that series' sentence as first published: \"{ROUTE_SENTENCE}\". " + (f"This option had not been tried in that series; the gap found is more than {s(100 * sb.TIE_SHARE)}%, the sentence is at odds with this measurement" if old - cheap >= sb.TIE_SHARE * old
                                                                                 else f"The gap found is less than {s(100 * sb.TIE_SHARE)}%, the sentence is not at odds with this measurement"))
    k = cal[f"K5_{z['limit']['K5']}"]["stuck"]
    if k["deliveries"]:
        say(f"K5 cannot take back onto a truck the goods beyond the limit that do not fit in one vehicle: at {s(z['limit']['K5'])} km {s(k['deliveries'])} deliveries ({s(k['pallets'])} pallets), {s(k['truck_cheaper'])} of them would have been cheaper by truck; missed in total TRY {m(k['missed_try'])} million. Small limits look dearer by that much")
    subheading("Headline window, annual")
    y = {name: {int(p): q for p, q in x["paths"].items()} for name, x in head.items()}
    say(f"{s(head['A0']['mondays'])} Mondays, limits from the calibration, median of {s(len(v.paths))} paths; TRY million a year. The late counts are the period's. The condition of the gaps to Lumoda: {CONDITION}"
        + ("" if z["limit"]["K5"] == threshold else f". K5 at {s(threshold)} km was not measured in this window"))

    def f(a: str, b: str) -> dict:
        return aggregate.spread({p: y[a][p]["annual_try"] - y[b][p]["annual_try"] for p in y[a]})

    def med(name: str, field: str) -> float:
        return statistics.median(q[field] for q in y[name].values())
    table(["method", "limit km", "cost", "against Lumoda", "against by load, one city", "lowest … highest of the paths", "late trucks", "truck deliveries", "late by the Route definition"],
          [[_METHOD[name], "" if name in ("A0", "A2") else s(head[name]["limit"]), m2(med(name, "annual_try")), "" if name == "A0" else im2(f(name, "A0")["median"]),
            *(("", "") if name == "A2" else (im2((g := f(name, "A2"))["median"]), f"{im2(g['lowest'])} … {im2(g['highest'])}")), *(s(med(name, a)) for a in ("late", "truck_deliveries", "late_routed"))] for name in head])
    base = med("A2", "annual_try")
    for name in ("K3", "K5", "K5_load"):
        tied, reasons = choice.tie([y[name][p]["annual_try"] for p in v.paths], [y["A2"][p]["annual_try"] for p in v.paths], base)
        x = f(name, "A2")["median"]
        say(f"{_METHOD[name]} ({s(head[name]['limit'])} km), against the rule by load with every truck going to one city (A2): " + (f"A TIE ({_reason(reasons)})" if tied else f"{'cheaper' if x < 0 else 'dearer'}, TRY {im(x)} million ({signed_pct(x / base)})")
            + f". The tie rule here is {s(100 * sb.TIE_SHARE)}% of A2's Monday cost and the sign of {s(len(v.paths))} paths")
    a0, a2 = (cal[f"{name}_{threshold}"]["paths"]["0"] for name in ("A0", "A2"))
    say(f"the two late counts say different things. In the calibration year A0 had {s(a0['late'])} late trucks, A2 {s(a2['late'])}. By the Route Optimisation series' definition the same plan gives {s(a2['late_routed'])} lates: every delivery that moves to part load counts as late, since its hour is not known. "
        "That series' condition was not to raise the number of lates; by this definition the part-load option was closed from the start, not because it was found dear")


def scene(v: Data) -> None:
    heading("SCENE")
    x = story.scene(v.k["details"]["city"], v.h["headline"])
    say("the rule was written without looking at the results: of the cities for which more than half of the trips move from truck to part load in A2, the one whose annual truck cost is nearest to their median, on a tie the first in the alphabet. Path 0")
    if x is None:
        say("THE RULE GIVES NO CITY: in no city do most of the trips move to part load. The rule was not loosened")
        return
    say(f"{s(len(x['candidates']))} candidate cities: {', '.join(x['candidates'])}; the median of their annual truck costs TRY {s(x['median_try'] / 1e3)} thousand")
    say(f"the city: {x['city']}; {s(x['stores'])} stores, {s(x['store_km'])} km by road from Gebze, {s(x['trips'])} trips a year, {s(x['annual_pallets'])} pallets; {pct(x['moved_trip_share'])} of the trips move to part load in A2")
    say(f"the median trip ({x['date']}; the one in the middle when the trips are put in order of pallets, then of cost): {s(x['pallets'])} pallets, {x['vehicle_type']}, {pct(x['fill'])} of the pallet places full, {s(x['stops'])} stores, {s(x['km'])} km there and back, "
        f"{s(x['duration_min'] / 60, 1)} hours from departure to return{', a hired vehicle' if x['is_hired'] else ''}")
    cheap = "part load" if x["part_load_try"] < x["truck_try"] else "the truck"
    say(f"the cost of that trip: by truck TRY {s(x['truck_try'])} ({s(x['truck_try'] / x['pallets'])} per pallet), the same goods by part load TRY {s(x['part_load_try'])} ({s(x['part_load_try'] / x['pallets'])} per pallet). The cheaper is {cheap}: TRY {s(abs(x['truck_try'] - x['part_load_try']))} apart, "
        f"the truck is {s(x['truck_try'] / x['part_load_try'], 1)} times part load")
    say(f"the city's annual bill: today (A0) TRY {s(x['a0_try'] / 1e3)} thousand, by load (A2) {s(x['a2_try'] / 1e3)} thousand, gap {signed_pct(x['a2_try'] / x['a0_try'] - 1)} {CONDITION}")
    say(f"the median trip is not the city's mean trip: the city's trucks are {pct(x['pallet_fill'])} full on average (by pallet places), the mean trip TRY {s(x['all_truck_try'] / x['trips'])}. It is not read as a typical trip")
    k, fixed = x["a5_items"], v.summary["A5_fast"][0]
    facility = listed(_FACILITY[t] for t in x["facility"])
    day = f"its day does not change ({_day_words(x['days_a0'])})" if x["days_a0"] == x["days_a5"] else f"its day is {_day_words(x['days_a5'])} instead of {_day_words(x['days_a0'])}"
    say(f"if a DC with stock opened in Ankara (A5, fast assignment) the city's goods would come from the {facility} DC; {day}. Its annual bill is TRY {s(x['a5_try'] / 1e3)} thousand: last leg {s(k['last_leg_try'] / 1e3)}, share of linehaul {s(k['linehaul_try'] / 1e3)}, "
        f"handling {s(k['handling_try'] / 1e3)} thousand. {signed_pct(x['a5_try'] / x['a0_try'] - 1)} against A0, {signed_pct(x['a5_try'] / x['a2_try'] - 1)} against A2 {CONDITION}")
    say(f"the DC itself is not in this bill: its fixed cost and opening share are TRY {m(fixed['annual_fixed_try'] + fixed['annual_opening_try'])} million a year, a shared cost of all the cities")


def _day_words(x: Sequence[int]) -> str:
    return "–".join(map(s, x)) + (" day" if list(x) == [1] else " days")


def demo_results(v: Data) -> list[dict]:
    """The results of the demo (`scenarios.py` reads this too): medians of the paths, gaps against A0. If not `complete`, gross profit and net
    are from path 0 only and the verdict is "none". `count`: stores by truck from Gebze, by part load; by truck from the second facility, by
    part load; without goods. `over`: the weeks the second facility exceeds its capacity (path 0), empty without a facility; `weeks`: the
    weeks of the window."""
    out = []
    for x in v.k["demo"]:
        name, delivery = x["arm"], ""
        for t, p in zip(x["stores"]["facility_id"], x["stores"]["part_load"], strict=True):
            c = "-" if p is None else "p" if p else "t"
            delivery += c if t == "GEBZE" else c.upper()
        facility = _second(v, name)
        out.append({"arm": name, "network": x["network"], "rule": x["rule"], "assignment": x["assignment"], "cost": v.cost_of(name), "cost_gap": v.gap("cost", name, "A0")["median"],
                    "days": x["mean_days"], "profit": v.gap("profit", name, "A0")["median"], "net": v.gap("net", name, "A0")["median"], "verdict": None if name == "A0" else v.verdict(name, "A0")[0],
                    "net_a2": v.gap("net", name, "A2")["median"], "verdict_a2": None if name == "A2" else v.verdict(name, "A2")[0],
                    "complete": v.complete(name), "upper_bound": upper_bound(v, name), "delivery": delivery, "count": [delivery.count(c) for c in "tpTP-"],
                    "over": sum(z["over_capacity_weeks"] for z in facility) if facility else None, "weeks": v.days // 7})
    return out


def single_path_deviation(v: Data) -> tuple[float, float] | None:
    """In the demo's networks that ran on every path and whose days differ from today's, the standard deviation of the gross profit gap of a
    single path: the least, the most."""
    x = [_deviation(v, y["arm"]) for y in v.k["demo"] if v.complete(y["arm"]) and not v.same_days(y["arm"])]
    return (min(x), max(x)) if x else None


def demo(v: Data) -> None:
    heading("DEMO")
    say(f"the results of the demo on the site. TRY million a year, median of {s(len(v.paths))} paths, plus is dearer (in gross profit plus is a gain); days is the mean target day of all goods, by units. The condition of the gaps to A0: {CONDITION}")
    if deviation := single_path_deviation(v):
        say(f"in the networks whose sales ran on every path the standard deviation of a single path is between TRY {s(deviation[0] / 1e6, 1)} and {s(deviation[1] / 1e6, 1)} million; one whose sales ran on path 0 only has no verdict. The range of the gross profit gap over the paths and the count of signs are in SALES. \"At most\" is the word of the demo's card, it is the \"upper bound\" of the other sections")
    say(f"today's rule: up to {s(ls.PART_LOAD_THRESHOLD_KM)} km from the facility by own truck. A store with more than half of its deliveries by part load counts as part load, the others as truck")
    say(f"capacity: in how many of the {s(v.days // 7)} weeks the weekly pallets of the second facility are exceeded (path 0); a network that exceeds it was not dropped, the extra cost of the goods beyond it was not counted")
    rows = []
    for x in demo_results(v):
        def mtl(field, x=x):
            return signed(x[field] / 1e6, 1)
        network = {"Gebze": "Gebze alone", "Ankara cross-dock": f"Ankara cross-dock ({ASSUMPTION})", "Izmir": "Izmir cross-dock", "Adana": "Adana DC"}.get(x["network"], x["network"])
        rows.append([network, {"load": "by load", "lumoda": "today's"}[x["rule"]], {None: "—", FAST: "fastest", CHEAP: "cheapest"}[x["assignment"]], s(x["cost"] / 1e6, 1), mtl("cost_gap"),
                     s(x["days"], 2), ("at most " if x["upper_bound"] else "") + mtl("profit"), mtl("net"), x["verdict"] or "—", mtl("net_a2"), x["verdict_a2"] or "—", "all" if x["complete"] else "path 0 only", *map(s, x["count"]), s(x["over"])])
    table(["network", "rule", "stores", "cost", "cost, against A0", "mean days", "gross profit, against A0", "net, against A0", "verdict", "net, against A2", "verdict (A2)", "sales paths",
           "Gebze truck", "Gebze part load", "second facility truck", "second facility part load", "without goods", "weeks over capacity"], rows)


def _line_limit(v: Data) -> str:
    t, d, e = day_line.facilities(v.line()), _line_cases(v), ls.TRANSIT_THRESHOLDS_KM[0]
    a, i = t["ANKARA"], t["IZMIR"]
    ga, gi = (2 if x["days"] == 1 else 1 for x in (a, i))
    return (f"the delivery day comes from the data set's stepped rule, the line is {s(e)} km in a straight line. The Ankara facility counts as {s(a['days'])} day{'s' * (a['days'] > 1)} at {s(a['straight_km'])} km, the Izmir facility as {s(i['days'])} day{'s' * (i['days'] > 1)} at {s(i['straight_km'])} km. "
            f"If Ankara counted as {s(ga)} day{'s' * (ga > 1)}, its cross-dock would shorten the day of {s(d['A4_fast', ga, 'again']['sooner'])} stores instead of {s(d['A4_fast', a['days'], 'again']['sooner'])}; "
            f"if Izmir counted as {s(gi)} day{'s' * (gi > 1)}, {s(d['A3_fast', gi, 'again']['sooner'])} instead of {s(d['A3_fast', i['days'], 'again']['sooner'])}. In such a case their sales were not measured, they have no net verdict"
            + ("; since the Gebze–facility day does not count for the DCs, this change does not touch them" if _dcs_same(d) else ""))


def limits(v: Data) -> None:
    heading("LIMITS")
    extra = () if v.same is None else ("the same-goods measurement was added after the headline. It can show a fast cross-dock worse than it is; in the DCs and in the loss from lateness the direction of its bias is not known. It carries no verdict alone and is not read as \"fast delivery lowers profit\"",
                                       f"the reading \"{_measurement_name(v, 'cal')}\" is the calibration year and its transport cost is the headline's; the sales effect may not have built up yet that year, the return of speed and the loss from lateness can both look small; in the DCs the stock taken as one pool pushes the other way")
    for x in (*extra, "the main finding rests on a synthetic tariff: the prices of truck and part load are the data set's assumption. The article recommends the method, not the ratio: work out your own truck cost per pallet city by city and compare it with your tariff",
              "the hour, damage, loss and delivery window of part load are not in the data; the saving does not include them",
              _line_limit(v),
              "the lateness of an own truck that stays on the road is not carried into sales, only counted",
              "the sales effect is measured with Lumoda's distribution rule (once a week, with a target of four weeks). In a chain that works with less stock a day may be worth more; it was not measured",
              "the stock of the regional DC was taken as one pool with Gebze's; the safety stock of a split stock and the stock on the road were not turned into money. The DCs' sales effect is therefore an upper bound",
              "the DCs handle the goods twice, the work Gebze loses was not taken off; this too is against the DCs and was not measured. Even if the lost work were as much as the handling in the DC, the gap would shrink by that much at most: a year "
              + ", ".join(f"{name_(name)} {m2(v.median(name, 'annual_handling_try'))}" for name in WITH_FACILITY if has_dc(name)) + " (TRY million)",
              "the day of the goods that go back to the DC from a store whose delivery day changes also changes (the engine's rule)",
              "the run with unannounced lateness makes a store late always or never; it was not run apart for the part load of the networks with a facility",
              "the facility is measured as if it had been open from the start; the pains of the opening year are represented by the opening cost only",
              "with every truck going to one city: consolidation was not tried from the facilities, only on Gebze's Mondays",
              "the place of the facility was not searched for, the data offers three candidates; moving or closing Gebze, sending online orders from the region and changing the dispatch days were not measured",
              "volume was measured with the fast assignment only and at four volumes, without counting sales. A network with the cheap assignment, if it is nearer to A2, may break even at a smaller volume; \"no facility\" cannot be said",
              "a network that exceeds its capacity was not dropped, the cost of exceeding it was not counted",
              "the gross profit gap of a single store is not written: it was measured on a single path, its noise may be larger than the gap itself"):
        say(f"- {x}")


# ---------------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------------


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def _equal(a, b) -> bool:
    """The stored and the recalculated; numbers within floating point."""
    if isinstance(a, Mapping):
        return isinstance(b, Mapping) and {str(k) for k in a} == {str(k) for k in b} and all(_equal(x, {str(k): y for k, y in b.items()}[str(k)]) for k, x in a.items())
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(_equal, a, b))
    if isinstance(a, bool) or a is None or isinstance(a, str):
        return a == b
    return b is not None and _close(a, b)


def checks(v: Data) -> list[tuple[str, Callable[[], bool]]]:
    k, o, a, cal = v.k, v.summary, v.k["details"], v.k["calibration"]
    year, arms_, demo_ = year_factor(v), k["arms"], {x["arm"]: x for x in k["demo"]}
    facility = {name: x["cost"]["facilities"] for name, x in arms_.items()}

    def total(rows, field):
        return sum(x[field] for x in rows)
    a0, a2 = o["A0"][0], o["A2"][0]
    moved, back = a["new_part_load"]["moved"], a["new_part_load"]["taken_back"]
    served = total(facility["A0"], "stores")
    dc = v.h["headline"]["ankara_dc"].values()

    return [
        ("A0's truck and part-load cost on path 0 is the published record's",
         lambda: k["anchor"] is not None and all(_close(k["anchor"]["published"][name], a0[f"period_{name}_try"]) for name in ("truck", "part_load"))),
        ("the five items give the total, truck and part load the last leg; in every arm, on every path",
         lambda: all(_close(sum(z[x] for x in ITEMS), z["annual_cost_try"]) and _close((z["period_truck_try"] + z["period_part_load_try"]) * year, z["annual_last_leg_try"]) for y in o.values() for z in y.values())),
        ("every arm carries the same deliveries, units and pallets",
         lambda: all(total(t, x) == total(facility["A0"], x) for t in facility.values() for x in ("deliveries", "units", "pallets")) and all(z["deliveries"] == a0["deliveries"] for y in o.values() for z in y.values())),
        ("the annual cost of the facilities is the network's total; the weeks and the years give the period",
         lambda: all(_close(total(t, "annual_cost_try"), o[name][0]["annual_cost_try"]) for name, t in facility.items())
         and all(_close(sum(x["cost"]["weekly"][f"{item}_try"]), o[arm][0][f"period_{item}_try"]) for arm, x in arms_.items() for item in ("last_leg", "linehaul", "handling"))
         and all(_close(statistics.mean(x[str(y)] for x in arms_[name]["cost"]["years"]), z["annual_cost_try"]) for name in o for y, z in o[name].items())),
        ("every store with goods is counted in one city, one distance band and one way of transport; no store is lost in part load",
         lambda: total(a["city"], "stores") == total(a["band"], "stores") == served and all(total(t, "stores") == served for t in facility.values())
         and all(sum(p is not None for p in x["stores"]["part_load"]) == served for x in demo_.values())),
        ("the cities give the last leg of A0 and of A2; the gap from A0 to A2 is the goods whose way changed and the swing in the cost of the ones whose way did not",
         lambda: all(_close(total(a["city"], f"{name.lower()}_try"), o[name][0]["annual_last_leg_try"]) for name in ("A0", "A2"))
         and _close(sum(x["a0_try"] - x["a2_try"] for x in (moved, back)) + v.h["headline"]["unchanged"]["cost_try"], a0["annual_cost_try"] - a2["annual_cost_try"])),
        ("with the Ankara DC open the cities' shares are A5's last leg, linehaul and handling; the newly moved deliveries are the same in both counts",
         lambda: all(_close(total(dc, f"{name}_try"), o["A5_fast"][0][f"annual_{name}_try"]) for name in ("last_leg", "linehaul", "handling"))
         and sum(v.h["headline"]["new_deliveries"].values()) == a2["late_routed"] - a2["late"] and _close(moved["deliveries"], (a2["late_routed"] - a2["late"]) * year)),
        ("in the weak baseline the cities' shares, the ones that stay with Gebze and the cost of the facility give the network's gap to A0, on every path; the last leg and the pallets of the store tables are the measurement's",
         lambda: all(_cities_hold(v, name, y) for name in WEAK for y in v.paths)),
        ("the number of stores tied to the second facility is the facility's measured stores; without the cost of the facility last leg, linehaul and handling remain",
         lambda: all(len(_tied(v, name)[0]) == total(_second(v, name), "stores") and _tied(v, name)[2] == served for name in (*WITH_FACILITY, *WEAK))
         and all(_close(z["annual_cost_try"] - _facility_costs(v, name)[y], sum(z[x] for x in list(ITEMS)[:3])) for name in WITH_FACILITY for y, z in o[name].items())),
        ("the day-line calculation, with the data set's days, gives the run's tying, days and days gained; the DCs' days do not look at the Gebze–facility day",
         lambda: all(_line_holds(v, name) for name in WITH_FACILITY) and _dcs_same(_line_cases(v))),
        ("the days of A1 and A2 are A0's, their sales are the same run", lambda: v.same_days("A1") and v.same_days("A2") and not any(v.profit["A2"].values())),
        ("the limit, the headline network and the Monday limits are found again from the calibration by the rule",
         lambda: v.chosen["limit"] == choice.choose_limit({int(km): tl for km, tl in cal["limit_try"].items()}) and v.network == choice.choose_network({name: x["net"] for name, x in cal["candidates"].items()})
         and all(k["mondays"]["limit"][arm] == choice.monday_limit({int(km): tl for km, tl in t.items()}) for arm, t in k["mondays"]["limit_try"].items())),
        ("the gaps and the verdicts come out of the measurements again", lambda: _comparison_holds(v, k["comparison"])),
        ("the calibration year of the headline sales runs gives, on path 0, the gross profit gap of the calibration's own run",
         lambda: all(_close(_cal_profit(v, name)[0], x["gross_profit_gap"]) for name, x in cal["candidates"].items())),
        ("the price and the return of a day are the stored ones", lambda: all(_day_holds(v, name) for name in WITH_FACILITY) and all(_equal(k["day_value"][name]["gross_profit_gap"], aggregate.spread(v.profit[name])) for name in ("one_day", "three_days"))),
        ("the part-load saving is the gap of A0 and A2; the break-evens bring the saving to zero", lambda: _part_load_holds(v)),
        ("the plans of A0 and A1 do not look at the tariff: at × c the cost is their truck + c × their part load", lambda: all(
            _close(x[name]["annual_try"], (o[name][0]["period_truck_try"] + float(c) * o[name][0]["period_part_load_try"]) * year) for c, x in k["sensitivity"]["tariff"].items() for name in ("A0", "A1"))),
        *(_same_checks(v) if v.same is not None else []),
    ]


def _comparison_holds(v: Data, stored: Mapping) -> bool:
    for name, x in stored.items():
        b = x["against"]
        if not all(_equal(x[f"{t}_gap"], v.gap(kind, name, b)) for t, kind in (("cost", "cost"), ("gross_profit", "profit"), ("net", "net"))):
            return False
        if x["tie"] is not {NO_VERDICT: None, TIE: True}.get(v.verdict(name, b)[0], False):
            return False
    return True


def _same_checks(v: Data) -> list[tuple[str, Callable[[], bool]]]:
    same, sold, record, path = v.same, v.same["sales"], v.same["records"], [str(y) for y in v.paths]
    large = {y: sold["A0"]["total"]["gross_profit"][y] for y in path}
    engine = same_goods_runner.ENGINE

    def close(a: float, b: float, y: str) -> bool:
        """The gaps, within the floating point of the totals they were taken from."""
        return abs(a - b) <= 1e-9 * large[y]

    def profit(name: str, g: str, y: str) -> float:
        return sold[name][g]["gross_profit_gap"]["paths"][y]

    def years_hold(name: str) -> bool:
        return all(close(d["paths"][y] + z["paths"][y], t["paths"][y], y) for d, z, t in zip(*(sold[name][g]["year_gross_profit_gap"] for g in ("continuous", "seasonal", "total")), strict=True) for y in path)
    return [
        ("same goods: the window, the years and the paths are the headline's; A0 with its own orders gave the engine itself on path 0; the engine's runs were compared with the stored sales record on every path",
         lambda: same["run_key"] == v.k["key"] and same["scope"]["cost"] == "headline" and list(same["scope"]["window"]) == [v.k["window"]["start"], v.k["window"]["end"]]
         and [list(x) for x in same["scope"]["years"]] == [list(x) for x in v.k["window"]["years"]] and tuple(same["scope"]["paths"]) == v.paths
         and all(set(x["total"]["gross_profit_gap"]["paths"]) == set(path) for x in sold.values())
         and same["checks"]["same_with_own_orders"] == [0] and set(same["checks"]["same_as_sales_record"]) == {f"{name}_p{y}" for name in ("A0", engine) for y in path}),
        ("same goods: every record is that of the requested path and days; A0's order list is another on every path; the records give the stored result in the headline window",
         lambda: record["identity"] and record["order_lists"] == len(path) and record["orders_hold"] and all(_close(t, sold[name][g]["gross_profit"][str(y)]) for name, x in record["profit"].items() for g, z in x["window"].items() for y, t in z.items())
         and all(_close(t, sold[name][g]["annual"][str(y)][field]) for measure, field in (("units", "units"), ("lost", "lost_units")) for name, x in record[measure].items() for g, z in x["window"].items() for y, t in z.items())),
        ("same goods: A0 and every store in 1 day, run by the engine's rule, give the gross profit of SALES, path by path; in 2023 too",
         lambda: all(_close(sold[a]["total"]["gross_profit"][y], v.k["sales"][b]["gross_profit"][y]) and _close(record["profit"][a]["cal"]["total"][int(y)], v.h["cal_gross_profit"][v.k["sales"][b]["identity"]][y])
                     for a, b in (("A0", "A0"), (engine, "one_day")) for y in path)
         and all(close(profit(engine, "total", y), v.profit["one_day"][int(y)], y) for y in path)),
        ("same goods: continuous and seasonal give the total, over the paths and the years; the continuous options give the continuous products",
         lambda: all(_close(x["continuous"]["gross_profit"][y] + x["seasonal"]["gross_profit"][y], x["total"]["gross_profit"][y]) for x in sold.values() for y in path)
         and all(close(profit(name, "continuous", y) + profit(name, "seasonal", y), profit(name, "total", y), y) for name in sold for y in path) and all(map(years_hold, sold))
         and all(close(sum(sum(x[y]) for x in o.values()) * year_factor(v), profit(name, "continuous", y), y) for name, o in same["continuous_option_gap"].items() for y in path)),
        ("same goods: the cost gaps are the headline's; the net gaps and the verdicts come out again", lambda: _comparison_holds(v.measured["same"], same["comparison"])),
        ("the networks under today's rule: the sales of networks with the same days are the same in all three measurements; net is the cost gap minus the gross profit gap; one that ran on path 0 only has no verdict",
         lambda: all(_weak_holds(v, name) for name in WEAK)),
    ]


def _weak_holds(v: Data, name: str) -> bool:
    identity, measured = v.sales[name]["identity"], {o: z for o, z in v.measured.items() if o != "same" or v.sales[name]["identity"] in v.ran}
    twins = [x for x in v.same["sales"] if x in v.sales and v.sales[x]["identity"] == identity] or [x for x in WITH_FACILITY if v.sales[x]["identity"] == identity]
    return (bool(twins) or not v.complete(name)) and all(z.profit[name] == z.profit[x] for x in twins for z in measured.values() if v.complete(name)) and all(
        abs(z.net[name][y] - z.net["A2"][y] - (v.cost[name][y] - v.cost["A2"][y]) + z.profit[name][y] - z.profit["A2"][y]) <= 1e-9 * v.sales["A0"]["gross_profit"][y] for z in measured.values() for y in z.profit[name]
    ) and all((z.verdict(name, "A2")[0] == NO_VERDICT) != v.complete(name) for z in measured.values())


def _cities_hold(v: Data, name: str, path: int) -> bool:
    (x, rest), z, a = _by_city(v, name, path), v.summary[name][path], v.summary["A0"][path]
    return (abs(x.gap.sum() + rest + _facility_costs(v, name)[path] - (z["annual_cost_try"] - a["annual_cost_try"])) <= 1e-9 * a["annual_cost_try"] and x.pallets.sum() == sum(t["pallets"] for t in _second(v, name))
            and all(_close(v.stores(b, path).last_leg_try.sum() * year_factor(v), v.summary[b][path]["annual_last_leg_try"]) for b in ("A0", name)))


def _day_holds(v: Data, name: str) -> bool:
    f, x = _day_price(v, name)[0], v.k["comparison"][name]
    return _equal(x["day_price"], f) and _close(x["days_gained"], v.days_gained(name))


def _part_load_holds(v: Data) -> bool:
    p = v.k["part_load"]
    saving = aggregate.spread({y: z["annual_cost_try"] - v.summary["A2"][y]["annual_cost_try"] for y, z in v.summary["A0"].items()})
    left, break_even = when_late(v, v.profit["late_stores"])
    return (_equal(p["break_even_when_late"], break_even) and _equal(p["saving"], saving) and _equal(p["saving_when_late"], left) and _close(p["new_part_load_try"], v.k["details"]["new_part_load"]["moved"]["a2_try"])
            and _zeroes(p, p["break_even"], saving["median"]) and _zeroes(p, p["break_even_when_late"], left["median"]))


def _zeroes(p: Mapping, b: Mapping, saving: float) -> bool:
    """With the break-evens put in, the saving ends: the goods that get dearer, the freed cost that goes on being paid, the truck cost that is
    always paid."""
    new, before, after = p["new_part_load_try"], p["truck_before_try"], p["truck_after_try"]
    left = [(b["tariff_factor"], lambda x: saving - (x - 1) * new), (b["freed_share"], lambda x: saving - x * (before - after)), (b["truck_share"], lambda x: saving + after - x * before)]
    return all(x is None or abs(f(x)) <= 1e-9 * max(before, new) for x, f in left)


def conservation(v: Data) -> None:
    heading("CONSERVATION")
    result = [(name, f()) for name, f in checks(v)]
    if broken := [name for name, ok in result if not ok]:
        raise AssertionError("conservation broken:\n  " + "\n  ".join(broken))
    for name, _ in result:
        say(f"holds: {name}")


SECTIONS = (discovery, lumoda, assumptions, calibration, main_table, sales, same_goods, net, one_day, paths, years, weeks, weak_baseline, several, hindsight, lateness, tariff, volume, truck, most_cost, mondays, scene,
            demo, limits, conservation)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="report.py", description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, default=RUN, help="run.json; story.json is read from beside it")
    a = p.parse_args(argv)
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            v = read(a.run)
            for x in SECTIONS:
                x(v)
    except AssertionError as e:
        print(e, file=sys.stderr)
        return 1
    except (Missing, KeyError, TypeError, ValueError, IndexError, AttributeError) as e:
        print(f"Missing: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(buffer.getvalue().lstrip("\n"))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
