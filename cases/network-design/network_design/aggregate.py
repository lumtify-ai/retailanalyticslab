"""The tables of `run.json` from the stored measurements: summaries over the paths, arms compared, break-evens, sensitivity, demo.

It does not measure, it only collects. The **net** of an arm is its annual cost minus the gap of its gross profit to the run with today's
days (A0). Comparisons are paired path by path: in the cost a path is traffic and unloading, in sales the demand seed; the two are
independent.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from . import choice, sales
from . import constants as c
from .arms import CANDIDATES, CHEAP, FAST, baseline
from .measure import Measurement

Window = tuple[str, str]
Measurements = Mapping[int, Measurement]  # path -> measurement
Sales = Mapping[int, Mapping]  # path -> sales record
TODAY = "A0"
SINGLE_PATH = "sales ran on a single path"
# The networks of the demo; two rules each, and two assignments for those with a facility
DEMO = {"Gebze": ("A2", "A0"), **{name: (f"A{i}", f"A{i}x") for i, name in ((3, "Izmir"), (4, "Ankara cross-dock"), (5, "Ankara DC"), (6, "Adana"))}}


def years(window: Window) -> list[Window]:
    """The 52-week slices of the window. HEADLINE is two of them; the second starts on 30 December."""
    start, end = map(pd.Timestamp, window)
    slices = pd.date_range(start, end, freq="364D")
    return [(f"{b:%Y-%m-%d}", f"{min(b + pd.Timedelta(363, 'D'), end):%Y-%m-%d}") for b in slices]


def spread(x: Mapping[int, float]) -> dict:
    """The median, the lowest and the highest of the paths, and how many are above and below zero."""
    d = np.array(list(x.values()), dtype=float)
    return {"paths": dict(x), "median": float(np.median(d)), "lowest": float(d.min()), "highest": float(d.max()),
            "plus": int((d > 0).sum()), "minus": int((d < 0).sum())}


# ---------------------------------------------------------------------------
# Per arm
# ---------------------------------------------------------------------------


def cost_table(o: Measurements, window: Window) -> dict:
    """The summaries of the paths and their median; the facility and week tables from path 0; the cost of the yearly slices path by path."""
    summary = {y: x.summary for y, x in o.items()}
    numeric = [k for k, v in o[0].summary.items() if isinstance(v, (int, float))]
    return {"summary": summary, "median": {k: float(np.median([z[k] for z in summary.values()])) for k in numeric},
            "facilities": o[0].facilities.to_dict("records"), "weekly": o[0].weekly.to_dict("list"),
            "years": [{y: _slice_try(x, d) for y, x in o.items()} for d in years(window)]}


def _slice_try(o: Measurement, part: Window) -> float:
    """The cost of a 52-week slice brought to a year, with the fixed cost and the opening share."""
    h = o.weekly[o.weekly.week.between(*part)]
    days = (pd.Timestamp(part[1]) - pd.Timestamp(part[0])).days + 1
    variable = h[["last_leg_try", "linehaul_try", "handling_try"]].to_numpy().sum()
    return float(variable * 365 / days + o.summary["annual_fixed_try"] + o.summary["annual_opening_try"])


def sales_table(arm: Sales, today: Sales, window: Window) -> dict:
    """The gap of the simulation run with the arm's days to today's, annual. `dispatch_ratio`: the ratio of the units that left the DC
    for the stores."""
    y = {p: sales.annual(k, window) for p, k in arm.items()}
    b = {p: sales.annual(today[p], window) for p in arm}
    slices = years(window)
    return {"signature": arm[0]["signature"], "annual": y, "gross_profit": {p: sales.gross_profit(k, window) for p, k in arm.items()},
            "gross_profit_gap": spread({p: sales.gross_profit(k, window) - sales.gross_profit(today[p], window) for p, k in arm.items()}),
            **{f"{name}_gap": spread({p: y[p][name] - b[p][name] for p in arm}) for name in ("revenue", "units", "lost_units")},
            "dispatch_ratio": {p: y[p]["shipped_units"] / b[p]["shipped_units"] for p in arm},
            "year_gross_profit_gap": [spread({p: sales.gross_profit(k, d) - sales.gross_profit(today[p], d) for p, k in arm.items()})
                                      for d in slices] if len(slices) > 1 else []}


def store_gross_profit(arm: Mapping, today: Mapping, first_year: int) -> dict[str, float]:
    """Store -> annual gross profit gap, the mean of the calendar years from `first_year` weighted by days (path 0)."""
    m = pd.DataFrame(arm["store"]).merge(pd.DataFrame(today["store"]), on=["store_id", "year", "days"], suffixes=("", "_b"))
    m = m[m.year >= first_year].assign(gap=lambda x: (x.gross_profit - x.gross_profit_b) * x.days)
    g = m.groupby("store_id")[["gap", "days"]].sum()
    return (g.gap / g.days).to_dict()


def year_days(o: Measurement, delivery: pd.DataFrame, window: Window) -> list[float]:
    """Per yearly slice the target day weighted by replenishment units; over all the slices it is `repl_days`. `delivery`: the deliveries
    of the window. The target day belongs to the store, not to the path."""
    days = delivery.destination.map(o.stores.set_index("store_id").target_days)

    def mean(x: pd.Series) -> float:
        return float((days[x] * delivery.units_replenishment[x]).sum() / delivery.units_replenishment[x].sum())
    if not np.isclose(mean(delivery.date.between(*window)), o.summary["repl_days"], rtol=1e-12):
        raise RuntimeError(f"{o.name}: the stores' target days do not give the days of the measurement")
    return [mean(delivery.date.between(*d)) for d in years(window)]


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def verdict(a: Mapping, b: Mapping, base: float) -> tuple[bool | None, list[str]]:
    """Whether two networks (`nets`) tie, and the reasons. A pair whose sales did not run on every path has no verdict (`None`): the noise
    of a single path is as large as the gap itself."""
    paths = [y for y in a["cost"] if y in a["net"] and y in b["net"]]
    if len(paths) < len(a["cost"]):
        return None, [SINGLE_PATH if len(paths) == 1 else f"sales ran on {len(paths)} paths"]
    return choice.tie([a["net"][y] for y in paths], [b["net"][y] for y in paths], base)


def nets(o: Measurements, sales_: Mapping) -> dict:
    """The annual cost on every path (if need be scaled by the units shipped; on a path whose sales did not run, by the median ratio of
    those that did), and the net on the paths whose sales ran."""
    ratio = sales_["dispatch_ratio"]
    middle = float(np.median(list(ratio.values())))
    cost, scaled = choice.scaled_cost([x.summary for x in o.values()], [ratio.get(y, middle) for y in o])
    cost = dict(zip(o, cost))
    return {"cost": cost, "scaled": scaled, "net": {y: cost[y] - f for y, f in sales_["gross_profit_gap"]["paths"].items()}}


def compare(name: str, against: str, measured: Mapping[str, Measurements], net: Mapping[str, dict], sold: Mapping[str, dict],
            yearly_days: Mapping[str, Sequence[float]], window: Window) -> dict:
    """`name` minus `against`. A cost gap above zero means that `name` is dearer. The cost on every path, gross profit and net on the paths
    where the sales of both ran (`sales_paths`: how many; if not all of them `tie` is empty); net gap = cost gap − gross profit gap.
    `years`: the days gained in the yearly slices and the price of a day, on the same paths."""
    a, b = net[name], net[against]
    paths = [y for y in a["net"] if y in b["net"]]
    cost = spread({y: tl - b["cost"][y] for y, tl in a["cost"].items()})
    profit = _profit_gap(sold[name]["gross_profit_gap"], sold[against]["gross_profit_gap"], paths)
    net_gap = spread({y: a["net"][y] - b["net"][y] for y in paths})
    a2 = float(np.median([x.summary["annual_cost_try"] for x in measured["A2"].values()]))
    tie, reasons = verdict(a, b, a2)
    days = measured[against][0].summary["repl_days"] - measured[name][0].summary["repl_days"]
    z = measured[name][0].summary
    facility = z["annual_fixed_try"] + z["annual_opening_try"]
    yearly = []
    for part, g, gb, x, y in zip(years(window), yearly_days[name], yearly_days[against], *(sold[i]["year_gross_profit_gap"] for i in (name, against))):
        m = spread({p: _year_try(name, p, part, measured, net) - _year_try(against, p, part, measured, net) for p in a["cost"]})
        f = _profit_gap(x, y, paths)
        yearly.append({"slice": part, "days_gained": gb - g, "cost_gap": m, "gross_profit_gap": f,
                       "day_price": choice.day_price(m["median"], f["median"], gb - g)})
    return {"against": against, "cost_gap": cost, "gross_profit_gap": profit, "net_gap": net_gap, "sales_paths": len(paths), "tie": tie,
            "reasons": reasons, "days_gained": days,
            "day_price": choice.day_price(cost["median"], profit["median"], days), "years": yearly,
            "facility_cost": facility, "facility_at_most": choice.facility_at_most(facility, net_gap["median"]) if facility else None}


def _profit_gap(a: Mapping, b: Mapping, paths: Sequence[int]) -> dict:
    return spread({y: a["paths"][y] - b["paths"][y] for y in paths})


def _year_try(name: str, path: int, part: Window, measured: Mapping[str, Measurements], net: Mapping[str, dict]) -> float:
    """The cost of the slice brought to a year; for an arm scaled by units the window's correction is added equally to both years."""
    o = measured[name][path]
    return _slice_try(o, part) + net[name]["cost"][path] - o.summary["annual_cost_try"]


def day_value(sales_: Mapping, days: float, yearly_days: Sequence[float]) -> dict:
    """The gap to today of delivery days without a network (every store in 1 or 3 days): `days` the mean replenishment days gained (below
    zero: lost), `return` the annual gross profit of a day. `years`: the yearly slices."""
    def row(profit: Mapping, g: float) -> dict:
        return {"days": g, "gross_profit_gap": profit, "return": profit["median"] / g if abs(g) >= c.DAY_THRESHOLD else None}
    return {**row(sales_["gross_profit_gap"], days), "sales_paths": len(sales_["gross_profit_gap"]["paths"]),
            "years": [row(k, g) for k, g in zip(sales_["year_gross_profit_gap"], yearly_days)]}


def compared_with(name: str) -> str:
    """A1 and A2 are compared with today's network, the others with Gebze alone under the same rule."""
    return TODAY if name in ("A1", "A2") else baseline(name)


def pairs(candidates: Sequence[str], net: Mapping[str, dict], a2: float) -> dict[str, dict]:
    """All pairs of candidates: the median of the net gap and whether it is a tie."""
    out = {}
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            x, y = (list(net[name]["net"].values()) for name in (a, b))
            tie, reasons = verdict(net[a], net[b], a2)
            out[f"{a}|{b}"] = {"net_gap": float(np.median(np.subtract(x, y))), "tie": tie, "reasons": reasons}
    return out


def part_load_saving(measured: Mapping[str, Measurements], late: Mapping, details: Mapping) -> dict:
    """A2's saving over A0; what the unannounced delay takes away; the break-evens of both. The saving and the truck cost are medians of
    the paths, a break-even brings the written saving to zero; the cost of the goods newly moved to part load is from path 0 (it is the
    tariff, known from the plan; it does not depend on the path)."""
    saving = spread({y: x.summary["annual_cost_try"] - measured["A2"][y].summary["annual_cost_try"] for y, x in measured["A0"].items()})
    lost = late["gross_profit_gap"]
    net = spread({y: saving["paths"][y] + f for y, f in lost["paths"].items()})
    before, after = (float(np.median([x.summary["period_truck_try"] * 365 / x.summary["days"] for x in measured[name].values()])) for name in ("A0", "A2"))
    given = (details["new_part_load"]["moved"]["a2_try"], before, after)
    a, b = (details["truck"][name] for name in ("A0", "A2"))
    return {"saving": saving, "late_gross_profit": lost, "saving_when_late": net, "new_part_load_try": given[0],
            "truck_before_try": given[1], "truck_after_try": given[2],
            "break_even": choice.break_even(saving["median"], *given), "break_even_when_late": choice.break_even(net["median"], *given),
            "freed": {k: a[k] - b[k] for k in ("trips_week", "vehicle_days_week", "hired_trips_week")}}


# ---------------------------------------------------------------------------
# Sensitivity and demo
# ---------------------------------------------------------------------------


def sensitivity_row(o: Measurement) -> dict:
    z = o.summary
    year = 365 / z["days"]
    return {"annual_try": z["annual_cost_try"], "truck_try": z["period_truck_try"] * year, "part_load_try": z["period_part_load_try"] * year,
            "over_capacity_weeks": z["over_capacity_weeks"], "weeks": z["days"] // 7,
            "facilities": o.facilities[["facility_id", "pallets", "max_week_pallets", "capacity_pallets_per_week", "over_capacity_weeks"]].to_dict("records")}


def demo_arms() -> list[tuple[str, str, str | None, str]]:
    """(network, rule, assignment, arm)"""
    return [(network, rule, a, f"{name}_{a}" if a else name) for network, names in DEMO.items()
            for rule, name in zip(("load", "lumoda"), names) for a in ((None,) if network == "Gebze" else (FAST, CHEAP))]


def demo(measured: Mapping[str, Measurements], net: Mapping[str, dict], sold: Mapping[str, dict]) -> list[dict]:
    """Every choice of the demo. TRY and gross profit from path 0 (every arm has it), for the ones measured on ten paths the median too.
    `part_load`: more than half of the store's deliveries go by part load; empty for a store without goods."""
    out = []
    for network, rule, a, name in demo_arms():
        m = measured[name][0].stores
        profit = sold[name]["gross_profit_gap"]
        share = m.part_load_share.astype(float)
        out.append({"network": network, "rule": rule, "assignment": a, "arm": name, "annual_try": net[name]["cost"][0], "gross_profit_gap": profit["paths"][0],
                    "median": {"annual_try": float(np.median(list(net[name]["cost"].values()))), "gross_profit_gap": profit["median"],
                               "paths": len(profit["paths"])},
                    "mean_days": measured[name][0].summary["mean_target_days"], "repl_days": measured[name][0].summary["repl_days"],
                    "stores": {"store_id": m.store_id.tolist(), "facility_id": m.facility_id.tolist(), "days": m.target_days.tolist(),
                               "part_load": [None if np.isnan(x) else bool(x > 0.5) for x in share]}})
    return out


def candidate_table(measured: Mapping[str, Measurement], net: Mapping[str, dict], sold: Mapping[str, dict]) -> dict[str, dict]:
    """The candidates of the calibration, path 0."""
    return {name: {"cost": net[name]["cost"][0], "scaled": net[name]["scaled"], "gross_profit_gap": sold[name]["gross_profit_gap"]["median"],
                   "net": net[name]["net"][0], "dispatch_ratio": sold[name]["dispatch_ratio"][0], "repl_days": measured[name].summary["repl_days"],
                   "days_gained": measured["A2"].summary["repl_days"] - measured[name].summary["repl_days"]} for name in CANDIDATES}
