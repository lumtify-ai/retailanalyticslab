"""The facts of the report that are not the measure: the discovery of the returns, the numbers per carton and per trip, the scene of the story. None of them
chooses an arm, K or the headline.

- `discovery`: the returns in the window, those whose product had a pick slot on the day it came (counted separately, from the published tables), and the
  occupied aisles of the slotting.
- `summary`: an arm's cartons (units, slots, aisles, fill, kilos) and trips (cartons, units, slots, aisles, metres, minutes); for an arm with reserve the
  desk–reserve and reserve–shelf parts of the walk; the aisles that fall into more than one zone.
- `scene`: the **rule** was written without looking at the results: of the cartons filled above the median of all of Lumoda's cartons, the one whose walk to the
  shelves is nearest to the median of all the cartons (the first if equal). Beside it, the trips of R2, R3, R4 and R2_large for the delivery in which the
  carton was closed; `standing` is where the scene's day, carton and delivery stand within the period.
- `demo`: the example delivery of the site's demo. The **rule** was written without comparing the results of the arrangements: of the deliveries whose first cart
  is completely full in all six arrangements of the demo (R2, R3, R4; Medium, Large carton), the one whose first cart tour under R2 (Medium) is nearest to the
  median of those deliveries (the first if equal). Beside it, the first cart tour of the six arrangements, with its walk carton by carton.

The arms' plans and tours are built again and are the same as those the measure builds (`measure.measure`); the report checks the kilometres against it. It
gives numbers only and writes no sentences. `summary_job` and `scene_job` run in a worker process (`runner.block_measure`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from retail_analytics import order as canonical
from warehouse_picking.chunk import write_json

from . import arms, inputs, measure
from .arms import ARMS, Arm, Trip
from .engine import AISLE_LENGTH_M, USABLE_SHARE, WALK_SPEED
from .jobs import _inputs
from .walking import DESK, Distance, Tour, _length, tour

SUMMARY_ARMS = ("R0", "R1", "R2", "R3", "R4", "R1_large", "R2_large", "R4_large", "density")
SCENE_ARMS = ("R2", "R3", "R4", "R2_large")
DEMO_ARMS = ("R2", "R3", "R4", "R2_large", "R3_large", "R4_large")
Walked = tuple[Trip, Tour]


# ---------------------------------------------------------------------------
# Plan and trips
# ---------------------------------------------------------------------------


def build(arm: Arm, data, g: inputs.Inputs, K: int, days: pd.DatetimeIndex) -> tuple[pd.DataFrame, list[Walked]]:
    """The arm's plan rows on `days` (with the slot, aisle, volume, kilos and arrival batch of the return) and its trips."""
    g = measure._cut(arm, data, g, days)
    p = arms.plan(arm, g, K)
    p = p[p.date.isin(days)].reset_index(drop=True)
    i = pd.Index(g.returns.return_id).get_indexer(p.return_id)
    d = g.returns.iloc[i].reset_index(drop=True)
    p = p.assign(product_id=d.product_id, slot=d.slot, aisle=d.aisle, arrival=d.batch, dm3=p.units * d.volume, kilos=p.units * d.kg)
    tt = arms.trips(arm, p, g)
    return p, [(t, tour([(k.target, k.slots) for k in t.cartons], reserve=arm.reserve, open=arm.open)) for t in tt]


def cartons(arm: Arm, p: pd.DataFrame, g: inputs.Inputs) -> pd.DataFrame:
    """The content per carton; the index is (date, carton_no)."""
    x = p.groupby(["date", "carton_no"])
    k = x.agg(units=("units", "sum"), lines=("return_id", "size"), products=("product_id", "nunique"), slots=("slot", "nunique"),
              aisles=("aisle", "nunique"), dm3=("dm3", "sum"), kg=("kilos", "sum"), batch=("batch", "first"))
    return k.assign(fill=k.dm3 / (float(g.carton_type.set_index("carton_type").volume_dm3[arm.carton]) * USABLE_SHARE))


def desk_reserve_m(y: Tour) -> float:
    """The first walk of a tour with reserve: from the desk to the reserve slots and back."""
    return _length(y.path[:y.path.index(DESK, 1) + 1])


def _trip_table(arm: Arm, walked: Sequence[Walked], aisle: dict[str, int]) -> pd.DataFrame:
    """Per trip; `slots` are the distinct slots goods are put away in, `stops` those the measure counts (the same slot again when cartons are emptied one by
    one)."""
    row = []
    for t, y in walked:
        slots = {z.location_id for k in t.cartons for z in k.slots}
        row.append((len(t.cartons), sum(k.units for k in t.cartons), len(slots), y.stops, len({aisle[z] for z in slots}), y.m,
                    desk_reserve_m(y) if arm.reserve else 0.0))
    d = pd.DataFrame(row, columns=["carton", "units", "slots", "stops", "aisles", "m", "reserve_m"])
    return d.assign(min=d.m / WALK_SPEED / 60)


def _spread(d: pd.DataFrame, names: Sequence[str]) -> dict[str, dict[str, float]]:
    return {a: {"mean": float(d[a].mean()), "median": float(d[a].median()), "p95": float(d[a].quantile(0.95))} for a in names}


# ---------------------------------------------------------------------------
# The summary of an arm, the discovery
# ---------------------------------------------------------------------------


def summary(arm: Arm, data, g: inputs.Inputs, K: int, days: pd.DatetimeIndex) -> dict:
    p, walked = build(arm, data, g, K, days)
    k, t = cartons(arm, p, g), _trip_table(arm, walked, g.location.set_index("location_id").aisle.to_dict())
    zones = p.groupby(["date", "aisle"]).sort_zone.nunique()  # into how many zones the returns of an aisle fall on a day it has any
    return {"carton_count": len(k), "trip_count": len(t), "units": int(k.units.sum()), "km": float(t.m.sum() / 1000),
            "desk_reserve_km": float(t.reserve_m.sum() / 1000),
            "carton": _spread(k, ["units", "products", "slots", "aisles", "fill", "kg"]),
            "trip": _spread(t, ["carton", "units", "slots", "stops", "aisles", "m", "reserve_m", "min"]),
            "single_aisle_cartons": int((k.aisles == 1).sum()),
            "aisle_days": len(zones), "split_aisle_days": int((zones > 1).sum())}


def _occupied_aisles(g: inputs.Inputs, days: pd.DatetimeIndex) -> dict[str, int]:
    """Number of occupied pick aisles -> days. The slotting changes only at the limits of its validity."""
    y = g.slotting
    limits = pd.DatetimeIndex(np.unique(np.concatenate([y.valid_from.to_numpy(), (y.valid_to + pd.Timedelta(1, "D")).to_numpy()])))
    part = np.searchsorted(limits, days, side="right")
    n = {i: len(g.occupied_aisles(days[part == i][0])) for i in np.unique(part)}
    x = pd.Series([n[i] for i in part]).value_counts().sort_index()
    return {str(k): int(v) for k, v in x.items()}


def _with_slot(data, days: pd.DatetimeIndex) -> dict[str, int]:
    """The return lines that arrived, and those of them whose product had a slot in the pick zone in the slotting of that day. `inputs.prepare` stops at a return
    without a slot; this count does not rest on it, it joins the published tables itself."""
    t = data.tables
    d = t["return_arrival"]
    d = d.loc[d.date.isin(days), ["return_id", "date", "product_id", "units"]]
    loc = t["dc_location"]
    y = t["slotting"]
    y = y.loc[y.location_id.isin(loc.location_id[loc.zone == "pick"]), ["product_id", "valid_from", "valid_to"]]
    x = d.merge(y, on="product_id")
    has = d.return_id.isin(x.return_id[(x.valid_from <= x.date) & (x.date <= x.valid_to)])
    return {"lines_arrived": len(d), "lines": int(has.sum()), "units": int(d.units[has].sum())}


def discovery(data, g: inputs.Inputs, days: pd.DatetimeIndex, s2: pd.DataFrame | None = None) -> dict:
    d = g.returns[g.returns.date.isin(days)]
    source = data.tables["return_arrival"].set_index("return_id").source.loc[d.return_id].to_numpy()
    batch = d.groupby(["date", "batch"]).units.sum()
    day = d.groupby("date").units.sum()
    return {"lines": len(d), "units": int(d.units.sum()), "with_slot": _with_slot(data, days), "days": len(days), "days_with_returns": len(day), "batches": len(batch),
            "products": int(d.product_id.nunique()), "single_unit_lines": int((d.units == 1).sum()), "online_units": int(d.units[source == "online"].sum()),
            "units_per_day": {"mean": float(day.mean()), "median": float(day.median()), "most": int(day.max())},
            "units_per_batch": {"median": float(batch.median()), "most": int(batch.max())},
            "units_by_time": {str(p): int(n) for p, n in d.groupby("batch").units.sum().items()},
            "occupied_aisles": _occupied_aisles(g, days), "pick_aisles": int(g.location.aisle[g.location.zone == "pick"].nunique()),
            "occupied_aisles_s2": None if s2 is None else _occupied_aisles(dataclasses.replace(g, slotting=s2), days)}


# ---------------------------------------------------------------------------
# The scene
# ---------------------------------------------------------------------------


def _standing(all_: pd.Series, value: float, period: float | None = None) -> dict[str, float]:
    """A value, its counterpart in the period (the median unless given) and the share of the period that is equal to it or smaller."""
    return {"value": float(value), "period": float(all_.median() if period is None else period), "share": float((all_ <= value + 1e-6).mean())}


def _trip_record(walked: Sequence[Walked]) -> dict:
    """The trips of a batch and their sum."""
    trips = [{"cartons": len(t.cartons), "units": sum(k.units for k in t.cartons), "slots": len({z for k in t.cartons for z in k.slots}),
              "stops": y.stops, "m": y.m, "min": y.m / WALK_SPEED / 60} for t, y in walked]
    return {"trip_list": trips, "trips": len(trips), **{a: sum(x[a] for x in trips) for a in ("cartons", "units", "stops", "m", "min")}}


def scene(data, g: inputs.Inputs, days: pd.DatetimeIndex, K: int, names: pd.DataFrame) -> dict:
    """The rule in the module docstring. `names`: the name and category of the products, indexed by `product_id`."""
    arm = ARMS["R0"]
    p, walked = build(arm, data, g, K, days)
    k = cartons(arm, p, g)
    path = pd.DataFrame([(t.day, t.cartons[0].no, t.cartons[0].target.location_id, desk_reserve_m(y), y.m) for t, y in walked],
                        columns=["date", "carton_no", "reserve", "reserve_m", "m"]).set_index(["date", "carton_no"])
    k = k.join(path).sort_index()
    k["redistribution_m"] = (k.m - k.reserve_m).round(6)
    median = {"fill": float(k.fill.median()), "redistribution_m": float(k.redistribution_m.median())}
    candidates = k[k.fill > median["fill"]]
    day, no = (candidates.redistribution_m - median["redistribution_m"]).abs().round(6).idxmin()  # the first (date, carton_no) if equal
    r, inside = k.loc[(day, no)], p[(p.date == day) & (p.carton_no == no)]
    y = next(y for t, y in walked if (t.day, t.cartons[0].no) == (day, no))
    aisle = g.location.set_index("location_id").aisle
    sequence = [int(aisle[z.location_id]) for z in y.path[y.path.index(DESK, 1) + 2:-1]]  # the aisles of the slots visited after reserve
    subcategory = inside.units.groupby(inside.product_id.map(names.subcategory).to_numpy()).sum()
    # subcategories with the same units stand in the order of the Turkish labels
    subcategory = subcategory.reindex(canonical.sort("subcategory", subcategory.index)).sort_values(ascending=False, kind="stable")

    # the plan of an arm that closes by batch is built from the batch's own returns: its groups do not go beyond the batch
    gp = dataclasses.replace(g, returns=g.returns[(g.returns.date == day) & (g.returns.batch == r.batch)].reset_index(drop=True))
    m = Distance(g.location)
    in_arms = {}
    for name in SCENE_ARMS:
        x = ARMS[name]
        tt = arms.trips(x, arms.plan(x, gp, K), gp)
        in_arms[name] = _trip_record([(t, tour([(q.target, q.slots) for q in t.cartons], reserve=x.reserve, open=x.open)) for t in tt])
    of_day = k.loc[day]
    closed = of_day[of_day.batch == r.batch]
    d = g.returns[g.returns.date.isin(days)]
    day_m = k.groupby("date").m.mean()
    standing = {"day_units": _standing(d.groupby("date").units.sum(), of_day.units.sum()), "day_carton_m": _standing(day_m, day_m[day], k.m.mean()),
                "desk_reserve_m": _standing(k.reserve_m, r.reserve_m), "carton_m": _standing(k.m, r.m),
                "batch_units": _standing(d.groupby(["date", "batch"]).units.sum(), gp.returns.units.sum())}
    return {
        "date": f"{day:%Y-%m-%d}", "carton_no": int(no), "batch": int(r.batch), "median": median, "candidates": len(candidates), "cartons": len(k),
        "units": int(r.units), "lines": int(r.lines), "products": int(r.products), "slots": int(r.slots), "aisles": int(r.aisles), "fill": float(r.fill),
        "kg": float(r.kg), "reserve_slot": r.reserve, "desk_reserve_m": float(r.reserve_m), "redistribution_m": float(r.redistribution_m), "m": float(r.m),
        "min": float(r.m / WALK_SPEED / 60), "farthest_from_desk_m": max(m.m(DESK.location_id, z) for z in inside.slot.unique()),
        "aisle_sequence": [a for i, a in enumerate(sequence) if i == 0 or a != sequence[i - 1]],
        "subcategories": {str(a): int(n) for a, n in subcategory.items()},
        "batches": {str(a): int(n) for a, n in inside.groupby("arrival").units.sum().items()},
        "day": {"units": int(of_day.units.sum()), "cartons": len(of_day), "m": float(of_day.m.sum())},
        "batch_r0": {"cartons": len(closed), "units": int(closed.units.sum()), "m": float(closed.m.sum())},
        "batch_units": int(gp.returns.units.sum()), "batch_lines": len(gp.returns), "arms": in_arms, "standing": standing,
    }


# ---------------------------------------------------------------------------
# The demo
# ---------------------------------------------------------------------------


def _position(z) -> list[float]:
    return [round(z.x, 6), round(z.y, 6)]


def _first_cart(arm: Arm, t: Trip, y: Tour) -> dict:
    """The first cart: its numbers and `walks`, the places of the slots visited, in order, per group of cartons emptied together: a single list on an open cart, one per
    carton otherwise."""
    slots = [set(k.slots) for k in t.cartons]
    lengths = [len(set().union(*slots))] if arm.open else [len(x) for x in slots]
    limits = np.cumsum([1, *lengths])  # `y.path` starts and ends with the desk
    if limits[-1] != len(y.path) - 1:
        raise AssertionError(f"{arm.name}: the {len(y.path) - 2} stops of the tour do not divide into the {sum(lengths)} slots of the cartons")
    return {"cartons": len(t.cartons), "units": sum(k.units for k in t.cartons), "slots": len(set().union(*slots)), "stops": y.stops, "m": y.m,
            "min": y.m / WALK_SPEED / 60, "walks": [[_position(z) for z in y.path[a:b]] for a, b in zip(limits, limits[1:])]}


def demo(g: inputs.Inputs, days: pd.DatetimeIndex, K: int) -> dict:
    """The rule in the module docstring. Every arm closes by batch: its plan is built from the returns of the batch alone."""
    g = dataclasses.replace(g, returns=g.returns[g.returns.date.isin(days)].reset_index(drop=True))
    full, base = [], None
    for name in DEMO_ARMS:
        arm = ARMS[name]
        if arm.open:  # its cartons are those of the cart emptied carton by carton
            continue
        p = arms.plan(arm, g, K)
        n = p.groupby(["date", "batch"]).carton_no.nunique()
        full.append(set(n.index[n >= arms.cart_capacity(arm.carton, g)]))
        if name == "R2":
            base = p, len(n)
    candidates = set.intersection(*full)
    if not candidates:
        raise ValueError("demo: no batch whose first cart is full in all six arrangements")
    m = {}
    for t in arms.trips(ARMS["R2"], base[0], g):
        if (t.day, t.batch) in candidates and (t.day, t.batch) not in m:  # the trips are in day and batch order: the first is the first cart
            m[t.day, t.batch] = tour([(k.target, k.slots) for k in t.cartons], reserve=False, open=False).m
    m = pd.Series(m).sort_index()
    median = float(m.median())
    day, batch = (m - median).abs().round(6).idxmin()  # the first (day, batch) if equal

    gp = dataclasses.replace(g, returns=g.returns[(g.returns.date == day) & (g.returns.batch == batch)].reset_index(drop=True))
    in_arms = {}
    for name in DEMO_ARMS:
        x = ARMS[name]
        walked = [(t, tour([(q.target, q.slots) for q in t.cartons], reserve=False, open=x.open)) for t in arms.trips(x, arms.plan(x, gp, K), gp)]
        everything = _trip_record(walked)
        in_arms[name] = {"first": _first_cart(x, *walked[0]), "batch": {a: everything[a] for a in ("trips", "cartons", "units", "m", "min")}}
    loc = g.location[g.location.zone == "pick"]
    return {"date": f"{day:%Y-%m-%d}", "batch": int(batch), "lines": len(gp.returns), "units": int(gp.returns.units.sum()), "batch_count": base[1], "candidates": len(m), "median_m": median,
            "arms": in_arms, "dc": {"aisle_x": sorted(set(loc.x.tolist())), "bay_y": sorted(set(loc.y.round(6).tolist())), "length": float(AISLE_LENGTH_M),
                                    "desk": _position(DESK), "reserve_x": float(g.location.x[g.location.zone == "reserve"].min())}}


# ---------------------------------------------------------------------------
# Jobs (in the worker process)
# ---------------------------------------------------------------------------


def summary_job(read, window, arm: str, K: int, destination: Path) -> None:
    data, g, days = _inputs(read, window, None)
    write_json(summary(ARMS[arm], data, g, K, days), destination)


def scene_job(read, window, K: int, s2: Path, names, destination: Path) -> None:
    data, g, days = _inputs(read, window, None)
    write_json({"discovery": discovery(data, g, days, pd.read_parquet(s2)), "scene": scene(data, g, days, K, names()), "demo": demo(g, days, K)}, destination)
