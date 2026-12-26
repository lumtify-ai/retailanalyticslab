"""The same-goods measurement: the continuous goods that enter the DC are A0's in every scenario, only the delivery day changes.

Lumoda's rule of continuous supply raises or lowers an order by the sales of the last 56 days; sales are limited by stock, and a small
difference feeds itself. What enters a scenario's gross profit gap is then not the delivery day's difference but the order chain's. Here
A0's continuous orders are recorded once per path (option, days, products, quantities, supplier) and given as they are in the other
scenarios, without calling the rule. The repeat orders, the first buy, the initial allocation, replenishment, demand, quality and returns
are the engine's. The measurement was added after the headline run.

Its limit: if faster delivery sells more, no extra continuous goods come to the DC for it.

The copy of the engine is built in `sales_engine` and carries both of its other options too: the unannounced delay and the known extra
days.
"""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from . import sales, sales_engine
from .infrastructure import read_json, write_json
from .sales_engine import START, Run, World, day_index
from .sales_job import Vector

GROUPS = ("continuous", "seasonal")
MEASURES = ("revenue", "units", "cost", "lost_units", "shipped_units")


def replay(scenario: sales.Scenario, world: World, last_day, path: int, orders: Sequence[Mapping]) -> Run:
    """`sales.simulate` when the continuous orders are `orders`. The world, the seed and the number of days are set up as there."""
    km, extra = sales.road(scenario)
    return sales_engine.replay(world, km, day_index(last_day) + 1, sales.demand_seed(path), np.array(scenario.late), extra, orders)


def check_days(record: Mapping, original: Mapping) -> None:
    """The record's day by day total is that of the case's sales record (`sales.summarise`; that one may have run longer)."""
    a, b = (pd.DataFrame(x["daily"]).groupby("date")[list(MEASURES)].sum() for x in (record, original))
    if not np.allclose(a, b.reindex(a.index), rtol=1e-9, atol=1e-6):
        raise RuntimeError("the engine's run is not the same as the stored sales record")


# ---------------------------------------------------------------------------
# Summary and job
# ---------------------------------------------------------------------------


def summarise(raw: Run, world: World, last_day, slices: Sequence[tuple[str, str]]) -> dict:
    """`daily`: for every day and group (continuous, seasonal) the measures of `sales.summarise`, online included. `continuous_option`:
    per continuous option `gross_profit_<i>`, the total of `slices[i]` (not brought to a year)."""
    start = day_index(START)
    dates = pd.date_range(START, last_day)
    n, seasonal = len(dates), world.is_seasonal

    def total(day: np.ndarray, option: np.ndarray, value: np.ndarray) -> np.ndarray:
        return np.bincount(day * 2 + seasonal[option], weights=value, minlength=2 * n)

    day, cell, units, revenue = sales.from_start(raw.sales, "cell", "units", "revenue")
    option = world.cell_option[cell]
    cost = units * world.cell_unit_cost[cell]
    g = {"revenue": total(day, option, revenue), "units": total(day, option, units), "cost": total(day, option, cost)}
    continuous = {"option_id": np.array(world.option_id, object)[~seasonal].tolist()}
    for i, part in enumerate(slices):
        b, e = (day_index(t) - start for t in part)
        inside = (day >= b) & (day <= e)
        continuous[f"gross_profit_{i}"] = np.bincount(option[inside], weights=(revenue - cost)[inside], minlength=len(seasonal))[~seasonal].tolist()
    day, cell, units = sales.from_start(raw.lost, "cell", "units")
    g["lost_units"] = total(day, world.cell_option[cell], units)
    day, source, destination, product, units = sales.from_start(raw.shipments, "source", "destination", "product", "units")
    x = (source < 0) & (destination >= 0)
    g["shipped_units"] = total(day[x], world.product_option[product[x]], units[x])
    return {"daily": {"date": np.repeat(dates.strftime("%Y-%m-%d"), 2).tolist(), "group": list(GROUPS) * n,
                      **{k: (v.astype(np.int64) if k.endswith("units") else v).tolist() for k, v in g.items()}},
            "continuous_option": continuous}


def group(record: Mapping, name: str | None) -> dict:
    """One group of the record (`None`: both), in the form `sales.annual` and `aggregate.sales_table` read."""
    g = pd.DataFrame(record["daily"]).rename(columns={"group": "channel"})
    return {"signature": record["signature"], "daily": (g if name is None else g[g.channel == name].reset_index(drop=True)).to_dict("list")}


def job(v: Vector, last_day: str, path: int, slices: Sequence[tuple[str, str]], target: Path, a0: Path | None = None, equal: bool = False,
        recorded: Path | None = None, scale: str = sales_engine.FULL) -> None:
    """One run, its checks and its record; if a check fails no file is written.

    Without `a0` the engine itself runs, and its orders and `fingerprint` go into the record; with it the orders of that record are
    replayed. `equal`: the outcome must be A0 itself, in every table. `recorded`: the stored sales run of the same days, which must agree
    day by day."""
    first = None if a0 is None else read_json(a0)
    world = sales_engine.world(scale)
    s = sales.scenario(v.identity, world, dict(v.days), dict(v.late))
    raw = sales.simulate(s, world, last_day, path) if first is None else replay(s, world, last_day, path, first["orders"])
    if raw.conservation_gap(world).any():
        raise RuntimeError("goods are not conserved: what came in is not equal to what was sold and what is left")
    record = {"signature": s.signature, "path": path, **summarise(raw, world, last_day, slices)}
    orders = raw.continuous_orders()
    if first is None:
        record |= {"orders": orders, "fingerprint": raw.fingerprint()}
    elif orders != first["orders"]:
        raise RuntimeError("the continuous orders are not the same as A0's")
    if equal and (own := raw.fingerprint()) != first["fingerprint"]:
        raise RuntimeError(f"A0 run with its own orders is not the engine itself: {[t for t, x in own.items() if x != first['fingerprint'][t]]}")
    if recorded is not None:
        check_days(record, read_json(recorded))
    write_json(record, target)
    del raw
    gc.collect()
