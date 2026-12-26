"""What a delivery day is worth in sales: the same simulation of Lumoda, only the road of the goods from the DC to the store has
changed.

A run starts in July 2022 and all of Lumoda's rules are the same. The engine reads the road both ways from the same day: goods that go
back to the DC from a store whose delivery day changed also take that many days. An unannounced delay does not change the way back
(`sales_engine`).

A FULL run takes close to three minutes and 7 GB of memory; the engine's output is not kept, `run` returns a small summary.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import constants as c
from . import sales_engine as se
from .sales_engine import START, Run, World, day_index

DAY_KM = {1: 100.0, 2: 500.0, 3: 1000.0}  # the engine reads the delivery day from the distance to the DC, at most 3
MOST_DAYS = 5  # the longest road through a cross-dock: 3 + 3 − 1. The engine's calendar reaches 8 days past the horizon
CHANNELS = ("store", "online")


@dataclass(frozen=True)
class Scenario:
    """Delivery day (1–`MOST_DAYS`) and unannounced delay (days) per store; in the world's store order, online included."""

    name: str
    days: tuple[int, ...]
    late: tuple[int, ...]

    @property
    def signature(self) -> str:
        """The same vectors have the same signature, whatever the name: the run is shared."""
        return hashlib.sha256(repr((self.days, self.late)).encode()).hexdigest()[:16]


def check(days: Iterable, late: Iterable) -> None:
    """`ValueError` for days that cannot be run. It needs no world: the runner tries every vector with this before it measures."""
    days, late = list(days), list(late)
    if any(int(x) != x for x in (*days, *late)):
        raise ValueError("a day must be a whole number")
    if not all(1 <= g <= MOST_DAYS for g in days) or any(x < 0 for x in late):
        raise ValueError(f"the delivery day must be 1–{MOST_DAYS}, a delay cannot be below zero")


def scenario(name: str, world: World, days: Mapping[str, int] | None, late: Mapping[str, int] | None) -> Scenario:
    """A store that is not given has its published day and is on time. Online sells from the DC: its day does not change even if given."""
    days, late = ({} if x is None else dict(x) for x in (days, late))  # `measure.day_vector` returns a Series
    if not days.keys() | late.keys() <= set(world.store_id):
        raise ValueError("a store that is not in the world")
    g = _vector(world, se.road_days(world.dc_km), days)
    x = _vector(world, np.zeros(len(world.store_id)), late)
    check(g, x)
    return Scenario(name, tuple(map(int, g)), tuple(map(int, x)))


def _vector(world: World, default: np.ndarray, given: Mapping[str, int]) -> list:
    return [v if online else given.get(store, v) for store, online, v in zip(world.store_id, world.is_online, default)]


def road(scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """(the distance from which the engine reads the day, the days beyond its longest road), per store."""
    short = [min(g, max(DAY_KM)) for g in scenario.days]
    return np.array([DAY_KM[g] for g in short]), np.array(scenario.days) - short


def demand_seed(path: int) -> int | None:
    """Path 0 is the published demand, path p the seed `base + p`."""
    return c.DEMAND_SEED_BASE + path if path else None


def simulate(scenario: Scenario, world: World, last_day, path: int) -> Run:
    """The scenario's raw output, `last_day` included. `world` does not change."""
    n = day_index(last_day) + 1
    if not day_index(START) < n <= world.n_days:
        raise ValueError(f"the last day is outside the simulation: {last_day}")
    km, extra = road(scenario)
    return se.simulate(world, km, n, demand_seed(path), np.array(scenario.late), extra)


def run(scenario: Scenario, world: World, last_day, path: int) -> dict:
    """Runs and summarises (`summarise`); written to JSON as it is. It carries no name: arms with the same signature share the record."""
    return {"signature": scenario.signature, "path": path} | summarise(simulate(scenario, world, last_day, path), world, last_day)


def from_start(frame: pd.DataFrame, *columns: str) -> list[np.ndarray]:
    """The day (0 = the first published day) and the columns of the rows from the start of the published period."""
    start, day = day_index(START), frame["day"].to_numpy()
    inside = day >= start
    return [day[inside] - start, *(frame[c].to_numpy()[inside] for c in columns)]


def summarise(raw: Run, world: World, last_day) -> dict:
    """Two tables (column -> list) from the engine's output, from the start of the published period to `last_day`.

    `daily`: for every day and channel (store, online) `revenue`, `units`, `cost` (units × purchase price; returns are negative in all
    three), `lost_units` (demand not met) and `shipped_units` (left the DC for the stores that day). `store`: per store and calendar year
    `gross_profit`, brought to 365 days from the `days` run in that year. The years are calendar years, not the window: the sum over the
    stores does not give `gross_profit(record, CAL)` (CAL starts on 2 January).
    """
    dates = pd.date_range(START, last_day)
    n, n_stores = len(dates), len(world.store_id)

    def total(day: np.ndarray, online: np.ndarray, value: np.ndarray) -> np.ndarray:
        return np.bincount(day * 2 + online, weights=value, minlength=2 * n)

    day, cell, units, revenue = from_start(raw.sales, "cell", "units", "revenue")
    cost = units * world.cell_unit_cost[cell]
    online = world.cell_online[cell]
    g = {"revenue": total(day, online, revenue), "units": total(day, online, units), "cost": total(day, online, cost)}

    years, year = np.unique(dates.year, return_inverse=True)
    profit = np.bincount(year[day] * n_stores + world.cell_store[cell], weights=revenue - cost,
                         minlength=len(years) * n_stores)
    year_days = np.repeat(np.bincount(year), n_stores)

    day, cell, units = from_start(raw.lost, "cell", "units")
    g["lost_units"] = total(day, world.cell_online[cell], units)
    day, source, destination, units = from_start(raw.shipments, "source", "destination", "units")
    from_dc = (source < 0) & (destination >= 0)
    g["shipped_units"] = total(day[from_dc], np.zeros(from_dc.sum(), dtype=np.int64), units[from_dc])

    return {
        "daily": {"date": np.repeat(dates.strftime("%Y-%m-%d"), 2).tolist(), "channel": list(CHANNELS) * n,
                  **{k: (v.astype(np.int64) if k.endswith("units") else v).tolist() for k, v in g.items()}},
        "store": {"store_id": list(world.store_id) * len(years),
                  "year": np.repeat(years, n_stores).tolist(), "days": year_days.tolist(),
                  "gross_profit": (profit * 365 / year_days).tolist()},
    }


def annual(record: Mapping, window: tuple[str, str]) -> dict[str, float]:
    """The daily totals of the window (both ends included), stores + online, brought to 365 days."""
    g = pd.DataFrame(record["daily"])
    start, end = (pd.Timestamp(t) for t in window)
    if not pd.Timestamp(g.date.iloc[0]) <= start <= end <= pd.Timestamp(g.date.iloc[-1]):
        raise ValueError(f"the window is outside the run: {window}")
    inside = g.date.between(f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}")
    return (g[inside].drop(columns=["date", "channel"]).sum() * 365 / ((end - start).days + 1)).to_dict()


def gross_profit(record: Mapping, window: tuple[str, str]) -> float:
    """Annual gross profit: revenue − units × purchase price, net of returns, stores + online."""
    y = annual(record, window)
    return y["revenue"] - y["cost"]
