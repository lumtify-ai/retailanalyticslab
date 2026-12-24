"""Search time by shelf level, estimated from the warehouse's own tour records.

A record gives the duration, the walk and the units of a tour, not its lines. The lines of a tour come from Lumoda's rule today
(`warehouse_picking.arms.k0_lumoda`): the tour (`date`, `tour_no`) of the plan built from the same orders is the tour in the record;
a single tour whose lines or units do not match is a `ValueError`.

    duration (sec) = walk (m) × a + units × b + Σ lines on level s × c_s

Least squares, no intercept. Only tours that start while at most `ACTIVE_LIMIT` people are working are used: in a crowd everyone
slows down, and that slowness would get into the coefficients. With few people it is not zero either; the coefficients carry it.

This is the only slotting module that reads `picking_actual`, and it reads the history window only (`constants.HISTORY`; anything
beyond is a `ValueError`). The coefficients are not compared with the engine's constants, nor corrected.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from warehouse_picking.arms import k0_lumoda
from warehouse_picking.inputs import arm_input
from warehouse_picking.plan import start_flags

from .constants import HISTORY
from .engine import PICKING_ACTUAL_FILE

TABLE = "picking_actual"
ACTIVE_LIMIT = 4
LEVELS = (1, 2, 3, 4)
COLUMNS = ["date", "tour_no", "start_min", "end_min", "lines", "units", "walk_m", "active_tours"]


class Estimate(NamedTuple):
    level_sec: tuple[float, ...]  # search per line on levels 1–4
    walk_sec_m: float             # walking per metre
    unit_sec: float               # picking per unit
    tour: int                     # tours used in the estimate
    r2: float                     # 1 − residual squares / squares around the mean


def _in_history(window) -> tuple[pd.Timestamp, pd.Timestamp]:
    start, end = map(pd.Timestamp, window)
    if start < pd.Timestamp(HISTORY[0]) or end > pd.Timestamp(HISTORY[1]):
        raise ValueError(f"nothing outside the history window can be read: {start.date()} … {end.date()}")
    return start, end


def read_tours(window=HISTORY, file_: Path = PICKING_ACTUAL_FILE) -> pd.DataFrame:
    """Of the published tours, only the days of the window."""
    start, end = _in_history(window)
    return pd.read_parquet(file_, columns=COLUMNS, filters=[("date", ">=", start), ("date", "<=", end)])


def _plan_tours(data, start, end) -> pd.DataFrame:
    """The tours of Lumoda's plan: `date, tour_no, lines_p, units_p` and the lines per level (`s1` … `s4`)."""
    g = arm_input(data, start, end)
    p = k0_lumoda(g)
    new = start_flags(p.date.to_numpy(), p.tour_no.to_numpy())
    tour, n = np.cumsum(new) - 1, int(new.sum())
    level = g.location.level.to_numpy()[p.location_id.cat.codes.to_numpy()]
    return p.loc[new, ["date", "tour_no"]].reset_index(drop=True).assign(
        lines_p=np.bincount(tour), units_p=np.bincount(tour, weights=p.units).astype(np.int64),
        **{f"s{s}": np.bincount(tour[level == s], minlength=n) for s in LEVELS})


def estimate(data, window=HISTORY) -> Estimate:
    """`data`: Lumoda's published tables and `TABLE` (`read_tours`). Tours outside the window are not read."""
    start, end = _in_history(window)
    t = data.tables[TABLE]
    t = t.loc[(t.date >= start) & (t.date <= end), COLUMNS]
    x = t.merge(_plan_tours(data, start, end), how="outer", on=["date", "tour_no"], validate="1:1")
    if (off := (x.lines != x.lines_p) | (x.units != x.units_p)).any():
        sample = x.loc[off, ["date", "tour_no", "lines", "lines_p", "units", "units_p"]].head(3).to_dict("records")
        raise ValueError(f"{int(off.sum())} tours do not match the plan: {sample}")

    x = x[x.active_tours <= ACTIVE_LIMIT]
    a = x[["walk_m", "units", *(f"s{s}" for s in LEVELS)]].to_numpy(float)
    duration = (x.end_min - x.start_min).to_numpy(float) * 60
    k, _, rank, _ = np.linalg.lstsq(a, duration, rcond=None)
    if rank < a.shape[1]:
        raise ValueError(f"{len(x)} tours are not enough to tell the six coefficients apart")
    r2 = 1 - ((duration - a @ k) ** 2).sum() / ((duration - duration.mean()) ** 2).sum()
    return Estimate(tuple(map(float, k[2:])), float(k[0]), float(k[1]), len(x), float(r2))
