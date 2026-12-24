"""Measurement: a window's tables, the layer's picking measurement and the lateness condition.

The window is cut by natural picking day (`inputs`): the tables and the measured days hold only the window's own
work, and `days` is always every day of the window. Work pushed outside the window is a `ValueError` in the engine.

`measure` adds three numbers to the layer's summary. The engine does not count waiting as hours, and delaying tours
lowers the number of tours under way at once, and with it congestion and hours; these numbers separate how much of a
gap in hours is less work and how much is less congestion:

- `waiting_hours`: the time between the moment a picker becomes free (shift start, or the end of their previous
  tour) and the start of their next tour. The gap after the last tour is not counted;
- `mean_active`: the number of tours under way when a tour starts, averaged over tours;
- `uncongested_hours`: Σ tour duration × congestion multiplier. How many hours the same tours would take with the same
  people if there were never any congestion.

`detailed` gives the tour and order tables of the same measurement and its **breakdown**. The breakdown holds only
additive numbers: days are measured independently, so adding up the breakdowns of the chunks (`chunk`) with `add_up` gives
that of the whole window. Uncongested time has three parts (walking, search + picking, sorting), and the parts are not
obtained by subtraction but computed again from the hidden truth; that they add up is a check on the measurement.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .engine import (
    EN_LAYER,
    UNIT_PICK_SEC,
    WALK_SPEED,
    WINDOW,
    LogisticsData,
    hidden_truth,
    measure_picking,
    read_seed,
    shift_roster,
)
from .inputs import DAY, ONLINE, day_index, cut_window, last_shift_end
from .plan import EPS, start_flags
from .constants import LATE_MIN_EDGES, TABLES_READ, PATHS


@dataclass
class WindowData(LogisticsData):
    """A window's `LogisticsData` and the days to measure."""
    days: pd.DatetimeIndex | None = None


# ---------------------------------------------------------------------------
# Reading and the window
# ---------------------------------------------------------------------------


def read_window(start, end, folder: Path = EN_LAYER) -> LogisticsData:
    """Only `TABLES_READ` from the published layer; orders and lines are those of orders dated `[start − 1 day, end]`.
    Enough for `arm_input` and `window_data` without reading the whole layer. The text columns of the lines are
    categorical. The line file has no date: `pick_order_id` rises with the date within a type, so the
    `pick_order_id` range per type is read first and the lines are then filtered by order."""

    days = day_index(start, end)
    p = Path(folder)
    tb = {name: pd.read_parquet(p / f"{name}.parquet") for name in TABLES_READ
          if name not in ("pick_order", "pick_line")}
    e = pd.read_parquet(p / "pick_order.parquet", filters=[
        ("date", ">=", days[0] - DAY), ("date", "<=", days[-1])])
    if not len(e):
        raise ValueError(f"no orders in the layer: {days[0].date()} … {days[-1].date()}")
    gap = e.groupby("type").pick_order_id.agg(["min", "max"])
    st = pq.read_table(p / "pick_line.parquet",
                       filters=[[("pick_order_id", ">=", a), ("pick_order_id", "<=", b)]
                                for a, b in gap.itertuples(index=False)])
    # encoded after filtering: reading as a dictionary from the file would carry the ids of the filtered lines too
    st = st.to_pandas(strings_to_categorical=True)
    inside = pd.Index(e.pick_order_id).get_indexer(st.pick_order_id) >= 0
    tb |= {"pick_order": e, "pick_line": st if inside.all() else st[inside].reset_index(drop=True)}
    return LogisticsData(tb, read_seed())


def window_data(data: LogisticsData, start, end, sorting_sec: float) -> WindowData:
    """Only the window's orders and lines (with the published columns), the other tables as they are, and the
    sorting time (`picking_setting`). `data` is not changed."""

    days = day_index(start, end)
    e, st, _ = cut_window(data, days)
    return WindowData({**data.tables, "pick_order": e.drop(columns="workday"), "pick_line": st,
                       "picking_setting": pd.DataFrame({"sorting_sec": [float(sorting_sec)]})},
                      data.seed, days)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def waiting_hours(tour: pd.DataFrame, shift: pd.DataFrame, picker: pd.DataFrame) -> float:
    """Total waiting, in hours, from the tour table (`date, picker_id, start_min, end_min`) (module docstring)."""
    roster = shift_roster(shift, picker)
    t = pd.DataFrame({"date": tour.date, "weekday": tour.date.dt.dayofweek,
                      "picker_id": tour.picker_id, "start": tour.start_min, "end": tour.end_min})
    t = t.merge(roster[["weekday", "picker_id", "start_min"]], how="left", validate="m:1",
                on=["weekday", "picker_id"])
    t = t.sort_values(["date", "picker_id", "start"], kind="stable")
    freed = t.groupby(["date", "picker_id"], sort=False).end.shift().fillna(t.start_min)
    return float((t.start - freed).sum(skipna=False) / 60)


def measure(plan: pd.DataFrame, wdata: WindowData, path: int) -> dict:
    """Measures the plan on every day of the window, on `path`: the summary of `measure_picking` plus `waiting_hours`,
    `mean_active`, `uncongested_hours` (module docstring)."""

    o = measure_picking(plan, wdata, path, days=wdata.days)
    active = o.tour.active_tours.to_numpy()
    multiplier = hidden_truth(path, wdata.seed).congestion_multiplier(active)
    duration = (o.tour.end_min - o.tour.start_min).to_numpy()
    return {**o.summary,
            "waiting_hours": waiting_hours(o.tour, wdata.tables["shift"], wdata.tables["picker"]),
            "mean_active": float(np.mean(active)),
            "uncongested_hours": float((duration * multiplier).sum() / 60)}


@dataclass(frozen=True, eq=False)
class Detail:
    """`tour`: the engine's tour table plus `order_count` (orders on the tour), `store`, `multiplier` (congestion) and
    the uncongested seconds `walk_sec`, `search_pick_sec`, `sorting_sec`. `order`: the engine's order table plus `start_min`
    (start of its first tour, from the order's date) and `single` (no other order on its tour). `breakdown`: additive numbers."""

    tour: pd.DataFrame
    order: pd.DataFrame
    breakdown: dict


def _position(key, value: pd.Series) -> np.ndarray:
    """Positions of `value` in `key`; for a categorical column only the categories are looked up."""
    if isinstance(value.dtype, pd.CategoricalDtype):
        return pd.Index(key).get_indexer(value.cat.categories)[value.cat.codes.to_numpy()]
    return pd.Index(key).get_indexer(value)


def detailed(plan: pd.DataFrame, wdata: WindowData, path: int) -> Detail:
    """Measures the plan like `measure`. The plan must be in (`date`, `tour_no`, `sequence`) order (`ValueError`)."""
    o, tb = measure_picking(plan, wdata, path, days=wdata.days), wdata.tables
    t, truth = o.tour, hidden_truth(path, wdata.seed)
    line_date, tour_no, sequence = (plan[c].to_numpy() for c in ("date", "tour_no", "sequence"))
    new = start_flags(line_date, tour_no)
    ti, first = np.cumsum(new) - 1, np.flatnonzero(new)
    if (len(first) != len(t) or (tour_no[first] != t.tour_no.to_numpy()).any()
        or (line_date[first] != t.date.to_numpy()).any() or (np.diff(sequence)[~new[1:]] <= 0).any()):
        raise ValueError("the plan is not in tour and sequence order")

    # parts per tour
    e, loc, headcount = tb["pick_order"], tb["dc_location"], tb["picker"]
    line_order, slot = _position(e.pick_order_id, plan.pick_order_id), _position(loc.location_id, plan.location_id)
    day = ((t.date.to_numpy() - WINDOW[0].to_datetime64()) // DAY).astype(np.int64)
    week = t.date.dt.dayofweek.to_numpy()
    roster = shift_roster(tb["shift"], headcount)
    shift_start = np.full((7, int(headcount.picker_no.max()) + 1), np.nan)
    shift_start[roster.weekday, roster.picker_no] = roster.start_min
    no = headcount.picker_no.to_numpy()[_position(headcount.picker_id, t.picker_id)]
    speed = truth.picker_speed(day, no, np.floor(t.start_min.to_numpy() - shift_start[week, no]))
    search = truth.search_sec(loc.level.to_numpy()[slot], day[ti], loc.location_no.to_numpy()[slot])
    unique_pairs = np.unique(ti * np.int64(len(e)) + line_order)  # (tour, order) pairs
    pair_tour, pair_order = unique_pairs // len(e), unique_pairs % len(e)
    order_count = np.bincount(pair_tour)
    sorting = tb["picking_setting"].sorting_sec.iloc[0] * t.lines.to_numpy() * (order_count > 1)
    tour = t.assign(order_count=order_count, store=~(e.type == ONLINE).to_numpy()[line_order[first]],
                    multiplier=truth.congestion_multiplier(t.active_tours.to_numpy()),
                    walk_sec=t.walk_m / WALK_SPEED / speed,
                    search_pick_sec=np.bincount(ti, weights=search) + t.units * UNIT_PICK_SEC / speed, sorting_sec=sorting / speed)

    # the order's first tour: the pairs are in tour order, so writing them backwards leaves the first
    first_tour = np.full(len(e), -1)
    first_tour[pair_order[::-1]] = pair_tour[::-1]
    first_tour = first_tour[_position(e.pick_order_id, o.order.pick_order_id)]
    shift_min = (t.date.to_numpy()[first_tour] - o.order.date.to_numpy()) // DAY
    order = o.order.assign(start_min=t.start_min.to_numpy()[first_tour] + 1440 * shift_min, single=order_count[first_tour] == 1)
    return Detail(tour, order, _breakdown(tour, order, line_order, ti, o.summary, tb))


def _breakdown(tour: pd.DataFrame, order: pd.DataFrame, line_order: np.ndarray, ti: np.ndarray, summary: dict, tb: Mapping) -> dict:
    hours = (tour.end_min - tour.start_min).to_numpy() / 60
    store, week = tour.store.to_numpy(), tour.date.dt.dayofweek.to_numpy()
    night = tour.start_min.to_numpy() >= last_shift_end(tb["shift"])[week]
    online = order[order.type == ONLINE]
    late = online[online.missed_cutoff]
    rest = (late.cutoff_min - late.release_min).to_numpy()
    e = tb["pick_order"]
    o_online = (e.type == ONLINE).to_numpy()
    o_lines = np.bincount(line_order, minlength=len(e))
    first_line = np.empty(len(e), np.int64)  # any line of the order: for the day it is picked
    first_line[line_order] = ti
    o_week = week[first_line]

    def weekly(day, weight=None):
        return np.bincount(day, weights=weight, minlength=7).tolist()

    return {
        **{name: summary[name] for name in ("day", "tour", "tours_online", "tours_store", "lines", "units", "order", "orders_online",
                                            "orders_store", "picker_hours", "missed_cutoff_store", "missed_cutoff_online",
                                            "overtime_tours", "walk_m")},
        "lines_online": int(o_lines[o_online].sum()),
        "single_line_online": int((o_lines[o_online] == 1).sum()),
        "single_order_tours": int((~store & (tour.order_count.to_numpy() == 1)).sum()),
        "hours_store": float(hours[store].sum()), "hours_online": float(hours[~store].sum()),
        "hours_1_5": float(hours[tour.lines.to_numpy() <= 5].sum()),
        "walk_m_online": float(tour.walk_m.to_numpy()[~store].sum()),
        "uncongested_hours": float((hours * tour.multiplier.to_numpy()).sum()),
        "walk_hours": float(tour.walk_sec.sum() / 3600), "search_pick_hours": float(tour.search_pick_sec.sum() / 3600),
        "sorting_hours": float(tour.sorting_sec.sum() / 3600),
        "waiting_hours": waiting_hours(tour, tb["shift"], tb["picker"]),
        "active_total": int(tour.active_tours.sum()),
        "started_after_tours": int(night.sum()), "started_after_hours": float(hours[night].sum()),
        # could not have started earlier: on its own, started the minute it was released, and still late
        "unavoidable_late": int((late.single & (late.start_min - late.release_min < 1e-6)).sum()),
        "late_release_gap": np.bincount(np.searchsorted(LATE_MIN_EDGES, rest), minlength=len(LATE_MIN_EDGES) + 1).tolist(),
        "online_by_hour": np.bincount(online.release_min.to_numpy() // 60, minlength=24).tolist(),
        "week_days": weekly(pd.DatetimeIndex(tour.date.unique()).dayofweek), "week_hours": weekly(week, hours),
        "week_tours": weekly(week), "week_online": weekly(o_week[o_online]), "week_store": weekly(o_week[~o_online]),
    }


def add_up(breakdowns: Sequence[Mapping]) -> dict:
    """Sum of the breakdowns of separate days. Lists element by element; the keys must be the same."""
    if not breakdowns or any(k.keys() != breakdowns[0].keys() for k in breakdowns):
        raise ValueError("no breakdowns to add up, or their keys differ")

    def t(x):
        if isinstance(x[0], list):
            return [t(y) for y in zip(*x, strict=True)]
        return math.fsum(x) if any(isinstance(y, float) for y in x) else sum(x)

    return {name: t([k[name] for k in breakdowns]) for name in breakdowns[0]}


def published_summary(k0: pd.DataFrame, wdata: WindowData, folder: Path = EN_LAYER) -> dict:
    """From the published `picking_actual`, without running the measurement engine: the window's number of tours, hours
    and walking, and the late orders from the ends of the tours of the K0 plan (`date`, `tour_no`)."""

    y = pd.read_parquet(Path(folder) / "picking_actual.parquet",
                        columns=["date", "tour_no", "start_min", "end_min", "walk_m"],
                        filters=[("date", ">=", wdata.days[0]), ("date", "<=", wdata.days[-1])])
    e = wdata.tables["pick_order"]
    lines = k0[["date", "tour_no"]].merge(y, how="left", on=["date", "tour_no"], validate="m:1")
    i = _position(e.pick_order_id, k0.pick_order_id)
    finish = np.full(len(e), -np.inf)
    np.maximum.at(finish, i, lines.end_min.to_numpy() + 1440 * ((lines.date.to_numpy() - e.date.to_numpy()[i]) // DAY))
    if np.isnan(finish).any():
        raise ValueError("a K0 tour that is not in the published table")
    late, online = finish > e.cutoff_min.to_numpy() + EPS, (e.type == ONLINE).to_numpy()
    return {"tour": len(y), "picker_hours": float((y.end_min - y.start_min).sum() / 60), "walk_m": float(y.walk_m.sum()),
            "missed_cutoff_store": int((late & ~online).sum()), "missed_cutoff_online": int((late & online).sum())}


# ---------------------------------------------------------------------------
# Condition
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Condition:
    passed: bool                   # on every path neither late count exceeded Lumoda's
    paths_held: int                # number of paths on which neither exceeded it
    excess_store: dict[int, int]   # path that exceeded -> by how many late store orders it exceeded Lumoda
    excess_online: dict[int, int]   # path that exceeded -> by how many late online orders


def condition(arm: pd.DataFrame, lumoda: pd.DataFrame, paths: Sequence[int] = PATHS) -> Condition:
    """The lateness condition. `arm` and `lumoda` are `measure` summaries per path (index: path; `missed_cutoff_store`,
    `missed_cutoff_online`). Stores and online are tested separately: an excess in one is not offset by a shortfall in the
    other. Both summaries must cover exactly `paths`, and no late count may be missing (NaN) (`ValueError`)."""

    expected = sorted(paths)
    for name, d in (("arm", arm), ("Lumoda", lumoda)):
        if not expected or sorted(d.index) != expected:
            raise ValueError(f"{name} paths {list(d.index)}, expected {expected}")
        if d[["missed_cutoff_store", "missed_cutoff_online"]].isna().any(axis=None):
            raise ValueError(f"missing late count: {name}")

    def excess(column: str) -> dict[int, int]:
        gap = (arm[column] - lumoda[column].reindex(arm.index)).sort_index()
        return {int(y): int(f) for y, f in gap.items() if f > 0}

    m, o = excess("missed_cutoff_store"), excess("missed_cutoff_online")
    over = m.keys() | o.keys()
    return Condition(passed=not over, paths_held=len(arm) - len(over), excess_store=m, excess_online=o)


# ---------------------------------------------------------------------------
# Headline
# ---------------------------------------------------------------------------

OnPaths = Mapping[int, Mapping]  # path -> breakdown


def condition_on_paths(arm: OnPaths, lumoda: OnPaths) -> Condition:
    return condition(pd.DataFrame(dict(arm)).T, pd.DataFrame(dict(lumoda)).T)


def median_(o: OnPaths, field_: str = "picker_hours") -> float:
    return statistics.median(x[field_] for x in o.values())


def headline_arm(summaries: Mapping[str, OnPaths]) -> tuple[str | None, list[str]]:
    """The arms that pass the condition on all five paths (Lumoda excluded) in order of median hours, and the first of them; `None` if none passes."""
    passing = [name for name, o in summaries.items() if name != "K0" and condition_on_paths(o, summaries["K0"]).passed]
    passing.sort(key=lambda name: (median_(summaries[name]), name))
    return (passing[0] if passing else None), passing
