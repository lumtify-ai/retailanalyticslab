"""The scene of the story, the demo, and the days of the late orders.

The scene and the demo are two ordinary days chosen from the headline window, in the published world (path 0). `late_days`
describes every day of the window: on which days do late online orders pile up, and what was the roster doing that day.

The days are chosen without looking at results: the scene is the day whose number of online orders is nearest to the
window's Monday median, the demo the one nearest to the weekday median (the earlier on ties). A day's measurement is of the
orders picked that day under the plan of its chunk; the tours are the same as in the large run. It produces only numbers
and builds no sentences.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import measure, chunk
from . import constants as s
from .engine import ONLINE_CUTOFF_MIN
from .setting import Setting
from .inputs import ONLINE, day_index
from .batching import order_volume
from .arms import ARMS
from .plan import CART_LIMIT
from .proximity import day_ends
from .walking import LENGTH_DM, SPUR_DM, AISLE_DM, BAY_DM, DISPATCH_DM, shortest_m

if TYPE_CHECKING:
    from .runner import Runner

NEAR_BAYS = 3  # the slots of the orders in the example are in one aisle, at most this many bays apart
CLUSTER_ARMS = ("K0", "K2", "K3", "K4", "K5")  # arms for which the number of separate tours the example's orders are spread over is counted
DEMO_HOURS = range(7, 15)  # after 06:00, when the store work is released, and before the last hour before the cutoff


def nearest_to_median(count_: pd.Series) -> tuple[pd.Timestamp, float]:
    """Index of the value nearest to the median (the first on ties), and the median."""
    m = float(count_.median())
    return (count_ - m).abs().idxmin(), m


def day_counts(k: Runner, window: str, field_: str) -> pd.Series:
    d = k.ledger(window)["chunks"].values()
    return pd.Series([n for p in d for n in p[field_]], index=pd.to_datetime([g for p in d for g in p["day"]]))


def day_measurement(k: Runner, window: str, day: pd.Timestamp, arm: str, setting: Setting) -> measure.Detail:
    """The tours the arm picks that day, on path 0. The `lines` attribute holds the plan's lines of that day (`bay`,
    `aisle`, `volume`: of the order)."""

    p = next(p for p in k.chunks[window] if p.start <= day <= p.end)
    data, g = chunk.chunk_input(p, k.read)
    batch = chunk.BatchLedger(k.folder / "batches" / k.batch_key / window / f"{p.name}.npz")
    plan = chunk.chunk_plan(ARMS[arm], setting, p, g, k.ledger(window), batch.batcher(arm))
    plan = plan[plan.date == day].reset_index(drop=True)
    a = measure.detailed(plan, chunk.plan_data(data, plan, chunk.Chunk(day, day, p.window), s.SORTING_SEC), 0)
    slot = g.location.iloc[measure._position(g.location.location_id, plan.location_id)]
    a.tour.attrs["lines"] = plan.assign(
        pick_order_id=plan.pick_order_id.astype(object), location_id=plan.location_id.astype(object), x=slot.x.to_numpy(), y=slot.y.to_numpy(),
        volume=order_volume(g)[measure._position(g.order.pick_order_id, plan.pick_order_id)],
        aisle=np.searchsorted(AISLE_DM, np.rint(slot.x.to_numpy() * 10)), bay=np.searchsorted(BAY_DM, np.rint(slot.y.to_numpy() * 10)))
    return a


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------


def _example(k0: measure.Detail) -> tuple[dict | None, int]:
    """On Lumoda's day, single-line orders released within the same hour, in the same aisle at most `NEAR_BAYS` bays apart,
    and picked on separate tours: the largest cluster (on ties the earlier hour, the aisle further left, the bay nearer the
    front) and the number of disjoint clusters of at least three orders. `orders` and the single tour are the cluster's first
    orders by release that fit one tour (`MAX_ORDERS`) and the cart; `cluster_size` is the cluster itself."""

    t, st = k0.tour, k0.tour.attrs["lines"]
    single = t[~t.store & (t.lines == 1)].merge(st[["tour_no", "pick_order_id", "product_id", "location_id", "x", "y", "aisle", "bay", "volume"]], on="tour_no")
    day = t.date.iloc[0]
    e = k0.order[k0.order.date == day]
    single = single.merge(e[["pick_order_id", "release_min"]], on="pick_order_id")
    single = single[single.release_min >= 360].assign(hours=lambda d: d.release_min // 60).sort_values(["hours", "aisle", "bay", "pick_order_id"])
    clusters, disjoint = [], 0
    for _, d in single.groupby(["hours", "aisle"], sort=True):
        bay, last = d.bay.to_numpy(), -1
        for a in np.unique(np.searchsorted(bay, bay)):
            b = np.searchsorted(bay, bay[a] + NEAR_BAYS, side="right")
            if b - a >= 3:
                clusters.append(d.iloc[a:b])
                if a >= last:
                    disjoint, last = disjoint + 1, b
    if not clusters:
        return None, 0
    cluster = max(clusters, key=len).sort_values(["release_min", "pick_order_id"])  # `max` gives the first of the largest
    d = cluster[(cluster.volume.cumsum() <= CART_LIMIT) & (np.arange(len(cluster)) < s.MAX_ORDERS)]
    together = float(shortest_m(np.zeros(len(d), int), d.x.to_numpy(), d.y.to_numpy(), 1)[0])
    return {"cluster_size": len(cluster), "cluster": cluster.pick_order_id.tolist(), "hours": int(d.hours.iloc[0]), "aisle": int(d.aisle.iloc[0]) + 1,
            "orders": [{"order": r.pick_order_id, "product": r.product_id, "slot": r.location_id, "bay": int(r.bay) + 1, "units": int(r.units),
                        "picker": r.picker_id, "release_min": int(r.release_min), "start_min": r.start_min, "duration_min": r.end_min - r.start_min, "metres": r.walk_m}
                       for r in d.itertuples()],
            "separate_metres": float(d.walk_m.sum()), "separate_min": float((d.end_min - d.start_min).sum()),
            "together_volume": float(d.volume.sum()), "together_earliest_min": int(d.release_min.max()),
            "together_first_waits_min": int(d.release_min.max() - d.release_min.min()), "together_metres": together, "together_walk_sec": together / s.PLAN_SPEED_M_SEC,
            "together_sorting_sec": len(d) * s.SORTING_SEC}, disjoint


def _day_summary(a: measure.Detail, shift_start: int) -> dict:
    t, day, k = a.tour, a.tour.date.iloc[0], a.breakdown
    store, online = t[t.store], t[~t.store]
    e = a.order[a.order.type == "online"]
    release = e.release_min - 1440 * (day - e.date).dt.days
    start = e.start_min - 1440 * (day - e.date).dt.days
    night, daytime = release < shift_start, release >= shift_start

    def end_of(x, f):
        return float(f(x)) if len(x) else None

    return {"tour": k["tour"], "tours_online": k["tours_online"], "tours_store": k["tours_store"], "hours": k["picker_hours"],
            "hours_store": k["hours_store"], "hours_online": k["hours_online"], "metres": k["walk_m"],
            "late_store": k["missed_cutoff_store"], "late_online": k["missed_cutoff_online"],
            "orders_per_tour": k["orders_online"] / max(len(online), 1),
            "opening_store": int((store.start_min == shift_start).sum()), "opening_online": int((online.start_min == shift_start).sum()),
            "first_online_start": end_of(online.start_min, min), "first_store_start": end_of(store.start_min, min), "last_store_end": end_of(store.end_min, max),
            "night_last_start_min": end_of(start[night], max), "daytime_wait_median_min": end_of((start - release)[daytime], np.median),
            "daytime_wait_longest_min": end_of((start - release)[daytime], max)}


def scene(k: Runner, arm: str | None) -> dict:
    """An ordinary Monday: under Lumoda's plan and under the headline arm (K5 if there is none)."""
    count_ = day_counts(k, "headline", "day_online")
    count_ = count_[count_.index.dayofweek == 0]
    day, median_ = nearest_to_median(count_)
    arm, settings = arm or "K5", k.settings()
    a = {name: day_measurement(k, "headline", day, name, settings[name]) for name in ("K0", arm)}
    _, g = chunk.chunk_input(chunk.Chunk(day, day, tuple(day_index(*k.windows["headline"])[[0, -1]])), k.read)
    start = day_ends(g.shift)[0][0]
    v = g.shift[(g.shift.weekday == 0) & (g.shift.headcount > 0)].sort_values("start_min")
    e = g.order[g.order.workday == day]
    example, cluster = _example(a["K0"])
    if example:
        t, st = a[arm].tour, a[arm].tour.attrs["lines"]
        x = st[st.pick_order_id.isin([r["order"] for r in example["orders"]])].groupby("tour_no").pick_order_id.nunique()
        t = t.set_index("tour_no").loc[x.index]
        example["headline"] = [{"start_min": r.start_min, "duration_min": r.end_min - r.start_min, "metres": r.walk_m, "order_count": int(r.order_count),
                                "lines": int(r.lines), "from_example": int(n)} for r, n in zip(t.itertuples(), x)]
        example["spread"] = {}  # all orders of the cluster: on how many separate tours, and how many together at most
        for name in CLUSTER_ARMS:
            st = (a[name] if name in a else day_measurement(k, "headline", day, name, settings[name])).tour.attrs["lines"]
            st = st[st.pick_order_id.isin(example["cluster"])]
            x = st.groupby("tour_no").pick_order_id.nunique()
            example["spread"][name] = {"order_count": int(x.sum()), "tour": len(x), "max_orders": int(x.max()),
                                       "moment": int(st.not_before_min.nunique()) if "not_before_min" in st else None}  # distinct release moments
    return {"day": f"{day:%Y%m%d}", "monday": len(count_), "online": int(count_[day]), "median_online": median_, "arm": arm,
            "shift_start": start, "roster_first": int(v.headcount[v.start_min == start].sum()),
            "roster": v[["shift", "start_min", "end_min", "headcount"]].to_dict("records"),
            "store_orders": int((~e.online).sum()), "waiting_at_opening": int((e.online & (e.effective_min < start)).sum()),
            "arms": {name: _day_summary(x, start) for name, x in a.items()}, "example": example, "example_clusters": cluster}


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def demo_total(tours: list[dict]) -> dict:
    """Total of the tours in the demo file; these are the DEMO lines of the report."""
    return {"tour": len(tours), "order_count": sum(t["n"] for t in tours), "metres": round(sum(t["m"] for t in tours), 1),
            "minutes": round(sum(t["min"] for t in tours), 2)}


def _demo_tours(a: measure.Detail, hours: int) -> tuple[list[dict], int]:
    """The online tours released within `hours` (in queue order) and the number of late orders on them."""
    day, st = a.tour.date.iloc[0], a.tour.attrs["lines"]
    e = a.order.set_index("pick_order_id")
    moment = st.pick_order_id.map(e.release_min - 1440 * (day - e.date).dt.days)
    if "not_before_min" in st:
        moment = np.maximum(moment, st.not_before_min)
    release_at = moment.groupby(st.tour_no).max()
    t = a.tour[~a.tour.store].set_index("tour_no")
    t = t[release_at[t.index].between(60 * hours, 60 * hours + 60, inclusive="left")]
    st = st[st.tour_no.isin(t.index)]
    slot = (st.aisle * len(BAY_DM) + st.bay).groupby(st.tour_no).agg(lambda x: x[x != x.shift()].tolist())
    tours = [{"g": slot[r.Index], "m": round(r.walk_m, 1), "min": round(r.end_min - r.start_min, 2), "n": int(r.order_count), "b": round(r.start_min, 1)}
             for r in t.itertuples()]
    return tours, int(e.missed_cutoff[st.pick_order_id.unique()].sum())


def demo(k: Runner, arm: str | None) -> tuple[dict, dict]:
    """(demo.json, summary for the report). An ordinary weekday, the hour whose number of released online orders is nearest
    to the median of `DEMO_HOURS`; Lumoda, K2 and the headline arm (K5 if the headline is K2 or there is none). A tour: `g`
    slots (aisle × number of bays + bay, from 0, in walking order), `m` metres, `min` duration, `n` orders, `b` start minute.
    `late` is the late orders on those tours; the period's late counts and the condition are added in the runner."""

    count_ = day_counts(k, "headline", "day_online")
    count_ = count_[count_.index.dayofweek < 5]
    day, median_ = nearest_to_median(count_)
    settings = k.settings()
    a = {name: day_measurement(k, "headline", day, name, settings[name]) for name in ("K0", "K2", "K5" if arm in (None, "K2") else arm)}
    e = a["K0"].order
    e = e[(e.type == "online") & (e.date == day)]
    hourly = pd.Series({h: int((e.release_min // 60 == h).sum()) for h in DEMO_HOURS})
    hours, hour_median = nearest_to_median(hourly)
    data, summary = {}, {}
    for name, x in a.items():
        tours, late = _demo_tours(x, hours)
        data[name], summary[name] = {"tours": tours, "late": late}, demo_total(tours) | {"late": late}
    dc = {"aisle_x": (AISLE_DM / 10).tolist(), "bay_y": (BAY_DM / 10).tolist(), "dispatch": [DISPATCH_DM / 10, -SPUR_DM / 10], "size": LENGTH_DM / 10}
    return ({"hours": int(hours), "dc": dc, "arms": data},
            {"day": f"{day:%Y%m%d}", "weekdays": len(count_), "online": int(count_[day]), "median_online": median_, "hours": int(hours),
             "orders_in_hour": int(hourly[hours]), "hour_median": hour_median, "arms": summary})


# ---------------------------------------------------------------------------
# Days of the late orders
# ---------------------------------------------------------------------------


def _day_state(day: pd.Timestamp, tour: pd.DataFrame, order: pd.DataFrame, shift: pd.DataFrame) -> dict:
    """A day's tours and orders (`tour_no`: first tour); minutes from 00:00 of that day. A "night" order is one waiting when
    the first shift opens; "before" means started before the last of the night orders has started."""

    v = shift[(shift.weekday == day.dayofweek) & (shift.headcount > 0)]
    shift_min = 1440 * (day - order.date).dt.days
    e = order.assign(release=order.release_min - shift_min, start=order.start_min - shift_min)
    online, store = e[e.type == ONLINE], tour[tour.store]
    night, daytime = online[online.release < v.start_min.min()], online[online.release >= v.start_min.min()]
    night_tours = tour[tour.tour_no.isin(night.tour_no)]
    last = night.start.max() if len(night) else -np.inf

    def hours(t):
        return float((t.end_min - t.start_min).sum() / 60)

    finish = v.end_min.max() if len(v) else 0  # on a day without shifts every tour is overtime (`measure`)
    overtime = tour[tour.start_min >= finish]
    return {
        # tours that start after the last shift has ended; `last_wave_hours`: those of them released in the last minute of the shift or later
        "after_hours": hours(overtime),
        "after_last_wave": hours(overtime[overtime.not_before_min >= finish - 1]) if "not_before_min" in tour else None,
        "hours": hours(tour), "uncongested": float(((tour.end_min - tour.start_min) * tour.multiplier).sum() / 60),
        "tour": len(tour), "active": int(tour.active_tours.sum()), "online": len(online), "late": int(online.missed_cutoff.sum()),
        # picker hours on shift up to the online cutoff
        "roster_hours": float((v.headcount * (v.end_min.clip(upper=ONLINE_CUTOFF_MIN) - v.start_min).clip(lower=0)).sum() / 60),
        "store_hours": hours(store), "store_last_end": float(store.end_min.max()) if len(store) else None,
        "late_store": int(e.missed_cutoff[e.type != ONLINE].sum()),
        "night": len(night), "night_hours": hours(night_tours), "night_late": int(night.missed_cutoff.sum()),
        "night_first_start": float(night.start.min()) if len(night) else None, "night_last_start": float(last) if len(night) else None,
        "before_store_hours": hours(store[store.start_min < last]), "before_daytime": int((daytime.start < last).sum()),
        # share of store tours whose priority comes before all the night batches; absent in an arm that sets no priority
        "priority_share": float((store.priority < night_tours.priority.min()).mean()) if "priority" in tour and len(store) and len(night) else None}


def late_chunk(p: chunk.Chunk, settings: Mapping[str, Setting], d: dict, batch_file: Path, read: chunk.Read) -> dict:
    """Per arm for the chunk's days: path -> late online orders day by day (`late`) and those released longer before the cutoff
    than the last of `LATE_MIN_EDGES` (`long_`); on path 0, the state of the days."""

    data, g = chunk.chunk_input(p, read)
    batches = chunk.BatchLedger(batch_file)
    result = {}
    for name, setting in settings.items():
        plan = chunk.chunk_plan(ARMS[name], setting, p, g, d, batches.batcher(name))
        pv = chunk.plan_data(data, plan, p, s.SORTING_SEC)
        first = plan.drop_duplicates("pick_order_id")
        first = first[["date", "tour_no"]].rename(columns={"date": "day"}).set_axis(first.pick_order_id.astype(object), axis=0)
        x = {"late": {}, "long": {}}
        for path in s.PATHS:
            a = measure.detailed(plan, pv, path)
            e = a.order.join(first, on="pick_order_id")
            late = e[(e.type == ONLINE) & e.missed_cutoff]
            for field_, q in (("late", late), ("long", late[late.cutoff_min - late.release_min > s.LATE_MIN_EDGES[-1]])):
                x[field_][path] = q.groupby("day").size().reindex(p.days, fill_value=0).tolist()
            if path == 0:
                tour = a.tour
                if extra := [c for c in ("not_before_min", "priority") if c in plan]:
                    tour = tour.merge(plan.drop_duplicates(["date", "tour_no"])[["date", "tour_no", *extra]], on=["date", "tour_no"])
                x["state"] = pd.DataFrame([_day_state(day, tour[tour.date == day], e[e.day == day], g.shift) for day in p.days],
                                          dtype=object).to_dict("list")
        result[name] = x
    return result


def fill_chunk(p: chunk.Chunk, settings: Mapping[str, Setting], d: dict, batch_file: Path, read: chunk.Read) -> dict[str, list[int]]:
    """Per arm in the chunk, the distribution of online tours by the number of orders they carry (index: orders). `release`:
    online orders by the time from release to cutoff (the bands of `LATE_MIN_EDGES`). Nothing is measured."""

    data, g = chunk.chunk_input(p, read)
    batches, e = chunk.BatchLedger(batch_file), data.tables["pick_order"]
    online = e.pick_order_id[e.type == ONLINE]
    result = {}
    for name, setting in settings.items():
        plan = chunk.chunk_plan(ARMS[name], setting, p, g, d, batches.batcher(name))[["date", "tour_no", "pick_order_id"]].drop_duplicates()
        n = plan[plan.pick_order_id.isin(online).to_numpy()].groupby(["date", "tour_no"]).size()
        result[name] = np.bincount(n, minlength=s.MAX_ORDERS + 1).tolist()
    o = e[(e.type == ONLINE) & e.pick_order_id.isin(plan.pick_order_id)]
    gap = np.searchsorted(s.LATE_MIN_EDGES, (o.cutoff_min - o.release_min).to_numpy())
    return result | {"release": np.bincount(gap, minlength=len(s.LATE_MIN_EDGES) + 1).tolist()}


def fill(k: Runner, arm: str | None) -> dict[str, list[int]]:
    """The online tours in the headline window of K2, of K3, which batches by wave, and of the headline arm (K5 if there is none),
    by number of orders; `release`: the window's online orders by how long before the cutoff they were released."""

    settings = {name: k.settings()[name] for name in dict.fromkeys(("K2", "K3", arm or "K5"))}
    d = k.ledger("headline")["chunks"]
    result = k._run("fill", [(p.name, d[p.name]["online"], (fill_chunk, p, settings, {"chunks": {p.name: d[p.name]}},
                                                            k.folder / "batches" / k.batch_key / "headline" / f"{p.name}.npz", k.read))
                             for p in k.chunks["headline"]])
    return {name: np.sum([r[name] for r in result.values()], axis=0).tolist() for name in (*settings, "release")}


def late_days(k: Runner, arm: str | None) -> dict:
    """Lumoda and the headline arm (K5 if there is none), every day of the headline window. The stored breakdowns are by
    half-month, so the days are measured again; the plans come from the stored batches and the totals equal the stored ones
    (the report's conservation section)."""

    settings = {name: k.settings()[name] for name in ("K0", arm or "K5")}
    d, jobs = k.ledger("headline")["chunks"], []
    for p in k.chunks["headline"]:
        batch = k.folder / "batches" / k.batch_key / "headline" / f"{p.name}.npz"
        jobs.append((p.name, d[p.name]["online"], (late_chunk, p, settings, {"chunks": {p.name: d[p.name]}}, batch, k.read)))
    result = k._run("late_days", jobs)
    ordered = [result[p.name] for p in k.chunks["headline"]]

    def add(name, field_):
        return {a: [x for r in ordered for x in r[name][field_][a]] for a in ordered[0][name][field_]}

    return {"day": [f"{x:%Y%m%d}" for p in k.chunks["headline"] for x in p.days],
            "arms": {name: {field_: add(name, field_) for field_ in ("late", "long", "state")} for name in settings}}
