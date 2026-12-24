"""The scene of the story, the transition night, how the lines spread over the shelves, and the demo. None of them chooses an arm, a setting or a headline.

- `scene`: on which level Lumoda keeps the products wanted most. **The rule** was written without looking at the results: the unit is product × period
  (Lumoda does not move products within a period); of the T-shirts that stay on the top level all period, the one with the most pick lines in that period
  (on ties the earlier period, then the product code). If there is no such T-shirt the same rule applies to all products and `tshirt` is false.
- `transition`: the products the arm moves on the first night of the window, and those of them with no lines expected until the end of the period.
- `spread`: the share of the lines on each level and the mean round trip per line.
- `demo`: one hour of one day, two picking methods × `DEMO_ARMS`, path 0. The day is the one whose picking hours with the full cart under Lumoda's
  slotting are nearest to the median day; the hour, the one of `DEMO_HOURS` with the most online orders released (the earlier on ties). The tours are the
  online tours released within that hour (as in the picking case's demo).

The measuring functions build the plan of `chunk.measure_chunk`. They produce numbers only, no sentences; all are called at the end of the run
(`runner.block_measure`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from warehouse_picking import chunk as pchunk
from warehouse_picking import measure as pmeasure
from warehouse_picking.constants import SORTING_SEC
from warehouse_picking.story import demo_total, nearest_to_median
from warehouse_picking.walking import AISLE_DM, BAY_DM, DISPATCH_DM, LENGTH_DM, SPUR_DM

from . import chunk, measure, moving, side, slotting
from .arms import Context
from .distance import round_trip_m
from .engine import PRODUCT_FILE

ONE_DAY = slotting.ONE_DAY
TSHIRT, TOP_LEVEL = "T-shirt", 4
TOP_SHARE = 0.2  # "the fifth of the products wanted most"
NAME_COLUMNS = ["model_name", "gender", "subcategory", "colour", "size", "line"]
DEMO_ARMS = ("S0", "S1", "S2")
DEMO_HOURS = range(10, 15)  # between 10:00 and 15:00


def product_names(file_: Path = PRODUCT_FILE) -> pd.DataFrame:
    """What the reader is told a product is: `NAME_COLUMNS`, indexed by `product_id`."""
    return pd.read_parquet(file_, columns=["product_id", *NAME_COLUMNS]).set_index("product_id")


def _day(t) -> str:
    return f"{pd.Timestamp(t):%Y%m%d}"


def _slots(b: Context) -> pd.DataFrame:
    return b.location.assign(round_trip_m=round_trip_m(b.location)).set_index("location_id")


def periods(b: Context) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Index]]:
    """The periods in the window, clipped to it: first day, last day, product list."""
    return [(start, min(last, b.window[1]), listing) for (start, last), listing in zip(b.ranges, b.listings, strict=True)]


def _lines(b: Context, start, last, listing) -> np.ndarray:
    """Pick lines by product (in the order of `listing`) × day, both ends included."""
    a, c = b.daily.days.searchsorted([start, last + ONE_DAY])
    return b.daily.lines[b.daily.position(listing), a:c]


def _top_share(lines: np.ndarray) -> float:
    """Share of the lines of the `TOP_SHARE` of products with the most lines."""
    x = np.sort(lines)[::-1]
    return float(x[:round(len(x) * TOP_SHARE)].sum() / x.sum())


# ---------------------------------------------------------------------------
# Warehouse, spread, transition
# ---------------------------------------------------------------------------


def dc(b: Context) -> dict:
    """The pick slots and their round trips from the dispatch area; the mean per aisle."""
    g = _slots(b)
    m = g.round_trip_m
    return {"slots": len(g), "aisles": int(g.aisle.nunique()), "bays": int(g.bay.nunique()), "levels": int(g.level.nunique()), "slots_per_level": int(g.slot.nunique()),
            "round_trip_m": {"shortest": float(m.min()), "median": float(m.median()), "longest": float(m.max())},
            "periods": [{"start": _day(start), "end": _day(last), "days": (last - start).days + 1, "products": len(listing)} for start, last, listing in periods(b)]}


def spread(b: Context, d: pd.DataFrame) -> dict:
    """The shares of the window's lines by level under the slotting `d`, and the mean round trip per line."""
    x = side.slot_lines(d, measure.window_daily(b.daily, b.window))
    g = _slots(b).loc[x.index]
    share = x.groupby(g.level.to_numpy()).sum().reindex(range(1, TOP_LEVEL + 1), fill_value=0) / x.sum()
    return {"level": [float(p) for p in share], "round_trip_m": float((x.to_numpy() * g.round_trip_m.to_numpy()).sum() / x.sum())}


def transition(b: Context, d: pd.DataFrame) -> dict:
    """The first night of the window: products listed, those with 0 lines expected until the end of the period, those moved, and of the moved those with 0
    lines expected."""
    start, last = b.ranges[0]
    listing, old, new = b.listings[0], moving._of_day(d, start - ONE_DAY), moving._of_day(d, start)
    none = b.expected(start, last, listing) == 0
    both = old.index.intersection(new.index)
    both = both[both.isin(moving.stocked(start, b.daily.before(start).first_line_day, b.product.set_index("product_id").launch))]
    moved = both[(old[both] != new[both]).to_numpy()]
    return {"listed": len(listing), "not_expected": int(none.sum()), "moved": len(moved), "moved_not_expected": int(none[moved].sum())}


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------


def _slot_record(g: pd.DataFrame, slot: str) -> dict:
    r = g.loc[slot]
    return {"slot": slot, "aisle": int(r.aisle), "bay": int(r.bay), "level": int(r.level), "round_trip_m": float(r.round_trip_m)}


def scene(b: Context, names: pd.DataFrame, slottings: Mapping[str, Mapping[str, pd.DataFrame]] | None = None) -> dict:
    """The rule of the module docstring. `slottings`: method -> arm -> table; the slot of the chosen product on the first day of that period is written."""
    g, x, share, without, days, first_, alone = _slots(b), [], [], [], 0, np.zeros(TOP_LEVEL, int), np.zeros(TOP_LEVEL, int)
    top_lines = np.zeros(TOP_LEVEL)  # lines of each period's most wanted fifth, by level
    for i, (start, last, listing) in enumerate(periods(b)):
        daily, slot = _lines(b, start, last, listing), moving._of_day(b.lumoda, start).loc[listing]
        lines, level = daily.sum(axis=1), g.level.loc[slot].to_numpy()
        # `listing` is in product order, so a stable sort leaves ties in it
        t = pd.DataFrame({"product": listing, "period": i, "lines": lines, "slot": slot.to_numpy(), "level": level})
        t = t.sort_values("lines", ascending=False, kind="stable", ignore_index=True)
        t["rank"] = np.arange(1, len(t) + 1)
        x.append(t)
        top = t[:round(len(t) * TOP_SHARE)]
        top_lines += np.bincount(top.level - 1, weights=top.lines, minlength=TOP_LEVEL)
        share.append(_top_share(lines))
        without.append(int((lines == 0).sum()))
        filled = daily.sum(axis=0) > 0
        days += int(filled.sum())
        first_place, single = daily[:, filled].argmax(axis=0), (daily[:, filled] == daily[:, filled].max(axis=0)).sum(axis=0) == 1
        first_ += np.bincount(level[first_place] - 1, minlength=TOP_LEVEL)  # on ties the first product code
        alone += np.bincount(level[first_place[single]] - 1, minlength=TOP_LEVEL)
    x = pd.concat(x, ignore_index=True)
    top = x[x.level == TOP_LEVEL]
    tshirt = top[top["product"].map(names.subcategory) == TSHIRT]
    # periods follow one another and products are in order within a period: the first of the largest is the rule's choice
    candidates = tshirt if len(tshirt) else top
    r = candidates.loc[candidates.lines.idxmax()]
    start, last, listing = periods(b)[r.period]
    daily = _lines(b, start, last, listing)
    own = daily[listing.get_loc(r["product"])]
    rank = 1 + (daily > own).sum(axis=0)  # the rank of the day; ties share a rank
    rank[own == 0] = len(listing)
    busiest = int(own.argmax())
    whole = x.groupby("product").lines.sum()
    # a slot on a low level and nearest the door: the shuffled order of the slots does not matter, the distance is the same
    near = g[g.level == 1].round_trip_m.idxmin()
    return {
        "tshirt": bool(len(tshirt)), "product": r["product"], "name": {a: str(names.at[r["product"], a]) for a in NAME_COLUMNS},
        "period": {"start": _day(start), "end": _day(last), "days": len(own), "products": len(listing), "lines": int(daily.sum())},
        "lines": int(r.lines), "rank": int(r["rank"]), "top_level_rank": int((top[top.period == r.period].lines > r.lines).sum()) + 1,
        "lumoda": _slot_record(g, r.slot), "near": _slot_record(g, near),
        "day": {"first": int((rank == 1).sum()), "top_ten": int((rank <= 10).sum()), "best_rank": int(rank.min()),
                "busiest_day": _day(start + busiest * ONE_DAY), "busiest_lines": int(own[busiest]), "busiest_rank": int(rank[busiest])},
        "window": {"lines": int(whole[r["product"]]), "rank": int((whole > whole[r["product"]]).sum()) + 1, "products": len(whole),
                   "levels": x[x["product"] == r["product"]].level.tolist()},
        "arms": {y: {name: _slot_record(g, moving._of_day(d, start).loc[r["product"]]) for name, d in z.items()} for y, z in (slottings or {}).items()},
        "top_share": {"periods": share, "without_lines": without, "window": _top_share(whole.to_numpy()), "level": (top_lines / top_lines.sum()).tolist()},
        "first_of_the_day": {"days": days, "level": first_.tolist(), "tied": days - int(alone.sum()), "alone": alone.tolist()},
    }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def _detailed(p: pchunk.Chunk, d: pd.DataFrame, method: str, read: pchunk.Read) -> tuple[pmeasure.Detail, pd.DataFrame, object]:
    """The measurement of `chunk.measure_chunk` on path 0, with the tour and order tables; also the plan and the input."""
    arm, setting = chunk.method_arm(method)
    data, g = pchunk.chunk_input(p, lambda start, end: slotting.apply(pmeasure.window_data(read(start, end), start, end, SORTING_SEC), d))
    plan = pchunk.chunk_plan(arm, setting, p, g, {})
    return pmeasure.detailed(plan, pchunk.plan_data(data, plan, p, SORTING_SEC), 0), plan, g


def day_hours(p: pchunk.Chunk, file_: Path, method: str, read: pchunk.Read) -> list[float]:
    """Picker hours of the chunk's days, path 0."""
    t = _detailed(p, pd.read_parquet(file_), method, read)[0].tour
    return ((t.end_min - t.start_min) / 60).groupby(t.date).sum().reindex(p.days, fill_value=0.0).tolist()


def _tours(a: pmeasure.Detail, plan: pd.DataFrame, g, hour: int) -> tuple[list[dict], int]:
    """The online tours released within `hour`, in order of their start, and the late orders on them. `g` stops (aisle × number of bays + bay, from 0, in
    walking order), `s` the levels of the lines taken at the stop, `m` metres, `min` duration, `n` orders, `b` start minute."""
    day, e = a.tour.date.iloc[0], a.order.set_index("pick_order_id")
    st = plan.assign(pick_order_id=plan.pick_order_id.astype(object))
    moment = st.pick_order_id.map(e.release_min - 1440 * (day - e.date).dt.days)
    if "not_before_min" in st:
        moment = np.maximum(moment, st.not_before_min)
    t = a.tour[~a.tour.store].set_index("tour_no")
    release_at = moment.groupby(st.tour_no).max()[t.index]
    t = t[release_at.between(60 * hour, 60 * hour + 60, inclusive="left")].sort_values("start_min", kind="stable")
    st = st[st.tour_no.isin(t.index)]
    slot = g.location.iloc[pmeasure._position(g.location.location_id, st.location_id)]
    stop = np.searchsorted(AISLE_DM, np.rint(slot.x.to_numpy() * 10)) * len(BAY_DM) + np.searchsorted(BAY_DM, np.rint(slot.y.to_numpy() * 10))
    stops: dict[int, tuple[list, list]] = {no: ([], []) for no in t.index}
    for no, k, level in zip(st.tour_no, stop.tolist(), slot.level.tolist()):
        places, levels = stops[no]
        if not places or places[-1] != k:
            places.append(k)
            levels.append([])
        levels[-1].append(int(level))
    return ([{"g": stops[r.Index][0], "s": stops[r.Index][1], "m": round(r.walk_m, 1), "min": round(r.end_min - r.start_min, 2),
              "n": int(r.order_count), "b": round(r.start_min, 1)} for r in t.itertuples()], int(e.missed_cutoff[st.pick_order_id.unique()].sum()))


def slot_line_counts(b: Context, d: pd.DataFrame, day: pd.Timestamp) -> list[int]:
    """Per pick slot (in `location_no` order), the lines of its product in the `w` weeks before `day`; 0 for an empty slot."""
    y = moving._of_day(d, day)
    lines = pd.Series(_lines(b, day - 7 * b.w * ONE_DAY, day - ONE_DAY, y.index).sum(axis=1), index=y.to_numpy(object))
    return lines.reindex(b.location.location_id, fill_value=0).astype(int).tolist()


def demo_day(hours_by_day: pd.Series) -> tuple[pd.Timestamp, float]:
    """The day whose hours are nearest to the median of all days (the earlier on ties), and the median."""
    return nearest_to_median(hours_by_day)


def demo(b: Context, hours_by_day: pd.Series, slottings: Mapping[str, Mapping[str, pd.DataFrame]], read: pchunk.Read) -> tuple[dict, dict]:
    """(demo.json, the summary for the report). `hours_by_day`: day -> picking hours of S0 under F (path 0); `slottings`: method -> arm -> table. The slots
    are one array in the order `slot_layout` = (aisle, bay, level, slot), the last one turning fastest."""
    day, median_ = demo_day(hours_by_day)
    p = pchunk.Chunk(day, day, b.window)
    measured = {y: {name: _detailed(p, d, y, read) for name, d in x.items()} for y, x in slottings.items()}
    picked = next(iter(measured["F"].values()))[0].order
    # the day's orders come from the order table: one released after the shift is picked the next day and is not in that day's plan
    e = read(day, day).tables["pick_order"]
    e = e[(e.type == "online") & (e.date == day)]
    hourly = {h: int((e.release_min // 60 == h).sum()) for h in DEMO_HOURS}
    hour = max(DEMO_HOURS, key=lambda h: (hourly[h], -h))
    data, summary = {}, {}
    for y, x in measured.items():
        data[y], summary[y] = {}, {}
        for name, (a, plan, g) in x.items():
            tours, late = _tours(a, plan, g, hour)
            level = np.bincount([s for t in tours for stop in t["s"] for s in stop], minlength=TOP_LEVEL + 1)[1:]
            data[y][name] = {"tours": tours, "late": late, "lines": slot_line_counts(b, slottings[y][name], day)}
            summary[y][name] = demo_total(tours) | {"late": late, "level": level.tolist(), "day_hours": a.breakdown["picker_hours"]}
    loc = b.location
    layout = [int(loc[c].nunique()) for c in ("aisle", "bay", "level", "slot")]
    place = loc[["aisle", "bay", "level", "slot"]].to_numpy() - 1
    if len(loc) != np.prod(layout) or (np.ravel_multi_index(place.T, layout) != np.arange(len(loc))).any():
        raise ValueError(f"the slots are not in (aisle, bay, level, slot) order: {layout}")
    plan = {"aisle_x": (AISLE_DM / 10).tolist(), "bay_y": (BAY_DM / 10).tolist(), "dispatch": [DISPATCH_DM / 10, -SPUR_DM / 10], "size": LENGTH_DM / 10,
            "slot_layout": layout}
    return ({"day": _day(day), "hour": hour, "weeks": b.w, "dc": plan, "arms": data},
            {"day": _day(day), "hour": hour, "day_count": len(hours_by_day), "day_hours": float(hours_by_day[day]), "median_hours": median_,
             "online_released": len(e), "online_picked": int((picked.type == "online").sum()), "hourly": {str(h): n for h, n in hourly.items()}, "arms": summary})
