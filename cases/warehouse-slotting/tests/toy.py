"""A toy warehouse, so that fast tests do not read the FULL layer.

The slots are the layer's own warehouse (`make_dc_location`). `toy_data`: Thursday 2023-08-17 … Thursday 2023-08-24, with Lumoda's season boundary (`BOUNDARY`,
Monday 21 August) in the middle. 40 products are in both periods and change slot at the boundary, 8 leave at it (`LEAVING`), 8 enter at it (`ENTERING`). The tables
have the published schema; `pick_line.location_id`, as in the published layer, is the product's slot on the order's date.

Orders of each day: 30 random online orders, a store order and two hand-written overnight orders (22:30): the last shift ends at 22:00, so their natural picking
day is the next one. One (`night_order`) carries only `SHARED`, the other also the last product of the period: on the night before the boundary that is a product
that leaves and has no slot the next morning.

The product table has the columns read from v4's: the first 28 of `STAYING` are continuity products, 12 were launched on 14 August (they give the profile of a new
product); `LEAVING` was launched in February, `ENTERING` at the boundary.

`long_data`: eleven weeks for the small run (`SHORT`). Its history starts on 24 July 2023, its calibration, like the real one, at the season boundary (21 August),
its headline in the middle of the period. The last period ends on the last day of the data: `foresight` reads to the end of the period.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from warehouse_picking import engine as ls
from warehouse_picking import measure as pmeasure
from warehouse_picking.arms import k0_lumoda
from warehouse_picking.engine import LogisticsData, make_dc_location, picker_table
from warehouse_picking.inputs import arm_input
from warehouse_slotting import runner, search, story
from warehouse_slotting.slotting import product_order

DAYS = pd.date_range("2023-08-17", "2023-08-24")
BOUNDARY = pd.Timestamp("2023-08-21")
NIGHT_MIN = 1350
STAYING = [f"MDL{i:04d}-BLK-M" for i in range(40)]
LEAVING = [f"MDL{i:04d}-BLK-M" for i in range(40, 48)]
ENTERING = [f"MDL{i:04d}-BLK-M" for i in range(48, 56)]
SHARED = STAYING[0]
# (valid_from, valid_to, products)
PERIODS = ((pd.Timestamp("2023-02-13"), pd.Timestamp("2023-08-20"), STAYING + LEAVING),
           (BOUNDARY, pd.Timestamp("2024-02-11"), STAYING + ENTERING))
SHORT = {"cal": ("2023-08-21", "2023-09-24"), "headline": ("2023-09-25", "2023-10-08")}
HISTORY = ("2023-07-24", "2023-08-20")
GRIDS = {"ALPHA_GRID": (0.1, 1.0), "P_GRID": (1, 2), "H_GRID": (14, 0)}


def night_order(day) -> str:
    """The order released at 22:30 on `day` that carries only `SHARED`."""
    return f"O-R{pd.Timestamp(day):%Y%m%d}"


def night_order_with_last(day) -> str:
    """The second order of that minute; its id sorts after `night_order`'s."""
    return f"O-R3{f'{pd.Timestamp(day):%Y%m%d}'[1:]}"


def _shift() -> pd.DataFrame:
    return pd.DataFrame([(g, name, start, end, 2) for g in range(7) for name, start, end in (("morning", 360, 840), ("evening", 840, 1320))],
                        columns=["weekday", "shift", "start_min", "end_min", "headcount"])


def _product() -> pd.DataFrame:
    """The subcategories are not in the same order as the product codes."""
    rows = [(u, "CONTINUITY", "2022-07-04", None) for u in STAYING[:28]] + [(u, "AW23", "2023-08-14", "2024-02-26") for u in STAYING[28:]]
    rows += [(u, "SS23", "2023-02-13", "2023-08-28") for u in LEAVING] + [(u, "AW23", "2023-08-21", "2024-02-26") for u in ENTERING]
    u = pd.DataFrame(rows, columns=["product_id", "season_code", "launch_date", "exit_date"])
    return u.assign(subcategory=[("T-shirt", "Blouse", "Jeans")[i % 3] for i in range(len(u))], gender="Women", size="M",
                    launch_date=pd.to_datetime(u.launch_date), exit_date=pd.to_datetime(u.exit_date))


def _published(df: pd.DataFrame) -> pd.DataFrame:
    """The row order of the published tables: by id, stores before online orders."""
    ids = df.pick_order_id
    return df.iloc[np.lexsort((ids, ids.str.startswith("O-")))].reset_index(drop=True)


def toy_data(seed: int = 11, days: pd.DatetimeIndex = DAYS) -> LogisticsData:
    r = np.random.default_rng(seed)
    loc = make_dc_location()
    pick = loc.location_id[loc.zone == "pick"].to_numpy(object)
    slotting = pd.concat([pd.DataFrame({
        "product_id": u, "valid_from": start, "valid_to": end, "location_id": r.choice(pick, len(u), replace=False),
    }) for start, end, u in PERIODS], ignore_index=True)

    order, lines = [], []

    def add(pick_order_id, type_, destination, day, release, products, slot):
        cutoff = ls.DC_READY_MIN if type_ == "store" else ls.ONLINE_CUTOFF_MIN + 1440 * (release >= ls.ONLINE_CUTOFF_MIN)
        order.append((pick_order_id, type_, destination, day, int(release), int(cutoff)))
        lines.extend((pick_order_id, u, int(r.integers(1, 4)), slot[u]) for u in products)

    receipt = iter(r.permutation(10_000).tolist())
    for day in days:
        start, _, products = PERIODS[day >= BOUNDARY]
        slot = slotting[slotting.valid_from == start].set_index("product_id").location_id
        add(f"S-D{day:%Y%m%d}", "store", "S001", day, ls.STORE_RELEASE_MIN, r.choice(products, 25, replace=False), slot)
        for release in r.integers(0, 1440, 30).tolist():
            add(f"O-R{next(receipt):08d}", "online", "ONL", day, release, r.choice(products, int(r.integers(1, 5)), replace=False), slot)
        add(night_order(day), "online", "ONL", day, NIGHT_MIN, [SHARED], slot)
        add(night_order_with_last(day), "online", "ONL", day, NIGHT_MIN, [STAYING[1], STAYING[2], products[-1]], slot)

    e = pd.DataFrame(order, columns=["pick_order_id", "type", "destination", "date", "release_min", "cutoff_min"])
    e["date"] = e.date.astype("datetime64[ns]")
    s = pd.DataFrame(lines, columns=["pick_order_id", "product_id", "units", "location_id"])
    shift = _shift()
    dimensions = pd.DataFrame({"product_id": STAYING + LEAVING + ENTERING, "volume_dm3": np.round(r.uniform(0.5, 6, 56), 3),
                               "weight_kg": 0.3, "is_foldable": True, "is_hanging": False})
    return LogisticsData({"pick_order": _published(e), "pick_line": _published(s), "dc_location": loc, "slotting": slotting, "product_dimensions": dimensions,
                          "product": _product(), "shift": shift, "picker": picker_table(shift)}, ls.LAYER_SEED)


def cut(data, start, end):
    """The orders of `data` dated `[start − 1 day, end]` and their lines (like `warehouse_picking.measure.read_window`): nothing after the last day asked for."""
    e, st = data.tables["pick_order"], data.tables["pick_line"]
    e = e[(e.date >= pd.Timestamp(start) - pd.Timedelta(1, "D")) & (e.date <= pd.Timestamp(end))].reset_index(drop=True)
    st = st[st.pick_order_id.isin(e.pick_order_id)].reset_index(drop=True)
    return dataclasses.replace(data, tables={**data.tables, "pick_order": e, "pick_line": st})


def long_data():
    """The toy warehouse with few best sellers: most of the lines are of a handful of products that change every week. The tours of the history are Lumoda's path 0
    measurement, as in the published table."""
    v = toy_data(days=pd.date_range(HISTORY[0], SHORT["headline"][1]))
    tb, r = v.tables, np.random.default_rng(23)
    y = tb["slotting"].assign(valid_to=tb["slotting"].valid_to.clip(upper=pd.Timestamp(SHORT["headline"][1])))
    first = tb["dc_location"].location_id.to_numpy(object)[:400]
    y["location_id"] = np.concatenate([r.permutation(first)[:len(g)] for _, g in y.groupby("valid_from")])
    v = dataclasses.replace(v, tables={**tb, "slotting": y})
    v = dataclasses.replace(v, tables={**v.tables, "pick_line": _skewed(v, r)})
    g = cut(v, *HISTORY)
    tour = pmeasure.detailed(k0_lumoda(arm_input(g, *HISTORY)), pmeasure.window_data(g, *HISTORY, 0.0), 0).tour
    return dataclasses.replace(v, tables={**v.tables, search.TABLE: tour[search.COLUMNS]})


def _skewed(v, r) -> pd.DataFrame:
    """The products of the lines, drawn skewed from the list of the order's day by an order that changes; the slot is that day's."""
    e, st, y = (v.tables[t] for t in ("pick_order", "pick_line", "slotting"))
    by_order = e.set_index("pick_order_id")
    date = by_order.date.loc[st.pick_order_id].to_numpy()
    night = by_order.release_min.loc[st.pick_order_id].to_numpy() == NIGHT_MIN  # the hand-written orders stay as they are
    night &= st.pick_order_id.str.match(r"O-R[23]").to_numpy()
    product, slot = st.product_id.to_numpy(object), np.empty(len(st), object)
    for start, g in y.groupby("valid_from"):
        inside = np.flatnonzero((date >= start) & (date <= g.valid_to.iloc[0]))
        listing = g.product_id.to_numpy(object)
        week = (pd.DatetimeIndex(date[inside]) - pd.Timestamp(HISTORY[0])).days.to_numpy() // 21
        rank = np.array([r.permutation(len(listing)) for _ in range(week.max() + 1)])
        product[inside] = np.where(night[inside], product[inside], listing[rank[week, (len(listing) * r.random(len(inside)) ** 3).astype(int)]])
        slot[inside] = g.set_index("product_id").location_id.loc[product[inside]].to_numpy()
    return st.assign(product_id=product, location_id=slot).drop_duplicates(["pick_order_id", "product_id"], ignore_index=True)


def product_names(data) -> pd.DataFrame:
    """The names of the toy products (like `story.product_names`)."""
    return data.tables["product"].set_index("product_id").assign(model_name="Basic Blouse", colour="Black", line="NOS")[story.NAME_COLUMNS]


def make_runner(data, folder, **extra) -> runner.Runner:
    """A runner without worker processes on the short windows."""
    def read(start, end):
        return cut(data, start, end)
    return runner.Runner(folder, **{"workers": 0, "read": read, "whole": read, "data_identity": "x", "windows": SHORT, "history": HISTORY, "published": None,
                                    "names": lambda: product_names(data)} | extra)


assert product_order(STAYING + LEAVING + ENTERING).tolist() == list(range(56))
