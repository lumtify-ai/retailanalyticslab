"""Everything the arms see of demand: pick lines and volume by product × day, the products of the tours, the product table.

`Daily` books store and online lines together on the order's **natural picking day** (`warehouse_picking.inputs.workday`); it does not
depend on the picking method. An arm takes only `before(day)`: the days before the day of the decision. The only exception is the
comparison arm that knowingly reads the period's actual lines. The list of products is that of `product_dimensions`, it is not built from the
lines: the list does not tell which product will sell later.

`first_line_day` and `daily_volume` have the form `moving` and `side` expect. The first day is counted from the first day of the tables
read; for it to be right, `daily_lines` must be called with tables read **from the start** of the data (2 January 2023).

`Tours` gives the tours of a picking method **under Lumoda's slotting** (store and online). They are not the arm's own tours: which lines
fill a cart depends on the order of the slots, and there is one table so that the pair frequencies are the same in every arm. The tours of a
day depend only on the orders picked that day (neither method leaves work for the next day): `between` carries nothing after the days asked for.

A **continuity product** is one whose season code in the published product table is `CONTINUITY` (the Basic and NOS lines): it was launched
before the start of the data, has no exit date, and is in the slotting in every period. The other products belong to a launch wave of a season.
The exit date is the product's last day of sale, and it can have a line that day too. The calendar of launches and exits is known in
advance and does not count as knowledge of the future.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from warehouse_picking.arms import k0_lumoda
from warehouse_picking.arrival import arrival_batches
from warehouse_picking.inputs import arm_input, workday
from warehouse_picking.plan import start_flags
from warehouse_picking.priority import RULES
from warehouse_picking.setting import Setting

from .constants import F_SETTING
from .engine import PRODUCT_FILE
from .slotting import ONE_DAY, _day_no, _position, _sample

PRODUCT_COLUMNS = ["product_id", "subcategory", "gender", "size", "launch", "exit", "continuity"]
CONTINUITY = "CONTINUITY"
TOUR_BLOCK_DAYS = 30  # the plan of the tours is built in blocks of this many days (memory); days are independent, the result does not depend on it


@dataclass(frozen=True, eq=False)
class Daily:
    """`lines[i, k]` and `volume[i, k]`: the pick lines and volume (dm³) of `product[i]` on `days[k]`. The days are contiguous.
    `first[i]`: day number of the first line, −1 without a line."""
    product: pd.Index
    days: pd.DatetimeIndex
    lines: np.ndarray
    volume: np.ndarray
    first: np.ndarray | None = None

    def __post_init__(self):
        if self.first is None:
            has = self.lines > 0
            object.__setattr__(self, "first", np.where(has.any(axis=1), has.argmax(axis=1), -1))

    def before(self, day) -> Daily:
        """Only the days before `day` (`day` excluded); a view of the arrays, not a copy."""
        k = int(self.days.searchsorted(pd.Timestamp(day)))
        return Daily(self.product, self.days[:k], self.lines[:, :k], self.volume[:, :k], np.where(self.first < k, self.first, -1))

    def position(self, products) -> np.ndarray:
        """Row numbers of the products; one that is not in the table is a `ValueError`."""
        i = self.product.get_indexer(products)
        if (i < 0).any():
            raise ValueError(f"unknown product: {_sample(np.asarray(products, dtype=object)[i < 0])}")
        return i

    @property
    def first_line_day(self) -> pd.Series:
        """Product -> day of its first line; a product without a line seen is absent (`moving.stocked`)."""
        has = self.first >= 0
        return pd.Series(self.days[self.first[has]], index=self.product[has])

    def daily_volume(self) -> pd.DataFrame:
        """The product-days with a line: `product_id, date, volume_dm3` (`side.refills`)."""
        i, k = np.nonzero(self.lines)
        return pd.DataFrame({"product_id": self.product.to_numpy(object)[i], "date": self.days[k], "volume_dm3": self.volume[i, k]})


def daily_lines(data) -> Daily:
    """All lines of `data`; the days run from the first order's day to the last picking day (the last night can fall on the next day)."""
    tb = data.tables
    e, st, dimensions = tb["pick_order"], tb["pick_line"], tb["product_dimensions"]
    product = pd.Index(dimensions.product_id.to_numpy(object))
    ei, ui = _position(e.pick_order_id, st.pick_order_id), _position(product, st.product_id)
    if (ei < 0).any() or (ui < 0).any():
        raise ValueError(f"order or product not in the tables: {_sample(st.pick_order_id[ei < 0])} {_sample(st.product_id[ui < 0])}")
    day = _day_no(workday(e, tb["shift"]))
    start = day.min()
    days = pd.date_range(np.datetime64(int(start), "D"), np.datetime64(int(day.max()), "D"))
    cell, size = ui * len(days) + (day - start)[ei], len(product) * len(days)
    volume = st.units.to_numpy() * dimensions.volume_dm3.to_numpy(float)[ui]
    shape = len(product), len(days)
    return Daily(product, days, np.bincount(cell, minlength=size).reshape(shape).astype(np.int32),
                 np.bincount(cell, weights=volume, minlength=size).reshape(shape))


@dataclass(frozen=True, eq=False)
class Tours:
    """The lines of the tours, in day order: those of `days[k]` are `[cuts[k], cuts[k + 1])`. `tour` is a tour number that rises
    through the table, `product_no` the product's position in `Daily.product`. A product can be in more than one line of a tour."""
    days: pd.DatetimeIndex
    cuts: np.ndarray
    tour: np.ndarray
    product_no: np.ndarray

    def between(self, start, last) -> Tours:
        """The tours of the days `[start, last]`; views of the arrays. A day the table does not cover is a `ValueError`."""
        start, last = map(pd.Timestamp, (start, last))
        if last < start or start < self.days[0] or last > self.days[-1]:
            raise ValueError(f"tour table {self.days[0].date()} … {self.days[-1].date()}, asked for {start.date()} … {last.date()}")
        a, b = self.days.searchsorted([start, last + ONE_DAY])
        p, q = self.cuts[a], self.cuts[b]
        return Tours(self.days[a:b], self.cuts[a:b + 1] - p, self.tour[p:q], self.product_no[p:q])


def _plan(method: str, g) -> pd.DataFrame:
    """The method's plan: the same as that of `chunk.method_arm`. That module and `warehouse_picking.combination` load the engine, which
    the leakage lock does not allow; F is built here from the same parts (`tests/test_parity.py` pairs them)."""
    if method == "O":
        return k0_lumoda(g, Setting())
    if method == "F":
        return RULES["plain_cutoff"].plan(g, F_SETTING, arrival_batches)
    raise ValueError(f"unknown picking method: {method!r}")


def tours(method: str, p, data) -> Tours:
    """The tours `method` builds with the published slotting on the picking days `p` = (first day, last day). The tables of `data` must
    hold all orders of those days; a block without orders is a `ValueError`."""
    tb = data.tables
    e, st, days = tb["pick_order"], tb["pick_line"], pd.date_range(*p)
    day = workday(e, tb["shift"]).to_numpy()
    line_day = day[_position(e.pick_order_id, st.pick_order_id)]
    count_, tour, product, previous = np.zeros(len(days), np.int64), [], [], 0
    dtype = np.min_scalar_type(-len(tb["product_dimensions"]))
    for a in range(0, len(days), TOUR_BLOCK_DAYS):
        block = days[a:a + TOUR_BLOCK_DAYS]
        inside, line_inside = ((x >= block[0].to_datetime64()) & (x <= block[-1].to_datetime64()) for x in (day, line_day))
        s = st[line_inside]
        if isinstance(s.pick_order_id.dtype, pd.CategoricalDtype):  # so that the ids of the whole window are not looked up in every block
            s = s.assign(pick_order_id=s.pick_order_id.cat.remove_unused_categories())
        plan = _plan(method, arm_input(SimpleNamespace(tables={**tb, "pick_order": e[inside], "pick_line": s}), block[0], block[-1]))
        no = np.cumsum(start_flags(plan.date.to_numpy(), plan.tour_no.to_numpy())) + previous - 1
        previous = int(no[-1]) + 1
        count_ += np.bincount(days.get_indexer(plan.date), minlength=len(days))
        tour.append(no.astype(np.int32))
        product.append(_position(tb["product_dimensions"].product_id, plan.product_id).astype(dtype))
    return Tours(days, np.append(0, np.cumsum(count_)), np.concatenate(tour), np.concatenate(product))


def read_products(file_: Path = PRODUCT_FILE) -> pd.DataFrame:
    """The columns `products` reads, from the published product table."""
    return pd.read_parquet(file_, columns=["product_id", "subcategory", "gender", "size", "season_code", "launch_date", "exit_date"])


def products(data) -> pd.DataFrame:
    """`PRODUCT_COLUMNS` from `data.tables["product"]` (`read_products`). The `exit` of a continuity product is empty (`NaT`)."""
    u = data.tables["product"]
    return u.assign(continuity=u.season_code == CONTINUITY).rename(
        columns={"launch_date": "launch", "exit_date": "exit"})[PRODUCT_COLUMNS].reset_index(drop=True)
