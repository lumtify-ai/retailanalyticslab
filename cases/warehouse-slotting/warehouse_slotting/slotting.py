"""The slotting table: which product is in which slot on which days.

It has the same form in every module: `product_id, valid_from, valid_to, location_id`. The days are inclusive, the ranges of a
product do not overlap, and on a given day a slot holds one product (`validate`). The table also covers the day before the
window: if the window starts on one of Lumoda's season boundaries, the overnight orders of the day before are picked on the first
morning from that day's slots.

**Which day's slot** (`apply`). The slotting changes at night and is finished before the workday starts; a line takes the slot of
its order's natural picking day (`warehouse_picking.inputs`). The only exception is the engine's: if the order's date and its
picking day fall in different ones of Lumoda's fixed periods (`SLOTTING_PERIOD_STARTS`), the slot is that of the order's date. There
is no exception for changes within a period. The engine rejects a plan with the slot of the wrong day.

**Product order.** Wherever products are sorted by code, the order is that of the Turkish edition (`retail_analytics.order`): some
ties are broken by it (`product_order`).

`data` is duck-typed (a dataclass with a `tables` dictionary); the measurement engine is not imported.
"""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np
import pandas as pd
from retail_analytics import order as canonical

from warehouse_picking.inputs import workday

from .engine import SLOTTING_PERIOD_STARTS

COLUMNS = ["product_id", "valid_from", "valid_to", "location_id"]
ONE_DAY = pd.Timedelta(1, "D")  # `days=1` warns in NumPy 2.5
PERIOD_STARTS = np.array(SLOTTING_PERIOD_STARTS, dtype="datetime64[D]")
DAY_CEILING = 1 << 20  # more than the days since 1970: (product, day) sorts as a single integer


def product_order(products) -> np.ndarray:
    """Positions that sort `products` by code, in the canonical order."""
    products = [str(u) for u in products]
    return np.array(sorted(range(len(products)), key=lambda i: canonical.key("product_id", products[i])), np.int64)


def lumoda(data, window) -> pd.DataFrame:
    """The rows of the published `slotting` that touch the window or the day before it (the ranges are not clipped)."""
    y = data.tables["slotting"]
    start, end = map(pd.Timestamp, window)
    return y.loc[(y.valid_to >= start - ONE_DAY) & (y.valid_from <= end), COLUMNS].reset_index(drop=True)


def digest(d: pd.DataFrame) -> str:
    """A 16-character digest, independent of the order of rows and columns and of the column types."""
    d = d[COLUMNS].astype({"product_id": object, "valid_from": "datetime64[ns]", "valid_to": "datetime64[ns]",
                           "location_id": object}).sort_values(COLUMNS)
    return hashlib.sha256(pd.util.hash_pandas_object(d, index=False).to_numpy().tobytes()).hexdigest()[:16]


def _sample(x) -> str:
    return str(sorted(set(map(str, x)))[:5])


def validate(d: pd.DataFrame, location: pd.DataFrame) -> None:
    """One slot per product and day, one product per slot and day, slots in the pick zone; otherwise a `ValueError`."""
    if d[COLUMNS].isna().any(axis=None):
        raise ValueError("missing value in the slotting")
    if (reversed_ := d.valid_to < d.valid_from).any():
        raise ValueError(f"reversed range in the slotting: {_sample(d.product_id[reversed_])}")
    if (outside := ~d.location_id.isin(location.location_id[location.zone == "pick"])).any():
        raise ValueError(f"slot outside the pick zone: {_sample(d.location_id[outside])}")
    for key, message in (("product_id", "a product in more than one slot on the same day"), ("location_id", "more than one product in a slot on the same day")):
        x = d.astype({key: object}).sort_values([key, "valid_from"])
        # if two ranges overlap, two that are neighbours in order of their start overlap too
        overlap = (x[key] == x[key].shift()) & (x.valid_from <= x.valid_to.shift())
        if overlap.any():
            raise ValueError(f"{message}: {_sample(x[key][overlap])}")


def _position(key, value: pd.Series) -> np.ndarray:
    """Positions of `value` in `key` (−1 if absent); for a categorical column only the categories are looked up."""
    # a copy of `warehouse_picking.measure._position`: that module loads the engine, which the leakage lock does not allow
    if isinstance(value.dtype, pd.CategoricalDtype):
        return pd.Index(key).get_indexer(value.cat.categories)[value.cat.codes.to_numpy()]
    return pd.Index(key).get_indexer(value)


def _day_no(date) -> np.ndarray:
    return np.asarray(date, dtype="datetime64[D]").astype(np.int64)


def _slot_day(order: pd.DataFrame, shift: pd.DataFrame) -> np.ndarray:
    """Per order, the day that decides its slot (module docstring)."""
    picked, date = workday(order, shift).to_numpy("datetime64[D]"), order.date.to_numpy("datetime64[D]")
    boundary = np.searchsorted(PERIOD_STARTS, picked, side="right") != np.searchsorted(PERIOD_STARTS, date, side="right")
    return np.where(boundary, date, picked)


def apply(data, d: pd.DataFrame):
    """A copy of `data` whose `pick_line.location_id` is written from `d`; `data` is not changed. `d` is a validated slotting
    (`validate`). Every line of the table must have a slot (`ValueError`)."""
    e, st = data.tables["pick_order"], data.tables["pick_line"]
    ei = _position(e.pick_order_id, st.pick_order_id)
    if (ei < 0).any():
        raise ValueError(f"order not in pick_order: {_sample(st.pick_order_id[ei < 0])}")
    day = _day_no(_slot_day(e, data.tables["shift"]))[ei]

    products, slot = pd.Index(d.product_id.unique()), d.location_id.astype("category")
    du, su = _position(products, d.product_id), _position(products, st.product_id)
    # the range of the line: the product's last range that does not start after the line's day
    key = du * DAY_CEILING + _day_no(d.valid_from)
    o = np.argsort(key)
    i = np.searchsorted(key[o], su * DAY_CEILING + day, side="right") - 1
    row = o[np.maximum(i, 0)]
    missing = (su < 0) | (i < 0) | (du[row] != su) | (day > _day_no(d.valid_to)[row])
    if missing.any():
        raise ValueError(f"{int(missing.sum())} lines without a slot in the slotting: {_sample(st.product_id[missing])}")
    new = pd.Categorical.from_codes(slot.cat.codes.to_numpy()[row], categories=slot.cat.categories)
    if not isinstance(st.location_id.dtype, pd.CategoricalDtype):
        new = np.asarray(new, dtype=object)
    return dataclasses.replace(data, tables={**data.tables, "pick_line": st.assign(location_id=new)})
