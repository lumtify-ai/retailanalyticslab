"""The input the arms see: the returns of the requested days, the slot of their products on that day and their dimensions.

`Inputs.returns` is in the order of arrival (`date, batch, return_id`; `batch` is the minute of the day the carrier brought them, `arrival_min`). `volume`
(dm³) and `kg` are **per unit**. `slot` is the product's pick slot in the slotting valid on that day, `x, y` its place, `aisle` the number of the pick aisle
(from 1).

Return ids sort in the order of the Turkish edition (`return_rank`): the id of a closed store's return ends with a product code, and as English text the
colours and sizes would sort differently. The order decides which carton a return goes into.

`data` is anything with a dict of `tables`; the measuring side is not imported. Only the published `return_arrival`, `product_dimensions`, `carton_type`,
`dc_location` and `slotting` are read.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from retail_analytics import order as canonical

from .engine import slot_on

COLUMNS = ["return_id", "date", "batch", "product_id", "units", "volume", "kg", "slot", "x", "y", "aisle"]
CLOSED_STORE = "CS-"  # CS-<store_id>-<yyyymmdd>-<product_id>


@dataclass(frozen=True, eq=False)
class Inputs:
    returns: pd.DataFrame
    carton_type: pd.DataFrame
    location: pd.DataFrame
    slotting: pd.DataFrame

    def occupied_aisles(self, day) -> np.ndarray:
        """The pick aisles with a product in the slotting of that day, ascending. It looks at the slotting, not at the returns."""
        y, day = self.slotting, pd.Timestamp(day)
        slots = y.location_id[(y.valid_from <= day) & (day <= y.valid_to)]
        loc = self.location
        return np.unique(loc.aisle[(loc.zone == "pick") & loc.location_id.isin(slots)].to_numpy())


def return_rank(ids) -> np.ndarray:
    """A number per id that sorts return ids as the Turkish edition sorts them; the same id gets the same number."""
    code, distinct = pd.factorize(np.asarray(ids, object))
    head, product = [], []
    for v in distinct:
        if v.startswith(CLOSED_STORE):
            shop, day, item = v[len(CLOSED_STORE):].split("-", 2)
            head.append(f"{CLOSED_STORE}{shop}-{day}")
            product.append(item)
        else:
            head.append(v)
            product.append("")
    place = {item: i for i, item in enumerate(canonical.sort("product_id", set(product) - {""}), 1)} | {"": 0}
    order = sorted(range(len(distinct)), key=lambda i: (head[i], place[product[i]]))
    rank = np.empty(len(distinct), np.int64)
    rank[order] = np.arange(len(distinct))
    return rank[code]


def _sample(x) -> str:
    return ", ".join(sorted(set(map(str, x)))[:5])


def prepare(data, days: pd.DatetimeIndex, slotting: pd.DataFrame | None = None) -> Inputs:
    """The returns that arrive on `days`. `slotting`, if given, takes the place of Lumoda's (the published table). A product without a pick slot on that day is
    a `ValueError`."""
    if not isinstance(days, pd.DatetimeIndex):  # the (first, last) pair of a window would silently count as two days
        raise TypeError("days must be a DatetimeIndex of the days (pd.date_range)")
    t = data.tables
    slotting = t["slotting"] if slotting is None else slotting
    loc, arrival = t["dc_location"].reset_index(drop=True), t["return_arrival"]
    d = arrival[arrival.date.isin(days)].rename(columns={"arrival_min": "batch"})
    if d.empty:
        raise ValueError("no returns on the requested days")
    d = d.assign(rank=return_rank(d.return_id)).sort_values(["date", "batch", "rank"], kind="stable", ignore_index=True)

    slot = slot_on(slotting, d.product_id.to_numpy(object), d.date.to_numpy("datetime64[ns]"))
    missing = pd.isna(slot)
    if missing.any():
        raise ValueError(f"products without a slot on that day in the slotting: {_sample(d.product_id[missing])}")
    i = pd.Index(loc.location_id).get_indexer(slot)
    outside = (i < 0) | (loc.zone.to_numpy()[i] != "pick")
    if outside.any():
        raise ValueError(f"places that are not pick slots: {_sample(slot[outside])}")
    dimensions = t["product_dimensions"].set_index("product_id")
    d = d.assign(volume=d.product_id.map(dimensions.volume_dm3).astype(float), kg=d.product_id.map(dimensions.weight_kg).astype(float),
                 slot=slot, **{c: loc[c].to_numpy()[i] for c in ("x", "y", "aisle")})
    if d[["volume", "kg"]].isna().any(axis=None):
        raise ValueError(f"products without dimensions: {_sample(d.product_id[d.volume.isna() | d.kg.isna()])}")
    return Inputs(d[COLUMNS], t["carton_type"], loc, slotting)
