"""Side measures that do not go into the hours: how the lines are spread over the aisles, and the walk to refill the slots.

The engine counts congestion over the whole warehouse and does not know the crowd in an aisle; `aisle_share` makes that limit visible.

`refills`: a slot is full in the morning; as many times as the product's volume of the day exceeds the slot, it is refilled from the reserve. All slots
have the same size, so the slotting does not change the number of refills, only the walk. The place of a product in the reserve is not published; every
refill is a round trip from the middle of the reserve zone to the slot, by the metric between two slots (`distance.between_m`). The middle falls between
two aisles, and the metric gives it a spur of half an aisle, that is, the average walk in a reserve aisle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .distance import between_m
from .engine import PICK_SLOT_DM3
from .slotting import ONE_DAY


def aisle_share(lines_by_slot: pd.Series) -> dict:
    """Share of the lines in the busiest aisle and in the busiest three. Input `location_id -> number of lines`; the aisle is the first part of the
    slot id (`P06-13-2-2` → `P06`)."""
    aisle = lines_by_slot.index.astype(str).str.split("-").str[0]
    share = lines_by_slot.groupby(aisle).sum().sort_values(ascending=False) / lines_by_slot.sum()
    return {"busiest": float(share.iloc[0]), "busiest_three": float(share.iloc[:3].sum())}


def _with_slot(d: pd.DataFrame, product_day: pd.DataFrame) -> pd.DataFrame:
    """`product_day` (one row per product × workday) in date order, with its `location_id`. The slot is that day's; a product that is not in the
    slotting that day takes the slot of the day before (an order released on the night it leaves). Without that either, a `ValueError`."""
    h = product_day.astype({"product_id": object, "date": "datetime64[ns]"}).sort_values("date")
    if (repeated := h.duplicated(["product_id", "date"])).any():
        raise ValueError(f"product-day with more than one row: {sorted(set(h.product_id[repeated]))[:5]}")
    y = d.astype({"product_id": object, "location_id": object, "valid_from": "datetime64[ns]"}).sort_values("valid_from")
    h = pd.merge_asof(h, y, left_on="date", right_on="valid_from", by="product_id")
    if (missing := ~(h.valid_to >= h.date - ONE_DAY)).any():
        raise ValueError(f"{int(missing.sum())} product-days without a slot in the slotting: {sorted(set(h.product_id[missing]))[:5]}")
    return h


def slot_lines(d: pd.DataFrame, daily_lines: pd.DataFrame) -> pd.Series:
    """Slot -> pick lines (the input of `aisle_share`). `daily_lines`: `product_id, date, lines` per product × workday. On the morning of a season
    boundary the engine picks the orders of the night before from the old slot; here only those of a product that leaves are."""
    return _with_slot(d, daily_lines[["product_id", "date", "lines"]]).groupby("location_id").lines.sum()


def _middle(location: pd.DataFrame, zone: str) -> tuple[float, float]:
    b = location[location.zone == zone]
    return (b.x.min() + b.x.max()) / 2, (b.y.min() + b.y.max()) / 2


def refills(d: pd.DataFrame, daily_volume: pd.DataFrame, location: pd.DataFrame) -> dict:
    """`refills` (their number) and `km`: per product-day ceil(volume / 280) − 1 refills, never negative.

    `daily_volume`: `product_id, date, volume_dm3` per product × workday; slots and errors as in `_with_slot`."""
    h = _with_slot(d, daily_volume[["product_id", "date", "volume_dm3"]])
    # the floating-point noise of the volume totals must not cause a refill
    n = np.maximum(np.ceil(np.round(h.volume_dm3.to_numpy() / PICK_SLOT_DM3, 9)) - 1, 0)
    slot = location.set_index("location_id")[["x", "y"]].loc[h.location_id]
    m = 2 * between_m(*_middle(location, "reserve"), slot.x.to_numpy(), slot.y.to_numpy())
    return {"refills": int(n.sum()), "km": float((n * m).sum() / 1000)}
