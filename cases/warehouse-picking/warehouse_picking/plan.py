"""Building blocks of a plan: Lumoda's tours, and the plan table from an arrangement of lines.

The plan has the form the measurement engine documents: `PLAN_COLUMNS`, `chain` and, optionally,
`not_before_min` and `priority`. Id columns stay categorical (memory). A plan is carried by two arrays: the
arrangement of `g.lines` in the plan (row numbers), and for each line a flag "a new tour starts here".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import CART_VOLUME_DM3
from .inputs import ArmInput

PLAN_COLUMNS = ("date", "tour_no", "sequence", "pick_order_id", "product_id", "units", "location_id")
EPS = 1e-9  # cart volume comparison (dm³), the engine's own
CART_LIMIT = CART_VOLUME_DM3 + EPS


def start_flags(*keys: np.ndarray) -> np.ndarray:
    """True where one of the keys differs from the previous row (the first row is always true)."""
    new = np.ones(len(keys[0]), bool)
    new[1:] = False
    for a in keys:
        new[1:] |= a[1:] != a[:-1]
    return new


def s_order(batch: np.ndarray, x: np.ndarray, y: np.ndarray, location_no: np.ndarray) -> np.ndarray:
    """Order of the lines by (batch, S-shape): aisles by increasing x; front to back in the batch's first
    aisle, then the direction flips in every aisle; within a bay, `location_no` follows the direction."""

    o = np.lexsort((location_no, y, x, batch))
    new_batch = start_flags(batch[o])
    aisle_run = np.cumsum(start_flags(batch[o], x[o]))
    first = np.maximum.accumulate(np.where(new_batch, aisle_run, 0))
    direction = np.where((aisle_run - first) % 2 == 1, -1, 1)
    return o[np.lexsort((direction * location_no[o], direction * y[o], x[o], batch[o]))]


def split_carts(batch: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """Tour start flags: every batch opens a new tour; within a batch a new tour opens when the next line does
    not fit the cart (`CART_VOLUME_DM3`). A line that does not fit on its own is a tour on its own."""

    new = start_flags(batch)
    start = np.flatnonzero(new)
    end = np.append(start[1:], len(batch))
    for a, b in ((start[k], end[k]) for k in np.flatnonzero(np.add.reduceat(volume, start) > CART_LIMIT)):
        full = 0.0
        for i, v in enumerate(volume[a:b].tolist(), int(a)):
            if full > 0 and full + v > CART_LIMIT:
                new[i] = True
                full = 0.0
            full += v
    return new


def lumoda_tours(g: ArmInput, batch: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(Arrangement, tour start flags) by Lumoda's rule: every batch is picked in S-shape order, and a new tour
    opens when the cart is full. `batch` is a batch number per line; without it, the order (`order_no`)."""

    st = g.lines
    batch = st.order_no.to_numpy() if batch is None else batch
    o = s_order(batch, st.x.to_numpy(), st.y.to_numpy(), st.location_no.to_numpy())
    return o, split_carts(batch[o], st.volume_dm3.to_numpy()[o])


def build_plan(g: ArmInput, sequence: np.ndarray, new_tour: np.ndarray, day: np.ndarray | None = None,
               chain: np.ndarray | None = None, **extras: np.ndarray) -> pd.DataFrame:
    """The plan from an arrangement `sequence` of `g.lines` and tour start flags. Given per order (in `order_no`
    order): `day` the workday (default: the order's natural day), `chain` the number of the order that names the
    chain (default: the order itself), `extras` optional plan columns. The arrangement must be sorted by
    workday; `tour_no` starts at 0 within a day, `sequence` at 1 within a tour."""

    st = g.lines
    no = st.order_no.to_numpy()[sequence]
    day = (g.order.workday.to_numpy() if day is None else day)[no]
    tour, i = np.cumsum(new_tour) - 1, np.arange(len(sequence))
    pick_order_id = st.pick_order_id.array.take(sequence)
    return pd.DataFrame({
        "date": day,
        "tour_no": (tour - np.maximum.accumulate(np.where(start_flags(day), tour, 0))).astype(np.int32),
        "sequence": (i - np.maximum.accumulate(np.where(new_tour, i, 0)) + 1).astype(np.int32),
        "pick_order_id": pick_order_id,
        "product_id": st.product_id.array.take(sequence),
        "units": st.units.to_numpy()[sequence],
        "location_id": st.location_id.array.take(sequence),
        "chain": pick_order_id if chain is None else pd.Categorical.from_codes(chain[no], dtype=pick_order_id.dtype),
        **{name: value[no] for name, value in extras.items()},
    }, copy=False)
