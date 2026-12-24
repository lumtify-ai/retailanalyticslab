"""A toy warehouse, so that fast tests do not read the FULL layer.

The slots are the layer's own warehouse (`make_dc_location`: 16 pick aisles, 26 bays, 4 levels); 160 products sit in random
slots and the layout stays the same over the days. The tables have the published schema (columns, types, `pick_order_id`
order); the case uses only the six in `constants.TABLES_READ`.

Days: Friday 2023-03-03 … Wednesday 2023-03-08 (the layout period does not change). The tests' window is `WINDOW` (Saturday
… Tuesday, Monday included): one day is left before and after it, so Friday's overnight order enters the window and
Tuesday's does not.

Orders of each day:
- 45 random online orders (minutes 0–1439, half of them single-line);
- one order at each `SPECIAL_MIN`: midnight, before the cutoff (15:50, 15:59), at the cutoff (16:00), either side of the
  last shift end (21:59, 22:00) and at night (23:30). There are two orders at 21:59 (the same moment);
- store orders: 3 on Monday, 1 on the other days; each a few carts;
- on Sunday `BIG`: an online order whose single line exceeds 480 dm³.
`pick_order_id` does not follow the release moment: the order among equal moments really comes from `pick_order_id`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from warehouse_picking import engine as ls
from warehouse_picking.engine import LogisticsData, make_dc_location, picker_table

DAYS = pd.date_range("2023-03-03", "2023-03-08")
WINDOW = ("2023-03-04", "2023-03-07")
MONDAY = pd.Timestamp("2023-03-06")
SPECIAL_MIN = (0, 950, 959, 960, 1319, 1319, 1320, 1410)
BIG = "O-R99999999"
BIG_PRODUCT, BIG_UNITS, BIG_DM3 = "MDL9999-BLK-M", 20, 30.0  # 600 dm³

# weekday -> (morning, evening) headcount
_HEADCOUNT = {0: (4, 3), 1: (2, 2), 2: (2, 2), 3: (2, 2), 4: (2, 2), 5: (2, 2), 6: (2, 2)}


def _shift() -> pd.DataFrame:
    return pd.DataFrame([(g, name, start, end, k) for g, (s, a) in _HEADCOUNT.items()
                         for name, start, end, k in (("morning", 360, 840, s), ("evening", 840, 1320, a))],
                        columns=["weekday", "shift", "start_min", "end_min", "headcount"])


def _published(df: pd.DataFrame) -> pd.DataFrame:
    """The row order of the published tables: by id, stores before online orders."""
    ids = df.pick_order_id
    return df.iloc[np.lexsort((ids, ids.str.startswith("O-")))].reset_index(drop=True)


def toy_data(seed: int = 11) -> LogisticsData:
    """The toy layer: the same form as `LogisticsData` (`tables`, `seed`)."""
    r = np.random.default_rng(seed)
    loc = make_dc_location()
    product = [f"MDL{i:04d}-BLK-M" for i in range(159)] + [BIG_PRODUCT]
    slot = r.choice(loc.location_id[loc.zone == "pick"].to_numpy(object), len(product), replace=False)
    dimensions = pd.DataFrame({"product_id": product, "volume_dm3": np.append(np.round(r.uniform(0.5, 6, 159), 3), BIG_DM3),
                               "weight_kg": 0.3, "is_foldable": True, "is_hanging": False})

    order, lines = [], []

    def add(pick_order_id, type, destination, day, release, products, unit_counts):
        cutoff = ls.DC_READY_MIN if type == "store" else (
            ls.ONLINE_CUTOFF_MIN + 1440 * (release >= ls.ONLINE_CUTOFF_MIN))
        order.append((pick_order_id, type, destination, day, int(release), int(cutoff)))
        lines.extend((pick_order_id, product[u], int(a), slot[u]) for u, a in zip(products, unit_counts))

    receipt = iter(r.permutation(10_000).tolist())
    m = 0
    for day in DAYS:
        for store in range(3 if day == MONDAY else 1):
            n = int(r.integers(60, 100))
            add(f"S-D{m:06d}", "store", f"S{store + 1:03d}", day, ls.STORE_RELEASE_MIN,
                r.choice(159, n, replace=False), r.integers(2, 9, n))
            m += 1
        for release in (*SPECIAL_MIN, *r.integers(0, 1440, 45).tolist()):
            n = 1 if r.random() < 0.5 else int(r.integers(2, 6))
            add(f"O-R{next(receipt):08d}", "online", "ONL", day, release, r.choice(159, n, replace=False),
                r.integers(1, 3, n))
    add(BIG, "online", "ONL", pd.Timestamp("2023-03-05"), 600, [159], [BIG_UNITS])

    e = pd.DataFrame(order, columns=["pick_order_id", "type", "destination", "date", "release_min", "cutoff_min"])
    e["date"] = e.date.astype("datetime64[ns]")
    s = pd.DataFrame(lines, columns=["pick_order_id", "product_id", "units", "location_id"])
    shift = _shift()
    return LogisticsData({
        "pick_order": _published(e),
        "pick_line": _published(s),
        "dc_location": loc, "product_dimensions": dimensions, "shift": shift,
        "picker": picker_table(shift),
    }, ls.LAYER_SEED)
