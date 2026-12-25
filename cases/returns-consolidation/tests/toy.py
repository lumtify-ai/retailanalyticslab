"""The toy warehouse: the fast tests run without the published layer.

It is the toy of the Turkish case's tests (`oyuncak.py`), made here with the same random draws. The slots are the layer's own warehouse
(`engine.make_dc_location`). The days are 2023-08-16 Wednesday … 2023-08-25 Friday; the slotting is laid out again on `BORDER` and every product changes slot.
As at Lumoda only the first 12 pick aisles are occupied; in an aisle a few slots are in the same bay (on different levels). There are no returns at all on
`EMPTY_DAY`, and the last delivery of `SHORT_DAY` did not come.

The ids are in random order: the order of arrival within a batch (`return_id`) has nothing to do with the product or the units. Every day one return does not
fit in a single carton (`BIG_UNITS` units). Every eighth product weighs 6 kg: some cartons are full by weight before they are full by volume.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from returns_consolidation import engine, runner

DAYS = pd.date_range("2023-08-16", "2023-08-25")
BORDER = pd.Timestamp("2023-08-21")
EMPTY_DAY, SHORT_DAY = pd.Timestamp("2023-08-19"), pd.Timestamp("2023-08-23")
OCCUPIED_AISLES = 12
BIG_UNITS = 40
PRODUCTS = [f"MDL{i:04d}-BLK-M" for i in range(150)]
SHORT = {"cal": ("2023-08-16", "2023-08-20"), "headline": ("2023-08-21", "2023-08-25")}


def return_id(k: int) -> str:
    """The Turkish toy writes `O-<six digits>`; an online return is `O-<receipt_line_id>`."""
    return f"O-RL{k:06d}"


def toy_data(seed: int = 7) -> engine.LogisticsData:
    r = np.random.default_rng(seed)
    loc = engine.make_dc_location()
    occupied = loc.location_id[(loc.zone == "pick") & (loc.aisle <= OCCUPIED_AISLES)].to_numpy(object)
    slotting = pd.concat([pd.DataFrame({
        "product_id": PRODUCTS, "valid_from": pd.Timestamp(start), "valid_to": pd.Timestamp(end),
        "location_id": r.choice(occupied, len(PRODUCTS), replace=False),
    }) for start, end in (("2023-01-02", "2023-08-20"), (BORDER, "2024-02-11"))], ignore_index=True)

    row = []
    for day in DAYS.drop(EMPTY_DAY):
        for batch, n in zip(engine.DELIVERY_MINUTES, (60, 40, 25)):
            if day == SHORT_DAY and batch == engine.DELIVERY_MINUTES[-1]:
                continue
            product = r.choice(PRODUCTS, n)
            units = r.choice([1, 2, 3], n, p=[0.8, 0.15, 0.05])
            if batch == engine.DELIVERY_MINUTES[1]:
                units[n // 2] = BIG_UNITS
            row += [(day, batch, u, int(a)) for u, a in zip(product, units)]
    g = pd.DataFrame(row, columns=["date", "arrival_min", "product_id", "units"])
    g.insert(0, "return_id", [return_id(k) for k in r.choice(10**6, len(g), replace=False)])
    g["date"] = g.date.astype("datetime64[ns]")
    dimensions = pd.DataFrame({"product_id": PRODUCTS, "volume_dm3": np.round(r.uniform(1.2, 9, len(PRODUCTS)), 3),
                               "weight_kg": np.where(np.arange(len(PRODUCTS)) % 8, np.round(r.uniform(0.1, 1, len(PRODUCTS)), 3), 6.0)})
    return engine.LogisticsData({
        "return_arrival": g.sample(frac=1, random_state=3).reset_index(drop=True).assign(source="online"),
        "product_dimensions": dimensions, "carton_type": engine.make_carton_type(), "dc_location": loc, "slotting": slotting,
    }, engine._pe.LAYER_SEED)


def names() -> pd.DataFrame:
    return pd.DataFrame({"subcategory": "T-shirt"}, index=PRODUCTS)


def shuffled(window=None) -> tuple[pd.DataFrame, dict]:
    """In place of the other case's slotting: one that starts on the day before the window, with its slots shuffled."""
    y = toy_data().tables["slotting"]
    s2 = y[y.valid_from == BORDER]
    s2 = s2.assign(location_id=np.random.default_rng(5).permutation(s2.location_id.to_numpy(object)))
    before = y[y.valid_from < BORDER].assign(valid_from=BORDER - pd.Timedelta(1, "D"))
    return pd.concat([before, s2], ignore_index=True), {"w": 2}


def make_runner(data, folder, **extra) -> runner.Runner:
    return runner.Runner(folder, **dict(workers=0, read=lambda: data, s2=shuffled, published=None, data_identity="x", names=names, windows=SHORT) | extra)
