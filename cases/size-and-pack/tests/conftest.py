"""Shared fixtures: toy tables with the English v4 schema.

**Stores** (8; decision day 2025-02-07, a Friday; launch 2025-02-10, a Monday). The size shift
(the toy counterpart of the hidden truth) comes in three profiles: `small` shifts to the small
sizes, `medium` to the middle, `large` to the large sizes. The shift lives only in the `hidden`
fixture and in the `PROFILE` set-up that produces the sales; `tables` does not carry it.

    S01 Istanbul Mall          Marmara             small
    S02 Istanbul High Street   Marmara             small
    S03 Ankara Mall            Central Anatolia    small
    S04 Bursa Mall             Marmara             medium
    S05 Konya High Street      Central Anatolia    medium
    S06 Erzurum Mall           Eastern Anatolia    large
    S07 Antalya Mall           Mediterranean       large
    S08 Kocaeli Mall           Marmara             medium; NEW: opened on 2024-12-02 (9 full weeks
                                                   with sales, Basic and NOS only: no Collection history)

Scope: 8 candidates; 7 are clustered (Store clustering's threshold is 26 weeks), S08 is new.

**Products** (26 SKUs, 6 options). Collection: two options each in SS24 and SS25 (`OPT-SS24-A`
Women's Alpha XS..XL, `OPT-SS24-B` Women's Numeric 34..42; SS25 the same two sets), Basic
(`OPT-BAS`, Women's Alpha) and the NOS accessory (`OPT-NOS-STD`, One Size). Five-size SKUs: 25;
accessory: 1.

**Sales**: every Monday from the store's opening (2023-01-02 at the earliest) to 2025-02-03,
Basic and NOS; SS24 Collection only on the Mondays 2024-02-12 … 2024-08-26. The size shares come
from the store's profile (`SHARE`); the weekly total changes with the store and the week by a
fixed formula (no randomness). After the decision day (2025-02-10) every store has SS25 and
Basic rows: the curve and the scope must not see them.

**Stock** (Monday snapshots): for every week with sales, the next Monday, 10 units of every SKU
sold that week, `in_stock_days` 7. No `ONL`; no outlet.

**Pack** (the published form): every five-size set 1-2-2-1-1, One Size a single size of 6.
**Shipment**: the SS24 initial allocation (`initial_allocation`, with a pack_id) and
replenishment (without a pack_id), one of them after the decision day. **DC**: the decision-day
stock of the SS25 SKUs. **Season**, **calendar**.

Ported from the Turkish `tests/conftest.py`: the same tables, the same numbers; names and labels
in English through the glossary (`Kadın Harf` → `Women's Alpha`, `Standart` → `One Size` with the
size `OS`, `DEPO` → `DC`, `PKT01` → `PK01`, `DEVAMLI` → `CONTINUITY`).
"""

import duckdb
import numpy as np
import pandas as pd
import pytest

DECISION = pd.Timestamp("2025-02-07")
LAUNCH = pd.Timestamp("2025-02-10")
CALIBRATION_DECISION = pd.Timestamp("2024-02-09")

_S, _T = "string", "datetime64[ns]"

_STORES = [   # store_id, name, city, region, type, latitude, area_sqm, opening
    ("S01", "Istanbul 1", "Istanbul", "Marmara", "Mall", 41.01, 700, "2015-03-02"),
    ("S02", "Istanbul 2", "Istanbul", "Marmara", "High Street", 41.03, 350, "2016-03-07"),
    ("S03", "Ankara 1", "Ankara", "Central Anatolia", "Mall", 39.93, 650, "2015-09-07"),
    ("S04", "Bursa 1", "Bursa", "Marmara", "Mall", 40.19, 600, "2016-10-03"),
    ("S05", "Konya 1", "Konya", "Central Anatolia", "High Street", 37.87, 320, "2018-04-02"),
    ("S06", "Erzurum 1", "Erzurum", "Eastern Anatolia", "Mall", 39.90, 580, "2019-05-06"),
    ("S07", "Antalya 1", "Antalya", "Mediterranean", "Mall", 36.89, 540, "2019-06-03"),
    ("S08", "Kocaeli 1", "Kocaeli", "Marmara", "Mall", 40.85, 900, "2024-12-02"),
]
_EVENTS = [("S08", "opening", "2024-09-01", "2024-12-02", None)]
NEW = "S08"

# the toy size shift that produces the sales (the hidden segment set-up); the `hidden` fixture
# carries the same
PROFILE = {"S01": "small", "S02": "small", "S03": "small", "S04": "medium", "S05": "medium",
           "S06": "large", "S07": "large", "S08": "medium"}
SHIFT = {"small": -1.0, "medium": 0.0, "large": 1.0}
SHARE = {   # profile -> share of size order 1..5 (the true curve that produces the sales)
    "small": (0.35, 0.30, 0.20, 0.10, 0.05),
    "medium": (0.10, 0.25, 0.30, 0.25, 0.10),
    "large": (0.05, 0.10, 0.20, 0.30, 0.35),
}
STANDARD_PACK = (1, 2, 2, 1, 1)

_ALPHA = ("XS", "S", "M", "L", "XL")
_NUMERIC = ("34", "36", "38", "40", "42")
# option_id, line, season, launch, exit, category, subcategory, segment, fit, size_set, sizes
_OPTIONS = [
    ("OPT-SS24-A", "Collection", "SS24", "2024-02-12", "2024-08-26", "Tops", "T-shirt", "mid",
     "regular", "Women's Alpha", _ALPHA),
    ("OPT-SS24-B", "Collection", "SS24", "2024-02-12", "2024-08-26", "Bottoms", "Trousers", "mid",
     "regular", "Women's Numeric", _NUMERIC),
    ("OPT-SS25-A", "Collection", "SS25", "2025-02-10", "2025-08-25", "Tops", "T-shirt", "mid",
     "regular", "Women's Alpha", _ALPHA),
    ("OPT-SS25-B", "Collection", "SS25", "2025-02-10", "2025-08-25", "Bottoms", "Trousers", "mid",
     "regular", "Women's Numeric", _NUMERIC),
    ("OPT-BAS", "Basic", "CONTINUITY", "2022-07-04", None, "Tops", "T-shirt", "entry",
     "relaxed", "Women's Alpha", _ALPHA),
    ("OPT-NOS-STD", "NOS", "CONTINUITY", "2022-07-04", None, "Accessories", "Bag", "mid",
     "regular", "One Size", ("OS",)),
]

SCHEMA = {   # the columns of the real v4 schema the toy tables use (English names)
    "store": {"store_id": _S, "name": _S, "city": _S, "region": _S, "latitude": "float64",
              "longitude": "float64", "type": _S, "area_sqm": "int64", "floors": "int64",
              "capacity": "int64", "opening_date": _T, "closing_date": _T},
    "store_event": {"store_id": _S, "event": _S, "decision_date": _T, "event_date": _T,
                    "event_end_date": _T},
    "product": {"product_id": _S, "option_id": _S, "line": _S, "season_code": _S, "wave": "int64",
                "launch_date": _T, "exit_date": _T, "category": _S, "subcategory": _S,
                "price_segment": _S, "fit": _S, "size_set": _S, "size": _S, "size_order": "int64"},
    "sales": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32", "revenue": "float64",
              "discount_amount": "float64", "promotion_id": _S},
    "stock": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32", "in_stock_days": "int8"},
    "pack": {"pack_id": _S, "size_set": _S, "size_order": "int64", "units": "int64"},
    "shipment": {"date": _T, "arrival_date": _T, "source": _S, "destination": _S, "product_id": _S,
                 "units": "int32", "type": _S, "pack_id": _S},
    "dc_stock": {"date": _T, "product_id": _S, "units": "int32"},
    "season": {"season_code": _S, "wave": "int64", "launch_date": _T, "markdown_start": _T,
               "exit_date": _T},
    "calendar": {"date": _T, "week": "int64", "month": "int32", "year": "int32", "season": _S,
                 "season_code": _S, "is_holiday": "bool", "is_markdown_period": "bool"},
}


def fill(table: str, rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(SCHEMA[table]))
    for c, t in SCHEMA[table].items():
        df[c] = pd.to_datetime(df[c]) if t == _T else df[c].astype(t)
    return df


def product_id(option_id: str, size: str) -> str:
    return f"{option_id}-{size}"


def _products() -> list[tuple]:
    return [(product_id(o, s), o, line, season, 1 if line == "Collection" else 0, launch, exit_, cat,
             sub, seg, fit, size_set, s, i + 1)
            for o, line, season, launch, exit_, cat, sub, seg, fit, size_set, sizes in _OPTIONS
            for i, s in enumerate(sizes)]


def _weeks(opening, last="2025-02-03") -> pd.DatetimeIndex:
    """The store's Mondays with sales (2023-01-02 at the earliest)."""
    first = pd.Timestamp(opening)
    first = first + pd.Timedelta(days=(7 - first.weekday()) % 7)
    return pd.date_range(max(first, pd.Timestamp("2023-01-02")), pd.Timestamp(last), freq="7D")


def _options_sold(t: pd.Timestamp, opening: str) -> list[tuple]:
    """The options sold on that Monday: Collection only between launch and exit; after the
    decision (t >= LAUNCH) SS25 Collection with Basic and NOS. A new store has no Collection
    history."""
    new = pd.Timestamp(opening) >= pd.Timestamp("2024-12-01")
    result = []
    for o in _OPTIONS:
        if o[1] != "Collection":
            result.append(o)
        elif t >= LAUNCH:
            if o[2] == "SS25":
                result.append(o)
        elif pd.Timestamp(o[3]) <= t <= pd.Timestamp(o[4]) and not new:
            result.append(o)
    return result


def _units(i: int, t: pd.Timestamp, option: tuple) -> list[int]:
    """Store i's units per size order of the option in week t (from the profile's share)."""
    if option[9] == "One Size":
        return [2]
    total = 20 + 5 * (i % 3) + t.isocalendar().week % 4
    total *= 0.5 if option[0].endswith("-B") else 0.6 if option[1] == "Basic" else 1.0
    share = SHARE[PROFILE[_STORES[i][0]]]
    return [max(1, int(round(total * p))) for p in share]


def _sales() -> list[tuple]:
    rows = []
    for i, (m, *_r, opening) in enumerate(_STORES):
        for t in list(_weeks(opening)) + [LAUNCH]:
            for opt in _options_sold(t, opening):
                for s, a in zip(opt[10], _units(i, t, opt)):
                    rows.append((t, m, product_id(opt[0], s), a, 100.0 * a, 0.0, None))
    return rows


def _stock() -> list[tuple]:
    rows = []
    for m, *_r, opening in _STORES:
        for t in _weeks(opening):
            for opt in _options_sold(t, opening):
                rows += [(t + pd.Timedelta(days=7), m, product_id(opt[0], s), 10, 7) for s in opt[10]]
    return rows


def _pack() -> list[tuple]:
    rows = [(f"PK0{i}", size_set, j + 1, a) for i, size_set in ((1, "Women's Alpha"), (2, "Women's Numeric"))
            for j, a in enumerate(STANDARD_PACK)]
    return rows + [("PK03", "One Size", 1, 6)]


def _shipment() -> list[tuple]:
    """The SS24 initial allocation (with a pack_id, 3 packs per store) and replenishment (one of
    them after the decision day); the new store gets no SS24 shipment."""
    rows = []
    for m, *_r, opening in _STORES:
        if m == NEW:
            continue
        for o, pack, sizes in (("OPT-SS24-A", "PK01", _ALPHA), ("OPT-SS24-B", "PK02", _NUMERIC)):
            rows += [("2024-02-09", "2024-02-10", "DC", m, product_id(o, s), 3 * a, "initial_allocation", pack)
                     for s, a in zip(sizes, STANDARD_PACK)]
        rows.append(("2024-03-04", "2024-03-05", "DC", m, product_id("OPT-SS24-A", "M"), 5,
                     "replenishment", None))
        rows.append(("2025-02-10", "2025-02-11", "DC", m, product_id("OPT-SS24-A", "M"), 5,
                     "replenishment", None))
    return rows


def _dc_stock() -> list[tuple]:
    return [(DECISION, product_id(o[0], s), 400 + 50 * i) for o in _OPTIONS if o[2] == "SS25"
            for i, s in enumerate(o[10])]


def _calendar() -> list[tuple]:
    rows = []
    for d in pd.date_range("2023-01-01", "2025-03-31"):
        code = (f"SS{d.year % 100}" if 2 <= d.month <= 7 else
                f"AW{d.year % 100}" if d.month >= 8 else f"AW{(d.year - 1) % 100}")
        rows.append((d, d.isocalendar().week, d.month, d.year,
                     "Spring/Summer" if code.startswith("SS") else "Autumn/Winter", code, False, False))
    return rows


def toy_tables() -> dict[str, pd.DataFrame]:
    store = fill("store", [(m, name, city, region, lat, 29.0, kind, area, 1, 8 * area + 100, o, None)
                           for m, name, city, region, kind, lat, area, o in _STORES])
    return {
        "store": store,
        "store_event": fill("store_event", _EVENTS),
        "product": fill("product", _products()),
        "sales": fill("sales", _sales()),
        "stock": fill("stock", _stock()),
        "pack": fill("pack", _pack()),
        "shipment": fill("shipment", _shipment()),
        "dc_stock": fill("dc_stock", _dc_stock()),
        "season": fill("season", [("SS24", 1, "2024-02-12", "2024-07-01", "2024-08-26"),
                                  ("SS25", 1, "2025-02-10", "2025-06-30", "2025-08-25")]),
        "calendar": fill("calendar", _calendar()),
    }


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    return toy_tables()


@pytest.fixture
def hidden() -> pd.DataFrame:
    """The hidden size shift (only for referee / measurement tests): -1 small, 0 medium, +1 large."""
    return pd.DataFrame({"store_id": list(PROFILE),
                         "size_shift": [SHIFT[p] for p in PROFILE.values()]})


def toy_connect(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for name, df in tables.items():
        con.register("_temp", df)
        con.execute(f"create table {name} as select * from _temp")
        con.unregister("_temp")
    return con


def true_share(profile: str) -> np.ndarray:
    """The profile's size share that produces the sales (for referee tests)."""
    return np.array(SHARE[profile])
