"""Shared fixtures: toy tables with the English v4 schema and a fake `View` maker.

**Day axis.** The world's day index 0 = 2022-07-04 (the start of the warm-up, a Monday;
`takvim.gun_indisi`). The toy `options` are on this axis (`DAY_ZERO`).

**Stores** (6 + ONL):

    S1 Istanbul 1   Marmara           S4 Izmir 1     Aegean
    S2 Istanbul 2   Marmara           S5 Antalya 1   Mediterranean
    S3 Ankara 1     Central Anatolia  S6 Trabzon 1   Black Sea      ONL  (Marmara, online)

**Options** (13): two Collection seasons (AW24, SS25) × 6 options × 3 sizes and 1 Basic. In each season
wave 1 (a, b, c), wave 2 (d), wave 3 (e, f). Periods: AW24 launch 2024-08-19 / 09-23 / 10-28, markdown
2025-01-02, exit 2025-02-24; SS25 launch 2025-02-10 / 03-17 / 04-21, markdown 2025-06-30, exit 2025-08-25.
Each season's `b` option sells out early (sells for 6 weeks from launch, then stock 0), its `c` option
never sells; the other four sell 2 units/SKU/store a week until the exit.

**Sales** every Monday (per store per SKU); in the week of 2025-01-13 the `KMP1` promotion is only in the
Marmara region's stores (S1, S2, ONL): in a covered store the rows carry the promotion id and a discount
amount, in an uncovered store they do not. **Price**: the mainline and online lane, weekly for every
option; 30% after the markdown day.

Ported from the Turkish `tests/conftest.py`: the same world, the same numbers; ids, labels and columns in
English (the glossary's values; store ids S1…S6 as in the Turkish toy; order ids `PO`, supplier `SUP1`).
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
import pytest

DAY_ZERO = pd.Timestamp("2022-07-04")

_S, _T = "string", "datetime64[ns]"

_STORES = [   # store_id, name, city, region, type
    ("S1", "Istanbul 1", "Istanbul", "Marmara", "Mall"),
    ("S2", "Istanbul 2", "Istanbul", "Marmara", "High Street"),
    ("S3", "Ankara 1", "Ankara", "Central Anatolia", "Mall"),
    ("S4", "Izmir 1", "Izmir", "Aegean", "Mall"),
    ("S5", "Antalya 1", "Antalya", "Mediterranean", "Mall"),
    ("S6", "Trabzon 1", "Trabzon", "Black Sea", "High Street"),
    ("ONL", "Online", "Istanbul", "Marmara", "Online"),
]
STORES = [m[0] for m in _STORES]
SIZES = ("S", "M", "L")

SEASON_PERIOD = {   # season -> (markdown, exit)
    "AW24": ("2025-01-02", "2025-02-24"),
    "SS25": ("2025-06-30", "2025-08-25"),
}
_LAUNCH = {   # season -> launch per wave
    "AW24": {1: "2024-08-19", 2: "2024-09-23", 3: "2024-10-28"},
    "SS25": {1: "2025-02-10", 2: "2025-03-17", 3: "2025-04-21"},
}
_WAVE = {"a": 1, "b": 1, "c": 1, "d": 2, "e": 3, "f": 3}
EARLY_SELLOUT, NEVER_SELLS = "b", "c"
SALES_END = pd.Timestamp("2025-07-07")   # the last sales Monday
PROMOTION_WEEK = pd.Timestamp("2025-01-13")
PROMOTION_REGION = "Marmara"
ORDER_DATES = ("2025-01-06", "2025-03-03")
STORE_EVENTS = [   # store_id, event, decision_date, event_date, event_end_date
    ("S6", "closure", "2024-12-02", "2025-02-03", None),     # decided early, happens late
    ("S5", "refurbishment", "2025-03-03", "2025-04-14", "2025-05-12"),
]
CONTINUITY = "CONTINUITY"


def _options() -> list[tuple]:
    """option_id, season, line, wave, launch, category, subcategory, list_price (season order AW24, SS25)."""
    rows = []
    for season in ("AW24", "SS25"):
        for letter, wave in _WAVE.items():
            rows.append((f"{season}-{letter}", season, "Collection", wave, _LAUNCH[season][wave],
                         "Tops" if letter in "abc" else "Bottoms",
                         "T-shirt" if letter in "abc" else "Trousers", 400.0 + 50 * len(rows)))
    rows.append(("BAS-1", CONTINUITY, "Basic", 0, "2022-07-04", "Tops", "T-shirt", 300.0))
    return rows


def day_index(date) -> int:
    return int((pd.Timestamp(date) - DAY_ZERO).days)


def toy_options() -> pd.DataFrame:
    """The world's `options` form (toy): the day columns relative to 2022-07-04; a non-seasonal option's
    markdown and exit day 10**6."""
    rows = []
    for o, season, line, wave, launch, category, subcategory, price in _options():
        seasonal = season != CONTINUITY
        markdown, exit_ = SEASON_PERIOD.get(season, (None, None))
        rows.append({
            "option_id": o, "season_code": season, "line": line, "wave": wave,
            "launch_day": day_index(launch),
            "markdown_day": day_index(markdown) if seasonal else 10**6,
            "exit_day": day_index(exit_) if seasonal else 10**6,
            "seasonal": seasonal, "category": category, "subcategory": subcategory, "list_price": price,
        })
    o = pd.DataFrame(rows)
    o["launch_day"] = o["launch_day"].astype("int64")
    return o


SCHEMA = {   # the columns of the real v4 schema the toy tables use
    "store": {"store_id": _S, "name": _S, "city": _S, "region": _S, "type": _S},
    "store_event": {"store_id": _S, "event": _S, "decision_date": _T, "event_date": _T,
                    "event_end_date": _T},
    "product": {"product_id": _S, "option_id": _S, "line": _S, "season_code": _S, "wave": "int64",
                "category": _S, "subcategory": _S, "size": _S, "size_order": "int64",
                "list_price": "float64", "launch_date": _T, "exit_date": _T},
    "sales": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32", "revenue": "float64",
              "discount_amount": "float64", "promotion_id": _S},
    "stock": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32", "in_stock_days": "int8"},
    "dc_stock": {"date": _T, "product_id": _S, "units": "int32"},
    "price": {"week_start": _T, "option_id": _S, "price_lane": _S, "markdown_rate": "float64"},
    "promotion": {"promotion_id": _S, "type": _S, "start_date": _T, "end_date": _T,
                  "scope_category": _S, "scope_line": _S, "scope_region": _S, "discount_rate": "float64"},
    "season": {"season_code": _S, "wave": "int64", "launch_date": _T, "markdown_start": _T,
               "exit_date": _T},
    "calendar": {"date": _T, "week": "int64", "month": "int32", "year": "int32", "season": _S,
                 "season_code": _S, "is_holiday": "bool", "is_markdown_period": "bool"},
    "purchase_order": {"order_id": _S, "type": _S, "option_id": _S, "product_id": _S, "supplier_id": _S,
                       "order_date": _T, "planned_delivery": _T, "actual_delivery": _T,
                       "units": "int32"},
}


def fill(table: str, rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(SCHEMA[table]))
    for s, t in SCHEMA[table].items():
        df[s] = pd.to_datetime(df[s]) if t == _T else df[s].astype(t)
    return df


def product_id(option_id: str, size: str) -> str:
    return f"{option_id}-{size}"


def _products() -> list[tuple]:
    return [(product_id(o, b), o, line, season, wave, category, subcategory, b, i + 1, price, launch,
             None if season == CONTINUITY else SEASON_PERIOD[season][1])
            for o, season, line, wave, launch, category, subcategory, price in _options()
            for i, b in enumerate(SIZES)]


def _units(option_id: str, week: int) -> int:
    """A store's sales per SKU `week` weeks after launch (0 = no sales row)."""
    letter = option_id.rsplit("-", 1)[1]
    if letter == NEVER_SELLS:
        return 0
    if letter == EARLY_SELLOUT:
        return 3 if week < 6 else 0
    return 2


def _sales() -> list[tuple]:
    rows = []
    for o, season, line, wave, launch, *_r in _options():
        if season == CONTINUITY:
            launch, exit_ = "2024-08-19", "2025-07-07"
        else:
            exit_ = SEASON_PERIOD[season][1]
        for h, t in enumerate(pd.date_range(launch, min(pd.Timestamp(exit_), SALES_END), freq="7D")):
            a = _units(o, h) if season != CONTINUITY else 2
            if a == 0:
                continue
            for m, _name, _city, region, _type in _STORES:
                promoted = t == PROMOTION_WEEK and region == PROMOTION_REGION
                for b in SIZES:
                    rows.append((t, m, product_id(o, b), a, 100.0 * a * (0.8 if promoted else 1.0),
                                 20.0 * a if promoted else 0.0, "KMP1" if promoted else None))
    return rows


def _stock() -> list[tuple]:
    rows = []
    for t in pd.date_range("2024-08-19", "2025-07-07", freq="7D"):
        for o, season, line, wave, launch, *_r in _options():
            if season != CONTINUITY and not pd.Timestamp(launch) <= t <= pd.Timestamp(SEASON_PERIOD[season][1]):
                continue
            h = (t - pd.Timestamp(launch)).days // 7 if season != CONTINUITY else 0
            left = 0 if _units(o, h) == 0 and o.endswith(EARLY_SELLOUT) else 10
            for m, *_x in _STORES:
                rows += [(t, m, product_id(o, b), left, 7 if left else 0) for b in SIZES]
    return rows


def _dc_stock() -> list[tuple]:
    return [(t, product_id(o, b), 400) for t in pd.date_range("2024-08-19", "2025-07-07", freq="28D")
            for o, *_r in _options() for b in SIZES]


def _price() -> list[tuple]:
    rows = []
    for t in pd.date_range("2024-08-19", "2025-07-07", freq="7D"):
        for o, season, *_r in _options():
            rate = 0.3 if season != CONTINUITY and t >= pd.Timestamp(SEASON_PERIOD[season][0]) else 0.0
            rows += [(t, o, lane, rate) for lane in ("mainline", "online")]
    return rows


def _calendar() -> list[tuple]:
    rows = []
    for d in pd.date_range("2023-01-01", "2025-12-31"):
        code = (f"SS{d.year % 100}" if 2 <= d.month <= 7 else
                f"AW{d.year % 100}" if d.month >= 8 else f"AW{(d.year - 1) % 100}")
        rows.append((d, d.isocalendar().week, d.month, d.year,
                     "Spring/Summer" if code.startswith("SS") else "Autumn/Winter", code, False, False))
    return rows


def _season() -> list[tuple]:
    return [(s, d, _LAUNCH[s][d], SEASON_PERIOD[s][0], SEASON_PERIOD[s][1])
            for s in ("AW24", "SS25") for d in (1, 2, 3)]


def _purchase_order() -> list[tuple]:
    return [(f"PO{i}", "repeat", "AW24-a", "AW24-a-M", "SUP1", t, "2025-01-20", "2025-03-10", 100)
            for i, t in enumerate(ORDER_DATES)]


def toy_tables() -> dict[str, pd.DataFrame]:
    return {
        "store": fill("store", _STORES),
        "store_event": fill("store_event", STORE_EVENTS),
        "product": fill("product", _products()),
        "sales": fill("sales", _sales()),
        "stock": fill("stock", _stock()),
        "dc_stock": fill("dc_stock", _dc_stock()),
        "price": fill("price", _price()),
        "promotion": fill("promotion", [("KMP1", "category", "2025-01-13", "2025-01-19", "", "",
                                         PROMOTION_REGION, 0.2)]),
        "season": fill("season", _season()),
        "calendar": fill("calendar", _calendar()),
        "purchase_order": fill("purchase_order", _purchase_order()),
    }


def toy_connect(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for name, df in tables.items():
        con.register("_temp", df)
        con.execute(f"create table {name} as select * from _temp")
        con.unregister("_temp")
    return con


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    return toy_tables()


@pytest.fixture
def con(tables):
    c = toy_connect(tables)
    yield c
    c.close()


@pytest.fixture
def options() -> pd.DataFrame:
    return toy_options()


# ---------------------------------------------------------------------------
# A fake View
# ---------------------------------------------------------------------------


class OpenWorld:
    """In place of `View.world`: only the public fields given exist. Any other field (`native`, `lam`, the
    elasticities, `hidden_*` …) raises `AttributeError`; the decision code cannot reach the hidden truth
    through a fake view either."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


def _read_only(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class ToyView:
    """A fake decision morning with the English `View`'s fields (`initial_allocation.engine.VIEW_FIELDS`
    and `open_orders`); frozen like the engine's view (`dataclasses.replace` gives a changed copy)."""

    world: object
    day: int
    date: pd.Timestamp
    store_stock: np.ndarray
    dc_stock: np.ndarray
    in_transit: np.ndarray
    sales_history: np.ndarray
    in_stock_history: np.ndarray
    sales_28: np.ndarray
    shipped_option: np.ndarray
    sold_option: np.ndarray
    sold_option_store: np.ndarray
    rpt_count: np.ndarray
    initial_allocation_day: np.ndarray
    price_rate: np.ndarray
    store_open: np.ndarray
    closing_decided: np.ndarray
    open_orders: tuple
    operations_seed: int
    before_sales_history: np.ndarray | None = None
    price_history: tuple | None = None
    stock_snapshots: object = None


def view(day: int, stock, dc, sales_history, in_stock_history, price_rate, *,
         world=None, in_transit=None, shipped_option=None, sold_option=None,
         sold_option_store=None, rpt_count=None, initial_allocation_day=None, store_open=None,
         closing_decided=None, open_orders=(), operations_seed: int = 0, store_count: int = 1,
         before_sales_history=None, price_history=None, stock_snapshots=None, **open_fields) -> ToyView:
    """A fake decision moment with the real `View`'s fields.

    Required: `stock` [C] (shelf per cell), `dc` [S], `sales_history` [day, C] and `in_stock_history`
    [day, C] (at least `day` rows), `price_rate` [O, 3] (mainline / outlet / online). The fields not given
    take empty/zero defaults (`sales_28` from the history's last 28 days); `store_count` only sets the
    length of the `store_open` / `closing_decided` defaults. Without `world` an `OpenWorld(**open_fields)`
    (e.g. `options=`, `promotions=`, `products=`) is built."""
    stock = np.asarray(stock, dtype=np.int64)
    dc = np.asarray(dc, dtype=np.int64)
    sales_history = np.asarray(sales_history, dtype=np.int16)
    in_stock_history = np.asarray(in_stock_history, dtype=bool)
    price_rate = np.asarray(price_rate, dtype=float)
    C, O = len(stock), len(price_rate)
    if sales_history.shape[1:] != (C,) or in_stock_history.shape != sales_history.shape:
        raise ValueError("sales_history and in_stock_history must have the same [day, C] shape")
    if len(sales_history) < day:
        raise ValueError("the history must have at least `day` rows (up to last night)")
    # In the real engine the history is [D, C] full length, today and later 0; the fake view is limited to
    # the rows before today and zeroed too.
    sg = sales_history.copy()
    sg[day:] = 0
    st = in_stock_history.copy()
    st[day:] = False

    def given(x, size, dtype, filler=0):
        return np.full(size, filler, dtype=dtype) if x is None else np.asarray(x, dtype=dtype)

    return ToyView(
        world=world if world is not None else OpenWorld(**open_fields),
        day=day,
        date=DAY_ZERO + pd.Timedelta(days=day),
        store_stock=_read_only(stock),
        dc_stock=_read_only(dc),
        in_transit=_read_only(given(in_transit, C, np.int64)),
        sales_history=_read_only(sg),
        in_stock_history=_read_only(st),
        sales_28=_read_only(sg[max(0, day - 28):day].sum(axis=0).astype(np.int64)),
        shipped_option=_read_only(given(shipped_option, O, np.int64)),
        sold_option=_read_only(given(sold_option, O, np.int64)),
        sold_option_store=_read_only(given(sold_option_store, O, np.int64)),
        rpt_count=_read_only(given(rpt_count, O, np.int64)),
        initial_allocation_day=_read_only(given(initial_allocation_day, O, np.int64, 10**6)),
        price_rate=_read_only(price_rate),
        store_open=_read_only(given(store_open, store_count, bool, True)),
        closing_decided=_read_only(given(closing_decided, store_count, bool, False)),
        open_orders=tuple(open_orders),
        operations_seed=operations_seed,
        before_sales_history=before_sales_history,
        price_history=price_history,
        stock_snapshots=stock_snapshots,
    )
