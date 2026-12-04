"""Shared fixtures.

`v4_con`: the real English v4 data (slow, tests marked `data`); opened once per
session, the test is skipped if the file is missing.

`toy_con`: a small v4 world in memory. The schema is the real English v4 schema
(column names and types); the rows can be followed by hand. Later tests add rows to
the dictionary of `toy_tables()` with `add()` and open a new connection with
`toy_connect()`; the base scenario in this file does not change.

BASE SCENARIO (2025-01-06 Mon ... 2025-01-26 Sun, three full weeks; Monday snapshots
on 01-06, 01-13, 01-20 and 01-27):

    stores      S001 (Mall, Marmara), S002 (Outlet, Aegean), ONL (Online)
    option      MDL0001-BLK (Men, Tops / Shirt, Basic); SKUs -S, -M, -L
                (size_order 2, 3, 4); launched 2024-11-04
    cells       S001 x S/M/L, S002 x S/M (each with a first allocation arriving
                2024-12-31) + ONL x every SKU
    S001 x M    Mon 01-06 stock 3; Tue 01-07 2 units sold (this row is DUPLICATED,
                written twice), Wed 01-08 1 unit, Thu 01-09 no sale and stock 0
                (out_of_stock), Fri 01-10 DC -> S001 replenishment of 4 units
                (departs 01-09, arrives 01-10), 1 unit sold on Friday; Mon 01-13
                stock 3
    S002 x L    PHANTOM stock: a single stock row (Mon 01-06, 2 units,
                in_stock_days 7), no shipment or sale -> not in the assortment
    dc_stock    2024-12-30 ... 2025-01-27 daily, per SKU

The Monday snapshot, in-stock days and DC stock are computed by `_simulate`, so stock
conservation holds: Monday snapshot = previous Monday + arrivals - sales (no returns).
"""

import warnings

import duckdb
import pandas as pd
import pytest

from retail_analytics import source

# numpy 2.5 + pandas 2.3: a "generic unit" warning inside Timedelta (not ours)
warnings.filterwarnings("ignore", message=".*generic.*unit.*", category=DeprecationWarning)

# --------------------------------------------------------------------- real


@pytest.fixture(scope="session")
def v4_con():
    if not source.DEFAULT_PATH.exists():
        pytest.skip(f"no English v4 data at {source.DEFAULT_PATH} ({source.BUILD})")
    con = source.connect()
    yield con
    con.close()


# ------------------------------------------------------------------- toy

# The real English v4 schema: table -> {column: pandas type}. Empty tables take their
# types from here ("string" columns become VARCHAR in DuckDB).
_S = "string"
_T = "datetime64[ns]"
_SCHEMA: dict[str, dict[str, str]] = {
    "store": {"store_id": _S, "name": _S, "city": _S, "region": _S, "latitude": "float64",
              "longitude": "float64", "type": _S, "area_sqm": "int64", "floors": "int64",
              "capacity": "int64", "opening_date": _T, "closing_date": _T},
    "store_event": {"store_id": _S, "event": _S, "decision_date": _T, "event_date": _T,
                    "event_end_date": _T},
    "product": {"product_id": _S, "option_id": _S, "model_code": _S, "model_name": _S,
                "name": _S, "brand": _S, "gender": _S, "category": _S, "subcategory": _S,
                "line": _S, "season_code": _S, "wave": "int64", "colour": _S,
                "colour_code": _S, "size_set": _S, "size": _S, "size_order": "int64",
                "fabric": _S, "fit": _S, "pattern": _S, "detail": _S, "detail_area": _S,
                "price_segment": _S, "cost_price": "float64", "list_price": "float64",
                "launch_date": _T, "exit_date": _T, "supplier_id": _S},
    "calendar": {"date": _T, "week": "int64", "month": "int32", "year": "int32", "season": _S,
                 "season_code": _S, "is_holiday": "bool", "is_markdown_period": "bool"},
    "season": {"season_code": _S, "wave": "int64", "launch_date": _T,
               "markdown_start": _T, "exit_date": _T},
    "promotion": {"promotion_id": _S, "type": _S, "start_date": _T, "end_date": _T,
                  "scope_category": _S, "scope_line": _S, "scope_region": _S,
                  "discount_rate": "float64"},
    "price": {"week_start": _T, "option_id": _S, "price_lane": _S, "markdown_rate": "float64"},
    "sales": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32",
              "revenue": "float64", "discount_amount": "float64", "promotion_id": _S},
    "stock": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32",
              "in_stock_days": "int8"},
    "dc_stock": {"date": _T, "product_id": _S, "units": "int32"},
    "shipment": {"date": _T, "arrival_date": _T, "source": _S, "destination": _S,
                 "product_id": _S, "units": "int32", "type": _S, "pack_id": _S},
    "purchase_order": {"order_id": _S, "type": _S, "option_id": _S, "product_id": _S,
                       "supplier_id": _S, "order_date": _T, "planned_delivery": _T,
                       "actual_delivery": _T, "units": "int32"},
    "quality_control": {"order_id": _S, "delivery_date": _T, "sample_size": "int32",
                        "defective": "int32"},
}


def empty(table: str) -> pd.DataFrame:
    """An empty table with the real v4 column names and types."""
    return pd.DataFrame({s: pd.Series(dtype=t) for s, t in _SCHEMA[table].items()})


def fill(table: str, rows: list[tuple]) -> pd.DataFrame:
    """A table from row tuples in schema order, cast to the schema types."""
    df = pd.DataFrame(rows, columns=list(_SCHEMA[table]))
    for s, t in _SCHEMA[table].items():
        df[s] = pd.to_datetime(df[s]) if t == _T else df[s].astype(t)
    return df


def add(tables: dict[str, pd.DataFrame], table: str, rows: list[tuple]) -> None:
    """For later tests: adds rows to a table (in place)."""
    tables[table] = pd.concat([tables[table], fill(table, rows)], ignore_index=True)


PERIOD = pd.date_range("2025-01-06", "2025-01-26", freq="D")
MONDAYS = [pd.Timestamp(g) for g in ("2025-01-06", "2025-01-13", "2025-01-20", "2025-01-27")]
_START = pd.Timestamp("2024-12-30")  # simulation start (before the first allocation)
_END = pd.Timestamp("2025-01-27")
_FIRST_ARRIVAL = pd.Timestamp("2024-12-31")
_FIRST_DEPARTURE = pd.Timestamp("2024-12-30")
_DC_OPENING = 100  # opening DC stock per SKU

SKUS = ("MDL0001-BLK-S", "MDL0001-BLK-M", "MDL0001-BLK-L")

# cell -> (first allocation units, {day: units sold}, {arrival day: replenishment units})
_CELLS: dict[tuple[str, str], tuple[int, dict[str, int], dict[str, int]]] = {
    ("S001", "MDL0001-BLK-S"): (10, {"2025-01-07": 1, "2025-01-09": 1, "2025-01-14": 2,
                                     "2025-01-18": 1, "2025-01-22": 1}, {}),
    ("S001", "MDL0001-BLK-M"): (3, {"2025-01-07": 2, "2025-01-08": 1, "2025-01-10": 1},
                                {"2025-01-10": 4}),
    ("S001", "MDL0001-BLK-L"): (6, {"2025-01-08": 1, "2025-01-16": 1, "2025-01-24": 1}, {}),
    ("S002", "MDL0001-BLK-S"): (5, {"2025-01-11": 1, "2025-01-19": 1}, {}),
    ("S002", "MDL0001-BLK-M"): (4, {"2025-01-15": 1}, {}),
}
_ONLINE = {"MDL0001-BLK-S": {"2025-01-08": 1},
           "MDL0001-BLK-M": {"2025-01-08": 1, "2025-01-15": 1},
           "MDL0001-BLK-L": {"2025-01-12": 1}}
# phantom stock (S002 x L): as in the real v4, a single Monday snapshot, 1-3 units,
# in_stock_days 7
_PHANTOM = {"2025-01-06": 2}
_PRICE = 250.0


def _simulate(first: int, sales: dict[str, int], repl: dict[str, int]):
    """Walks a cell's daily stock.

    Returns: {Monday: (snapshot units, in_stock_days)}. Opening stock = the previous
    day's closing + the day's arrivals; sales can be at most the opening stock (missed
    demand does not show in the data). The snapshot is Monday morning's; in_stock_days
    is the number of the previous 7 days with positive opening stock."""
    sales = {pd.Timestamp(g): n for g, n in sales.items()}
    repl = {pd.Timestamp(g): n for g, n in repl.items()}
    stock = 0
    opening: dict[pd.Timestamp, int] = {}
    for g in pd.date_range(_START, _END, freq="D"):
        if g == _FIRST_ARRIVAL:
            stock += first
        stock += repl.get(g, 0)
        opening[g] = stock
        n = sales.get(g, 0)
        assert n <= stock, f"{g.date()}: sold more than the stock"
        stock -= n
    snap = {}
    for p in MONDAYS:
        days = sum(opening[p - pd.Timedelta(days=k)] > 0 for k in range(1, 8))
        snap[p] = (opening[p], days)
    return snap


def _sort(df: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    return df.sort_values(key, kind="stable", ignore_index=True)


def toy_tables() -> dict[str, pd.DataFrame]:
    """The base scenario's v4-schema tables (see the module docstring)."""
    store = fill("store", [
        ("S001", "Istanbul Mall", "Istanbul", "Marmara", 41.0, 29.0, "Mall", 400, 1, 5000,
         "2015-01-01", None),
        ("S002", "Izmir Outlet", "Izmir", "Aegean", 38.4, 27.1, "Outlet", 600, 1, 8000,
         "2016-01-01", None),
        ("ONL", "Online", "Istanbul", "Marmara", 41.0, 29.0, "Online", 0, 0, 0,
         "2012-01-01", None),
    ])
    product = fill("product", [
        (u, "MDL0001-BLK", "MDL0001", "Regular Fit Shirt", f"Men's Basic Regular Fit Shirt Black {b}",
         "Lumoda", "Men", "Tops", "Shirt", "Basic", "AW24", 1, "Black", "BLK", "Men's Alpha", b,
         order, "cotton", "regular", "plain", "classic collar", "neckline", "mid", 100.0, _PRICE,
         "2024-11-04", None, "SUP01")
        for u, b, order in zip(SKUS, ("S", "M", "L"), (2, 3, 4))])

    sales_r, stock_r, ship_r = [], [], []
    dc_out: dict[str, dict[pd.Timestamp, int]] = {u: {} for u in SKUS}
    for (m, u), (first, sold, repl) in _CELLS.items():
        ship_r.append((_FIRST_DEPARTURE, _FIRST_ARRIVAL, "DC", m, u, first, "initial_allocation",
                       "PK01"))
        dc_out[u][_FIRST_DEPARTURE] = dc_out[u].get(_FIRST_DEPARTURE, 0) + first
        for day, n in repl.items():
            departs = pd.Timestamp(day) - pd.Timedelta(days=1)
            ship_r.append((departs, day, "DC", m, u, n, "replenishment", None))
            dc_out[u][departs] = dc_out[u].get(departs, 0) + n
        for day, n in sold.items():
            sales_r.append((day, m, u, n, n * _PRICE, 0.0, None))
        for p, (units, days) in _simulate(first, sold, repl).items():
            stock_r.append((p, m, u, units, days))
    # duplicated sale: S001 x M, the 01-07 row is written twice
    sales_r.append(("2025-01-07", "S001", "MDL0001-BLK-M", 2, 2 * _PRICE, 0.0, None))
    for u, days in _ONLINE.items():
        for day, n in days.items():
            sales_r.append((day, "ONL", u, n, n * _PRICE, 0.0, None))
    # phantom stock: S002 x L, no shipment and no sale
    for day, n in _PHANTOM.items():
        stock_r.append((day, "S002", "MDL0001-BLK-L", n, 7))

    dc_r = []
    for u in SKUS:
        left = _DC_OPENING
        for g in pd.date_range(_START, _END, freq="D"):
            left -= dc_out[u].get(g, 0)
            dc_r.append((g, u, left))

    t = {name: empty(name) for name in _SCHEMA}
    t["store"], t["product"] = store, product
    t["sales"] = _sort(fill("sales", sales_r), ["date", "store_id", "product_id"])
    t["stock"] = _sort(fill("stock", stock_r), ["date", "store_id", "product_id"])
    t["dc_stock"] = fill("dc_stock", dc_r)
    t["shipment"] = _sort(fill("shipment", ship_r), ["date", "destination", "product_id"])
    return t


def toy_connect(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    """Writes the table dictionary into an in-memory DuckDB as real tables."""
    con = duckdb.connect(":memory:")
    for name, df in tables.items():
        con.register("_temp", df)
        con.execute(f"create table {name} as select * from _temp")
        con.unregister("_temp")
    return con


@pytest.fixture
def toy_con():
    con = toy_connect(toy_tables())
    yield con
    con.close()
