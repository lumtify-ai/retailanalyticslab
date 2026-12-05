"""Shared fixtures: toy tables in the published v4 schema and the real data connection.

**Toy world** (AW24 decision day: Monday 2024-12-09; markdown 2025-01-02):

    S1 Mall          open                                  S5 Mall   closure decided 2024-11-20 (event 2025-02-01)
    S2 High Street   open                                  S6 Mall   closure decided 2024-12-20 (after the decision: unknown)
    S3 Outlet        not physical                          S7 Mall   refurbishment 2024-12-01 .. 2024-12-20
    ONL Online       not physical                          S8 Mall   opens 2025-01-05 (closed on the decision day)
    S4 Mall          closed (closing_date 2024-10-01)

Options: `AW24-a` (Collection, Women's Alpha, 5 sizes), `AW24-s` (Collection, One Size, a single size),
`AW24-o` (Outlet line), `SS25-a` (the other test season). Only `AW24-a` is in scope.

`calendar` daily (holidays: 2024-11-29, 2025-01-01); `promotion` (in the published schema, scope columns
included): Black Friday 2024-11-29..12-02 (30%, no scope) and a category promotion after the decision
(Accessories, two regions).

**Orders for `AW24-a-2` (the second size)** (relative to the decision day): A open and planned for delivery
before the markdown (10, counts); B planned after the markdown (does not count); C delivered before the
decision (does not count); D ordered after the decision (does not count); E delivered on the decision day
(7, counts: `>= decision`); F delivered after the decision, planned before the markdown (3, counts). Total 20.

Ported from the Turkish `vakalar/kiriklik/tests/conftest.py`: the same world, the same numbers; columns,
labels and ids in English (the glossary's values; store ids S1…S8 and order ids A…G as in the Turkish toy;
supplier `SUP1`, category promotion `CAT2025_07`).
"""

import duckdb
import pandas as pd
import pytest

from broken_sizes import source

_S, _T = "string", "datetime64[ns]"

DECISION = pd.Timestamp("2024-12-09")
MARKDOWN = pd.Timestamp("2025-01-02")
EXIT = pd.Timestamp("2025-02-24")
OPEN_ORDER_TOTAL = 20

SCHEMA = {
    "store": {"store_id": _S, "name": _S, "city": _S, "region": _S, "type": _S,
              "opening_date": _T, "closing_date": _T},
    "store_event": {"store_id": _S, "event": _S, "decision_date": _T, "event_date": _T, "event_end_date": _T},
    "product": {"product_id": _S, "option_id": _S, "line": _S, "season_code": _S, "wave": "int64",
                "category": _S, "subcategory": _S, "size_set": _S, "size": _S, "size_order": "int64",
                "list_price": "float64", "cost_price": "float64", "launch_date": _T, "exit_date": _T},
    "stock": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32", "in_stock_days": "int8"},
    "dc_stock": {"date": _T, "product_id": _S, "units": "int32"},
    "sales": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32", "revenue": "float64",
              "discount_amount": "float64", "promotion_id": _S},
    "season": {"season_code": _S, "wave": "int64", "launch_date": _T, "markdown_start": _T,
               "exit_date": _T},
    "calendar": {"date": _T, "is_holiday": "bool"},
    "promotion": {"promotion_id": _S, "type": _S, "start_date": _T, "end_date": _T, "scope_category": _S,
                  "scope_line": _S, "scope_region": _S, "discount_rate": "float64"},
    "purchase_order": {"order_id": _S, "type": _S, "option_id": _S, "product_id": _S, "supplier_id": _S,
                       "order_date": _T, "planned_delivery": _T, "actual_delivery": _T, "units": "int32"},
}

_STORES = [   # store_id, name, city, region, type, opening, closing
    ("S1", "Istanbul 1", "Istanbul", "Marmara", "Mall", "2023-01-01", None),
    ("S2", "Istanbul 2", "Istanbul", "Marmara", "High Street", "2023-01-01", None),
    ("S3", "Outlet 1", "Kocaeli", "Marmara", "Outlet", "2023-01-01", None),
    ("ONL", "Online", "Istanbul", "Marmara", "Online", "2023-01-01", None),
    ("S4", "Izmir 1", "Izmir", "Aegean", "Mall", "2023-01-01", "2024-10-01"),
    ("S5", "Ankara 1", "Ankara", "Central Anatolia", "Mall", "2023-01-01", "2025-02-01"),
    ("S6", "Antalya 1", "Antalya", "Mediterranean", "Mall", "2023-01-01", "2025-03-01"),
    ("S7", "Trabzon 1", "Trabzon", "Black Sea", "Mall", "2023-01-01", None),
    ("S8", "Van 1", "Van", "Eastern Anatolia", "Mall", "2025-01-05", None),
]
_EVENTS = [   # store_id, event, decision_date, event_date, event_end_date
    ("S5", "closure", "2024-11-20", "2025-02-01", None),
    ("S6", "closure", "2024-12-20", "2025-03-01", None),
    ("S7", "refurbishment", "2024-11-25", "2024-12-01", "2024-12-20"),
    ("S8", "opening", "2024-10-01", "2025-01-05", None),
]
# option_id, line, season, size_set, sizes, list price, cost price
_OPTIONS = [
    ("AW24-a", "Collection", "AW24", "Women's Alpha", ("XS", "S", "M", "L", "XL"), 500.0, 200.0),
    ("AW24-s", "Collection", "AW24", "One Size", ("OS",), 100.0, 40.0),
    ("AW24-o", "Outlet", "AW24", "Women's Alpha", ("XS", "S", "M", "L", "XL"), 300.0, 120.0),
    ("SS25-a", "Collection", "SS25", "Women's Alpha", ("XS", "S", "M", "L", "XL"), 600.0, 250.0),
]
_MONDAYS = ("2024-11-25", "2024-12-02", "2024-12-09", "2024-12-16")   # the last one is after the decision


def product_id(option_id: str, order: int) -> str:
    return f"{option_id}-{order}"


def _fill(table: str, rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(SCHEMA[table]))
    for s, t in SCHEMA[table].items():
        df[s] = pd.to_datetime(df[s]) if t == _T else df[s].astype(t)
    return df


def _products() -> list[tuple]:
    return [(product_id(o, i + 1), o, line, season, 1, "Tops", "T-shirt", size_set, b, i + 1, price, cost,
             "2024-08-19", "2025-02-24" if season == "AW24" else "2025-08-25")
            for o, line, season, size_set, sizes, price, cost in _OPTIONS for i, b in enumerate(sizes)]


def _stock() -> list[tuple]:
    """AW24-a: S1 on every date 1-0-2-1-1 (broken: no second size), S2 the full set 1-2-2-1-1. The Monday
    after the decision (2024-12-16) is full in S1 (9 units) so that it can be told apart. One row in S5;
    S3 / One Size / the other season must not enter a cell."""
    rows = []
    for t in _MONDAYS:
        after = t == "2024-12-16"
        for i, a in enumerate((1, 0, 2, 1, 1)):
            rows.append((t, "S1", product_id("AW24-a", i + 1), 9 if after else a, 7))
        for i, a in enumerate((1, 2, 2, 1, 1)):
            rows.append((t, "S2", product_id("AW24-a", i + 1), a, 7))
        rows.append((t, "S5", product_id("AW24-a", 1), 3, 7))
        rows.append((t, "S3", product_id("AW24-a", 1), 4, 7))      # Outlet: does not enter a cell
        rows.append((t, "S1", product_id("AW24-s", 1), 5, 7))      # One Size: does not enter
        rows.append((t, "S1", product_id("SS25-a", 1), 5, 7))      # the other season: does not enter
    return rows


def _dc_stock() -> list[tuple]:
    return [(t, product_id("AW24-a", i), a) for t in ("2024-12-08", "2024-12-09", "2024-12-10")
            for i, a in ((1, 0), (2, 6), (3, 0), (4, 0), (5, 0))]


def _sales() -> list[tuple]:
    """S1 / AW24-a-1: before the decision 2024-12-07 (2 units; one duplicate copy), 2024-12-08 (a return,
    -1), on the decision day 2024-12-09 (5, left out) and after it 2024-12-10 (7, left out)."""
    u = product_id("AW24-a", 1)
    return [("2024-12-07", "S1", u, 2, 800.0, 0.0, None),
            ("2024-12-07", "S1", u, 2, 800.0, 0.0, None),       # duplicate copy: dropped
            ("2024-12-08", "S1", u, -1, -400.0, 0.0, None),     # return: kept raw, with its sign
            ("2024-12-09", "S1", u, 5, 2000.0, 0.0, None),
            ("2024-12-10", "S1", u, 7, 2800.0, 0.0, None),
            ("2024-12-07", "S3", u, 3, 600.0, 0.0, None)]       # Outlet: does not enter


def _purchase_orders() -> list[tuple]:
    u = product_id("AW24-a", 2)
    return [   # order_id, type, option, product, supplier, ordered, planned, actual, units
        ("A", "repeat", "AW24-a", u, "SUP1", "2024-11-01", "2024-12-20", None, 10),
        ("B", "repeat", "AW24-a", u, "SUP1", "2024-11-01", "2025-01-10", None, 100),
        ("C", "repeat", "AW24-a", u, "SUP1", "2024-10-01", "2024-11-20", "2024-12-01", 200),
        ("D", "repeat", "AW24-a", u, "SUP1", "2024-12-10", "2024-12-20", None, 300),
        ("E", "repeat", "AW24-a", u, "SUP1", "2024-11-15", "2024-12-05", "2024-12-09", 7),
        ("F", "repeat", "AW24-a", u, "SUP1", "2024-11-15", "2024-12-20", "2024-12-30", 3),
        ("G", "repeat", "SS25-a", product_id("SS25-a", 2), "SUP1", "2024-11-01", "2024-12-20", None, 400)]


def _calendar() -> list[tuple]:
    """Daily 2024-11-01 .. 2025-03-01; holidays: Black Friday (2024-11-29) and 2025-01-01."""
    return [(d, d in (pd.Timestamp("2024-11-29"), pd.Timestamp("2025-01-01")))
            for d in pd.date_range("2024-11-01", "2025-03-01")]


def toy_tables() -> dict[str, pd.DataFrame]:
    return {
        "store": _fill("store", _STORES),
        "store_event": _fill("store_event", _EVENTS),
        "product": _fill("product", _products()),
        "stock": _fill("stock", _stock()),
        "dc_stock": _fill("dc_stock", _dc_stock()),
        "sales": _fill("sales", _sales()),
        "season": _fill("season", [("AW24", 1, "2024-08-19", "2025-01-02", "2025-02-24"),
                                   ("SS25", 1, "2025-02-10", "2025-06-30", "2025-08-25")]),
        "purchase_order": _fill("purchase_order", _purchase_orders()),
        "calendar": _fill("calendar", _calendar()),
        "promotion": _fill("promotion", [("BF2024", "black_friday", "2024-11-29", "2024-12-02", "", "", "", 0.3),
                                         ("CAT2025_07", "category", "2025-01-12", "2025-01-24", "Accessories", "",
                                          "Mediterranean,Aegean", 0.4)]),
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


@pytest.fixture(scope="session")
def data_con():
    """A read-only connection to the published English v4 (`LUMODA_V4_DB` or
    `data/output/en/lumoda-v4.duckdb`); without the file the tests marked `data` are skipped."""
    path = source.DATABASE
    if not path.exists():
        pytest.skip(f"no English v4 data at {path}")
    c = source.connect(path)
    yield c
    c.close()


def pytest_collection_modifyitems(config, items):
    """Tests marked `slow` (a FULL run, ~4 min, ~8 GB) run only if the `-m` expression names `slow`
    (`-m "data and slow"`); every other call skips them."""
    if "slow" in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason='slow: run with -m "data and slow"')
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
