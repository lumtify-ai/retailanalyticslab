"""A toy v4 world for the decision-moment gate (in-memory DuckDB; the schema is the real v4 one).

The schema and helpers are loaded from `cases/shared/tests/conftest.py` by file path (under another name, so
they do not clash with the `conftest` modules of the same name).

    decision moment  T = 2024-01-15 (Monday)
    stores           M001, M002, ONL
    AW23 (closed)    Collection A1, A2 (A1 and A2 in the same subcategory and segment), launch 2023-09-25,
                     exit 2024-01-08 < T; Outlet OA1 (out of scope)
    SS24 (open)      Collection B1, B2, launch 2024-01-01 < T, exit 2024-08-26
    AW24 (played)    Collection C1, C2, C3, launch 2024-08-19; initial orders on 2024-01-15 and after
    Daily sales and Monday snapshots 2023-12-04 .. 2024-03-04, on both sides of T.

Ported from the Turkish `tests/oyuncak.py`. The domain values are English (`glossary/values.tsv`); the toy's
two made-up price segments `alt`/`ust` are `entry`/`premium`.
"""

import importlib.util
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

_PATH = Path(__file__).resolve().parents[2] / "shared" / "tests" / "conftest.py"
_spec = importlib.util.spec_from_file_location("shared_conftest", _PATH)
_shared = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_shared)
empty, fill, SCHEMA = _shared.empty, _shared.fill, _shared._SCHEMA

T = pd.Timestamp("2024-01-15")
START = pd.Timestamp("2023-12-04")     # Monday
LAST = pd.Timestamp("2024-03-04")      # Monday
SIZES = ("S", "M")

# option -> (season, line, subcategory, segment, cost, list, launch, exit)
OPTIONS = {
    "A1": ("AW23", "Collection", "Jumper", "mid", 100.0, 250.0, "2023-09-25", "2024-01-08"),
    "A2": ("AW23", "Collection", "Jumper", "mid", 110.0, 260.0, "2023-09-25", "2024-01-08"),
    "OA1": ("AW23", "Outlet", "Jumper", "mid", 50.0, 120.0, "2023-09-25", "2024-01-08"),
    "B1": ("SS24", "Collection", "Shirt", "entry", 60.0, 150.0, "2024-01-01", "2024-08-26"),
    "B2": ("SS24", "Collection", "Shirt", "entry", 70.0, 170.0, "2024-01-01", "2024-08-26"),
    "C1": ("AW24", "Collection", "Coat", "premium", 300.0, 700.0, "2024-08-19", "2025-02-24"),
    "C2": ("AW24", "Collection", "Coat", "mid", 200.0, 500.0, "2024-08-19", "2025-02-24"),
    "C3": ("AW24", "Collection", "Jumper", "mid", 120.0, 300.0, "2024-09-23", "2025-02-24"),
}
# option -> [(initial order units per SKU, order date)]; the AW24 records are on T and after
ORDER = {
    "A1": [(40, "2023-02-01")], "A2": [(30, "2023-02-01")], "OA1": [(10, "2023-02-01")],
    "B1": [(50, "2023-07-10")], "B2": [(20, "2023-07-10")],
    "C1": [(25, "2024-01-15")], "C2": [(35, "2024-02-05")], "C3": [(15, "2024-08-12")],
}


def tables(seed: int = 5) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    t = {name: empty(name) for name in SCHEMA}
    t["store"] = fill("store", [
        ("M001", "A", "Istanbul", "Marmara", 41.0, 29.0, "Mall", 400, 1, 5000, "2015-01-01", None),
        ("M002", "B", "Izmir", "Aegean", 38.4, 27.1, "High Street", 300, 1, 4000, "2016-01-01", None),
        ("ONL", "Online", "Istanbul", "Marmara", 41.0, 29.0, "Online", 0, 0, 0, "2012-01-01", None)])
    product, orders, sales, stock, shipment = [], [], [], [], []
    days = pd.date_range(START, LAST, freq="D")
    mondays = [d for d in days if d.weekday() == 0]
    for o, (season, line, sub, seg, cost, list_price, launch, exit_) in OPTIONS.items():
        for s in SIZES:
            p = f"{o}-{s}"
            product.append((p, o, o[:1], "Model", "Name", "Lumoda", "Women", "Tops", sub, line, season, 1,
                            "Black", "BLK", "Alpha", s, 1, "f", "f", "p", "p", "p", seg, cost, list_price,
                            launch, exit_, "SUP01"))
    for o, records in ORDER.items():
        for units, date in records:
            for s in SIZES:
                orders.append((f"PO-{o}-{s}", "initial", o, f"{o}-{s}", "SUP01", date, date, date, units))
    # sales and stock only on the options alive on both sides of T (AW23, SS24, the Outlet OA1 in A1/A2's
    # group) and also on one AW24 SKU (a sale after T: the candidate gate must not see it either)
    for o in ("A1", "A2", "OA1", "B1", "B2", "C1"):
        launch = pd.Timestamp(OPTIONS[o][6])
        for s in SIZES:
            p = f"{o}-{s}"
            for m in ("M001", "M002", "ONL"):
                if m != "ONL":
                    shipment.append((START - pd.Timedelta(days=30), START - pd.Timedelta(days=28),
                                     "DC", m, p, 30, "initial_allocation", "P1"))
                for d in days:
                    if d < launch and o != "C1":
                        continue
                    n = int(rng.poisson(1.2))
                    if n:
                        sales.append((d, m, p, n, n * OPTIONS[o][5], 0.0, None))
                if m == "ONL":
                    continue
                for d in mondays:
                    stock.append((d, m, p, int(rng.integers(0, 6)), 7))
    t["product"] = fill("product", product)
    t["purchase_order"] = fill("purchase_order", orders)
    t["sales"] = fill("sales", sales)
    t["stock"] = fill("stock", stock)
    t["shipment"] = fill("shipment", shipment)
    return t


def connect(tables_: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for name, df in tables_.items():
        con.register("_g", df)
        con.execute(f"create table {name} as select * from _g")
        con.unregister("_g")
    return con
