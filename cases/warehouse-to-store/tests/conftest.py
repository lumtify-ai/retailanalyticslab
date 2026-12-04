"""Shared fixtures and the temporary v2 skip list.

`TEMP_V2`: old (v2) tests of modules not yet moved to v4. Each calls
`temp_skip(__name__)` at the top of its file; when the module leaves the list the skip
goes. The list only shrinks; the last task (Task 16) checks that it is empty.

`toy_tables` / `toy_con`: a toy world with the v4 schema (DuckDB in memory). Launch
2025-02-10 (Monday, d0); 14 days (d0…d13), Monday snapshots on d0, d7, d14. Two products
(A-S, A-M, one option); stores:

    S1  Istanbul (Marmara)          A-S and A-M sell every day, plenty of stock
    S2  Ankara (Central Anatolia)   3 units of A-S sell in the first three days, then
                                    empty; A-M in stock but never sells
    S3  Bursa (Marmara)             NOT Istanbul (the Marmara region ≠ Istanbul); no movement
    ONL online                      A-S 1 a day; A-M 2 on d5; A-M's DC stock runs out on d10

A duplicated sale (a second copy of S1 A-S on d3) and a return (S1 A-M on d4, -1) are
there on purpose. The Monday snapshots are computed from the flows by `_snapshot`; stock
conservation holds.
"""

import duckdb
import pandas as pd
import pytest
from retail_analytics import order

# v2 tests not yet moved to v4: module name -> the task that moves it
TEMP_V2: dict[str, str] = {}
TEMP_V2_INITIAL = frozenset(TEMP_V2)  # the exemption only shrinks


def temp_skip(module_name: str) -> None:
    """Skips at module level if the module is in `TEMP_V2` (an old v2 test). The modules
    the old test imports may have been deleted; so it is called BEFORE the imports."""
    name = module_name.rsplit(".", 1)[-1]
    if name in TEMP_V2:
        pytest.skip(f"v2 test; moving it to v4: {TEMP_V2[name]}", allow_module_level=True)


D0 = pd.Timestamp("2025-02-10")  # launch, Monday


def day(n: int) -> pd.Timestamp:
    return D0 + pd.Timedelta(days=n)


_S, _T = "string", "datetime64[ns]"
# The real v4 schema (only the tables and columns the case reads)
_SCHEMA = {
    "store": {"store_id": _S, "name": _S, "city": _S, "region": _S, "latitude": "float64",
              "longitude": "float64", "type": _S, "area_sqm": "int64", "floors": "int64",
              "capacity": "int64", "opening_date": _T, "closing_date": _T},
    "store_event": {"store_id": _S, "event": _S, "decision_date": _T, "event_date": _T,
                    "event_end_date": _T},
    "product": {"product_id": _S, "option_id": _S, "line": _S, "season_code": _S, "wave": "int64",
                "launch_date": _T, "exit_date": _T, "supplier_id": _S},
    "sales": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32", "revenue": "float64",
              "discount_amount": "float64", "promotion_id": _S},
    "stock": {"date": _T, "store_id": _S, "product_id": _S, "units": "int32", "in_stock_days": "int8"},
    "dc_stock": {"date": _T, "product_id": _S, "units": "int32"},
    "shipment": {"date": _T, "arrival_date": _T, "source": _S, "destination": _S, "product_id": _S,
                 "units": "int32", "type": _S, "pack_id": _S},
    "purchase_order": {"order_id": _S, "type": _S, "option_id": _S, "product_id": _S, "supplier_id": _S,
                       "order_date": _T, "planned_delivery": _T, "actual_delivery": _T,
                       "units": "int32"},
}


def _fill(table: str, rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(_SCHEMA[table]))
    for c, t in _SCHEMA[table].items():
        df[c] = pd.to_datetime(df[c]) if t == _T else df[c].astype(t)
    return df


PRODUCTS = ("A-S", "A-M")
# cell -> {arrival day: units} (initial allocation d0; later ones replenishment / outlet transfer)
_ARRIVAL = {
    ("S1", "A-S"): {0: 60, 8: 12},
    ("S1", "A-M"): {0: 30, 1: 7},
    ("S2", "A-S"): {0: 3},
    ("S2", "A-M"): {0: 10, 9: 4},
}
_GROSS = {  # cell -> {day: positive sales row}
    ("S1", "A-S"): {i: 2 for i in range(14)},
    ("S1", "A-M"): {i: 1 for i in range(14)},
    ("S2", "A-S"): {0: 1, 1: 1, 2: 1},
    ("S2", "A-M"): {},
}
_RETURN = {("S1", "A-M"): {4: 1}}  # a return of 1 unit on d4 (a negative row)
_ONLINE = {"A-S": {i: 1 for i in range(14)}, "A-M": {5: 2}}


def _snapshot(arrival: dict[int, int], gross: dict[int, int], ret: dict[int, int]) -> dict[int, tuple[int, int]]:
    """{Monday: (snapshot units, in_stock_days)}. The snapshot is taken on Monday morning,
    before the day's movements (= the previous day's closing stock; the store is empty on
    d0); a return goes back to the shelf at the end of the day. In-stock day: a day whose
    opening stock (after the arrival) > 0."""
    last, opening, closing = 0, {}, {}
    for d in range(14):
        opening[d] = last + arrival.get(d, 0)
        last = opening[d] - gross.get(d, 0) + ret.get(d, 0)
        closing[d] = last
    return {0: (0, 0),
            7: (closing[6], sum(opening[d] > 0 for d in range(7))),
            14: (closing[13], sum(opening[d] > 0 for d in range(7, 14)))}


def toy_tables() -> dict[str, pd.DataFrame]:
    store = _fill("store", [
        ("S1", "One", "Istanbul", "Marmara", 41.0, 29.0, "Mall", 400, 1, 5000, "2015-01-01", None),
        ("S2", "Two", "Ankara", "Central Anatolia", 39.9, 32.8, "High Street", 300, 1, 4000, "2016-01-01", None),
        ("S3", "Three", "Bursa", "Marmara", 40.2, 29.0, "Mall", 350, 1, 4500, "2017-01-01", None),
        ("ONL", "Online", "Gebze", "Marmara", 40.8, 29.4, "Online", 0, 0, 0, "2012-01-01", None),
    ])
    product = _fill("product", [(u, "OPT-A", "Collection", "SS25", 1, D0, day(28), "SUP01") for u in PRODUCTS])
    shipment = [(day(-2), day(0), "DC", m, u, v[0], "initial_allocation", f"PK-{u}")
                for (m, u), v in _ARRIVAL.items()]
    shipment += [
        # replenishment Mondays: d0 (week 0, 7 units), d7 (week 1, 12 units), d14 (outside the window)
        (day(0), day(1), "DC", "S1", "A-M", 7, "replenishment", None),
        (day(7), day(8), "DC", "S1", "A-S", 12, "replenishment", None),
        (day(14), day(16), "DC", "S1", "A-S", 9, "replenishment", None),
        # not counted as replenishment
        (day(7), day(9), "DC", "S2", "A-M", 4, "outlet_transfer", None),
    ]
    sales = []
    for (m, u), gr in _GROSS.items():
        sales += [(day(i), m, u, n, 100.0 * n, 0.0, None) for i, n in gr.items()]
    for (m, u), rt in _RETURN.items():
        sales += [(day(i), m, u, -n, -100.0 * n, 0.0, None) for i, n in rt.items()]
    for u, d in _ONLINE.items():
        sales += [(day(i), "ONL", u, n, 100.0 * n, 0.0, None) for i, n in d.items()]
    sales.append((day(3), "S1", "A-S", 2, 200.0, 0.0, None))  # duplicate: a second copy of d3
    stock = []
    for (m, u), arrival in _ARRIVAL.items():
        for p, (units, sd) in _snapshot(arrival, _GROSS[(m, u)], _RETURN.get((m, u), {})).items():
            stock.append((day(p), m, u, units, sd))
    dc = []
    for i in range(15):
        dc.append((day(i), "A-S", 100 - i))
        dc.append((day(i), "A-M", 50 if i < 10 else 0))

    t = {name: _fill(name, []) for name in _SCHEMA}
    t["store"], t["product"], t["shipment"] = store, product, _fill("shipment", shipment)
    # Sorted as the published tables: (date, store, product) in canonical order (the online
    # store after the physical ones, as the Turkish M1 < ONL)
    t["sales"] = _canonical(_fill("sales", sales))
    t["stock"] = _canonical(_fill("stock", stock))
    t["dc_stock"] = _fill("dc_stock", dc)
    return t


def _canonical(df: pd.DataFrame) -> pd.DataFrame:
    def k(s: pd.Series) -> pd.Series:
        if s.name == "store_id":
            return pd.Series([order.key("store_id", v) for v in s], index=s.index)
        return s

    return df.sort_values(["date", "store_id", "product_id"], key=k, ignore_index=True)


def toy_connect(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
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
