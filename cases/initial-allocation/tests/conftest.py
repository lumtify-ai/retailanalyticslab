"""Shared fixtures: a toy world with the v4 schema and the toy counterpart of the published
tables, in English (the names the engine's `World` and the English dataset carry).

**World** (`toy_world`): a small object carrying the public fields of the engine's English
`World` (`initial_allocation.engine.World`). Fields a decision module must never read (the
generator's own world `native`, the hidden truth `rpt_deviation`, and the generator's
hidden fields `lam`, `hidden_*`, `elasticity*`, `initial_orders`) blow the test up if read
(`build_map` and the policies must not touch them).

    stores      S1 Istanbul (Mall), S2 Ankara (High Street), S3 Bursa (Mall),
                S4 Izmir (High Street), SO Istanbul (Outlet type), ONL (online, the last row)
    options     6, with different attributes (SKU = option × size; accessories one size):

        0 GA  SS23 Collection w1  Women Tops     Women's Alpha  (5 sizes)
        1 GB  SS24 Collection w2  Men Bottoms    Men's Numeric  (5)
        2 A   SS25 Collection w1  Men Tops       Men's Alpha    (5)  <- the tracked option
        3 B   SS25 Collection w2  Women Outerwear Women's Alpha (5)  launch after the window
        4 C   SS25 Outlet    w1   Unisex Tops    Unisex Alpha   (5)
        5 X   SS25 Collection w3  Accessories    One Size       (1)

                subcategory, price segment, fit, fabric, colour, pattern, list price and
                `initial_buy` (public fields) in `_ATTRIBUTES` / `_INITIAL_BUY`

    cells       physical store × Collection SKUs, SO × Outlet SKUs, ONL × every SKU
    packs       1-2-2-1-1 (= 7) in the five-size sets, One Size a single size (6)
    calendar    2025-02-03 (Monday, day 0) – 2025-02-23, 21 days

**Tables** (`toy_tables`): two weeks of the `A-1` SKU (`OPT-A-1`) that can be followed by
hand. Launch D0 = 2025-02-10 (Monday, world day 7); d0…d13 = world days 7…20; Monday
snapshots d0, d7, d14. Only this SKU's cells have flows:

    (S1, A-1)   6 arrive on d0; sales d0:2 d1:2 d2:2 d5:1 d6:1 d8:1; 4 arrive on d5
                (replenishment); 1 return on d7 (a negative row, back on the shelf at the
                end of the day); d1's row is duplicated.
                shelf before sales d0…d13: 6 4 2 0 0 4 3 2(+1 return at day end) 3 2 2 2 2 2
                in stock: T T T F F T T T T T T T T T      (d2 sold out: gross >= shelf, still in stock)
    (S2, A-1)   3 arrive on d0, 1 sells on each of d0 d1 d2; empty afterwards
                in stock: T T T F F F F F F F F F F F
    (ONL, A-1)  DC morning stock d0…d14: 6 5 4 3 2 1 0 0 …; one online sale on each of d0…d5
                in stock: T T T T T T F F F F F F F F

The Monday snapshots are computed from the flows by `_snapshot` (stock conservation holds).

Ported from the Turkish `tests/conftest.py`: the same world, the same numbers; ids and
labels in English (store ids S…, `DC`, the glossary's values; the toy-only values the
glossary has no row for, such as the Blue colour or the tartan pattern, take plain English).
"""

from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

D0 = pd.Timestamp("2025-02-10")      # the launch of option A, a Monday
WORLD_START = pd.Timestamp("2025-02-03")   # day 0 of the toy world (a Monday)
DAY_D0 = (D0 - WORLD_START).days           # the world day of d0 (7)


def day(n: int) -> pd.Timestamp:
    return D0 + pd.Timedelta(days=n)


# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------

_STORES = [   # store_id, name, city, region, type
    ("S1", "One", "Istanbul", "Marmara", "Mall"),
    ("S2", "Two", "Ankara", "Central Anatolia", "High Street"),
    ("S3", "Three", "Bursa", "Marmara", "Mall"),
    ("S4", "Four", "Izmir", "Aegean", "High Street"),
    ("SO", "Outlet", "Istanbul", "Marmara", "Outlet"),
    ("ONL", "Online", "Gebze", "Marmara", "Online"),
]
_OPTIONS = [   # option_id, season, line, wave, category, gender, size_set, number of sizes
    ("OPT-GA", "SS23", "Collection", 1, "Tops", "Women", "Women's Alpha", 5),
    ("OPT-GB", "SS24", "Collection", 2, "Bottoms", "Men", "Men's Numeric", 5),
    ("OPT-A", "SS25", "Collection", 1, "Tops", "Men", "Men's Alpha", 5),
    ("OPT-B", "SS25", "Collection", 2, "Outerwear", "Women", "Women's Alpha", 5),
    ("OPT-C", "SS25", "Outlet", 1, "Tops", "Unisex", "Unisex Alpha", 5),
    ("OPT-X", "SS25", "Collection", 3, "Accessories", "Unisex", "One Size", 1),
]
# the options' public attributes (in the row order of `options`) and initial buy (`initial_buy`)
_ATTRIBUTE_COLUMNS = ("subcategory", "price_segment", "fit", "fabric", "colour", "pattern",
                      "list_price")
_ATTRIBUTES = [
    ("Blouse", "mid", "regular", "cotton", "White", "plain", 499.99),
    ("Trousers", "mid", "slim", "denim", "Blue", "plain", 899.99),
    ("T-shirt", "entry", "regular", "cotton", "Black", "plain", 299.99),
    ("Jacket", "premium", "oversized", "wool", "Beige", "tartan", 1499.99),
    ("Sweatshirt", "entry", "relaxed", "cotton", "Grey", "printed", 399.99),
    ("Hat", "entry", "standard", "cotton", "Black", "plain", 199.99),
]
_INITIAL_BUY = [700, 1400, 2100, 1400, 700, 600]
_SEASON = [   # season, wave, launch, markdown_start, exit (from the published v4)
    ("SS23", 1, "2023-02-13", "2023-07-03", "2023-08-28"),
    ("SS23", 2, "2023-03-20", "2023-07-03", "2023-08-28"),
    ("SS23", 3, "2023-04-24", "2023-07-03", "2023-08-28"),
    ("SS24", 1, "2024-02-12", "2024-07-01", "2024-08-26"),
    ("SS24", 2, "2024-03-18", "2024-07-01", "2024-08-26"),
    ("SS24", 3, "2024-04-22", "2024-07-01", "2024-08-26"),
    ("SS25", 1, "2025-02-10", "2025-06-30", "2025-08-25"),
    ("SS25", 2, "2025-03-17", "2025-06-30", "2025-08-25"),
    ("SS25", 3, "2025-04-21", "2025-06-30", "2025-08-25"),
]
_SIZE_SHARE = np.array([1, 2, 2, 1, 1]) / 7


class _Hidden:
    """A hidden field: the test blows up if it is read."""

    def __init__(self, name: str):
        self.name = name

    def __get__(self, obj, owner=None):
        raise AssertionError(f"hidden field read: {self.name}")


class ToyWorld(SimpleNamespace):
    native = _Hidden("native")
    rpt_deviation = _Hidden("rpt_deviation")
    lam = _Hidden("lam")
    hidden_store = _Hidden("hidden_store")
    hidden_supplier = _Hidden("hidden_supplier")
    hidden_demand = _Hidden("hidden_demand")
    elasticity = _Hidden("elasticity")
    elasticity_cell = _Hidden("elasticity_cell")
    initial_orders = _Hidden("initial_orders")


def toy_world() -> ToyWorld:
    stores = pd.DataFrame(
        [(s, name, city, region, kind) for s, name, city, region, kind in _STORES],
        columns=["store_id", "name", "city", "region", "type"])
    stores["opening_date"] = pd.Timestamp("2015-01-01")
    stores["closing_date"] = pd.NaT

    options = pd.DataFrame(
        [(o, sz, ln, w, c, g, ss) for o, sz, ln, w, c, g, ss, _ in _OPTIONS],
        columns=["option_id", "season_code", "line", "wave", "category", "gender", "size_set"])
    options["wave"] = options["wave"].astype("Int64")
    launch = {(r[0], r[1]): pd.Timestamp(r[2]) for r in _SEASON}
    exit_ = {r[0]: pd.Timestamp(r[4]) for r in _SEASON}
    options["launch_date"] = [launch[(sz, int(w))] for sz, w in
                              zip(options["season_code"], options["wave"])]
    options["exit_date"] = [exit_[sz] for sz in options["season_code"]]
    for c, values in zip(_ATTRIBUTE_COLUMNS, zip(*_ATTRIBUTES)):
        options[c] = list(values)

    sku_row, sku_option, sku_share = [], [], []
    for o, (oid, *_rest, n) in enumerate(_OPTIONS):
        for b in range(1, n + 1):
            sku_row.append((f"{oid}-{b}", oid, b))
            sku_option.append(o)
            sku_share.append(_SIZE_SHARE[b - 1] if n == 5 else 1.0)
    products = pd.DataFrame(sku_row, columns=["product_id", "option_id", "size_order"])
    products = products.merge(options[["option_id", "line", "season_code", "wave", "size_set",
                                       "launch_date", "exit_date"]], on="option_id")

    packs = pd.DataFrame(
        [(f"PK{i + 1:02d}", ss, b + 1, a)
         for i, ss in enumerate(["Men's Alpha", "Men's Numeric", "Women's Alpha", "Unisex Alpha"])
         for b, a in enumerate([1, 2, 2, 1, 1])] + [("PK05", "One Size", 1, 6)],
        columns=["pack_id", "size_set", "size_order", "units"])

    seasons = pd.DataFrame(_SEASON, columns=["season_code", "wave", "launch_date",
                                             "markdown_start", "exit_date"])
    for c in ("launch_date", "markdown_start", "exit_date"):
        seasons[c] = pd.to_datetime(seasons[c])

    date = pd.date_range(WORLD_START, periods=21, freq="D")
    calendar = pd.DataFrame({"date": date, "is_monday": date.weekday == 0})

    # cells: physical store × non-Outlet SKU; SO × Outlet SKU; ONL × every SKU
    onl_m = len(_STORES) - 1
    cm, cs = [], []
    for m, (_, _, _, _, kind) in enumerate(_STORES):
        for s, o in enumerate(sku_option):
            outlet_option = _OPTIONS[o][2] == "Outlet"
            if kind == "Online" or (kind == "Outlet") == outlet_option:
                cm.append(m)
                cs.append(s)
    cm, cs = np.array(cm), np.array(cs)
    sku_option = np.array(sku_option)
    return ToyWorld(
        stores=stores, products=products, options=options, packs=packs,
        seasons=seasons, calendar=calendar, store_events=pd.DataFrame(columns=["store_id", "event"]),
        cell_store=cm, cell_sku=cs, cell_option=sku_option[cs],
        cell_online=cm == onl_m,
        cell_outlet_transfer=np.array([_STORES[m][4] == "Outlet" for m in cm]),
        sku_option=sku_option, sku_size_share=np.array(sku_share), initial_buy=np.array(_INITIAL_BUY),
        n_days=len(calendar))


@pytest.fixture
def world() -> ToyWorld:
    return toy_world()


# ---------------------------------------------------------------------------
# The toy counterpart of the published tables
# ---------------------------------------------------------------------------

_S, _T = "string", "datetime64[ns]"
# The real v4 schema (the tables and columns the shared `stock` module reads)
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
    "purchase_order": {"order_id": _S, "type": _S, "option_id": _S, "product_id": _S,
                       "supplier_id": _S, "order_date": _T, "planned_delivery": _T,
                       "actual_delivery": _T, "units": "int32"},
}


def _fill(table: str, rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(_SCHEMA[table]))
    for c, t in _SCHEMA[table].items():
        df[c] = pd.to_datetime(df[c]) if t == _T else df[c].astype(t)
    return df


TRACKED = "OPT-A-1"
# cell -> {arrival day: units}
_ARRIVAL = {("S1", TRACKED): {0: 6, 5: 4}, ("S2", TRACKED): {0: 3}}
_GROSS = {("S1", TRACKED): {0: 2, 1: 2, 2: 2, 5: 1, 6: 1, 8: 1},
          ("S2", TRACKED): {0: 1, 1: 1, 2: 1}}
_RETURN = {("S1", TRACKED): {7: 1}}      # back on the shelf at the end of the day
_ONLINE = {i: 1 for i in range(6)}     # online sales d0…d5
_DC = [6, 5, 4, 3, 2, 1] + [0] * 9     # DC morning stock d0…d14


def _snapshot(arrival: dict[int, int], gross: dict[int, int],
              returns: dict[int, int]) -> dict[int, tuple[int, int]]:
    """{Monday: (snapshot units, in_stock_days)}. The snapshot is taken on Monday morning,
    before the day's movements (= the previous day's close; the store is empty on d0); a
    return goes back on the shelf at the end of the day."""
    last, opening, close = 0, {}, {}
    for g in range(14):
        opening[g] = last + arrival.get(g, 0)
        last = opening[g] - gross.get(g, 0) + returns.get(g, 0)
        close[g] = last
    return {0: (0, 0),
            7: (close[6], sum(opening[g] > 0 for g in range(7))),
            14: (close[13], sum(opening[g] > 0 for g in range(7, 14)))}


def toy_tables() -> dict[str, pd.DataFrame]:
    w = toy_world()
    store = _fill("store", [
        (s, name, city, region, 41.0, 29.0, kind, 400, 1, 5000, "2015-01-01", None)
        for s, name, city, region, kind in _STORES])
    product = _fill("product", [
        (r.product_id, r.option_id, r.line, r.season_code, int(r.wave), r.launch_date,
         r.exit_date, "SUP01") for r in w.products.itertuples()])
    shipment = [(day(-2), day(0), "DC", s, p, v[0], "initial_allocation", f"PK-{p}")
                for (s, p), v in _ARRIVAL.items()]
    shipment += [(day(4), day(5), "DC", "S1", TRACKED, 4, "replenishment", None)]
    sales = []
    for (s, p), gr in _GROSS.items():
        sales += [(day(i), s, p, n, 100.0 * n, 0.0, None) for i, n in gr.items()]
    for (s, p), rt in _RETURN.items():
        sales += [(day(i), s, p, -n, -100.0 * n, 0.0, None) for i, n in rt.items()]
    sales += [(day(i), "ONL", TRACKED, n, 100.0 * n, 0.0, None) for i, n in _ONLINE.items()]
    sales.append((day(1), "S1", TRACKED, 2, 200.0, 0.0, None))   # duplicate: a second copy of d1
    stock = []
    for (s, p), arrival in _ARRIVAL.items():
        for d, (units, sd) in _snapshot(arrival, _GROSS[(s, p)], _RETURN.get((s, p), {})).items():
            stock.append((day(d), s, p, units, sd))
    dc = [(day(i), TRACKED, a) for i, a in enumerate(_DC)]

    t = {name: _fill(name, []) for name in _SCHEMA}
    t["store"], t["product"], t["shipment"] = store, product, _fill("shipment", shipment)
    # sorted by (date, store_id, product_id): the toy ids sort the same in both editions
    t["sales"] = _fill("sales", sales).sort_values(["date", "store_id", "product_id"], ignore_index=True)
    t["stock"] = _fill("stock", stock).sort_values(["date", "store_id", "product_id"], ignore_index=True)
    t["dc_stock"] = _fill("dc_stock", dc)
    return t


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    return toy_tables()


def toy_connect(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for name, df in tables.items():
        con.register("_temp", df)
        con.execute(f"create table {name} as select * from _temp")
        con.unregister("_temp")
    return con
