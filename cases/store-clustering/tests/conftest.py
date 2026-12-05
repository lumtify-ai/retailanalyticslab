"""Shared fixtures: toy tables in the v4 schema (English names).

**Stores** (12; decision day Friday 2025-02-07, launch Monday 2025-02-10):

    S01 Istanbul Mall          Marmara           metro
    S02 Istanbul High Street   Marmara           metro
    S03 Ankara Mall            Central Anatolia  metro
    S04 Ankara High Street     Central Anatolia  metro
    S05 Bursa Mall             Marmara
    S06 Konya High Street      Central Anatolia
    S07 Denizli Mall           Aegean
    S08 Bodrum Mall            Aegean            resort
    S09 Kocaeli Mall           Marmara           NEW: opened 2024-11-23, 10 complete selling weeks by the decision day
    S10 Istanbul Mall          Marmara           closed: closed on 2024-09-18
    S11 Istanbul Outlet        Marmara           outlet (out of scope)
    ONL Online                 Marmara           online (out of scope)

Scope: S01–S09 (9; 8 clustered, 1 new). Three visible regions: Marmara, Central Anatolia, Aegean.

**Products** (7 SKUs, 4 options): Collection SS24 T-shirt (`SKU-SS24` M/3 and `SKU-SS24-S` S/2) and AW24
Jacket (`SKU-AW24` M/3 and `SKU-AW24-L` L/4), Women's Alpha; Basic Trousers (`SKU-BAS-36` 36/2,
`SKU-BAS-40` 40/4), Women's Numeric; NOS Bag (`SKU-NOS-STD`, One Size, a single size).

**Sales** (two seasons): every store every Monday from the Monday it opened to 2025-02-03; between
2024-02-05 … 2024-08-26 the SS24 Collection SKUs, after that the AW24 Collection SKUs; Basic and NOS
every week. The main Collection row (`SKU-SS24` / `SKU-AW24`) is the row the scope tests rely on; the
other SKUs are added on the same Mondays (the selling week count does not change). The quantities
follow the store's toy profile (`_PROFILE`; not the hidden segment, the fiction that makes the sales):
`young` (S01, S03) sells much Collection and the small size, `family` Basic and the large size, `resort`
(S08) much in summer. Every fourth week's Tuesday has a return row (`SKU-BAS-40`, -1). After the decision
day (2025-02-10) every open store has one more row: the scope and the features must not see it.

**Stock** (Monday photos): for each SKU of the season of every physical store, the Monday after each
selling week (the photo describes the 7 days before it) units 10, `in_stock_days` 7; also the 2025-02-10
and 2025-02-17 photos after the decision day. `ONL` holds no stock.

**Hidden segment** only in the `hidden` fixture (`hidden_store`: store_id, segment); `tables` does
not carry it.

The Turkish fixture's values in English (glossary): the toy price segment `üst` (not a real segment)
is `upper`, the toy hidden segments `metropol_aile` and `turistik` are `metro_family` and `resort`.
"""

import duckdb
import pandas as pd
import pytest

DECISION = pd.Timestamp("2025-02-07")
LAUNCH = pd.Timestamp("2025-02-10")

_STORES = [   # store_id, name, city, region, type, latitude, area_sqm, opening, closing
    ("S01", "Istanbul 1", "Istanbul", "Marmara", "Mall", 41.01, 700, "2015-03-02", None),
    ("S02", "Istanbul 2", "Istanbul", "Marmara", "High Street", 41.03, 350, "2016-03-07", None),
    ("S03", "Ankara 1", "Ankara", "Central Anatolia", "Mall", 39.93, 650, "2015-09-07", None),
    ("S04", "Ankara 2", "Ankara", "Central Anatolia", "High Street", 39.91, 380, "2017-02-06", None),
    ("S05", "Bursa 1", "Bursa", "Marmara", "Mall", 40.19, 600, "2016-10-03", None),
    ("S06", "Konya 1", "Konya", "Central Anatolia", "High Street", 37.87, 320, "2018-04-02", None),
    ("S07", "Denizli 1", "Denizli", "Aegean", "Mall", 37.78, 560, "2019-05-06", None),
    ("S08", "Bodrum 1", "Bodrum", "Aegean", "Mall", 37.04, 540, "2019-06-03", None),
    ("S09", "Kocaeli 1", "Kocaeli", "Marmara", "Mall", 40.85, 900, "2024-11-23", None),
    ("S10", "Istanbul 3", "Istanbul", "Marmara", "Mall", 41.00, 410, "2016-05-02", "2024-09-18"),
    ("S11", "Istanbul Outlet", "Istanbul", "Marmara", "Outlet", 41.05, 800, "2017-01-02", None),
    ("ONL", "Online", "Gebze", "Marmara", "Online", 40.80, 0, "2015-01-05", None),
]
_EVENTS = [   # store_id, event, decision_date, event_date, event_end_date
    ("S09", "opening", "2024-09-01", "2024-11-23", None),
    ("S10", "closure", "2024-07-01", "2024-09-18", None),
]
SKU_SS24, SKU_AW24 = "SKU-SS24", "SKU-AW24"
_PRODUCTS = [   # product_id, option_id, line, season_code, wave, launch, exit, category, subcategory, segment, fit, size_set, size, order
    (SKU_SS24, "OPT-SS24", "Collection", "SS24", 1, "2024-02-12", "2024-08-26",
     "Tops", "T-shirt", "mid", "regular", "Women's Alpha", "M", 3),
    ("SKU-SS24-S", "OPT-SS24", "Collection", "SS24", 1, "2024-02-12", "2024-08-26",
     "Tops", "T-shirt", "mid", "regular", "Women's Alpha", "S", 2),
    (SKU_AW24, "OPT-AW24", "Collection", "AW24", 1, "2024-09-02", "2025-02-24",
     "Outerwear", "Jacket", "upper", "slim", "Women's Alpha", "M", 3),
    ("SKU-AW24-L", "OPT-AW24", "Collection", "AW24", 1, "2024-09-02", "2025-02-24",
     "Outerwear", "Jacket", "upper", "slim", "Women's Alpha", "L", 4),
    ("SKU-BAS-36", "OPT-BAS", "Basic", "CONTINUITY", 0, "2022-07-04", None,
     "Bottoms", "Trousers", "entry", "relaxed", "Women's Numeric", "36", 2),
    ("SKU-BAS-40", "OPT-BAS", "Basic", "CONTINUITY", 0, "2022-07-04", None,
     "Bottoms", "Trousers", "entry", "relaxed", "Women's Numeric", "40", 4),
    ("SKU-NOS-STD", "OPT-NOS", "NOS", "CONTINUITY", 0, "2022-07-04", None,
     "Accessories", "Bag", "mid", "regular", "One Size", "OS", 1),
]

# the toy profile that makes the sales (not the hidden segment); a store not listed is "family"
_PROFILE = {"S01": "young", "S03": "young", "S08": "resort"}
# profile -> (second Collection size, Basic 36, Basic 40, NOS) weekly units; resort ×3 in the summer months
_QUANTITY = {"young": (3, 2, 1, 1), "family": (1, 1, 3, 1), "resort": (2, 2, 2, 2)}

_S, _T = "string", "datetime64[ns]"
SCHEMA = {   # the columns of the real v4 schema used in the toy tables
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
}


def fill(table: str, rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(SCHEMA[table]))
    for c, t in SCHEMA[table].items():
        df[c] = pd.to_datetime(df[c]) if t == _T else df[c].astype(t)
    return df


def _weeks(opening, closing) -> pd.DatetimeIndex:
    """The store's selling Mondays (2024-02-05 … 2025-02-03 or until closing)."""
    first = pd.Timestamp(opening)
    first = first + pd.Timedelta(days=(7 - first.weekday()) % 7)         # the opening week or the next Monday
    first = max(first, pd.Timestamp("2024-02-05"))
    last = pd.Timestamp(closing) if closing else pd.Timestamp("2025-02-03")
    return pd.date_range(first, last, freq="7D")


def _season_skus(t: pd.Timestamp) -> tuple[str, str]:
    return (SKU_SS24, "SKU-SS24-S") if t < pd.Timestamp("2024-09-02") else (SKU_AW24, "SKU-AW24-L")


def _sales() -> list[tuple]:
    rows = []
    for i, (m, _n, _c, _r, _t, _la, _a, opening, closing) in enumerate(_STORES):
        second, b36, b40, nos = _QUANTITY[_PROFILE.get(m, "family")]
        for j, t in enumerate(_weeks(opening, closing)):
            main, side = _season_skus(t)
            units = 1 + (i + t.isocalendar().week) % 4
            rows.append((t, m, main, units, 100.0 * units, 0.0, None))
            k = 3 if _PROFILE.get(m) == "resort" and t.month in (6, 7, 8) else 1
            rows += [(t, m, sku, a * k, 50.0 * a * k, 0.0, None)
                     for sku, a in ((side, second), ("SKU-BAS-36", b36), ("SKU-BAS-40", b40),
                                    ("SKU-NOS-STD", nos))]
            if j % 4 == 3:      # a return: a Basic back on the shelf
                rows.append((t + pd.Timedelta(days=1), m, "SKU-BAS-40", -1, -50.0, 0.0, None))
        if not closing:     # after the decision day: the scope must not see it
            rows.append((LAUNCH, m, SKU_AW24, 3, 300.0, 0.0, None))
    return rows


def _stock() -> list[tuple]:
    rows = []
    for m, _n, _c, _r, type_, _la, _a, opening, closing in _STORES:
        if type_ == "Online":
            continue
        for t in _weeks(opening, closing):
            d = t + pd.Timedelta(days=7)                            # the photo describes the week before
            rows += [(d, m, sku, 10, 7) for sku in _season_skus(t) + ("SKU-BAS-36", "SKU-BAS-40",
                                                                      "SKU-NOS-STD")]
        if not closing:     # the photos after the decision day
            rows += [(d, m, sku, 10, 7) for d in (LAUNCH, LAUNCH + pd.Timedelta(days=7))
                     for sku in (SKU_AW24, "SKU-AW24-L", "SKU-BAS-36")]
    return rows


def toy_tables() -> dict[str, pd.DataFrame]:
    store = fill("store", [(m, n, c, r, la, 29.0, t, a, 1, 8 * a + 100, o, k)
                           for m, n, c, r, t, la, a, o, k in _STORES])
    return {
        "store": store,
        "store_event": fill("store_event", _EVENTS),
        "product": fill("product", _PRODUCTS),
        "sales": fill("sales", _sales()),
        "stock": fill("stock", _stock()),
    }


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    return toy_tables()


@pytest.fixture
def hidden() -> pd.DataFrame:
    """The hidden segment table (only for the referee / measurement tests)."""
    seg = {"S01": "metro_young", "S02": "anatolian_family", "S03": "metro_young",
           "S04": "metro_family", "S05": "anatolian_family", "S06": "anatolian_family",
           "S07": "anatolian_family", "S08": "resort", "S09": "anatolian_family"}
    return pd.DataFrame({"store_id": list(seg), "segment": list(seg.values())})


def toy_connect(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for name, df in tables.items():
        con.register("_temporary", df)
        con.execute(f"create table {name} as select * from _temporary")
        con.unregister("_temporary")
    return con
