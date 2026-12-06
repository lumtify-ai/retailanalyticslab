"""Toy run records for the metrics (`initial_allocation.engine.Run`; the tables in the run's schema, only the
columns the metrics read).

Game season AW24; window [2024-08-19, 2025-05-19) (earliest launch → exit 2025-02-24 + 84 days).

    option  season       line        subcategory  segment  cost  SKUs
    C1      AW24         Collection  Coat         mid      100   C1-S, C1-M
    C2      AW24         Collection  Coat         mid       80   C2-M
    C3      AW24         Collection  Jumper       mid       50   C3-M
    O1      AW24         Outlet      Coat         entry     30   O1-M
    X1      SS24         Collection  Shirt        mid       40   X1-M
    B1      CONTINUITY   Basic       Coat         entry     20   B1-M

Stores: M001 (Mall), OUT1 (Outlet), ONL (Online). `lumoda()` is the baseline; `cut_c1()` the arm that cuts C1
(C1 has no row at all, its demand goes to substitution and permanent loss; its price is at list: the `price`
rows' rate is 0, Ruling R16). The values are worked out by hand in `test_contribution_formula` (EXPECTED at the
end of the module).

Ported from the Turkish `tests/oyuncak_kosu.py`. The domain values are English (`glossary/values.tsv`); the
toy's made-up price segment `alt` is `entry`.
"""

import pandas as pd
from initial_allocation import engine

T = pd.Timestamp
START, END = T("2024-08-19"), T("2025-05-19")

# option -> (season, line, subcategory, segment, cost, list, launch, exit, sizes)
OPTIONS = {
    "C1": ("AW24", "Collection", "Coat", "mid", 100.0, 250.0, "2024-08-19", "2025-02-24", ("S", "M")),
    "C2": ("AW24", "Collection", "Coat", "mid", 80.0, 200.0, "2024-09-23", "2025-02-24", ("M",)),
    "C3": ("AW24", "Collection", "Jumper", "mid", 50.0, 150.0, "2024-10-28", "2025-02-24", ("M",)),
    "O1": ("AW24", "Outlet", "Coat", "entry", 30.0, 60.0, "2024-08-19", "2025-02-24", ("M",)),
    "X1": ("SS24", "Collection", "Shirt", "mid", 40.0, 100.0, "2024-02-12", "2024-08-26", ("M",)),
    "B1": ("CONTINUITY", "Basic", "Coat", "entry", 20.0, 50.0, "2022-07-04", None, ("M",)),
}


def product() -> pd.DataFrame:
    rows = []
    for o, (season, line, sub, seg, cost, list_price, launch, exit_, sizes) in OPTIONS.items():
        for s in sizes:
            rows.append((f"{o}-{s}", o, line, season, sub, seg, cost, list_price, T(launch),
                         T(exit_) if exit_ else pd.NaT, "SUP01"))
    return pd.DataFrame(rows, columns=["product_id", "option_id", "line", "season_code", "subcategory",
                                       "price_segment", "cost_price", "list_price", "launch_date",
                                       "exit_date", "supplier_id"])


def store() -> pd.DataFrame:
    return pd.DataFrame({"store_id": ["M001", "OUT1", "ONL"], "type": ["Mall", "Outlet", "Online"]})


def _df(rows, columns, dates=("date",)) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=columns)
    for c in dates:
        df[c] = pd.to_datetime(df[c])
    return df


SALES = ["date", "store_id", "product_id", "units", "revenue", "discount_amount", "promotion_id"]
SALES_ROWS = [
    ("2024-08-18", "M001", "C1-S", 5, 1250.0),     # before the window
    ("2024-09-01", "M001", "C1-S", 10, 2500.0),
    ("2024-09-02", "M001", "C1-M", 4, 1000.0),
    ("2024-10-01", "M001", "C1-S", -1, -250.0),    # return
    ("2025-03-10", "OUT1", "C2-M", 6, 600.0),      # outlet transfer
    ("2025-05-19", "OUT1", "C2-M", 3, 300.0),      # the window's end: outside
    ("2024-12-01", "ONL", "C3-M", 2, 300.0),
    ("2024-08-20", "M001", "X1-M", 5, 400.0),
    ("2025-01-05", "M001", "B1-M", 20, 1000.0),
    ("2025-04-01", "OUT1", "O1-M", 4, 200.0),
]


def sales(rows=SALES_ROWS) -> pd.DataFrame:
    return _df([(*s, 0.0, None) for s in rows], SALES)


STOCK = ["date", "store_id", "product_id", "units", "in_stock_days"]
STOCK_ROWS = [
    ("2025-05-19", "M001", "C1-S", 2),
    ("2025-05-19", "OUT1", "C2-M", 5),
    ("2025-05-12", "M001", "C1-M", 9),             # an earlier snapshot
    ("2025-05-19", "M001", "B1-M", 50),
]
DC_ROWS = [
    ("2025-05-19", "C1-S", 50),
    ("2025-05-19", "C1-M", 27),
    ("2025-05-19", "C2-M", 201),
    ("2025-05-19", "C3-M", 50),
    ("2025-05-18", "C3-M", 99),                    # the day before
    ("2025-05-19", "B1-M", 500),
]
SHIPMENT = ["date", "arrival_date", "source", "destination", "product_id", "units", "type", "pack_id"]
SHIPMENT_ROWS = [
    ("2025-05-16", "2025-05-20", "M001", "OUT1", "C2-M", 4, "outlet_transfer"),    # in transit
    ("2025-05-10", "2025-05-15", "DC", "M001", "C1-S", 8, "replenishment"),        # arrived
    ("2025-05-19", "2025-05-21", "DC", "M001", "C3-M", 3, "replenishment"),        # leaves on end: counted at the DC
    ("2025-05-15", "2025-05-19", "DC", "M001", "C3-M", 2, "replenishment"),        # arrives on end (after the snapshot): in transit
    ("2025-05-18", None, "DC", "M001", "C1-M", 1, "replenishment"),                # arrives after the data: in transit
    ("2024-09-30", "2024-10-02", "DC", "M001", "C2-M", 10, "initial_allocation"),
    ("2025-05-19", "2025-05-22", "OUT1", "DC", "C2-M", 20, "recall"),              # the outlet cell closes on end
    ("2025-05-16", "2025-05-19", "M001", "OUT1", "C2-M", 3, "manual_transfer"),    # arrives on end, in a recall: not in transit
]
PRICE = ["week_start", "option_id", "price_lane", "markdown_rate"]
# Weekly price rows: C1 and C2 at list price (rate 0; the cut C1's rows stay in the cutting arm too, R16),
# C3 and O1 marked down
PRICE_ROWS = [
    ("2024-11-04", "C1", "mainline", 0.0), ("2024-11-04", "C1", "online", 0.0),
    ("2024-11-04", "C2", "mainline", 0.0), ("2024-11-04", "C2", "online", 0.0),
    ("2024-12-02", "C3", "mainline", 0.3), ("2024-12-02", "C3", "online", 0.3),
    ("2025-03-03", "O1", "mainline", 0.5),
]
QUALITY = [("S1", 2), ("S2", 4), ("S3", 1), ("S4", 0), ("S5", 1), ("S6", 0), ("S7", 3)]
ORDER = ["order_id", "type", "option_id", "product_id", "supplier_id", "order_date", "planned_delivery",
         "actual_delivery", "units"]
ORDER_ROWS = [
    ("S1", "initial", "C1", "C1-S", "SUP01", "2024-01-15", "2024-08-12", "2024-08-12", 60),
    ("S1", "initial", "C1", "C1-M", "SUP01", "2024-01-15", "2024-08-12", "2024-08-12", 40),
    ("S2", "initial", "C2", "C2-M", "SUP01", "2024-02-05", "2024-09-16", "2024-09-16", 200),
    ("S3", "initial", "C3", "C3-M", "SUP01", "2024-03-04", "2024-10-21", "2024-10-21", 55),
    ("S4", "initial", "O1", "O1-M", "SUP01", "2024-01-15", "2024-08-12", "2024-08-12", 30),
    ("S5", "initial", "X1", "X1-M", "SUP01", "2023-07-10", "2024-02-05", "2024-02-05", 70),
    ("S6", "repeat", "C2", "C2-M", "SUP01", "2024-10-07", "2024-11-04", "2024-11-06", 40),
    ("S7", "continuous", "B1", "B1-M", "SUP01", "2024-12-02", "2024-12-30", "2024-12-30", 300),
]
TRUTH = ["date", "store_id", "product_id", "demand", "own_sales", "unmet_demand", "substituted",
         "permanent_loss"]
# (date, store, product, demand, own_sales, substituted) → unmet = demand − own; permanent = the rest
TRUTH_ROWS = [
    ("2024-08-18", "M001", "C1-S", 6, 5, 0),       # before the window
    ("2024-09-01", "M001", "C1-S", 12, 10, 1),
    ("2024-09-02", "M001", "C1-M", 4, 4, 0),
    ("2024-09-03", "M001", "C1-M", 3, 0, 1),       # a stock-out day
    ("2025-05-19", "OUT1", "C2-M", 3, 3, 0),       # the window's end: outside
    ("2025-03-10", "OUT1", "C2-M", 7, 6, 0),
    ("2024-12-01", "ONL", "C3-M", 2, 2, 0),
    ("2025-01-05", "M001", "B1-M", 21, 20, 0),
]


def _truth(rows) -> pd.DataFrame:
    s = [(t, m, u, d, k, d - k, i, d - k - i) for t, m, u, d, k, i in rows]
    return _df(s, TRUTH)


def run(*, sales_=None, stock_=None, dc_=None, shipment_=None, order_=None, truth_=None, price_=None,
        meta=None) -> engine.Run:
    """A toy run; a table not given is Lumoda's."""
    t = {
        "product": product(),
        "store": store(),
        "sales": sales(SALES_ROWS if sales_ is None else sales_),
        "stock": _df([(*s, 7) for s in (STOCK_ROWS if stock_ is None else stock_)], STOCK),
        "dc_stock": _df(DC_ROWS if dc_ is None else dc_, ["date", "product_id", "units"]),
        "shipment": _df([(*s, None) for s in (SHIPMENT_ROWS if shipment_ is None else shipment_)], SHIPMENT,
                        ("date", "arrival_date")),
        "purchase_order": _df(ORDER_ROWS if order_ is None else order_, ORDER,
                              ("order_date", "planned_delivery", "actual_delivery")),
        "quality_control": pd.DataFrame(QUALITY, columns=["order_id", "defective"]),
        "price": _df(PRICE_ROWS if price_ is None else price_, PRICE, ("week_start",)),
    }
    m = {"key": "toy", "scale": "small", "initial_buy_multiplier": None, "cut": [], "multiplier": None,
         "tables": sorted(t), "logs": []}
    return engine.Run(tables=t, truth=_truth(TRUTH_ROWS if truth_ is None else truth_),
                      meta={**m, **(meta or {})})


def lumoda() -> engine.Run:
    return run()


def _not_c1(rows, column=2):
    return [s for s in rows if not str(s[column]).startswith("C1")]


# C1's demand in the cutting arm: substituted + permanent loss (no own sales)
C1_CUT_TRUTH = [
    ("2024-09-01", "M001", "C1-S", 12, 0, 4),
    ("2024-09-02", "M001", "C1-M", 4, 0, 1),
    ("2024-09-03", "M001", "C1-M", 3, 0, 0),
]


def cut_c1(**change) -> engine.Run:
    """The arm that cuts C1: no sales, stock, shipment or order row of C1; its demand goes to substitution and
    permanent loss."""
    t = dict(
        sales_=_not_c1(SALES_ROWS),
        stock_=_not_c1(STOCK_ROWS),
        dc_=_not_c1(DC_ROWS, 1),
        shipment_=_not_c1(SHIPMENT_ROWS, 4),
        order_=_not_c1(ORDER_ROWS, 2),
        truth_=_not_c1(TRUTH_ROWS) + C1_CUT_TRUTH,
        meta={"initial_buy_multiplier": "toy", "cut": ["C1"], "multiplier": {"C1": 0.0}},
    )
    t.update(change)
    return run(**t)


# By hand (test_contribution_formula). Game season (C1, C2, C3), sales inside the window:
#   revenue 2500 + 1000 − 250 + 600 + 300 = 4150; units C1 13, C2 6, C3 2 → cost 1300 + 480 + 100 = 1880
#   left (end's morning):
#     C1  2 (M001 snapshot) + 1 (in transit, arrives after the data) + 77 (DC) = 80 → 8,000
#     C2  5 (snapshot) + 4 (in transit) + 20 (OUT1 recall) + 201 (DC) = 230 → 18,400 (the 3 arriving on end
#         are in the recall)
#     C3  50 (DC) + 2 (arriving on end, into a cell with no recall) = 52 → 2,600
#   contribution 4150 − 1880 − 29000 = −26730
# Conservation (leftover_balance): delivered before end C1 100 + C2 240 + C3 55 = 395, quality rejects (S1, S2,
#   S3, S6) 7, net sales before end C1 18 (the 5 before the window included) + C2 6 + C3 2 = 26
#   → 395 − 7 − 26 = 362 = 80 + 230 + 52
# Other: revenue 400 + 1000 + 200 = 1600; cost X1 5 × 40 + B1 20 × 20 + O1 4 × 30 = 720; contribution 880
EXPECTED = {
    "contribution": -25850.0, "revenue": 5750.0, "cost_of_sold": 2600.0, "leftover_cost": 29000.0,
    "game_season": {"revenue": 4150.0, "cost_of_sold": 1880.0, "leftover_cost": 29000.0, "contribution": -26730.0,
                    "units_sold": 21.0, "units_left": 362.0},
    "other": {"revenue": 1600.0, "cost_of_sold": 720.0, "contribution": 880.0, "units_sold": 29.0},
}
