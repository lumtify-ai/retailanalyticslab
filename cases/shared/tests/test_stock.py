"""stock.daily_store: daily store stock rebuilt from the Monday snapshot."""

from datetime import date

import pandas as pd
import pytest
from conftest import add, toy_connect, toy_tables

from retail_analytics import order, stock

COLUMNS = ["date", "store_id", "product_id", "option_id", "stock_before_sales", "gross_sales",
           "net_sales", "day_state"]
M = "MDL0001-BLK-M"


def _days(g: pd.DataFrame, store: str, product: str) -> pd.DataFrame:
    """A cell's daily rows in date order (date -> row)."""
    h = g[(g["store_id"] == store) & (g["product_id"] == product)]
    return h.set_index("date").sort_index()


def _dates(g: pd.DataFrame, store: str, product: str) -> list[pd.Timestamp]:
    return list(_days(g, store, product).index)


def _january(days) -> list[pd.Timestamp]:
    return [pd.Timestamp(2025, 1, d) for d in days]


# ------------------------------------------------------------ extra scenarios
# The base scenario is NOT touched; new stores / SKUs / dates are added (R2). Each
# scenario lives in its own cell; stock conservation is kept consistent only as far as
# the rule its test checks.

def _add_product(t, product_id: str, launch: str = "2024-11-04") -> None:
    new = t["product"].iloc[[0]].copy()
    new["product_id"] = product_id
    new["option_id"] = product_id.rsplit("-", 1)[0]
    new["launch_date"] = pd.to_datetime(launch)
    t["product"] = pd.concat([t["product"], new], ignore_index=True)


def _add_store(t, store_id: str, opening: str = "2015-01-01", closing=None) -> None:
    add(t, "store", [(store_id, f"Store {store_id}", "Ankara", "Central Anatolia", 39.9, 32.8,
                      "High Street", 300, 1, 4000, opening, closing)])


def _stock(t, store: str, product: str, **snapshots) -> None:
    """snapshots: p0106=3, p0113=1 ... (Monday -> units; in_stock_days irrelevant)."""
    add(t, "stock", [(f"2025-{k[1:3]}-{k[3:5]}", store, product, n, 7)
                     for k, n in snapshots.items()])


@pytest.fixture
def extra_con():
    t = toy_tables()
    for m in ("S003",):
        _add_store(t, m)
    _add_store(t, "S004")   # refurbishment 01-08 .. 01-10 (open again on 01-11)
    add(t, "store_event", [("S004", "refurbishment", "2024-12-01", "2025-01-08", "2025-01-11")])
    _add_store(t, "S005", opening="2025-01-08")   # opened on 01-08
    _add_store(t, "S006", closing="2025-01-10")   # closed on 01-10 (closed that day)
    for u in ("MDL0002-BLK-S", "MDL0002-BLK-M", "MDL0002-BLK-L", "MDL0003-BLK-M",
              "MDL0003-BLK-L", "MDL0004-BLK-S"):
        _add_product(t, u)
    _add_product(t, "MDL0003-BLK-S", launch="2025-01-09")

    # A) return: S003 x MDL0002-BLK-S, Monday 2 units, 2 sold + 1 returned on 01-07
    _stock(t, "S003", "MDL0002-BLK-S", p0106=2, p0113=1)
    add(t, "sales", [("2025-01-07", "S003", "MDL0002-BLK-S", 2, 500.0, 0.0, None),
                     ("2025-01-07", "S003", "MDL0002-BLK-S", -1, -250.0, 0.0, None)])
    # B) edge week: snapshots on 01-13 and 01-20 only (no 01-06 and no 01-27)
    _stock(t, "S003", "MDL0002-BLK-M", p0113=3, p0120=3)
    # C) closed days: the same SKU in three stores, all with 01-06 and 01-13 snapshots
    for m in ("S004", "S005", "S006"):
        _stock(t, m, "MDL0002-BLK-L", p0106=5, p0113=5)
    # D) launch on 01-09
    _stock(t, "S003", "MDL0003-BLK-S", p0106=5, p0113=5)
    # E) one-sided transfer: S003 -> S004, empty arrival (no cell is born at the destination)
    _stock(t, "S003", "MDL0003-BLK-M", p0106=1, p0113=0)
    add(t, "shipment", [("2025-01-07", None, "S003", "S004", "MDL0003-BLK-M", 2,
                         "manual_transfer", None)])
    # F) a cell that never had stock: both snapshots 0, no arrival, no sale
    _stock(t, "S003", "MDL0003-BLK-L", p0106=0, p0113=0)
    # G) F's opposite: snapshots 0 but an arrival (4) and a sale (4) in the window
    _stock(t, "S003", "MDL0004-BLK-S", p0106=0, p0113=0)
    add(t, "shipment", [("2025-01-07", "2025-01-08", "DC", "S003", "MDL0004-BLK-S", 4,
                         "replenishment", None)])
    add(t, "sales", [("2025-01-09", "S003", "MDL0004-BLK-S", 4, 1000.0, 0.0, None)])
    con = toy_connect(t)
    yield con
    con.close()


@pytest.fixture
def extra(extra_con):
    return stock.daily_store(extra_con, date(2025, 1, 6), date(2025, 2, 2))


# ------------------------------------------------------------------ base

def test_rebuild_by_hand(toy_con):
    g = stock.daily_store(toy_con, date(2025, 1, 6), date(2025, 1, 12)).set_index(
        ["date", "store_id", "product_id"])
    # S001 × -M: Monday 3 units; Tuesday 2 sold; Wednesday 1 sold → Thursday empty;
    # Friday 4 arrive
    assert g.loc[(pd.Timestamp(2025, 1, 7), "S001", M), "stock_before_sales"] == 3
    assert g.loc[(pd.Timestamp(2025, 1, 8), "S001", M), "day_state"] == "sold_out"
    assert g.loc[(pd.Timestamp(2025, 1, 9), "S001", M), "day_state"] == "out_of_stock"
    assert g.loc[(pd.Timestamp(2025, 1, 10), "S001", M), "day_state"] == "in_stock"


def test_rebuild_whole_week(toy_con):
    g = stock.daily_store(toy_con, date(2025, 1, 6), date(2025, 1, 12))
    h = _days(g, "S001", M)
    assert list(h["stock_before_sales"]) == [3, 3, 1, 0, 4, 3, 3]
    # the duplicated sales row counts once: Tuesday gross 2
    assert list(h["gross_sales"]) == [0, 2, 1, 0, 1, 0, 0]
    assert list(h["net_sales"]) == [0, 2, 1, 0, 1, 0, 0]
    assert list(h["day_state"]) == ["in_stock", "in_stock", "sold_out", "out_of_stock",
                                    "in_stock", "in_stock", "in_stock"]
    assert list(h["option_id"].astype(str).unique()) == ["MDL0001-BLK"]


def test_schema(toy_con):
    g = stock.daily_store(toy_con, date(2025, 1, 6), date(2025, 1, 26))
    assert list(g.columns) == COLUMNS
    for s in ("store_id", "product_id", "option_id", "day_state"):
        assert isinstance(g[s].dtype, pd.CategoricalDtype), s
    for s in ("stock_before_sales", "gross_sales", "net_sales"):
        assert str(g[s].dtype) == "int32", s
    assert str(g["date"].dtype) == "datetime64[ns]"
    # date, store_id, product_id order (canonical)
    key = [(d, order.key("store_id", m), order.key("product_id", u))
           for d, m, u in zip(g["date"], g["store_id"].astype(str), g["product_id"].astype(str))]
    assert key == sorted(key)
    assert set(g["day_state"].astype(str)) <= {"in_stock", "sold_out", "out_of_stock"}


def test_canonical_order_of_codes_and_rows():
    """English colour codes sort differently from the Turkish ones: white (BYZ in
    Turkish, WHT in English) sorts before black (SYH, BLK) in the Turkish edition, so
    the canonical order puts MDL0001-WHT-S before MDL0001-BLK-*, and ONL last among
    the stores (after S001, as after M001 in Turkish)."""
    t = toy_tables()
    _add_product(t, "MDL0001-WHT-S")
    _stock(t, "S001", "MDL0001-WHT-S", p0106=2, p0113=2)
    con = toy_connect(t)
    try:
        g = stock.daily_store(con, date(2025, 1, 6), date(2025, 1, 12))
    finally:
        con.close()
    assert list(g["product_id"].cat.categories) == [
        "MDL0001-WHT-S", "MDL0001-BLK-L", "MDL0001-BLK-M", "MDL0001-BLK-S"]
    assert list(g["option_id"].cat.categories) == ["MDL0001-WHT", "MDL0001-BLK"]
    assert list(g["store_id"].cat.categories) == ["S001", "S002", "ONL"]
    day = g[(g["date"] == pd.Timestamp(2025, 1, 6)) & (g["store_id"] == "S001")]
    assert list(day["product_id"].astype(str)) == [
        "MDL0001-WHT-S", "MDL0001-BLK-L", "MDL0001-BLK-M", "MDL0001-BLK-S"]


def test_no_online_and_no_phantom(toy_con):
    g = stock.daily_store(toy_con, date(2025, 1, 6), date(2025, 1, 26))
    assert "ONL" not in set(g["store_id"].astype(str))
    assert _dates(g, "S002", "MDL0001-BLK-L") == []   # phantom: outside the assortment
    assert len(g) == 5 * 21  # 5 cells × 3 full weeks


def test_part_week_window_same_values(toy_con):
    full = stock.daily_store(toy_con, date(2025, 1, 6), date(2025, 1, 12))
    short = stock.daily_store(toy_con, date(2025, 1, 8), date(2025, 1, 10))
    assert set(short["date"]) == {pd.Timestamp(2025, 1, 8), pd.Timestamp(2025, 1, 9),
                                  pd.Timestamp(2025, 1, 10)}
    a = full[full["date"].isin(set(short["date"]))].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, short.reset_index(drop=True))


# ------------------------------------------------------- eligibility and edges

def test_return_after_sales(extra):
    h = _days(extra, "S003", "MDL0002-BLK-S")
    assert list(h.index) == _january(range(6, 13))
    # 01-07: 2 sold (gross 2), 1 returned (net 1); the return does not enter the same
    # day's stock_before_sales
    assert h.loc[pd.Timestamp(2025, 1, 7),
                 ["stock_before_sales", "gross_sales", "net_sales"]].tolist() == [2, 2, 1]
    assert h.loc[pd.Timestamp(2025, 1, 7), "day_state"] == "sold_out"
    # next day the shelf holds 2 - 1 = 1, the return went back to the shelf
    assert h.loc[pd.Timestamp(2025, 1, 8), "stock_before_sales"] == 1
    assert h.loc[pd.Timestamp(2025, 1, 8), "day_state"] == "in_stock"


def test_edge_week_not_eligible(extra):
    # the week without a next-Monday snapshot (01-27) (01-20..01-26) is missing; its
    # cells are there in other weeks
    assert extra["date"].max() == pd.Timestamp(2025, 1, 26)
    # cell B: no 01-06 snapshot (no week 1), 01-13..01-19 full, the 01-20 week has no
    # next Monday
    assert _dates(extra, "S003", "MDL0002-BLK-M") == _january(range(13, 20))
    # base cell: three full weeks
    assert len(_dates(extra, "S001", M)) == 21
    # the week starting Monday 01-27 (no next snapshot): no rows at all
    assert not (extra["date"] >= pd.Timestamp(2025, 1, 27)).any()


def test_closed_day_not_eligible(extra):
    # refurbishment [01-08, 01-11): no 01-08, 01-09, 01-10; open again on 01-11
    assert _dates(extra, "S004", "MDL0002-BLK-L") == _january([6, 7, 11, 12])
    # opened on 01-08: no earlier days
    assert _dates(extra, "S005", "MDL0002-BLK-L") == _january(range(8, 13))
    # closed on 01-10: not the closing day nor after
    assert _dates(extra, "S006", "MDL0002-BLK-L") == _january(range(6, 10))


def test_before_launch_not_eligible(extra):
    assert _dates(extra, "S003", "MDL0003-BLK-S") == _january(range(9, 13))


def test_negative_stock_counts_as_out_of_stock(extra):
    h = _days(extra, "S003", "MDL0003-BLK-M")
    assert h.loc[pd.Timestamp(2025, 1, 6), "day_state"] == "in_stock"
    # 01-07: 1 unit - 2 units out (a one-sided transfer that never arrives) = -1
    assert h.loc[pd.Timestamp(2025, 1, 7), "stock_before_sales"] == -1
    assert set(h.loc[pd.Timestamp(2025, 1, 7):, "day_state"].astype(str)) == {"out_of_stock"}
    # no cell is born at the destination (S004)
    assert _dates(extra, "S004", "MDL0003-BLK-M") == []


def test_never_stocked_cell_not_eligible(extra):
    # every snapshot 0, no arrival, no sale: a product never replenished, not a stock-out
    assert _dates(extra, "S003", "MDL0003-BLK-L") == []
    # with snapshots 0 but an arrival and a sale in the window, the cell is eligible
    h = _days(extra, "S003", "MDL0004-BLK-S")
    assert list(h.index) == _january(range(6, 13))
    assert list(h["day_state"].astype(str)) == [
        "out_of_stock", "out_of_stock", "in_stock", "sold_out", "out_of_stock",
        "out_of_stock", "out_of_stock"]
    assert list(h["stock_before_sales"]) == [0, 0, 4, 4, 0, 0, 0]


# --------------------------------------------------------------- real data

def match_rate_2025(v4_con):
    """(matching cell-weeks, full cell-weeks): the rebuilt in-stock day count in 2025
    against the next Monday's `in_stock_days`."""
    g = stock.daily_store(v4_con, date(2025, 1, 6), date(2025, 12, 28))
    v4_con.register("g_2025", g)
    try:
        hit, total = v4_con.execute("""
            with h as (
                select store_id::varchar m, product_id::varchar u,
                       date_trunc('week', date::date)::date p,
                       count(*) n, count(*) filter (where day_state <> 'out_of_stock') as stocked
                from g_2025 group by 1, 2, 3 having count(*) = 7)
            select count(*) filter (where h.stocked = s.in_stock_days), count(*)
            from h join stock s on s.store_id::varchar = h.m and s.product_id::varchar = h.u
                               and s.date::date = h.p + 7
        """).fetchall()[0]
    finally:
        v4_con.unregister("g_2025")
    return hit, total


@pytest.mark.data
def test_real_v4_in_stock_days_match(v4_con):
    # 2025: the rebuilt in-stock day count = the next Monday's in_stock_days
    hit, total = match_rate_2025(v4_con)
    print(f"match: {hit:,} / {total:,} = {hit / total:.6f}")
    assert total > 1_000_000
    assert hit / total >= 0.9999
