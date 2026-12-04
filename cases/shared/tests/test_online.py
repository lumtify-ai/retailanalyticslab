"""stock.daily_online: online daily stock, sold from the central warehouse (DC)."""

from datetime import date

import pandas as pd
import pytest
from conftest import add, toy_connect, toy_tables

from retail_analytics import order, stock

COLUMNS = ["date", "store_id", "product_id", "option_id", "stock_before_sales", "gross_sales",
           "net_sales", "day_state"]

A = "MDL0005-BLK-M"   # toy scenario: DC 2 -> 2 online sales (a duplicated row) -> sold_out
B = "MDL0006-BLK-M"   # the window's last day: forward build
C = "MDL0007-BLK-M"   # launch 01-09, exit 01-12
D = "MDL0008-BLK-M"   # no dc_stock row at all
E = "MDL0009-BLK-M"   # online return


def _days(g: pd.DataFrame, product: str) -> pd.DataFrame:
    return g[g["product_id"] == product].set_index("date").sort_index()


def _t(month_day: str) -> pd.Timestamp:
    return pd.Timestamp(f"2025-{month_day}")


def _add_product(t, product_id: str, launch: str = "2024-11-04", exit_=None) -> None:
    new = t["product"].iloc[[0]].copy()
    new["product_id"] = product_id
    new["option_id"] = product_id.rsplit("-", 1)[0]
    new["launch_date"] = pd.to_datetime(launch)
    if exit_ is not None:
        new["exit_date"] = pd.to_datetime(exit_)
    t["product"] = pd.concat([t["product"], new], ignore_index=True)


def _dc(t, product: str, **days) -> None:
    """days: g0108=2 ... (day -> DC morning snapshot)."""
    add(t, "dc_stock", [(f"2025-{k[1:3]}-{k[3:5]}", product, n) for k, n in days.items()])


@pytest.fixture
def onl_con():
    t = toy_tables()
    for u in (A, B, C, D, E):
        _add_product(t, u, launch="2025-01-09" if u == C else "2024-11-04",
                     exit_="2025-01-12" if u == C else None)

    # A) DC 2; 2 units sold online on 01-08 (the row is duplicated, counts once) ->
    #    sold_out; DC 0 the next day -> out_of_stock
    _dc(t, A, g0108=2, g0109=0, g0110=0, g0111=0)
    add(t, "sales", [("2025-01-08", "ONL", A, 2, 500.0, 0.0, None),
                     ("2025-01-08", "ONL", A, 2, 500.0, 0.0, None)])

    # B) the window's last day (the last day of dc_stock is 01-27). A consistent chain:
    #    01-25 no movement, net 1 -> 9 on the morning of 01-26; 01-26: arrival 2,
    #    departure 4, net 1 -> 6 on the morning of 01-27
    _dc(t, B, g0125=10, g0126=9, g0127=6)
    add(t, "sales", [("2025-01-25", "ONL", B, 1, 250.0, 0.0, None),
                     ("2025-01-26", "ONL", B, 1, 250.0, 0.0, None),
                     ("2025-01-27", "ONL", B, 1, 250.0, 0.0, None)])
    add(t, "shipment", [
        ("2025-01-25", "2025-01-26", "S003", "DC", B, 2, "recall", None),         # arrives 01-26
        ("2025-01-26", "2025-01-27", "S003", "DC", B, 2, "recall", None),         # arrives 01-27
        ("2025-01-26", "2025-01-27", "DC", "S001", B, 4, "replenishment", None),  # departs 01-26
        ("2025-01-27", "2025-01-28", "DC", "S001", B, 4, "replenishment", None),  # departs 01-27
    ])
    add(t, "purchase_order", [("PO1", "continuous", "MDL0006-BLK", B, "SUP01", "2025-01-10",
                               "2025-01-27", "2025-01-27", 3)])

    # C) launch 01-09, exit 01-12: eligible days 01-09, 01-10, 01-11
    _dc(t, C, **{f"g01{g:02d}": 5 for g in range(6, 28)})

    # E) online return: DC 3; 2 sold + 1 returned on 01-08 -> DC 2 the next morning
    _dc(t, E, g0108=3, g0109=2, g0110=2)
    add(t, "sales", [("2025-01-08", "ONL", E, 2, 500.0, 0.0, None),
                     ("2025-01-08", "ONL", E, -1, -250.0, 0.0, None)])

    con = toy_connect(t)
    yield con
    con.close()


# ------------------------------------------------------------------- by hand

def test_online_by_hand(onl_con):
    g = stock.daily_online(onl_con, date(2025, 1, 8), date(2025, 1, 10))
    h = _days(g, A)
    assert list(h.index) == [_t("01-08"), _t("01-09"), _t("01-10")]
    # 01-08: dc(01-09) 0 + net 2 = 2; gross 2 >= 2 -> sold_out
    assert h.loc[_t("01-08"), ["stock_before_sales", "gross_sales", "net_sales"]].tolist() == [
        2, 2, 2]
    assert h.loc[_t("01-08"), "day_state"] == "sold_out"
    # next day DC 0, no sale -> out_of_stock
    assert h.loc[_t("01-09"), ["stock_before_sales", "gross_sales", "net_sales"]].tolist() == [
        0, 0, 0]
    assert h.loc[_t("01-09"), "day_state"] == "out_of_stock"
    assert set(g["store_id"].astype(str)) == {"ONL"}


def test_online_return_after_sales(onl_con):
    h = _days(stock.daily_online(onl_con, date(2025, 1, 8), date(2025, 1, 9)), E)
    # morning 3; 2 sold + 1 returned: the return does not enter the same day's
    # stock_before_sales
    assert h.loc[_t("01-08"), ["stock_before_sales", "gross_sales", "net_sales"]].tolist() == [
        3, 2, 1]
    assert h.loc[_t("01-08"), "day_state"] == "in_stock"
    assert h.loc[_t("01-09"), "stock_before_sales"] == 2


def test_last_day_built_forward(onl_con):
    g = stock.daily_online(onl_con, date(2025, 1, 25), date(2025, 1, 27))
    h = _days(g, B)
    # the window's last day (no 01-28 in dc_stock) is in the table
    assert list(h.index) == [_t("01-25"), _t("01-26"), _t("01-27")]
    # forward build: dc(01-27) 6 + order delivery 3 + arrival (DC) 2 - departure (DC) 4 = 7
    assert h.loc[_t("01-27"), "stock_before_sales"] == 6 + 3 + 2 - 4
    assert h.loc[_t("01-27"), "day_state"] == "in_stock"
    # on a day without a delivery the d+1 formula gives the forward build's result:
    # dc(01-27) 6 + net 1 = 7  ==  dc(01-26) 9 + arrival 2 - departure 4
    assert h.loc[_t("01-26"), "stock_before_sales"] == 7 == 9 + 2 - 4
    assert h.loc[_t("01-25"), "stock_before_sales"] == 10
    # the d+1 formula does not depend on the end of the window
    short = _days(stock.daily_online(onl_con, date(2025, 1, 25), date(2025, 1, 26)), B)
    assert list(short["stock_before_sales"]) == [10, 7]


def test_eligible_day_launch_and_exit(onl_con):
    h = _days(stock.daily_online(onl_con, date(2025, 1, 6), date(2025, 1, 15)), C)
    # launch_date <= d < exit_date
    assert list(h.index) == [_t("01-09"), _t("01-10"), _t("01-11")]
    # a product without an exit is eligible over the whole window
    assert len(_days(stock.daily_online(onl_con, date(2025, 1, 6), date(2025, 1, 15)), A)) == 10


def test_no_dc_row_zero_stock(onl_con):
    h = _days(stock.daily_online(onl_con, date(2025, 1, 8), date(2025, 1, 10)), D)
    assert list(h["stock_before_sales"]) == [0, 0, 0]
    assert set(h["day_state"].astype(str)) == {"out_of_stock"}


# ------------------------------------------------------------------- schema

def test_schema_and_concat_with_stores(toy_con):
    onl = stock.daily_online(toy_con, date(2025, 1, 6), date(2025, 1, 26))
    assert list(onl.columns) == COLUMNS
    for s in ("store_id", "product_id", "option_id", "day_state"):
        assert isinstance(onl[s].dtype, pd.CategoricalDtype), s
    for s in ("stock_before_sales", "gross_sales", "net_sales"):
        assert str(onl[s].dtype) == "int32", s
    assert str(onl["date"].dtype) == "datetime64[ns]"
    assert list(onl["day_state"].cat.categories) == stock.STATES
    key = [(d, order.key("product_id", u)) for d, u in zip(onl["date"],
                                                           onl["product_id"].astype(str))]
    assert key == sorted(key)
    assert len(onl) == 3 * 21   # 3 SKUs x 21 days
    # concat keeps the category types
    st = stock.daily_store(toy_con, date(2025, 1, 6), date(2025, 1, 26))
    both = pd.concat([st, onl])
    for s in ("store_id", "product_id", "option_id", "day_state"):
        assert isinstance(both[s].dtype, pd.CategoricalDtype), s
    assert len(both) == len(st) + len(onl)
    assert "ONL" in set(both["store_id"].astype(str))


# --------------------------------------------------------------- real data

@pytest.mark.data
def test_real_v4_dc_chain(v4_con):
    # on days without a delivery dc_stock(d+1) = dc_stock(d) + arrivals(DC) - departures(DC)
    # - net_sales_ONL(d)
    hit, total = v4_con.execute("""
        with
        ds as (select product_id::varchar u, date::date d, units from dc_stock),
        delivered as (select distinct product_id::varchar u, actual_delivery::date d
                      from purchase_order where actual_delivery is not null),
        arrival as (select product_id::varchar u, arrival_date::date d, sum(units) n
                    from shipment where destination::varchar = 'DC' and arrival_date is not null
                    group by 1, 2),
        departure as (select product_id::varchar u, date::date d, sum(units) n
                      from shipment where source::varchar = 'DC' group by 1, 2),
        onl as (select product_id::varchar u, date::date d, sum(units) n
                from (select distinct * from sales) where store_id::varchar = 'ONL'
                group by 1, 2)
        select count(*) filter (where b.units = a.units + coalesce(v.n, 0) - coalesce(c.n, 0)
                                                - coalesce(o.n, 0)),
               count(*)
        from ds a
        join ds b on b.u = a.u and b.d = a.d + 1
        left join arrival v on v.u = a.u and v.d = a.d
        left join departure c on c.u = a.u and c.d = a.d
        left join onl o on o.u = a.u and o.d = a.d
        where not exists (select 1 from delivered t where t.u = a.u and t.d = a.d)
    """).fetchone()
    print(f"DC chain: {hit:,} / {total:,} = {hit / total:.7f}")
    assert total > 1_000_000
    assert hit / total >= 0.9999
