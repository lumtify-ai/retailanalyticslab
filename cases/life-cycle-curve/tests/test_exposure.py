"""Exposure: the logic on toy published tables; a single store-week slice on the real v4 data.

The toy world has one store (S1), one (subcategory, price segment) set (Jumper, mid) and one or two
options. Option launches are on a Monday; a `stock` row is written on Monday and carries the PREVIOUS
week's in-stock days, so the option's week w from launch is on the row `date = launch + 7 (w + 1)`.

Ported from the Turkish `tests/test_maruziyet.py`: the same worlds and numbers, English tables and labels.
"""

from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
import pytest

from life_cycle_curve import constants, exposure

L = date(2024, 1, 1)          # a Monday; everyone's launch
END = date(2024, 3, 25)       # the toy learning cut


def _day(n: int) -> date:
    return L + timedelta(days=n)


def _product(option: str, season: str, line: str, sizes: tuple = ("M",), seg: str = "mid",
             sub: str = "Jumper", launch: date = L) -> list[dict]:
    return [{"product_id": f"{option}-{b}", "option_id": option, "line": line, "season_code": season,
             "subcategory": sub, "price_segment": seg, "launch_date": pd.Timestamp(launch),
             "exit_date": pd.NaT if season == "CONTINUITY" else pd.Timestamp(launch + timedelta(days=300))}
            for b in sizes]


def _stock(product_id: str, days: list[int], store: str = "S1", week0: int = 1) -> list[dict]:
    """`days[i]` = the in-stock days of week (week0 + i) from launch; row date launch + 7 (week0 + i)."""
    return [{"date": pd.Timestamp(_day(7 * (week0 + i))), "store_id": store, "product_id": product_id,
             "units": 5, "in_stock_days": g} for i, g in enumerate(days)]


def _sales(product_id: str, first_day: int, day_count: int, units: int, store: str = "S1") -> list[dict]:
    return [{"date": pd.Timestamp(_day(first_day + i)), "store_id": store, "product_id": product_id,
             "units": units} for i in range(day_count)]


def _con(product, stock, sales):
    c = duckdb.connect(":memory:")
    for name, rows in (("product", product), ("stock", stock), ("sales", sales)):
        df = pd.DataFrame(rows)
        c.register("_t", df)
        c.execute(f"create table {name} as select * from _t")
        c.unregister("_t")
    return c


def _records(product_id: str, weeks, store: str = "S1") -> pd.DataFrame:
    return pd.DataFrame({"store_id": store, "product_id": product_id, "week": list(weeks),
                         "A": 1.0, "N": 7.0})


# The base window (the first four in-stock weeks) is always in stock; weight = that window's daily sales.
FULL = [7, 7, 7, 7]


def _world(siblings: dict, own_stock=None, own_sales=2):
    """The owner option `O` (Collection, SS24) + `siblings` {name: (line, season, in-stock days, daily sales)}.
    Every stock row starts in week 1; sales in the first 28 days (the base window)."""
    product, stock, sales = _product("O", "SS24", "Collection"), [], []
    own_stock = own_stock or FULL + [7]
    stock += _stock("O-M", own_stock)
    sales += _sales("O-M", 0, 28, own_sales)
    for name, (line, season, days, rate) in siblings.items():
        product += _product(name, season, line)
        stock += _stock(f"{name}-M", days)
        sales += _sales(f"{name}-M", 0, 28, rate)
    return _con(product, stock, sales)


# The 5th stock row (week index 4 → date launch + 35): the week after the siblings' base window
H = 4


def test_own_stock_out_not_counted():
    # the owner itself has no in-stock day that week, the sibling is fully in stock: exposure 0
    con = _world({"B": ("Collection", "AW23", FULL + [7], 3)}, own_stock=FULL + [0])
    r = exposure.exposure_table(con, _records("O-M", [H]), END)
    assert r["exposure"].iloc[0] == 0.0
    assert r["siblings"].iloc[0] == 1
    # control: if the sibling has no in-stock day that week the exposure is 1 (own stock-out still not counted)
    con = _world({"B": ("Collection", "AW23", FULL + [0], 3)}, own_stock=FULL + [7])
    assert exposure.exposure_table(con, _records("O-M", [H]), END)["exposure"].iloc[0] == 1.0


def test_own_sizes_not_counted():
    # the owner has two sizes, both out of stock; the sibling is half in stock → only the sibling counts
    product = _product("O", "SS24", "Collection", sizes=("M", "L")) + _product("B", "AW23", "Collection")
    stock = (_stock("O-M", FULL + [0]) + _stock("O-L", FULL + [0]) + _stock("B-M", FULL + [4]))
    sales = _sales("B-M", 0, 28, 2)
    r = exposure.exposure_table(_con(product, stock, sales), _records("O-L", [H]), END)
    assert r["exposure"].iloc[0] == pytest.approx(3 / 7)


def test_sibling_set_crosses_lines():
    product = pd.DataFrame(_product("B", "CONTINUITY", "Basic") + _product("C", "AW23", "Collection")
                           + _product("D", "AW23", "Collection", seg="premium")
                           + _product("E", "AW23", "Collection", sub="Trousers"))
    k = exposure.sibling_set(product).set_index("option_id")
    assert list(k.loc["B", ["subcategory", "price_segment"]]) == list(k.loc["C", ["subcategory", "price_segment"]])
    assert k.loc["D", "price_segment"] != k.loc["C", "price_segment"]
    assert k.loc["E", "subcategory"] != k.loc["C", "subcategory"]
    assert k["continuity"].to_dict() == {"B": True, "C": False, "D": False, "E": False}
    assert len(k) == 4                      # one row per option (not per SKU)
    # the exposure also counts Basic and Collection in the same set; another segment and subcategory are out
    con = _con(_product("O", "SS24", "Collection") + _product("B", "CONTINUITY", "Basic")
               + _product("D", "AW23", "Collection", seg="premium")
               + _product("E", "AW23", "Collection", sub="Trousers"),
               _stock("O-M", FULL + [7]) + _stock("B-M", FULL + [0]) + _stock("D-M", FULL + [0])
               + _stock("E-M", FULL + [0]),
               _sales("B-M", 0, 28, 1))
    r = exposure.exposure_table(con, _records("O-M", [H]), END)
    assert r["siblings"].iloc[0] == 1 and r["continuity_siblings"].iloc[0] == 1
    assert r["exposure"].iloc[0] == 1.0    # the only sibling (Basic) is fully out of stock


def test_sibling_in_another_store_not_counted():
    product = _product("O", "SS24", "Collection") + _product("B", "AW23", "Collection")
    stock = _stock("O-M", FULL + [7]) + _stock("B-M", FULL + [0], store="S2")
    r = exposure.exposure_table(_con(product, stock, _sales("B-M", 0, 28, 1, store="S2")),
                                _records("O-M", [H]), END)
    assert r["siblings"].iloc[0] == 0 and r["exposure"].iloc[0] == 0.0


def test_weight_favours_the_large_sibling():
    # the large sibling (10 a day) is fully out of stock, the small one (1 a day) fully in stock: weighted share 10/11
    con = _world({"B": ("Collection", "AW23", FULL + [0], 10), "C": ("Collection", "AW23", FULL + [7], 1)})
    r = exposure.exposure_table(con, _records("O-M", [H]), END)
    assert r["exposure"].iloc[0] == pytest.approx(10 / 11)
    # the reverse: the small one out of stock, the large one in stock → 1/11 (unweighted it would be 0.5 both times)
    con = _world({"B": ("Collection", "AW23", FULL + [7], 10), "C": ("Collection", "AW23", FULL + [0], 1)})
    assert exposure.exposure_table(con, _records("O-M", [H]), END)["exposure"].iloc[0] == pytest.approx(1 / 11)


def test_weight_is_the_in_stock_day_rate():
    # the sibling is in stock half of the days in its base window: the same sales total means a higher rate
    # B: 4 weeks × 3 in-stock days, 12 in-stock days → but daily sales 6 for 28 days → total 168 / 12 = 14
    con = _world({"B": ("Collection", "AW23", [3, 3, 3, 3, 0], 6), "C": ("Collection", "AW23", FULL + [7], 7)})
    r = exposure.exposure_table(con, _records("O-M", [H]), END)
    assert r["exposure"].iloc[0] == pytest.approx(14 * 7 / (14 * 7 + 7 * 7))     # w_B = 14, w_C = 7


def test_continuity_sibling_counted_and_flagged():
    con = _world({"B": ("NOS", "CONTINUITY", FULL + [0], 4), "C": ("Collection", "AW23", FULL + [7], 4)})
    r = exposure.exposure_table(con, _records("O-M", [H]), END)
    assert r["siblings"].iloc[0] == 2
    assert r["continuity_siblings"].iloc[0] == 1
    assert r["exposure"].iloc[0] == pytest.approx(0.5)      # a CONTINUITY sibling enters the set


def test_sibling_outside_its_window_not_out_of_stock():
    # the out-of-stock days of a sibling past its exit raise no demand; the same for a row before its launch
    product = _product("O", "SS24", "Collection") + _product("B", "AW23", "Collection")
    product[-1]["exit_date"] = pd.Timestamp(_day(7 * H))          # B exits at the start of O's 4th week
    stock = _stock("O-M", FULL + [7]) + _stock("B-M", FULL + [0])
    r = exposure.exposure_table(_con(product, stock, _sales("B-M", 0, 28, 1)), _records("O-M", [H]), END)
    assert r["siblings"].iloc[0] == 0 and r["exposure"].iloc[0] == 0.0


def test_exposure_empty_bin():
    # no out-of-stock sibling at all: exposure 0, bin 0 (so E2a can fall back to E1)
    con = _world({"B": ("Collection", "AW23", FULL + [7], 3), "C": ("NOS", "CONTINUITY", FULL + [7], 3)})
    r = exposure.exposure_table(con, _records("O-M", range(1, 5)), END)
    assert (r["exposure"] == 0.0).all()
    assert (exposure.exposure_bin(r["exposure"]) == 0).all()


def test_bin_equal_values_share_a_bin():
    v = pd.Series([0.0, 0.0, 0.1, 0.1, 0.2, 0.9, 0.5, 0.3], index=list("abcdefgh"))
    d = exposure.exposure_bin(v, 4)
    assert list(d.index) == list(v.index)
    assert d["a"] == d["b"] == 0 and d["c"] == d["d"]
    assert d["f"] == 3 and d["a"] == 0
    assert all(d[v.index[i]] <= d[v.index[j]] for i in range(len(v)) for j in range(len(v)) if v.iloc[i] <= v.iloc[j])
    assert set(d) <= set(range(4))
    # unmeasurable (NaN) is bin −1; the others are not affected
    d2 = exposure.exposure_bin(pd.Series([0.0, np.nan, 0.5, 1.0]), 2)
    assert list(d2) == [0, -1, 0, 1]
    assert exposure.exposure_bin(pd.Series([0.3] * 5)).eq(0).all()
    assert constants.EXPOSURE_BINS == 4


def test_nothing_after_the_end_is_read():
    # B is fully out of stock on its 2nd row (t = launch + 14); the base windows pass the end (day 24).
    # The stock row and the sales after the end must not change the result.
    end = _day(7 * 3 + 3)
    siblings = {"B": ("Collection", "AW23", [7, 0, 7, 7, 0], 2), "C": ("Collection", "AW23", FULL + [7], 2)}
    base, with_future = _world(siblings), _world(siblings)
    with_future.execute("insert into sales values (?, 'S1', 'C-M', 500)", [pd.Timestamp(_day(25))])
    with_future.execute("insert into sales values (?, 'S1', 'B-M', 500)", [pd.Timestamp(_day(26))])
    with_future.execute("insert into stock values (?, 'S1', 'B-M', 1, 0)", [pd.Timestamp(_day(7 * 8))])
    k = _records("O-M", [1, 2])                              # t = launch + 14, + 21: before the end
    a = exposure.exposure_table(base, k, end)
    b = exposure.exposure_table(with_future, k, end)
    # the window ends on day 21 (the last row used t = 21): B 42 sales / 14 in-stock days = 3, C 42 / 21 = 2
    assert a["exposure"].iloc[0] == pytest.approx(3 * 7 / (3 * 7 + 2 * 7))
    assert b["exposure"].tolist() == a["exposure"].tolist()
    assert b["siblings"].tolist() == a["siblings"].tolist()
    # a record row whose week row is on or after the end is unmeasurable
    last = exposure.exposure_table(with_future, _records("O-M", [3, 4]), end)
    assert last["exposure"].isna().all() and (last["siblings"] == 0).all()


def test_end_monday_uses_the_same_cut():
    # the end is a Monday (as the real cuts): the stock row dated on the end (its level the end morning's)
    # is not read; the week row before it is. The end row's value does not affect the result.
    end = _day(28)
    siblings = {"B": ("Collection", "AW23", [7, 0, 7, 7, 0], 2), "C": ("Collection", "AW23", FULL + [7], 2)}
    base, tampered = _world(siblings), _world(siblings)
    tampered.execute("update stock set units = 9999, in_stock_days = 0 where date = ?", [pd.Timestamp(end)])
    k = _records("O-M", [1, 2, 3])                            # t = day 14, 21, 28 (= end)
    a = exposure.exposure_table(base, k, end)
    b = exposure.exposure_table(tampered, k, end)
    assert a["exposure"].iloc[:2].notna().all() and a["exposure"].iloc[0] > 0
    assert np.isnan(a["exposure"].iloc[2]) and a["siblings"].iloc[2] == 0
    assert a["exposure"].iloc[:2].tolist() == b["exposure"].iloc[:2].tolist()
    assert np.isnan(b["exposure"].iloc[2])


def test_output_keeps_the_record_order_and_columns():
    con = _world({"B": ("Collection", "AW23", FULL + [4], 3)})
    k = _records("O-M", [4, 2, 3])
    r = exposure.exposure_table(con, k, END)
    assert list(r.columns) == list(k.columns) + ["exposure", "siblings", "continuity_siblings"]
    assert r["week"].tolist() == [4, 2, 3]
    assert r["exposure"].iloc[0] == pytest.approx(3 / 7) and r["exposure"].iloc[1] == 0.0


@pytest.mark.data
def test_real_data_single_store_week():
    """Path 0: one store's AW23 Collection cells, one week. Values 0–1, the sibling count sensible."""
    from markdown_calendar import source
    con = source.connect()
    end = date(2024, 11, 11)
    u = con.execute(f"""
        select store_id::varchar as store_id, product_id::varchar as product_id from
        (select distinct s.store_id, s.product_id from stock s join product u using (product_id)
         where u.line = 'Collection' and u.season_code = 'AW23' and s.store_id = 'S007')
        order by {source_order('product_id')} limit 40""").df()
    assert len(u) > 0
    k = pd.concat([u.assign(week=h, A=1.0, N=7.0) for h in (2, 8, 14)], ignore_index=True)
    r = exposure.exposure_table(con, k, end)
    assert r["exposure"].between(0, 1).all() and r["exposure"].notna().all()
    assert (r["siblings"] > 0).any()          # not every group has siblings (a small set)
    assert (r["continuity_siblings"] >= 0).all() and (r["continuity_siblings"] <= r["siblings"]).all()
    assert r["exposure"].nunique() > 1
    d = exposure.exposure_bin(r["exposure"])
    assert d.min() == 0 and d.max() <= constants.EXPOSURE_BINS - 1


def source_order(column: str) -> str:
    """The Turkish `order by 2 limit 40` picks the first 40 products in Turkish id order: canonical keys."""
    from life_cycle_curve import ordering
    return ordering.sql("product_id", f"{column}::varchar")
