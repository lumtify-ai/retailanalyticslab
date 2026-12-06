"""`sku_rationalisation.source`: the decision moment, candidates, history, stock-out events (toy world) and the
decision days and candidate counts expected in the published v4 (`data`).

Ported from the Turkish `tests/test_kaynak.py`."""

import pandas as pd
import pytest
from toy import T, connect, tables

from sku_rationalisation import ordering, source


@pytest.fixture(scope="module")
def con():
    c = connect(tables())
    yield c
    c.close()


# ------------------------------------------------------------------ decision moment, candidates


def test_another_season_is_rejected(con):
    for f in (source.decision_day, source.candidates):
        with pytest.raises(ValueError, match="SS23"):
            f(con, "SS23")


def test_decision_day_toy(con):
    assert source.decision_day(con, "AW24") == T.date()


def test_candidates_toy(con):
    a = source.candidates(con, "AW24")
    assert list(a.columns) == ["option_id", "subcategory", "price_segment", "category",
                               "cost_price", "list_price", "plan_units"]
    assert list(a["option_id"]) == ["C1", "C2", "C3"]
    # plan_units: the SKUs' initial order total (two sizes), whatever the date
    assert list(a["plan_units"]) == [50, 70, 30]
    assert a["plan_units"].dtype.kind == "i"
    c1 = a.set_index("option_id").loc["C1"]
    assert (c1["subcategory"], c1["price_segment"], c1["cost_price"], c1["list_price"]) == (
        "Coat", "premium", 300.0, 700.0)
    assert "OA1" not in set(a["option_id"])        # only Collection, only that season


# ------------------------------------------------------------------ history


def test_history_scope(con):
    g = source.history(con, T)
    assert list(g.columns) == ["option_id", "season_code", "subcategory", "price_segment", "cost_price",
                               "list_price", "plan_units", "sales_units_t", "revenue_t", "days_t", "closed"]
    # the Collection options launched before t: AW23 and SS24 (AW24 later, Outlet out of scope)
    assert sorted(g["option_id"]) == ["A1", "A2", "B1", "B2"]
    g = g.set_index("option_id")
    assert g["closed"].to_dict() == {"A1": True, "A2": True, "B1": False, "B2": False}
    assert g["plan_units"].to_dict() == {"A1": 80, "A2": 60, "B1": 100, "B2": 40}
    # the day count: from launch to min(t, exit)
    assert g.loc["A1", "days_t"] == (pd.Timestamp("2024-01-08") - pd.Timestamp("2023-09-25")).days
    assert g.loc["B1", "days_t"] == 14


def test_open_season_up_to_t(con):
    """The sales of the `closed=False` rows are `< t`: the total is the hand-computed `date < t` total."""
    g = source.history(con, T).set_index("option_id")
    for o in ("B1", "B2"):
        by_hand = con.execute(
            "select coalesce(sum(s.units), 0), coalesce(sum(s.revenue), 0) from sales s "
            "join product p using(product_id) where p.option_id = ? and s.date < ?", [o, T]).fetchone()
        assert not g.loc[o, "closed"]
        assert g.loc[o, "sales_units_t"] == by_hand[0] and g.loc[o, "revenue_t"] == pytest.approx(by_hand[1])
        assert by_hand[0] > 0
    total = con.execute("select sum(s.units) from sales s join product p using(product_id) "
                        "where p.option_id = 'B1'").fetchone()[0]
    assert g.loc["B1", "sales_units_t"] < total


def test_history_duplicate_sale_counts_once():
    t = tables()
    row = t["sales"][t["sales"]["product_id"].eq("A1-S") & t["sales"]["date"].lt(T)].iloc[[0]]
    c0 = connect(t)
    before = source.history(c0, T).set_index("option_id")["sales_units_t"]
    c0.close()
    t["sales"] = pd.concat([t["sales"], row], ignore_index=True)
    c1 = connect(t)
    after = source.history(c1, T).set_index("option_id")["sales_units_t"]
    c1.close()
    assert after.equals(before)


# ------------------------------------------------------------------ stock-out events


def test_stockout_events_shape(con):
    e = source.stockout_events(con, T)
    assert list(e.columns) == ["store_id", "option_id", "subcategory", "price_segment", "day",
                               "day_state"]
    assert len(e) > 0
    assert set(e["day_state"]) <= {"in_stock", "sold_out", "out_of_stock"}
    assert e["day"].max() < T                          # before t
    assert set(e["option_id"]) <= {"A1", "A2", "B1", "B2"}   # Collection, launched before t
    assert not e.duplicated(["store_id", "option_id", "day"]).any()
    assert "ONL" not in set(e["store_id"])


def test_stockout_option_day_is_the_best_size_state(con):
    """The option-store-day state: in stock if any size is in stock, else sold out if any size is sold out,
    else out of stock."""
    from retail_analytics import stock
    e = source.stockout_events(con, T)
    g = stock.daily_store(con, e["day"].min(), T - pd.Timedelta(days=1))
    g = g[g["option_id"].astype(str).isin(["A1", "A2", "B1", "B2"])]
    g = g[g["date"] < T]
    # the gate sees only the rows/snapshots before t; the raw computation sees after t too, so the comparison
    # is only on the cell-days the gate returns
    rank = {"in_stock": 0, "sold_out": 1, "out_of_stock": 2}
    g["k"] = g["day_state"].astype(str).map(rank)
    ref = (g.groupby([g["store_id"].astype(str), g["option_id"].astype(str), "date"],
                     observed=True)["k"].min().rename("k").reset_index())
    m = e.assign(store_id=e["store_id"].astype(str), option_id=e["option_id"].astype(str)).merge(
        ref, left_on=["store_id", "option_id", "day"], right_on=["store_id", "option_id", "date"])
    assert len(m) > 0
    assert (m["day_state"].map(rank) == m["k"]).all()


def test_group_states_every_line(con):
    """`group_states` = `stockout_events` + the other lines (the same rule, a `line` column): the Collection rows
    are exactly the same, the Outlet OA1 shows too (a peer in A1/A2's group)."""
    d = source.group_states(con, T)
    assert list(d.columns) == ["store_id", "option_id", "line", "subcategory", "price_segment", "day",
                               "day_state"]
    assert d["day"].max() < T and "ONL" not in set(d["store_id"])
    assert not d.duplicated(["store_id", "option_id", "day"]).any()
    assert set(d["line"]) == {"Collection", "Outlet"} and "OA1" in set(d["option_id"])
    oa1 = d[d["option_id"] == "OA1"].iloc[0]
    assert (oa1["line"], oa1["subcategory"], oa1["price_segment"]) == ("Outlet", "Jumper", "mid")
    col = d[d["line"] == "Collection"].drop(columns="line").reset_index(drop=True)
    pd.testing.assert_frame_equal(col, source.stockout_events(con, T))


# ------------------------------------------------------------------ daily sales


def test_daily_sales_shape_and_total(con):
    """Store × option × day gross sales (returns excluded), every line, no `ONL`, only the `days` days before
    `t`; the total equals the hand-computed one."""
    s = source.daily_sales(con, T)
    assert list(s.columns) == ["store_id", "option_id", "subcategory", "price_segment", "day", "units"]
    assert len(s) > 0 and s["day"].max() < T
    assert "ONL" not in set(s["store_id"])
    assert not s.duplicated(["store_id", "option_id", "day"]).any()
    assert (s["units"] > 0).all() and s["units"].dtype.kind == "i"
    assert s.equals(ordering.sort_frame(s, ["day", ("store_id", "store_id"), ("option_id", "option_id")])
                    .reset_index(drop=True))
    by_hand = con.execute("""
        select p.option_id, sum(a.units) from (select distinct * from sales) a join product p using (product_id)
        where a.date < ? and a.store_id::varchar <> 'ONL' and a.units > 0 group by 1""", [T]).fetchall()
    assert s.groupby("option_id")["units"].sum().to_dict() == {o: n for o, n in by_hand}
    a1 = s[s["option_id"] == "A1"].iloc[0]
    assert (a1["subcategory"], a1["price_segment"]) == ("Jumper", "mid")
    short = source.daily_sales(con, T, days=7)
    assert short["day"].min() >= T - pd.Timedelta(days=7) and short["day"].max() < T


def test_daily_sales_return_and_duplicate():
    """A return row (negative units) does not count; a duplicated sales row counts once."""
    t = tables()
    c0 = connect(t)
    before = source.daily_sales(c0, T)
    c0.close()
    row = t["sales"][t["sales"]["product_id"].eq("B1-S") & t["sales"]["date"].lt(T)].iloc[[0]]
    ret = row.assign(units=-1, revenue=-150.0, date=row["date"] + pd.Timedelta(days=1))
    t["sales"] = pd.concat([t["sales"], row, ret], ignore_index=True)
    c1 = connect(t)
    after = source.daily_sales(c1, T)
    c1.close()
    pd.testing.assert_frame_equal(before, after)


# ------------------------------------------------------------------ the published v4


@pytest.fixture(scope="module")
def v4():
    from retail_analytics import source as shared_source
    if not shared_source.DEFAULT_PATH.exists():
        pytest.skip("no v4 data")
    c = shared_source.connect()
    yield c
    c.close()


@pytest.mark.data
def test_decision_day_aw24_ss25(v4):
    assert source.decision_day(v4, "AW24") == pd.Timestamp("2024-01-15").date()
    assert source.decision_day(v4, "SS25") == pd.Timestamp("2024-07-08").date()


@pytest.mark.data
@pytest.mark.parametrize("season", ["AW24", "SS25"])
def test_candidates_210(v4, season):
    a = source.candidates(v4, season)
    assert len(a) == 210 and a["option_id"].is_unique
    assert (a["plan_units"] > 0).all()
    assert not a.isna().any().any()
