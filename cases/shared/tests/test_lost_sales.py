"""lost_sales: the Poisson conditional excess, the lost-sales table and the summary."""

import logging
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import add, toy_connect, toy_tables

from retail_analytics import lost_sales, order, stock

S, M, L = "MDL0001-BLK-S", "MDL0001-BLK-M", "MDL0001-BLK-L"
LIST, COST = 250.0, 100.0   # the toy product table


# ----------------------------------------------------------- Poisson excess

def _direct(lam: float, s: int) -> float:
    """E[D | D >= s] - s, by summing the upper tail directly (in log space)."""
    if lam <= 0:
        return 0.0
    k_last = int(s + lam + 40 * math.sqrt(lam + 1) + 200)
    logp = [-lam + k * math.log(lam) - math.lgamma(k + 1) for k in range(s, k_last + 1)]
    m = max(logp)
    w = [math.exp(x - m) for x in logp]
    num = math.fsum(k * wi for k, wi in zip(range(s, k_last + 1), w))
    denom = math.fsum(w)
    return num / denom - s


def test_poisson_conditional_excess_known():
    assert lost_sales.poisson_conditional_excess(np.array([2.0]), np.array([0]))[0] == \
        pytest.approx(2.0)
    assert lost_sales.poisson_conditional_excess(np.array([2.0]), np.array([2]))[0] == \
        pytest.approx(0.9114, abs=1e-3)


def test_poisson_conditional_excess_equals_direct_sum():
    lams = [0.01, 0.5, 2.0, 10.0, 50.0]
    ss = [0, 1, 2, 5, 20, 80]
    lam = np.repeat(lams, len(ss))
    s = np.tile(ss, len(lams))
    result = lost_sales.poisson_conditional_excess(lam, s)
    expected = np.array([_direct(l, int(k)) for l, k in zip(lam, s)])
    assert np.isfinite(result).all() and (result >= 0).all()
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=0)


def test_poisson_conditional_excess_tail_and_edge_values():
    # s >> lam: P(D >= s) ~ 1e-100s; the result is finite and close to lam/(s+1)
    lam = np.array([0.01, 0.5, 2.0, 0.0, 3.0, 1e-9])
    s = np.array([200, 400, 300, 5, 0, 7])
    result = lost_sales.poisson_conditional_excess(lam, s)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[:3], lam[:3] / (s[:3] + 1), rtol=5e-2)
    assert result[3] == 0.0                      # lam 0 -> 0
    assert result[4] == pytest.approx(3.0)       # s 0 -> lam
    assert result[5] == pytest.approx(1e-9 / 8, rel=1e-3)
    # large lam: no exponential underflow
    large = lost_sales.poisson_conditional_excess(np.array([900.0, 900.0]), np.array([850, 1000]))
    np.testing.assert_allclose(
        large, [_direct(900.0, 850), _direct(900.0, 1000)], rtol=1e-9)


def test_poisson_conditional_excess_empty_and_bad_input():
    assert lost_sales.poisson_conditional_excess(np.array([]), np.array([], dtype=int)).shape \
        == (0,)
    with pytest.raises(ValueError, match="finite"):
        lost_sales.poisson_conditional_excess(np.array([np.nan]), np.array([1]))
    with pytest.raises(ValueError, match="negative"):
        lost_sales.poisson_conditional_excess(np.array([1.0]), np.array([-1]))
    with pytest.raises(ValueError, match="length"):
        lost_sales.poisson_conditional_excess(np.array([1.0, 2.0]), np.array([1]))


def test_tail_rows_counted_and_logged(caplog):
    lam = np.array([0.01, 2.0, 0.01])
    s = np.array([100, 2, 50])                   # first and third: P(D >= s) < 1e-12
    with caplog.at_level(logging.INFO, logger="retail_analytics.lost_sales"):
        result, n = lost_sales.poisson_conditional_excess_count(lam, s)
    assert n == 2 and len(result) == 3
    assert "2" in caplog.text and "tail" in caplog.text


# ------------------------------------------------------------ write_losses

def _daily(rows: list[tuple]) -> pd.DataFrame:
    """(date, store, product, day_state, stock_before_sales, gross_sales) -> daily table.

    Ids are categoricals in canonical order, as `stock.daily_*` returns them."""
    df = pd.DataFrame(rows, columns=["date", "store_id", "product_id", "day_state",
                                     "stock_before_sales", "gross_sales"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["option_id"] = df["product_id"].str.rsplit("-", n=1).str[0]
    df["net_sales"] = df["gross_sales"]
    df["day_state"] = pd.Categorical(df["day_state"], categories=stock.STATES)
    for c in ("store_id", "product_id", "option_id"):
        df[c] = order.categorical(c, df[c])
    for c in ("stock_before_sales", "gross_sales", "net_sales"):
        df[c] = df[c].astype("int32")
    return df[["date", "store_id", "product_id", "option_id", "stock_before_sales",
               "gross_sales", "net_sales", "day_state"]]


def _three_states():
    g = _daily([("2025-01-08", "S001", S, "out_of_stock", 0, 0),
                ("2025-01-09", "S001", S, "sold_out", 2, 2),
                ("2025-01-10", "S001", S, "in_stock", 3, 1),
                ("2025-01-11", "S001", S, "sold_out", 5, 5)])
    t = pd.Series([1.5, 2.0, 0.7, 0.4], index=g.index)
    return g, t


def test_out_of_stock_day_loses_the_estimate():
    g, t = _three_states()
    k = lost_sales.write_losses(g, t)
    r = k.iloc[0]
    assert r["day_state"] == "out_of_stock" and r["sales"] == 0
    assert r["lost_sales"] == pytest.approx(1.5) and r["lost_sales_plain"] == pytest.approx(1.5)
    assert r["estimated_demand"] == pytest.approx(1.5)


def test_sold_out_day_loses_more_than_plain():
    g, t = _three_states()
    k = lost_sales.write_losses(g, t)
    r = k.iloc[1]          # lam 2, s 2: lost 0.9114, plain max(0, 2 - 2) = 0
    assert r["sales"] == 2
    assert r["lost_sales"] == pytest.approx(0.9114, abs=1e-3) and r["lost_sales_plain"] == 0.0
    r = k.iloc[3]          # lam 0.4, s 5: plain 0, lost ~ lam/(s+1) > 0
    assert r["lost_sales"] > 0 and r["lost_sales_plain"] == 0.0
    sold_out = k[k["day_state"] == "sold_out"]
    assert (sold_out["lost_sales"] >= sold_out["lost_sales_plain"]).all()
    assert (sold_out["lost_sales"] > 0).all()


def test_in_stock_day_loses_nothing():
    g, t = _three_states()
    r = lost_sales.write_losses(g, t).iloc[2]
    assert r["lost_sales"] == 0.0 and r["lost_sales_plain"] == 0.0
    assert r["estimated_demand"] == pytest.approx(0.7) and r["sales"] == 1


def test_write_losses_schema_and_types():
    g, t = _three_states()
    k = lost_sales.write_losses(g, t)
    assert list(k.columns) == list(g.columns) + ["estimated_demand", "sales", "lost_sales",
                                                 "lost_sales_plain"]
    for c in ("estimated_demand", "lost_sales", "lost_sales_plain"):
        assert k[c].dtype == np.float64
    assert k["date"].dtype == np.dtype("datetime64[ns]")
    assert k["day_state"].cat.categories.tolist() == list(stock.STATES)
    assert k.index.equals(g.index) and len(k) == len(g)
    assert k["sales"].tolist() == g["gross_sales"].tolist()


def test_write_losses_zero_estimate_zero_loss():
    g = _daily([("2025-01-08", "S001", S, "out_of_stock", 0, 0),
                ("2025-01-09", "S001", S, "sold_out", 4, 4)])
    k = lost_sales.write_losses(g, pd.Series([0.0, 0.0], index=g.index))
    assert (k["lost_sales"] == 0).all() and (k["lost_sales_plain"] == 0).all()


def test_write_losses_index_alignment_and_errors():
    g, t = _three_states()
    g2 = g.iloc[::-1]                       # reversed order, aligned by index
    k = lost_sales.write_losses(g2, t)
    assert k.index.equals(g2.index)
    assert k["estimated_demand"].tolist() == [0.4, 0.7, 2.0, 1.5]
    with pytest.raises(ValueError, match="finite"):
        lost_sales.write_losses(g, pd.Series([1.0, np.nan, 1.0, 1.0], index=g.index))
    with pytest.raises(ValueError, match="negative"):
        lost_sales.write_losses(g, pd.Series([1.0, -1.0, 1.0, 1.0], index=g.index))
    with pytest.raises(ValueError, match="align"):
        lost_sales.write_losses(g, t.iloc[:3])


def test_write_losses_vectorised_large_input_equals_direct_sum():
    rng = np.random.default_rng(1)
    n = 3000
    s = rng.integers(0, 12, n)
    lam = rng.gamma(1.5, 1.0, n)
    state = np.where(s > 0, "sold_out", "out_of_stock")
    g = _daily([("2025-01-08", "S001", S, d, int(x), int(x)) for d, x in zip(state, s)])
    k = lost_sales.write_losses(g, pd.Series(lam, index=g.index))
    expected = np.array([_direct(l, int(x)) for l, x in zip(lam, s)])
    np.testing.assert_allclose(k["lost_sales"].to_numpy(), expected, rtol=1e-9)
    assert (k["lost_sales"] >= k["lost_sales_plain"] - 1e-12).all()


def test_write_losses_tail_count_in_attrs():
    g = _daily([("2025-01-08", "S001", S, "sold_out", 100, 100),
                ("2025-01-09", "S001", S, "sold_out", 1, 1)])
    k = lost_sales.write_losses(g, pd.Series([0.01, 1.0], index=g.index))
    assert k.attrs["tail_rows"] == 1


# -------------------------------------------------------------------- summary

@pytest.fixture
def summary_con():
    t = toy_tables()
    add(t, "price", [("2025-01-06", "MDL0001-BLK", "mainline", 0.30),
                     ("2025-01-13", "MDL0001-BLK", "mainline", 0.10)])
    con = toy_connect(t)
    yield con
    con.close()


def _summary_input():
    g = _daily([("2025-01-08", "S001", S, "out_of_stock", 0, 0),   # week 01-06: rate .30
                ("2025-01-09", "S001", M, "out_of_stock", 0, 0),   # rate .30
                ("2025-01-14", "S001", S, "out_of_stock", 0, 0),   # week 01-13: rate .10
                ("2025-01-14", "ONL", S, "out_of_stock", 0, 0)])   # online lane, no panel: 0
    return g, pd.Series([2.0, 1.0, 4.0, 3.0], index=g.index)


def test_summary_value_and_margin_at_ticket_price(summary_con):
    g, t = _summary_input()
    k = lost_sales.write_losses(g, t)
    o = lost_sales.summary(k, ["store_id"], summary_con)
    assert list(o.columns) == ["store_id", "lost_units", "lost_value", "lost_margin"]
    assert o["store_id"].tolist() == ["S001", "ONL"]          # canonical order: online last
    s001 = o.iloc[0]
    ticket = [LIST * 0.70, LIST * 0.70, LIST * 0.90]
    units = [2.0, 1.0, 4.0]
    assert s001["lost_units"] == pytest.approx(7.0)
    assert s001["lost_value"] == pytest.approx(sum(a * e for a, e in zip(units, ticket)))
    assert s001["lost_margin"] == pytest.approx(sum(a * (e - COST) for a, e in zip(units, ticket)))
    onl = o.iloc[1]
    assert onl["lost_value"] == pytest.approx(3.0 * LIST)
    assert onl["lost_margin"] == pytest.approx(3.0 * (LIST - COST))


def test_summary_no_float32_noise_in_rate(summary_con):
    g, t = _summary_input()
    o = lost_sales.summary(lost_sales.write_losses(g, t), [], summary_con)
    assert len(o) == 1
    assert o["lost_value"].iloc[0] == pytest.approx(
        2 * 175.0 + 1 * 175.0 + 4 * 225.0 + 3 * 250.0, rel=1e-12)


def test_summary_does_not_add_discount_rate_if_present(summary_con):
    g, t = _summary_input()
    k = lost_sales.write_losses(g, t)
    k["discount_rate"] = np.float32(0.5)
    o = lost_sales.summary(k, [], summary_con)
    assert o["lost_value"].iloc[0] == pytest.approx(10.0 * LIST * 0.5)


def test_summary_derived_levels_and_sorting(summary_con):
    g, t = _summary_input()
    k = lost_sales.write_losses(g, t)
    o = lost_sales.summary(k, ["year", "week", "channel"], summary_con)
    assert list(o.columns) == ["year", "week", "channel", "lost_units", "lost_value",
                               "lost_margin"]
    assert o["year"].tolist() == [2025, 2025, 2025]
    assert o["week"].tolist() == [pd.Timestamp("2025-01-06"), pd.Timestamp("2025-01-13"),
                                  pd.Timestamp("2025-01-13")]
    assert o["channel"].tolist() == ["store", "store", "online"]
    assert o["lost_units"].tolist() == pytest.approx([3.0, 4.0, 3.0])
    assert o["week"].dtype == np.dtype("datetime64[ns]")
    # week: the Monday (01-08 Wednesday -> 01-06)
    o2 = lost_sales.summary(k, ["week", "store_id", "category"], summary_con)
    assert o2["category"].tolist() == ["Tops"] * 3
    assert o2["lost_units"].sum() == pytest.approx(10.0)


def test_summary_total_unchanged_and_in_stock_adds_nothing(summary_con):
    g = _daily([("2025-01-08", "S001", S, "in_stock", 3, 1),
                ("2025-01-08", "S001", M, "out_of_stock", 0, 0)])
    k = lost_sales.write_losses(g, pd.Series([5.0, 2.0], index=g.index))
    o = lost_sales.summary(k, ["day_state"], summary_con)
    assert o["day_state"].tolist() == ["in_stock", "out_of_stock"]   # unobserved state absent
    assert o["lost_units"].tolist() == pytest.approx([0.0, 2.0])


def test_summary_unknown_level(summary_con):
    g, t = _summary_input()
    with pytest.raises(ValueError, match="level"):
        lost_sales.summary(lost_sales.write_losses(g, t), ["no_such_column"], summary_con)


# --------------------------------------------------------------- real data

@pytest.mark.data
def test_real_v4_write_losses_and_summary(v4_con, caplog):
    from retail_analytics import demand, features
    start, end = date(2024, 9, 1), date(2024, 10, 31)
    g = pd.concat([stock.daily_store(v4_con, start, end), stock.daily_online(v4_con, start, end)],
                  ignore_index=True)
    g = features.add(v4_con, g)
    observations = g[g["day_state"] == "in_stock"].reset_index(drop=True)
    target = g[(g["day_state"] != "in_stock") & (g["date"] >= "2024-10-01")]
    k = demand.Naive()
    k.fit(observations)
    t = k.predict(target)
    with caplog.at_level(logging.INFO, logger="retail_analytics.lost_sales"):
        ld = lost_sales.write_losses(target[stock_columns()], t)
    assert np.isfinite(ld["lost_sales"]).all()
    assert (ld["lost_sales"] >= ld["lost_sales_plain"] - 1e-9).all()
    o = lost_sales.summary(ld, ["year", "channel"], v4_con)
    assert (o["lost_value"] > 0).all() and (o["lost_margin"] <= o["lost_value"]).all()
    print("tail_rows", ld.attrs["tail_rows"], "total_rows", len(ld),
          "sold_out", int((ld["day_state"] == "sold_out").sum()))


def stock_columns() -> list[str]:
    return ["date", "store_id", "product_id", "option_id", "stock_before_sales", "gross_sales",
            "net_sales", "day_state"]
