"""evaluate: comparing the estimate with the referee (with frames built by hand)."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import add, toy_connect, toy_tables

from retail_analytics import evaluate, stock

S, M, L = "MDL0001-BLK-S", "MDL0001-BLK-M", "MDL0001-BLK-L"


# --------------------------------------------------------------- frames

def _lost(rows: list[tuple]) -> pd.DataFrame:
    """(date, store, product, day_state, lost_sales, lost_sales_plain) -> lost-sales table."""
    df = pd.DataFrame(rows, columns=["date", "store_id", "product_id", "day_state",
                                     "lost_sales", "lost_sales_plain"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["option_id"] = df["product_id"].str.rsplit("-", n=1).str[0]
    df["day_state"] = pd.Categorical(df["day_state"], categories=stock.STATES)
    for c in ("store_id", "product_id", "option_id"):
        df[c] = df[c].astype("category")
    return df


def _referee(rows: list[tuple]) -> pd.DataFrame:
    """(date, store, product, unmet_demand, substituted, permanent_loss) -> referee table."""
    df = pd.DataFrame(rows, columns=["date", "store_id", "product_id", "unmet_demand",
                                     "substituted", "permanent_loss"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    for c in ("store_id", "product_id"):
        df[c] = df[c].astype("category")
    for c in ("unmet_demand", "substituted", "permanent_loss"):
        df[c] = df[c].astype("int32")
    return df


def _matched(rows: list[tuple]) -> pd.DataFrame:
    """(date, store, product, day_state, lost_sales, lost_sales_plain, unmet_demand), matched
    directly."""
    k = _lost([s[:6] for s in rows])
    k["unmet_demand"] = np.array([s[6] for s in rows], dtype="int32")
    k["substituted"] = np.int32(0)
    k["permanent_loss"] = k["unmet_demand"]
    return k


# ---------------------------------------------------------------- match

def test_not_in_referee_is_zero():
    k = _lost([("2025-01-08", "S001", S, "out_of_stock", 1.5, 1.5),
               ("2025-01-09", "S001", S, "sold_out", 2.0, 0.0),
               ("2025-01-09", "S002", M, "out_of_stock", 0.7, 0.7)])
    h = _referee([("2025-01-09", "S001", S, 3, 1, 2)])
    e = evaluate.match(k, h)
    assert list(e.columns) == list(k.columns) + ["unmet_demand", "substituted", "permanent_loss"]
    assert e.index.equals(k.index)
    assert list(e["unmet_demand"]) == [0, 3, 0]
    assert list(e["substituted"]) == [0, 1, 0]
    assert list(e["permanent_loss"]) == [0, 2, 0]
    for s in ("unmet_demand", "substituted", "permanent_loss"):
        assert e[s].dtype == np.int32
    assert e["lost_sales"].tolist() == k["lost_sales"].tolist()   # input columns as they were
    assert "unmet_demand" not in k.columns                         # the input did not change


def test_match_different_category_universes_and_empty_referee():
    k = _lost([("2025-01-09", "S001", S, "out_of_stock", 1.0, 1.0),
               ("2025-01-09", "S002", M, "out_of_stock", 1.0, 1.0)])
    # the referee has a store / product not in the lost table too, in a different order
    h = _referee([("2025-01-09", "S009", L, 5, 0, 5),
                  ("2025-01-09", "S002", M, 2, 2, 0),
                  ("2025-01-09", "S001", S, 4, 0, 4)])
    e = evaluate.match(k, h)
    assert list(e["unmet_demand"]) == [4, 2]
    empty = evaluate.match(k, h.iloc[0:0])
    assert list(empty["unmet_demand"]) == [0, 0] and empty["unmet_demand"].dtype == np.int32


def test_match_repeated_referee_key_fails():
    k = _lost([("2025-01-09", "S001", S, "out_of_stock", 1.0, 1.0)])
    h = _referee([("2025-01-09", "S001", S, 1, 0, 1), ("2025-01-09", "S001", S, 2, 0, 2)])
    with pytest.raises(ValueError, match="unique"):
        evaluate.match(k, h)


# ---------------------------------------------------------------- metrics

def test_wape_by_hand():
    # t = [3, 1], g = [2, 2]; row level (date): Σ|t-g| = 2, Σg = 4 -> wape 0.5, bias 0
    e = _matched([("2025-01-08", "S001", S, "out_of_stock", 3.0, 3.0, 2),
                  ("2025-01-09", "S001", S, "out_of_stock", 1.0, 1.0, 2)])
    o = evaluate.metrics(e, ["date"])
    assert o["wape"] == pytest.approx(0.5) and o["bias"] == pytest.approx(0.0)
    assert o["estimate"] == pytest.approx(4.0) and o["unmet_demand"] == pytest.approx(4.0)
    assert o["groups"] == 2
    # in total the two rows cancel: Σt = Σg = 4
    assert evaluate.metrics(e, [])["wape"] == pytest.approx(0.0)
    assert evaluate.metrics(e, [])["groups"] == 1
    # overestimate: t = [3, 3], g = [2, 2] -> wape = bias = 0.5 (at every level)
    e["lost_sales"] = [3.0, 3.0]
    for level in (["date"], []):
        o = evaluate.metrics(e, level)
        assert o["wape"] == pytest.approx(0.5) and o["bias"] == pytest.approx(0.5)


def test_metrics_sum_first_then_difference():
    # same week, two days: at day level |3-1| + |1-3| = 4 / 4 = 1.0; 0 for the week
    e = _matched([("2025-01-06", "S001", S, "out_of_stock", 3.0, 3.0, 1),
                  ("2025-01-07", "S001", S, "out_of_stock", 1.0, 1.0, 3),
                  ("2025-01-14", "S001", S, "out_of_stock", 2.0, 2.0, 1)])
    day = evaluate.metrics(e, ["store_id", "option_id", "date"])
    week = evaluate.metrics(e, ["store_id", "option_id", "week"])
    assert day["groups"] == 3 and week["groups"] == 2
    assert day["wape"] == pytest.approx((2 + 2 + 1) / 5)
    assert week["wape"] == pytest.approx((0 + 1) / 5)       # week 1: 4 vs 4, week 2: 2 vs 1
    assert week["bias"] == pytest.approx(1 / 5)
    assert "week" not in e.columns                           # deriving does not change the input
    assert evaluate.metrics(e, ["week"])["groups"] == 2


def test_metrics_plain_estimate_column():
    e = _matched([("2025-01-08", "S001", S, "sold_out", 2.0, 1.0, 2),
                  ("2025-01-09", "S001", S, "sold_out", 1.0, 0.0, 2)])
    assert evaluate.metrics(e, [])["wape"] == pytest.approx(1 / 4)
    plain = evaluate.metrics(e, [], estimate="lost_sales_plain")
    assert plain["wape"] == pytest.approx(3 / 4) and plain["bias"] == pytest.approx(-3 / 4)


def test_metrics_nan_if_referee_zero_and_empty_input():
    e = _matched([("2025-01-08", "S001", S, "out_of_stock", 1.0, 1.0, 0)])
    assert np.isnan(evaluate.metrics(e, [])["wape"])
    empty = evaluate.metrics(e.iloc[0:0], ["store_id"])
    assert empty["groups"] == 0 and empty["estimate"] == 0.0


# ---------------------------------------------------------------- decomposition

def test_decomposition_totals():
    k = _lost([("2025-01-08", "S001", S, "out_of_stock", 1.5, 1.5),
               ("2025-01-09", "S001", S, "sold_out", 2.5, 0.5),
               ("2025-01-10", "S001", S, "out_of_stock", 0.25, 0.25)])
    h = _referee([("2025-01-08", "S001", S, 3, 1, 2), ("2025-01-09", "S001", S, 4, 4, 0),
                  ("2025-01-20", "S001", S, 9, 9, 0)])     # the last row is not in the lost table
    a = evaluate.decomposition(evaluate.match(k, h))
    assert a == {"estimate": pytest.approx(4.25), "lost_sales_plain": pytest.approx(2.25),
                 "unmet_demand": 7, "substituted": 5, "permanent_loss": 2}
    assert a["unmet_demand"] == a["substituted"] + a["permanent_loss"]


# -------------------------------------------------------------- breakdowns

@pytest.fixture
def bd_con():
    """Three kinds of option (seasonal + continuity), store and online sales, delivered and
    undelivered orders."""
    t = toy_tables()
    template = t["product"].iloc[[0]]
    sold, orders = [], []
    rows = []
    # 20 seasonal options (AW24), STR = 0.05 k (k = 1..20); 10 seasonal (SS25), STR = 0.01 k;
    # one continuity option (STR = 5); one seasonal without delivery; the base seasonal
    # option has no delivery and no order
    options = ([(f"AWO{k:02d}", "AW24", 100, 5 * k) for k in range(1, 21)]
               + [(f"SSO{k:02d}", "SS25", 100, k) for k in range(1, 11)]
               + [("CONO01", "CONTINUITY", 100, 500), ("NDO01", "AW24", 0, 900)])
    for o, season, delivered, units in options:
        u = template.copy()
        u["product_id"], u["option_id"], u["season_code"] = f"{o}-M", o, season
        u["line"] = "Premium" if o.startswith("SS") else "Basic"
        rows.append(u)
        if delivered:
            orders += [(f"{o}-1", "initial", o, f"{o}-M", "SUP01", "2024-10-01", "2024-11-01",
                        "2024-11-02", delivered * 6 // 10),
                       (f"{o}-2", "repeat", o, f"{o}-M", "SUP01", "2024-10-01", "2024-11-01",
                        "2024-11-03", delivered * 4 // 10),
                       (f"{o}-3", "repeat", o, f"{o}-M", "SUP01", "2025-12-20", "2026-02-01",
                        None, 10_000)]
        a, b = units // 2, units - units // 2
        sold += [("2025-01-07", "S001", f"{o}-M", a, 0.0, 0.0, None),
                 ("2025-01-08", "ONL", f"{o}-M", b, 0.0, 0.0, None)]
    t["product"] = pd.concat([t["product"]] + rows, ignore_index=True)
    add(t, "sales", sold)
    add(t, "purchase_order", orders)
    con = toy_connect(t)
    yield con
    con.close()


def test_hit_top_tenth(bd_con):
    labels = evaluate.hit_labels(bd_con)
    aw = [o for o in labels.index if o.startswith("AWO")]
    ss = [o for o in labels.index if o.startswith("SSO")]
    # each season on its own: the top 2 of 20 options, the top 1 of 10
    assert sorted(o for o in aw if labels[o] == "hit") == ["AWO19", "AWO20"]
    assert sorted(o for o in ss if labels[o] == "hit") == ["SSO10"]
    assert labels["CONO01"] == "other"          # continuity, however high its STR
    assert labels["NDO01"] == "other"           # no delivery (STR undefined)
    assert labels["MDL0001-BLK"] == "other"     # seasonal but never delivered


def test_breakdowns_hit_rows(bd_con):
    rows = [("2025-01-09", "S001", f"{o}-M", "out_of_stock", 1.0, 1.0, 2)
            for o in ("AWO20", "AWO19", "AWO05", "SSO10", "SSO01", "CONO01")]
    k = evaluate.breakdowns(_matched(rows), bd_con).set_index(["breakdown", "value"])
    assert k.loc[("hit", "hit"), "unmet_demand"] == 6 and k.loc[("hit", "hit"), "groups"] == 3
    assert k.loc[("hit", "other"), "unmet_demand"] == 6
    assert k.loc[("hit", "other"), "groups"] == 3
    assert k.loc[("hit", "hit"), "wape"] == pytest.approx(0.5)      # t = 1, g = 2
    assert k.loc[("hit", "hit"), "bias"] == pytest.approx(-0.5)


def test_breakdowns_schema_line_channel_state(bd_con):
    e = _matched([("2025-01-09", "S001", "AWO01-M", "out_of_stock", 1.0, 1.0, 2),
                  ("2025-01-09", "ONL", "AWO01-M", "sold_out", 3.0, 1.0, 1),
                  ("2025-01-09", "S001", "SSO01-M", "out_of_stock", 0.0, 0.0, 1)])
    k = evaluate.breakdowns(e, bd_con)
    assert list(k.columns) == ["breakdown", "value", "wape", "bias", "estimate", "unmet_demand",
                               "groups"]
    assert set(k["breakdown"]) == set(evaluate.BREAKDOWNS)
    kd = k.set_index(["breakdown", "value"])
    assert kd.loc[("channel", "store"), "unmet_demand"] == 3
    assert kd.loc[("channel", "online"), "unmet_demand"] == 1
    assert kd.loc[("day_state", "out_of_stock"), "groups"] == 2
    assert kd.loc[("day_state", "sold_out"), "groups"] == 1
    assert ("day_state", "in_stock") not in kd.index                 # no unobserved category
    assert kd.loc[("line", "Premium"), "unmet_demand"] == 1          # SSO01
    assert kd.loc[("line", "Basic"), "unmet_demand"] == 3
    assert kd.loc[("day_state", "sold_out"), "wape"] == pytest.approx(2.0)   # t = 3, g = 1
    # the unmet-demand total is the same in every breakdown
    assert (k.groupby("breakdown")["unmet_demand"].sum() == 4).all()


def test_duration_short_and_long_runs(bd_con):
    def days(m, u, day_list):
        return [(f"2025-01-{g:02d}", m, u, "out_of_stock", 1.0, 1.0, 1) for g in day_list]
    rows = (days("S001", "AWO01-M", [1, 2, 3])                 # 3 consecutive: short
            + days("S001", "AWO02-M", [1, 2, 3, 4])            # 4 consecutive: long
            + days("S001", "AWO03-M", [1, 2, 3, 5, 6])         # 3 + 2: both short
            + days("S001", "AWO04-M", [1, 2, 3, 4, 6])         # 4 long + 1 short
            + days("S002", "AWO01-M", [1, 2, 3, 4, 5]))        # same SKU, another store: long
    # shuffle the rows: the order must not affect the runs
    rows = [rows[i] for i in np.random.default_rng(1).permutation(len(rows))]
    e = _matched(rows)
    label = evaluate._duration_label(e)
    table = {(m, u, t.day): str(x) for m, u, t, x in
             zip(e["store_id"], e["product_id"], e["date"], label)}
    assert {table[("S001", "AWO01-M", g)] for g in (1, 2, 3)} == {"short"}
    assert {table[("S001", "AWO02-M", g)] for g in (1, 2, 3, 4)} == {"long"}
    assert {table[("S001", "AWO03-M", g)] for g in (1, 2, 3, 5, 6)} == {"short"}
    assert {table[("S001", "AWO04-M", g)] for g in (1, 2, 3, 4)} == {"long"}
    assert table[("S001", "AWO04-M", 6)] == "short"
    assert {table[("S002", "AWO01-M", g)] for g in range(1, 6)} == {"long"}
    k = evaluate.breakdowns(e, bd_con).set_index(["breakdown", "value"])
    assert k.loc[("duration", "short"), "unmet_demand"] == 3 + 5 + 1
    assert k.loc[("duration", "long"), "unmet_demand"] == 4 + 4 + 5


# --------------------------------------------------------------- outside assortment

def test_outside_assortment_and_unmet_on_in_stock_days():
    eligible = _lost([("2025-01-08", "S001", S, "out_of_stock", 0, 0),
                      ("2025-01-09", "S001", S, "out_of_stock", 0, 0),
                      ("2025-01-10", "S001", S, "in_stock", 0, 0),
                      ("2025-01-09", "S002", M, "out_of_stock", 0, 0)])
    lost_keys = eligible[eligible["day_state"] != "in_stock"]
    h = _referee([("2025-01-08", "S001", S, 3, 0, 3),     # eligible, in the lost table
                  ("2025-01-10", "S001", S, 2, 0, 2),     # eligible, in-stock day: not in the table
                  ("2025-01-12", "S001", S, 4, 0, 4),     # not eligible (day)
                  ("2025-01-09", "S003", L, 1, 0, 1)])    # not eligible (cell)
    c = evaluate.outside_assortment(h, eligible, lost_keys)
    assert c["total_units"] == 10 and c["total_rows"] == 4
    assert c["outside_units"] == 5 and c["outside_rows"] == 2
    assert c["outside_share"] == pytest.approx(0.5)
    assert c["outside_row_share"] == pytest.approx(0.5)
    assert c["in_stock_units"] == 2 and c["in_stock_rows"] == 1
    assert c["in_stock_share"] == pytest.approx(0.2)
    c2 = evaluate.outside_assortment(h, eligible)
    assert "in_stock_units" not in c2 and c2["outside_units"] == 5


def test_outside_assortment_nothing_outside():
    eligible = _lost([("2025-01-08", "S001", S, "out_of_stock", 0, 0)])
    h = _referee([("2025-01-08", "S001", S, 3, 0, 3)])
    c = evaluate.outside_assortment(h, eligible, eligible)
    assert c["outside_units"] == 0 and c["outside_share"] == 0.0 and c["in_stock_units"] == 0


# --------------------------------------------------------------- real data

@pytest.mark.data
def test_real_v4_simple_one_month(v4_con):
    from retail_analytics import demand, features, lost_sales, multipliers
    from retail_analytics import referee
    if not (referee.REFEREE_DIR / referee.UNMET_FILE).exists():
        pytest.skip(f"no referee cache ({referee.COMMAND})")
    h = referee.read()["unmet_demand"]
    start, end = date(2024, 12, 1), date(2025, 2, 28)
    g = pd.concat([stock.daily_store(v4_con, start, end), stock.daily_online(v4_con, start, end)],
                  ignore_index=True)
    g = features.add(v4_con, g)
    observations = g[g["day_state"] == "in_stock"].reset_index(drop=True)
    target = g[(g["day_state"] != "in_stock") & (g["date"] >= "2025-01-01")
               & (g["date"] <= "2025-01-31")]
    k = demand.Simple(multipliers=multipliers.learn(observations))
    k.fit(observations)
    columns = ["date", "store_id", "product_id", "option_id", "stock_before_sales", "gross_sales",
               "net_sales", "day_state"]
    ld = lost_sales.write_losses(target[columns], k.predict(target))
    e = evaluate.match(ld, h)
    assert len(e) == len(ld)
    a = evaluate.decomposition(e)
    assert a["unmet_demand"] == a["substituted"] + a["permanent_loss"]
    for level in (["store_id", "option_id", "week"], ["week"], []):
        o = evaluate.metrics(e, level)
        assert np.isfinite(o["wape"]) and o["groups"] >= 1
    bl = evaluate.breakdowns(e, v4_con)
    assert set(bl["breakdown"]) == set(evaluate.BREAKDOWNS)
    print(bl.to_string())
