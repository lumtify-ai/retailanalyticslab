"""`repeat_order.snapshot`: the View → shared daily table adapter (Rulings R5, R6).

R5 equality: one run in the SMALL world; on decision Monday `t` the in-engine path
(`snapshot.daily_from_view`, with the history record) and the same run's tables (cut to
`t`) through the shared `stock.daily_store` + `daily_online` + `features.add` give the
same daily table in the decision pool and the same estimate in
`censoring.decision_demand` (exactly).

Two decision dates: h = 2 of AW24's second wave (two waves in the pool) and h = 2 of
SS25's first wave; to the second one's pool AW24's options are added from launch to
exit, so it crosses the past year boundary (2024 → 2025): the row order of `prepare`'s
year-by-year file and of the adapter is the same across the year boundary too. (The
game's own decision pool runs from a season's launch to h ≤ 6 and does not cross a
year boundary in the SMALL/FULL calendar; the curve's past pool does, and the adapter
builds it the same way.)
"""

from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest
from retail_analytics import features, multipliers, stock
from retail_analytics import prepare as shared_prepare

from repeat_order import candidate, censoring, curve, engine, prepare, snapshot, source

CASES = ("aw24", "ss25_year_boundary")


class _Capture:
    """Wraps Lumoda's RPT; on Monday `t` it captures the daily table and the state."""

    needs_history = True

    def __init__(self, t: int, pool: pd.DataFrame, base):
        self.t, self.pool, self.base = t, pool, base
        self.daily = self.state = self.view = None

    def __call__(self, g):
        if g.day == self.t:
            self.daily = snapshot.daily_from_view(g, self.pool)
            self.state = snapshot.state_from_view(g, self.pool["option_id"])
            self.view = g
        return self.base(g)


def _table_path(tables: dict, t: pd.Timestamp, pool: pd.DataFrame):
    """The path of `prepare` + `pool_daily`, with the run's tables: tables cut to `t` →
    in-memory DuckDB → the shared daily table (year by year, stores then online) → the
    pool's rows + Simple's features. The multipliers come from the same table's in-stock
    days (both paths get the same multipliers)."""
    cut = source.before_date(tables, t)
    con = duckdb.connect()
    for name, df in {**tables, **cut}.items():
        con.register(name, df)
    start = date(pd.to_datetime(pool["start"]).min().year, 1, 1)
    parts = []
    for year in range(start.year, t.year + 1):
        b, e = max(date(year, 1, 1), start), min(date(year, 12, 31), (t - pd.Timedelta(days=1)).date())
        for f in (stock.daily_store, stock.daily_online):
            parts.append(f(con, b, e)[shared_prepare.DAILY_COLUMNS])
    daily = pd.concat(parts, ignore_index=True)
    in_stock = daily[daily["day_state"] == "in_stock"].reset_index(drop=True)
    mult = multipliers.learn(features.add(con, in_stock, shared_prepare.MULTIPLIER_FEATURES))
    ids = set(pool["option_id"].astype(str))
    chosen = daily["option_id"].astype(str).isin(ids) & (daily["date"] >= pd.to_datetime(pool["start"]).min())
    g = features.add(con, daily[chosen].reset_index(drop=True), snapshot.SIMPLE_FEATURES)
    return g, mult


def _launches(opt, season):
    chosen = (opt["season_code"] == season) & (opt["line"] == "Collection")
    return sorted(int(x) for x in opt.loc[chosen, "launch_day"].unique())


@pytest.fixture(scope="module", params=CASES)
def r5(request):
    w = engine.world("small")
    pb = engine.policy_view(w)
    opt = w.options
    if request.param == "aw24":
        season, t = "AW24", _launches(opt, "AW24")[1] + 14      # h = 2 of the second wave
    else:
        season, t = "SS25", _launches(opt, "SS25")[0] + 14      # h = 2 of the first wave
    t_ts = pd.Timestamp(engine.day_dates([t])[0])
    pool = censoring.decision_pool(pb.options, season, t_ts)
    if request.param != "aw24":
        past = curve.past_pool(pb.options, ["AW24"])            # launch → exit, 2024 → 2025
        pool = pd.concat([pool, past], ignore_index=True)
        assert pd.to_datetime(pool["start"]).min().year < t_ts.year
    y = _Capture(t, pool, engine.lumoda("rpt"))
    k = engine.run(rpt=y, name="r5", parameters={}, cache=None, scale="small", n_days=t + 8)
    g_table, mult = _table_path(k.tables, t_ts, pool)
    return {"t": t_ts, "season": season, "pool": pool, "capture": y, "run": k, "table": g_table,
            "mult": mult, "pb": pb}


def test_window_equals_prepare_and_v4():
    from perakende_veri.v4 import sabitler

    assert snapshot.WINDOW == prepare.WINDOW
    assert snapshot.WINDOW == (pd.Timestamp(sabitler.BASLANGIC).date(), pd.Timestamp(sabitler.BITIS).date())


def test_r5_daily_table_exact(r5):
    t, pool = r5["t"], r5["pool"]
    a = censoring.pool_rows(r5["table"], t, pool)
    b = censoring.pool_rows(r5["capture"].daily, t, pool)
    assert len(pool) >= 2 and len(a) > 1000
    assert set(a["day_state"]) == {"in_stock", "sold_out", "out_of_stock"}
    assert (a["channel"] == "online").any() and (a["discount_rate"] > 0).any()
    if r5["season"] == "SS25":
        assert set(a["date"].dt.year) == {2024, 2025}
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_r5_in_engine_estimate_equals_table_path(r5):
    """Ruling R5: the two paths give the same estimate on the same input (exactly)."""
    t, pool, mult = r5["t"], r5["pool"], r5["mult"]
    e_table = censoring.decision_demand(r5["table"], t, mult, pool)
    e_engine = censoring.decision_demand(r5["capture"].daily, t, mult, pool)
    assert (e_table["lost_sales"] > 0).sum() > 100
    pd.testing.assert_frame_equal(e_table, e_engine, check_exact=True)
    pd.testing.assert_frame_equal(censoring.summary(e_table), censoring.summary(e_engine), check_exact=True)
    # Decision row: the in-engine `decision_rows` = the table path's `decision_summaries` row
    opt = r5["pb"].options
    table = censoring.decision_summaries(r5["table"], opt, [r5["season"]], (2, 3, 4, 5, 6), lambda _: mult)
    table = table[table["decision_date"] == t].reset_index(drop=True)
    in_engine = censoring.decision_rows(r5["capture"].daily, opt, r5["season"], t, (2, 3, 4, 5, 6), mult)
    assert len(table) > 0
    pd.testing.assert_frame_equal(table, in_engine, check_exact=True)


def test_state_from_view_equals_table_path(r5):
    """The decision-morning state: STR and the store shares are exactly the table
    path's; the inventory position (DC + store + in transit + on order) differs per
    option by exactly this morning's delivery quality rejection + the goods that left a
    store for the DC this morning before the decision (closure transfer, recall;
    `snapshot.state_from_view`). The decision season's options (the exit day of the
    added past options is not a decision week)."""
    t = r5["t"]
    pool = censoring.decision_pool(r5["pb"].options, r5["season"], t)
    tab = r5["run"].tables
    table = candidate.state_from_tables(tab, t, pool["option_id"]).set_index("option_id")
    view = r5["capture"].state.set_index("option_id").loc[pool["option_id"].astype(str)]
    for s in ("sold", "shipped", "str", "in_stock_store_share", "broken_store_share", "rpt_count"):
        np.testing.assert_array_equal(view[s].to_numpy(), table.loc[view.index, s].to_numpy(), err_msg=s)
    ip = lambda d: (d["dc_units"] + d["store_units"] + d["in_transit"] + d["on_order"]).to_numpy()  # noqa: E731
    diff = pd.Series(ip(table.loc[view.index]) - ip(view), index=view.index)
    po = tab["purchase_order"].drop_duplicates("order_id").set_index("order_id")["option_id"].astype(str)
    qc = tab["quality_control"]
    qc = qc[qc["delivery_date"] == t]
    rejected = qc["defective"].groupby(qc["order_id"].map(po)).sum()
    product = tab["product"].astype({"product_id": str}).set_index("product_id")["option_id"].astype(str)
    sv = tab["shipment"]
    sv = sv[(sv["date"] == t) & sv["type"].astype(str).isin(["closure_transfer", "recall"])]
    back = sv["units"].groupby(sv["product_id"].astype(str).map(product)).sum()
    expected = (rejected.reindex(view.index).fillna(0) + back.reindex(view.index).fillna(0)).to_numpy()
    np.testing.assert_array_equal(diff.to_numpy(), expected)
    zero = view["rpt_count"].to_numpy() == 0
    assert zero.any()


def test_view_without_history_raises():
    w = engine.world("small")

    class G:
        world = w
        day = 7
        before_sales_history = None

    with pytest.raises(ValueError, match="history"):
        snapshot.daily_from_view(G(), pd.DataFrame({"option_id": [], "start": []}))


def test_decision_date_must_be_a_monday(r5):
    import dataclasses

    g = r5["capture"].view
    # the next day's view: the engine's own view with its day field (the generator's
    # name for `day`) moved on by one
    raw_day = engine._VIEW_TR["day"]
    g2 = engine.View(dataclasses.replace(g.raw, **{raw_day: g.day + 1}), g.world)
    assert g2.day == g.day + 1
    with pytest.raises(ValueError, match="Monday"):
        snapshot.daily_from_view(g2, r5["pool"])
