from datetime import date

import pandas as pd
import pytest

from block_transfer.core import metrics
from block_transfer.core.parameters import Parameters

DECISION = date(2025, 12, 29)


def cell(df, m, o):
    row = df[(df.store_id == m) & (df.option_id == o)]
    assert len(row) == 1, f"{len(row)} rows for ({m},{o})"
    return row.iloc[0]


def test_rate_is_the_mean_of_in_stock_weeks(con):
    df = metrics.rates(con, DECISION, 8)
    assert cell(df, "SA", "OPT1").rate == pytest.approx(0.5)
    # SC-OPT1: 4 of the 8 weeks in stock, 1 in each in-stock week → 1.0 (NOT 0.5)
    assert cell(df, "SC", "OPT1").rate == pytest.approx(1.0)


def test_rate_nets_returns(con):
    df = metrics.rates(con, DECISION, 8)
    assert cell(df, "SB", "OPT1").rate == pytest.approx(4.0)  # 12-08: +5 −1


def test_cell_without_any_in_stock_week_is_not_returned(con):
    df = metrics.rates(con, DECISION, 8)
    assert df[(df.store_id == "SC") & (df.option_id == "OPT2")].rate.iloc[0] == pytest.approx(2.0)
    assert len(df[(df.store_id == "SD") & (df.option_id == "OPT2")]) == 0


def test_stock_snapshot_on_decision_day(con):
    df = metrics.stock_snapshot(con, DECISION)
    assert cell(df, "SA", "OPT1").units == 12
    assert cell(df, "SB", "OPT2").units == 1
    assert len(df[(df.store_id == "SC") & (df.option_id == "OPT1")]) == 0  # 0 stock is not returned


def test_broken_looks_at_size_order_not_label(con):
    df = metrics.broken(con, DECISION)
    pairs = set(zip(df.store_id, df.option_id))
    assert pairs == {("SB", "OPT1"), ("SB", "OPT2")}  # SA/SD full set, SC without stock


def test_cover_and_large_value_at_zero_rate(con):
    p = Parameters()
    df = metrics.covers(con, DECISION, p)
    assert cell(df, "SA", "OPT1").cover == pytest.approx(24.0)   # 12 / 0.5
    assert cell(df, "SA", "OPT2").cover == pytest.approx(p.large_cover)  # no sales at all


def test_sell_through_cumulative(con):
    df = metrics.sell_through(con, DECISION)
    assert cell(df, "SB", "OPT1").sell_through == pytest.approx(0.8)   # 32/40
    assert cell(df, "SA", "OPT2").sell_through == pytest.approx(0.0)   # 0/8
    assert cell(df, "SA", "OPT3").sell_through == pytest.approx(0.25)  # 2/8
    # a duplicate sale does not inflate the numerator: SA-OPT1 4 sold / 16 shipped
    assert cell(df, "SA", "OPT1").sell_through == pytest.approx(0.25)


def test_sell_through_has_no_store_outside_the_universe(con):
    # SF closed, SG not open yet, SH refurbishing, ONL online: their shipments do not count
    df = metrics.sell_through(con, DECISION)
    assert set(df.store_id) == {"SA", "SB", "SC", "SD", "SE"}


def test_store_outside_the_universe_gives_no_metric(con):
    p = Parameters()
    for df in (metrics.rates(con, DECISION, 8), metrics.stock_snapshot(con, DECISION),
               metrics.broken(con, DECISION), metrics.covers(con, DECISION, p)):
        assert not set(df.store_id) & {"SF", "SG", "SH", "ONL"}


def test_phantom_stock_is_not_a_donor(con):
    # SD-OPT3-1: decision day only, 7 units, no arrival, no sale = phantom.
    # Unfiltered, it would be a donor with cover 999.
    con.execute("insert into stock values ('2025-12-29', 'SD', 'OPT3-1', 7)")
    p = Parameters()
    stock = metrics.stock_snapshot(con, DECISION)
    assert set(stock[stock.store_id == "SD"].option_id) == {"OPT1"}
    cover = metrics.covers(con, DECISION, p)
    assert ("SD", "OPT3") not in set(zip(cover.store_id, cover.option_id))
    # the fixture's phantom (SD-OPT2-3, 12-15) gives no in-stock week in the rate window
    rate = metrics.rates(con, DECISION, 8)
    assert len(rate[(rate.store_id == "SD") & (rate.option_id == "OPT2")]) == 0


def test_one_size_option_is_never_broken(con):
    # OPT3 is single size (order 1): no core sizes, never broken
    df = metrics.broken(con, DECISION)
    assert "OPT3" not in set(df.option_id)


def test_rows_after_the_decision_do_not_change_metrics(con, con_later):
    p = Parameters()
    # the decision day's sales do not count either (ruling R6: the snapshot is before that day's sales)
    con_later.execute("insert into sales values (?, 'SA', 'OPT1-3', 9)", [DECISION])
    for f in (lambda c: metrics.rates(c, DECISION, 8),
              lambda c: metrics.sell_through(c, DECISION),
              lambda c: metrics.stock_snapshot(c, DECISION),
              lambda c: metrics.broken(c, DECISION),
              lambda c: metrics.covers(c, DECISION, p)):
        pd.testing.assert_frame_equal(
            f(con).sort_values(["store_id", "option_id"]).reset_index(drop=True),
            f(con_later).sort_values(["store_id", "option_id"]).reset_index(drop=True),
        )
