from datetime import date, timedelta
from pathlib import Path

import duckdb
import pytest

from block_transfer.core import data
from block_transfer.core.parameters import Parameters

from conftest import DECISION

DECISION_DATE = date.fromisoformat(DECISION)
UNIVERSE = {"SA", "SB", "SC", "SD", "SE"}


def test_default_parameters():
    p = Parameters()
    assert p.rate_window_weeks == 8
    assert p.horizon_weeks == 8
    assert p.cooling_weeks == 2
    assert p.min_route_units == 6
    assert p.unit_cost_try == 25.0
    assert p.route_fixed_cost_try == 500.0
    assert p.large_cover == 999.0
    assert p.donor_cover_floor == 6.0
    assert p.receiver_cover_cap == 0.0
    assert p.min_rate == 1.0
    # added with v4
    assert p.peak_weeks == 52
    assert p.measure_weeks == 8
    assert p.mip_time_limit_s == 3600
    assert p.mip_node_limit == 10_000            # task 5 measurement (decision log, ruling)
    assert p.mip_gap_rel == 5e-3


# --- decision date (spec §3.1) ----------------------------------------------

def _with_calendar(last_snapshot: date, markdown: date = date(2025, 12, 1)):
    """Synthetic: Monday snapshots 2025-09-01 .. last_snapshot; AW25 until the start of
    2026, then SS26. The three waves share one markdown start."""
    c = duckdb.connect()
    c.execute("create table stock (date timestamp, store_id varchar, product_id varchar, units bigint)")
    c.execute("create table calendar (date timestamp, season_code varchar)")
    c.execute("""create table season (season_code varchar, wave bigint, launch_date timestamp,
                 markdown_start timestamp, exit_date timestamp)""")
    t = date(2025, 9, 1)
    while t <= last_snapshot:
        c.execute("insert into stock values (?, 'SA', 'U1', 1)", [t])
        t += timedelta(days=7)
    t = date(2025, 8, 1)
    while t <= date(2026, 3, 1):
        c.execute("insert into calendar values (?, ?)", [t, "AW25" if t < date(2026, 1, 1) else "SS26"])
        t += timedelta(days=1)
    for wave in (1, 2, 3):
        c.execute("insert into season values ('AW25', ?, '2025-08-18', ?, '2026-02-23')", [wave, markdown])
    c.execute("insert into season values ('SS26', 1, '2026-02-02', '2026-06-01', '2026-07-01')")
    return c


def test_decision_date_rule():
    # Last snapshot 2026-01-12: for the forward window (8 weeks) t <= 2025-11-17.
    # 11-24: window incomplete; 12-01 and after: markdown started (t < markdown strict);
    # the Mondays of 2026: SS26. The latest is 11-17.
    c = _with_calendar(date(2026, 1, 12))
    assert data.decision_date(c) == date(2025, 11, 17)


def test_decision_date_limited_by_markdown():
    # A 4-week window: fine up to 12-15, but the 12-01 markdown has started: 11-24.
    c = _with_calendar(date(2026, 1, 12))
    assert data.decision_date(c, measure_weeks=4) == date(2025, 11, 24)


def test_decision_date_steps_back_when_forward_window_incomplete():
    # Stock ends on 2025-12-29: t <= 2025-11-03.
    c = _with_calendar(date(2025, 12, 29))
    assert data.decision_date(c) == date(2025, 11, 3)


def test_no_decision_date_is_an_error():
    c = _with_calendar(date(2026, 1, 12))
    with pytest.raises(ValueError, match="AW25"):
        data.decision_date(c, measure_weeks=40)
    with pytest.raises(ValueError, match="XX99"):
        data.decision_date(c, season_code="XX99")


# --- universe -----------------------------------------------------------------

def test_universe_leaves_out_online_closed_unopened_refurbishing(con):
    stores = {r[0] for r in con.execute("select store_id from bt_store").fetchall()}
    assert stores == UNIVERSE
    # SE's refurbishment has ended: it stays. SF closed, SG not open, SH refurbishing, ONL online.
    assert {"ONL", "SF", "SG", "SH"}.isdisjoint(stores)
    types = dict(con.execute("select store_id, type from bt_store").fetchall())
    assert types["SC"] == "Outlet" and types["SA"] == "High Street"


def test_refurbishment_without_end_counts_as_ongoing(con):
    # A refurbishment with an empty end date is ongoing: the store must stay outside the
    # universe (the NULL comparison `day < NULL` returns nothing; without the guard SD
    # would stay in the universe).
    con.execute("insert into store_event values ('SD', 'refurbishment', '2025-11-01', '2025-12-01', NULL)")
    data.views(con, DECISION_DATE)
    stores = {r[0] for r in con.execute("select store_id from bt_store").fetchall()}
    assert stores == UNIVERSE - {"SD"}
    # an endless refurbishment that has not started yet (event date after the decision)
    # does not change the universe
    con.execute("insert into store_event values ('SA', 'refurbishment', '2025-12-30', '2026-02-02', NULL)")
    data.views(con, DECISION_DATE)
    assert "SA" in {r[0] for r in con.execute("select store_id from bt_store").fetchall()}


def test_rows_of_stores_outside_the_universe_not_in_views(con):
    for view in ("bt_stock", "bt_sales", "bt_shipment"):
        stores = {r[0] for r in con.execute(f"select distinct store_id from {view}").fetchall()}
        assert stores <= UNIVERSE, view
    # the raw table has them (the view really filters)
    raw = {r[0] for r in con.execute("select distinct store_id from sales").fetchall()}
    assert {"ONL", "SF", "SH"} <= raw


# --- dirty records ------------------------------------------------------------

def test_duplicate_sale_does_not_change_rate(con):
    raw = con.execute("select sum(units) from sales where store_id = 'SA' and product_id like 'OPT1-%'").fetchone()[0]
    clean = con.execute("select sum(units) from bt_sales where store_id = 'SA' and product_id like 'OPT1-%'").fetchone()[0]
    assert raw == 5          # the duplicate copy is in the raw table
    assert clean == 4        # it drops in the view
    assert clean / 8 == 0.5  # rate (8-week window)


def test_phantom_stock_not_in_view(con):
    assert con.execute("select count(*) from stock where store_id='SD' and product_id='OPT2-3'").fetchone()[0] == 1
    assert con.execute("select count(*) from bt_stock where store_id='SD' and product_id='OPT2-3'").fetchone()[0] == 0


def test_fixture_legitimate_decision_day_rows_stay_in_bt_stock(con):
    """The fixture's legitimate decision-day SKU rows must not be taken for phantom
    stock and dropped; otherwise every expected number would change silently."""
    expected = {tuple(r) for r in con.execute(
        "select store_id, product_id, units from stock where date = ? and store_id in "
        "('SA','SB','SC','SD','SE')", [DECISION]).fetchall()}
    left = {tuple(r) for r in con.execute(
        "select store_id, product_id, units from bt_stock where date = ?", [DECISION]).fetchall()}
    assert expected and expected == left
    # option totals: SA-OPT1 12, SB-OPT1 5, SD-OPT1 10, SA-OPT2 8, SB-OPT2 1, SE-OPT1 5, SA-OPT3 4
    total = {(m, o): t for m, o, t in con.execute(
        "select b.store_id, u.option_id, sum(b.units) from bt_stock b join product u using (product_id) "
        "where b.date = ? group by 1, 2", [DECISION]).fetchall()}
    assert total[("SA", "OPT1")] == 12 and total[("SB", "OPT1")] == 5
    assert total[("SD", "OPT1")] == 10 and total[("SA", "OPT2")] == 8
    assert total[("SB", "OPT2")] == 1 and total[("SE", "OPT1")] == 5
    assert total[("SA", "OPT3")] == 4


# --- shipments ------------------------------------------------------------------

def test_shipment_dated_on_arrival_and_by_destination(con):
    con.execute("insert into shipment values ('2025-12-15', '2025-12-17', 'DC', 'SB', 'OPT2-2', 7, 'replenishment')")
    con.execute("insert into shipment values ('2025-12-15', NULL, 'DC', 'SB', 'OPT2-3', 9, 'replenishment')")  # in transit
    data.views(con, DECISION_DATE)
    rows = con.execute(
        "select date, store_id, product_id, units, type from bt_shipment where product_id in ('OPT2-2','OPT2-3')"
    ).fetchall()
    assert [(r[1], r[2], r[3], r[4]) for r in rows] == [("SB", "OPT2-2", 7, "replenishment")]
    assert rows[0][0].date() == date(2025, 12, 17)      # date = arrival date
    assert con.execute("select count(*) from bt_shipment where date is null").fetchone()[0] == 0


# --- real data --------------------------------------------------------------------

@pytest.mark.data
def test_real_data_decision_date():
    con = data.connect()
    assert data.decision_date(con) == date(2025, 11, 3)


@pytest.mark.data
def test_real_data_universe_and_views():
    con = data.connect()
    decision = data.decision_date(con)
    data.views(con, decision)
    n, = con.execute("select count(*) from bt_store").fetchone()
    assert 70 <= n <= 84
    assert con.execute("select count(*) from bt_store where store_id = 'ONL'").fetchone()[0] == 0
    assert con.execute("select count(*) from bt_stock where store_id = 'ONL'").fetchone()[0] == 0
    # phantom and duplicates drop: the clean views are smaller than the raw tables
    assert con.execute("select count(*) from bt_sales").fetchone()[0] < con.execute("select count(*) from sales").fetchone()[0]
    assert con.execute("select count(*) from bt_stock").fetchone()[0] < con.execute("select count(*) from stock").fetchone()[0]


def test_missing_file_is_a_clear_error():
    with pytest.raises(FileNotFoundError, match="retail_lab_data.relabel"):
        data.connect(Path("no/such/file.duckdb"))
