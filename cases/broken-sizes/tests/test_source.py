"""`source`: the decision input (cells, sales, in-stock days, store eligibility, options) and the decision-moment cut.

The toy tests use `conftest`'s AW24 fixture of 8 stores (4 not `eligible`); the tests marked `data` need the
published English v4.

Ported from the Turkish `tests/test_kaynak.py`.
"""

import ast
import re
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from conftest import DECISION, EXIT, MARKDOWN, OPEN_ORDER_TOTAL, product_id

from broken_sizes import constants, source

SOURCE_FILE = Path(source.__file__)


def _cell(g, store, order, column="stock"):
    s = g.cells[(g.cells.store_id == store) & (g.cells.product_id == product_id("AW24-a", order))]
    assert len(s) == 1, (store, order)
    return s.iloc[0][column]


# ------------------------------------------------------------------ season and dates


def test_other_season_rejected(con):
    with pytest.raises(ValueError, match="AW25"):
        source.decision_input(con, "AW25")


def test_decision_dates_from_constants(con):
    g = source.decision_input(con, "AW24")
    assert (g.season, g.decision, g.markdown, g.exit) == (
        "AW24", date(2024, 12, 9), date(2025, 1, 2), date(2025, 2, 24))
    assert source.season_dates(con, "AW24") == (date(2025, 1, 2), date(2025, 2, 24))
    assert constants.DECISION["AW24"] == DECISION.date() and constants.DECISION["SS25"] == date(2025, 6, 2)
    assert MARKDOWN.date() == g.markdown and EXIT.date() == g.exit


def test_unpublished_season_dates_error(con):
    with pytest.raises(ValueError):
        source.season_dates(con, "AW25")


# ------------------------------------------------------------------ cells


def test_cell_scope_physical_collection_not_one_size(con):
    g = source.decision_input(con, "AW24")
    assert list(g.cells.columns) == ["store_id", "product_id", "option_id", "size_order", "stock", "dc_stock",
                                     "open_orders", "list_price", "cost_price"]
    assert set(g.cells.option_id) == {"AW24-a"}                       # One Size, Outlet line, SS25 left out
    assert set(g.cells.store_id) == {"S1", "S2", "S4", "S5", "S6", "S7", "S8"}   # Outlet and Online left out
    assert len(g.cells) == 7 * 5                                      # a missing row is a cell too
    assert sorted(g.cells.size_order.unique()) == [1, 2, 3, 4, 5]
    assert (g.cells.list_price == 500.0).all() and (g.cells.cost_price == 200.0).all()


def test_cell_decision_day_snapshot_missing_row_zero(con):
    g = source.decision_input(con, "AW24")
    assert [_cell(g, "S1", i) for i in range(1, 6)] == [1, 0, 2, 1, 1]       # 2024-12-16 (9) not visible
    assert [_cell(g, "S2", i) for i in range(1, 6)] == [1, 2, 2, 1, 1]
    assert [_cell(g, "S5", i) for i in range(1, 6)] == [3, 0, 0, 0, 0]
    assert [_cell(g, "S7", i) for i in range(1, 6)] == [0] * 5               # no stock row -> 0
    assert g.cells.stock.dtype.kind == "i"


def test_cell_dc_stock_decision_day(con):
    g = source.decision_input(con, "AW24")
    assert [_cell(g, "S2", i, "dc_stock") for i in range(1, 6)] == [0, 6, 0, 0, 0]


def test_open_order_definition(con):
    """A: open and planned before the markdown (10). B: planned after the markdown (does not count). C: delivered
    before the decision (does not count). D: ordered after the decision (does not count). E: delivered on the
    decision day (7, `>= decision`). F: delivered after the decision, planned before the markdown (3). G: the
    other season (not in the cells)."""
    g = source.decision_input(con, "AW24")
    assert [_cell(g, "S1", i, "open_orders") for i in range(1, 6)] == [0, OPEN_ORDER_TOTAL, 0, 0, 0]
    assert OPEN_ORDER_TOTAL == 10 + 7 + 3


def test_open_order_on_markdown_day_does_not_count(con):
    """Planned delivery exactly on the markdown day: `planned_delivery < markdown` does not hold."""
    con.execute("update purchase_order set planned_delivery = '2025-01-02' where order_id = 'A'")
    g = source.decision_input(con, "AW24")
    assert _cell(g, "S1", 2, "open_orders") == 10        # E (7) + F (3)


def test_hidden_table_not_read(con):
    """`hidden_*` tables (if present) do not change the result; the source does not even name them."""
    before = source.decision_input(con, "AW24")
    con.execute("create table hidden_demand as select 1 as x")
    con.execute("create table hidden_lost_sales as select 'AW24-a-1' as product_id, 99 as units")
    after = source.decision_input(con, "AW24")
    pd.testing.assert_frame_equal(before.cells, after.cells)
    pd.testing.assert_frame_equal(before.sales, after.sales)
    tree = ast.parse(SOURCE_FILE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):               # every string constant (SQL included), docstrings excepted
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node):
            node.body = node.body[1:]
    texts = [d.value for d in ast.walk(tree) if isinstance(d, ast.Constant) and isinstance(d.value, str)]
    assert not [t for t in texts if re.search(r"hidden_|gizli_", t)]


# ------------------------------------------------------------------ stores


def test_store_eligibility(con):
    g = source.decision_input(con, "AW24")
    assert list(g.stores.columns) == ["store_id", "name", "city", "region", "type", "eligible"]
    assert set(g.stores.type) == {"Mall", "High Street"}
    eligible = dict(zip(g.stores.store_id, g.stores.eligible, strict=True))
    assert eligible == {"S1": True, "S2": True,
                        "S4": False,    # closed on the decision day (closing_date passed)
                        "S5": False,    # closure decided before the decision day (the event is in the future)
                        "S6": True,     # closure decided after the decision: not known at the decision moment
                        "S7": False,    # being refurbished
                        "S8": False}    # opens after the decision day


def test_store_eligible_when_refurbishment_ends(con):
    con.execute("update store_event set event_end_date = '2024-12-09' where store_id = 'S7'")
    g = source.decision_input(con, "AW24")
    assert g.stores.set_index("store_id").eligible["S7"]     # the refurbishment is over on its end day


# ------------------------------------------------------------------ sales, in-stock days, options


def test_no_row_after_the_decision(con):
    g = source.decision_input(con, "AW24")
    assert g.sales.date.max() < pd.Timestamp(g.decision)
    assert g.in_stock.date.max() == pd.Timestamp(g.decision)
    assert g.in_stock.date.min() == pd.Timestamp("2024-11-25")


def test_sales_duplicate_dropped_return_kept(con):
    g = source.decision_input(con, "AW24")
    assert list(g.sales.columns) == ["store_id", "product_id", "date", "units", "revenue"]
    s = g.sales.sort_values("date")
    assert list(zip(s.store_id, s.date.dt.strftime("%Y-%m-%d"), s.units, s.revenue, strict=True)) == [
        ("S1", "2024-12-07", 2, 800.0), ("S1", "2024-12-08", -1, -400.0)]    # S3 (Outlet) left out


def test_in_stock_cell_keys(con):
    g = source.decision_input(con, "AW24")
    assert list(g.in_stock.columns) == ["store_id", "product_id", "date", "in_stock_days"]
    assert set(g.in_stock.store_id) <= {"S1", "S2", "S4", "S5", "S6", "S7", "S8"}
    assert set(g.in_stock.product_id) <= set(g.cells.product_id)
    assert len(g.in_stock) == 3 * (5 + 5 + 1)       # 3 Mondays: S1 (5) + S2 (5) + S5 (1)


def test_options(con):
    g = source.decision_input(con, "AW24")
    assert list(g.options.columns) == ["option_id", "subcategory", "category", "wave",
                                       "launch_date", "list_price", "cost_price"]
    assert list(g.options.option_id) == ["AW24-a"]
    assert g.options.launch_date.iloc[0] == pd.Timestamp("2024-08-19")


def test_calendar_and_promotions_not_cut(con):
    """Plan information (R33): `calendar` and `promotions` carry the days after the decision too; `promotions` is
    every row (not only Black Friday), with the scope columns."""
    g = source.decision_input(con, "AW24")
    assert list(g.calendar.columns) == ["date", "is_holiday"] and g.calendar.date.max() > pd.Timestamp(g.decision)
    assert g.calendar[g.calendar.is_holiday].date.dt.strftime("%Y-%m-%d").tolist() == ["2024-11-29", "2025-01-01"]
    assert list(g.promotions.columns) == ["promotion_id", "type", "start_date", "end_date", "scope_category",
                                          "scope_line", "scope_region", "discount_rate"]
    assert g.promotions.promotion_id.tolist() == ["BF2024", "CAT2025_07"]          # not cut after the decision
    assert (g.promotions.scope_region.tolist() == ["", "Mediterranean,Aegean"]
            and g.promotions.discount_rate.tolist() == [0.3, 0.4])


@pytest.mark.parametrize("table", ["calendar", "promotion"])
def test_missing_plan_table_clear_error(con, table):
    con.execute(f"drop table {table}")
    with pytest.raises(ValueError, match=table):
        source.decision_input(con, "AW24")


def test_input_immutable(con):
    g = source.decision_input(con, "AW24")
    with pytest.raises(AttributeError):
        g.decision = date(2024, 12, 16)


# ------------------------------------------------------------------ connection and the decision-module lock


def test_connect_read_only(tmp_path):
    path = tmp_path / "x.duckdb"
    c = duckdb.connect(str(path))
    c.execute("create table t as select 1 as x")
    c.close()
    ro = source.connect(path)
    assert ro.execute("select x from t").fetchone() == (1,)
    with pytest.raises(duckdb.Error):
        ro.execute("insert into t values (2)")
    ro.close()


def test_connect_missing_file_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        source.connect(tmp_path / "missing.duckdb")


@pytest.mark.parametrize("module", ["source", "constants"])
def test_decision_module_no_forbidden_import(module):
    path = SOURCE_FILE.with_name(f"{module}.py")
    names = []
    for d in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(d, ast.Import):
            names += [a.name for a in d.names]
        elif isinstance(d, ast.ImportFrom):
            names.append(d.module or "")
            names += [f"{d.module}.{a.name}" for a in d.names]
    forbidden = ("perakende_veri", "initial_allocation.engine", "broken_sizes.referee", "broken_sizes.simulation",
                 "broken_sizes.metrics", "broken_sizes.game")
    assert not [a for a in names if a.startswith(forbidden)]


# ------------------------------------------------------------------ real data


@pytest.mark.data
def test_exploration_counts_aw24(data_con):
    g = source.decision_input(data_con, "AW24")
    stocked = g.cells.groupby(["store_id", "option_id"]).stock.sum()
    assert int((stocked > 0).sum()) == 4051
    assert g.cells[g.cells.stock > 0].option_id.nunique() == 181


@pytest.mark.data
def test_exploration_counts_ss25(data_con):
    g = source.decision_input(data_con, "SS25")
    stocked = g.cells.groupby(["store_id", "option_id"]).stock.sum()
    assert int((stocked > 0).sum()) == 4258
    assert g.cells[g.cells.stock > 0].option_id.nunique() == 193


@pytest.mark.data
@pytest.mark.parametrize("season", constants.TEST_SEASONS)
def test_no_row_after_the_decision_data(data_con, season):
    g = source.decision_input(data_con, season)
    assert g.sales.date.max() < pd.Timestamp(g.decision)
    assert g.in_stock.date.max() == pd.Timestamp(g.decision)
    assert g.stores.eligible.any() and g.cells.open_orders.ge(0).all()
    assert set(g.stores.type) == set(constants.PHYSICAL_TYPES)
    assert g.markdown > g.decision and g.exit > g.markdown


@pytest.mark.data
def test_dc_stock_and_open_orders_filled_aw24(data_con):
    sku = source.decision_input(data_con, "AW24").cells.drop_duplicates("product_id")   # SKU level: repeated per store
    assert int(sku.open_orders.sum()) > 0 and int(sku.dc_stock.sum()) > 0
