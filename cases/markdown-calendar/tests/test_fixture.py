"""The fixtures themselves: the fake view carries the English `View`'s fields, the toy tables have the
English v4 schema.

Ported from the Turkish `tests/test_fikstur.py`; the Turkish fake view is the generator's `Gorunum`, the
English one a frozen `ToyView` with the engine's English view fields (`VIEW_FIELDS` + `open_orders`).
"""

import dataclasses

import duckdb
import numpy as np
import pytest
from conftest import DAY_ZERO, OpenWorld, ToyView, toy_options, view
from initial_allocation import engine

OPTION_COLUMNS = ["option_id", "season_code", "line", "launch_day", "markdown_day", "exit_day",
                  "seasonal", "category", "subcategory", "wave", "list_price"]


def _sample(day=10, **kw):
    C, S, O = 4, 3, 2
    sg = np.arange(30 * C, dtype=np.int16).reshape(30, C) % 3
    return view(day, stock=[5, 0, 2, 9], dc=[1, 2, 3], sales_history=sg,
                in_stock_history=sg > 0, price_rate=np.zeros((O, 3)), **kw)


def test_view_carries_the_real_fields():
    g = _sample(options="x")
    assert isinstance(g, ToyView)
    fields = {f.name for f in dataclasses.fields(g)}
    assert fields == set(engine.VIEW_FIELDS.values()) | {"world", "open_orders"}
    assert g.world.options == "x" and g.date == DAY_ZERO + np.timedelta64(10, "D")
    assert g.sales_history.shape == (30, 4) and g.store_stock.tolist() == [5, 0, 2, 9]
    assert g.before_sales_history is None and g.price_history is None


def test_view_does_not_see_today_and_later():
    g = _sample(day=10)
    assert g.sales_history[10:].sum() == 0 and not g.in_stock_history[10:].any()
    assert g.sales_history[:10].sum() > 0
    assert g.sales_28.tolist() == g.sales_history[:10].sum(axis=0).tolist()    # a history shorter than 28 days


def test_view_read_only():
    g = _sample()
    for name in ("store_stock", "dc_stock", "sales_history", "price_rate", "shipped_option"):
        with pytest.raises(ValueError):
            getattr(g, name)[...] = 1


def test_view_world_gives_no_hidden_field():
    g = _sample(options="x")
    for name in ("lam", "elasticity", "hidden_store", "initial_orders", "truth", "native"):
        with pytest.raises(AttributeError):
            getattr(g.world, name)
    assert isinstance(g.world, OpenWorld)


def test_view_invalid_input():
    sg = np.zeros((5, 4), dtype=np.int16)
    with pytest.raises(ValueError, match="day"):
        view(10, [0] * 4, [0], sg, sg > 0, np.zeros((1, 3)))
    with pytest.raises(ValueError, match="shape"):
        view(2, [0] * 3, [0], sg, sg > 0, np.zeros((1, 3)))


def test_toy_options_form(options):
    assert set(options.columns) == set(OPTION_COLUMNS)
    assert len(options) == 13 and options["seasonal"].sum() == 12
    assert (options["launch_day"] < options["exit_day"]).all()
    assert options.equals(toy_options())


def test_toy_connection(con):
    names = {t for (t,) in con.execute("show tables").fetchall()}
    assert {"sales", "stock", "price", "promotion", "season", "calendar", "store", "product"} <= names
    assert con.execute("select count(distinct store_id) from sales").fetchone()[0] == 7


def test_toy_promotion_covered_and_uncovered_store(con):
    covered, uncovered = (con.execute(
        "select count(*) from sales where date = '2025-01-13' and promotion_id is " + state
    ).fetchone()[0] for state in ("not null", "null"))
    assert covered > 0 and uncovered > 0
    marmara = {m for (m,) in con.execute(
        "select distinct store_id from sales where promotion_id is not null").fetchall()}
    assert marmara == {"S1", "S2", "ONL"}


def test_toy_early_sellout_and_never_selling_option(con):
    sold = dict(con.execute("select o.option_id, coalesce(sum(s.units), 0) from "
                            "(select distinct option_id from product where line = 'Collection') o "
                            "left join product u using (option_id) left join sales s using (product_id) "
                            "group by 1").fetchall())
    assert sold["SS25-c"] == 0 and sold["AW24-c"] == 0
    last = con.execute("select max(date) from sales s join product u using (product_id) "
                       "where u.option_id = 'AW24-b'").fetchone()[0]
    assert str(last)[:10] == "2024-09-23"           # launch 08-19 + 5 weeks; no sales afterwards
    assert isinstance(con, duckdb.DuckDBPyConnection)
