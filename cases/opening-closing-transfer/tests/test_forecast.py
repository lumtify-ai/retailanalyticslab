import numpy as np
import pytest

from helpers import view_at
from opening_closing import engine, forecast


@pytest.fixture(scope="module")
def moment(w):
    return view_at(w, "S037")


def _full_option(view, m):
    """The cells of an option with at least two sizes and a known rate of sale (store `m`)."""
    w = view.world
    cells = np.flatnonzero((w.cell_store == m) & ~w.cell_outlet_transfer)
    v, known = forecast.rate(view, cells)
    o = next(o for o in np.flatnonzero(known & (v > 0)) if (w.cell_option[cells] == o).sum() >= 2)
    return cells, o, cells[w.cell_option[cells] == o]


def test_the_rate_does_not_count_days_without_stock(moment):
    """Every size 14 days on the shelf and 14 days off it; 14 units sold → 1 a day (not 0.5). The same with half the sizes missing."""
    view, m = moment
    cells, o, own = _full_option(view, forecast.similar(view, m))
    in_stock, sales = view.in_stock_history.copy(), view.sales_28.copy()
    in_stock[view.day - 28:view.day, own] = False
    in_stock[view.day - 14:view.day, own] = True
    sales[own] = 0
    sales[own[0]] = 14
    v, known = forecast.rate(engine.changed(view, in_stock_history=in_stock, sales_28=sales), cells)
    assert known[o] and v[o] == pytest.approx(1.0)
    in_stock[view.day - 28:view.day, own] = False
    v, known = forecast.rate(engine.changed(view, in_stock_history=in_stock, sales_28=sales), cells)
    assert not known[o] and v[o] == 0


def test_ahead_is_the_rate_times_the_growth_of_the_plan(moment):
    view, m = moment
    w = view.world
    b = forecast.similar(view, m)
    cells, o, own = _full_option(view, b)
    v, _ = forecast.rate(view, cells)
    coming = w.forward_plan(view.day, 56)[own].sum()
    past = w.forward_plan(view.day - 28, 28)[own].sum()
    t = forecast.ahead(view, cells, view.day, view.day + 56)[np.isin(cells, own)]
    assert t.sum() == pytest.approx(v[o] * 28 * coming / past)
    np.testing.assert_allclose(t / t.sum(), w.sku_size_share[w.cell_sku[own]], atol=1e-9)
    assert forecast.ahead(view, cells, view.day, view.day).sum() == 0


def test_the_similar_store_is_open_of_the_same_type_and_another_store(moment):
    view, m = moment
    b = forecast.similar(view, m)
    stores = view.world.stores
    assert b != m and stores["type"].iloc[b] == stores["type"].iloc[m] and view.store_open[b] and not view.closing_decided[b]


def test_the_need_is_for_the_new_stores_cells(moment):
    view, m = moment
    w = view.world
    cells = forecast.opening_cells(w, m)
    a = forecast.opening_day(w, m)
    t = forecast.need(view, m, cells, a, a + 28)
    assert (w.cell_store[cells] == m).all() and (t >= 0).all() and t.sum() > 0
    assert forecast.need(view, m, cells, a, a + 56).sum() > t.sum()
