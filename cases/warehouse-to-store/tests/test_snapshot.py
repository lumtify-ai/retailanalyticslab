"""`warehouse_to_store.snapshot`: the decision-time Simple forecast on the engine's `View`.

A Lumoda run with the history record in the SMALL world (~5 s up to the game start):
the views of the game's first Monday `t` and of two weeks later are captured. The
later one's history arrays carry `t`'s real future; when `t`'s view is extended with
them (and the future rows are corrupted besides) the forecast must not change.

The generator is called directly (`simule_et`); the English capture policy is injected
through the engine's wrapper (`engine._Hook`: it sees the English `View`). A view is
changed by replacing fields of the engine's own view (`View.raw`) and wrapping it again.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from retail_analytics.multipliers import Multipliers

from warehouse_to_store import engine, snapshot, source
from warehouse_to_store.constants import GAME_START

_RAW = {en: tr for tr, en in engine.VIEW_FIELDS.items()}


def _replace(view, **fields):
    """The view with English fields replaced (on the engine's view, wrapped again)."""
    return engine.View(dataclasses.replace(view.raw, **{_RAW[k]: v for k, v in fields.items()}), view.world)


class _Done(Exception):
    pass


class _Capture:
    needs_history = True

    def __init__(self, days, base):
        self.days, self.base, self.views = set(days), base, {}

    def __call__(self, view):
        if view.day in self.days:
            self.views[view.day] = view
            if len(self.views) == len(self.days):
                raise _Done
        return self.base(view)


@pytest.fixture(scope="module")
def run_():
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.politika import Politikalar

    w = engine.world("small")
    t0 = pd.Timestamp(w.calendar["date"].iloc[0])
    t = int((pd.Timestamp(GAME_START) - t0).days)
    c = _Capture((t, t + 14), engine.lumoda("replenishment"))
    with pytest.raises(_Done):
        simule_et(w.native, Politikalar(**{engine.HOOKS["replenishment"]: engine._Hook(c, w)}),
                  kayit_talep=False, gecmis_kaydi=True)
    return w, source.build_cell_map(w), c.views[t], c.views[t + 14]


def test_snapshot_does_not_see_the_future(run_):
    """When `t`'s view is extended with the real future (two weeks of sales, stock, price
    record, snapshots) and the future rows are corrupted, the forecast is exactly the
    same."""
    w, h, g, later = run_
    t = g.day
    o = snapshot.decision_time_forecast(g, Multipliers(), h)
    long = _replace(
        g, sales_history=later.sales_history, in_stock_history=later.in_stock_history,
        before_sales_history=later.before_sales_history, price_history=later.price_history,
        stock_snapshots=later.stock_snapshots)
    assert len(long.sales_history) == t + 14
    assert any(p[0] > t for p in long.stock_snapshots)
    assert np.array_equal(o, snapshot.decision_time_forecast(long, Multipliers(), h))

    corrupt = _replace(
        long, sales_history=np.concatenate([g.sales_history, np.full_like(later.sales_history[t:], 99)]),
        in_stock_history=np.concatenate([g.in_stock_history, ~later.in_stock_history[t:]]),
        before_sales_history=np.concatenate([g.before_sales_history,
                                             np.zeros_like(later.before_sales_history[t:])]))
    assert np.array_equal(o, snapshot.decision_time_forecast(corrupt, Multipliers(), h))


def test_forecast_gross_plus_loss(run_):
    """Forecast = the last 7 days' physical gross sales + Simple's loss (≥ 0, finite);
    online pairs 0; the loss is really added (there are out-of-stock cell-days at the
    game start)."""
    w, h, g, _ = run_
    t = g.day
    o = snapshot.decision_time_forecast(g, Multipliers(), h)
    S = np.asarray(g.sales_history)
    gross = np.bincount(h.pair, weights=np.where(h.cell_online, 0, S[t - 7:t].sum(0)), minlength=len(h.pair_store))
    assert o.shape == (len(h.pair_store),) and np.isfinite(o).all()
    assert (o[h.pair_online] == 0).all()
    assert (o >= gross - 1e-9).all() and o.sum() > gross.sum()


def test_loss_only_from_last_week_and_out_of_stock_days(run_):
    """The loss table is the `[t−28, t)` rows; an in-stock row's loss is 0; only
    `[t−7, t−1]` enters the forecast."""
    w, h, g, _ = run_
    builder = snapshot.DailyBuilder(w)
    t = g.day
    start = t - snapshot.WINDOW_DAYS
    S, F = np.asarray(g.sales_history), np.asarray(g.in_stock_history)
    active = ~h.cell_online & ((S[start:t] > 0).any(0) | F[start:t].any(0))
    daily = builder(g, np.unique(h.cell_option[active]), start)
    d = pd.Timestamp(g.date)
    assert daily["date"].min() >= d - pd.Timedelta(days=snapshot.WINDOW_DAYS)
    assert daily["date"].max() < d
    assert not h.cell_online[daily["cell"]].any()
    k = snapshot.decision_time_loss(daily, d, Multipliers())
    state = daily.set_index(["cell", "date"])["day_state"]
    in_stock = (state.reindex(pd.MultiIndex.from_frame(k[["cell", "date"]])) == "in_stock").to_numpy()
    assert (k["lost_sales"].to_numpy()[in_stock] == 0).all() and (k["lost_sales"] >= 0).all()
    last = k[k["date"] >= d - pd.Timedelta(days=7)]
    S7 = np.where(h.cell_online, 0, S[t - 7:t].sum(0))
    expected = np.bincount(h.pair, weights=S7, minlength=len(h.pair_store)) + np.bincount(
        h.pair[last["cell"]], weights=last["lost_sales"], minlength=len(h.pair_store))
    assert np.allclose(snapshot.decision_time_forecast(g, Multipliers(), h, builder=builder), expected)


def test_daily_rows_in_canonical_order(run_):
    """The rows come in (date, store, product) order with the id categories in canonical
    order: the Turkish edition's text order of its ids (the online store after the
    physical ones, colour codes and sizes ranked by their Turkish codes)."""
    w, h, g, _ = run_
    t = g.day
    start = t - snapshot.WINDOW_DAYS
    active = ~h.cell_online & (np.asarray(g.sales_history)[start:t] > 0).any(0)
    daily = snapshot.DailyBuilder(w)(g, np.unique(h.cell_option[active]), start)
    from retail_analytics import order

    for c, kind in (("store_id", "store_id"), ("product_id", "product_id"), ("option_id", "option_id")):
        cats = list(daily[c].cat.categories)
        assert cats == order.sort(kind, cats)
    key = list(zip(daily["date"], daily["store_id"].cat.codes, daily["product_id"].cat.codes))
    assert key == sorted(key)


def test_needs_the_history_record(run_):
    w, h, g, _ = run_
    with pytest.raises(ValueError, match="history=True"):
        snapshot.decision_time_forecast(_replace(g, before_sales_history=None), Multipliers(), h)
