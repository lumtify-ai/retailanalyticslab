"""Goods from a store do not arrive before the opening; a closure not yet announced does not show as zero in the plan."""

import numpy as np
import pytest

from opening_closing import constants as c
from opening_closing import delivery, engine, forecast, metrics, opening
from opening_closing import simulation as sim


class TakeFromNearby:
    """To the new store, one unit of each seasonal SKU the stores within 150 km hold that morning."""

    def parameters(self):
        return {}

    def __call__(self, view, m):
        w = view.world
        near = forecast.candidate_stores(view) & (w.distance_km[m] <= 150)
        near[m] = False
        in_target = np.isin(w.cell_sku, w.cell_sku[(w.cell_store == m) & ~w.cell_outlet_transfer])
        cells = np.flatnonzero(near[w.cell_store] & (view.store_stock > 0) & in_target & ~w.cell_outlet_transfer)
        return engine.Transfers(w.cell_store[cells], np.full(cells.size, m), w.cell_sku[cells], np.ones(cells.size, dtype=np.int64))


def _two_days(w):
    """An opening two days by road from the DC with an open store within 150 km."""
    for e in c.EVENTS.values():
        if e.kind == c.OPENING and e.store in set(w.stores["store_id"]):
            m = sim.store_index(w, e.store)
            if engine.road_days_from_dc(w)[m] == 2 and ((w.distance_km[m] <= 150).sum() > 1):
                return e, m
    pytest.skip("no such opening in the small world")


def test_goods_from_a_nearby_store_arrive_on_the_opening_day(w, base, root):
    e, m = _two_days(w)
    a = forecast.opening_day(w, m)
    raw = sim.arm(base, e, "raw", {"opening": TakeFromNearby()}, root / "en")
    assert delivery.returned_early(w, m, raw.tables["shipments"]) > 0
    with pytest.raises(RuntimeError, match="before the opening"):
        metrics.conservation(base, raw, w, e)
    k = sim.arm(base, e, "delivery", {"opening": delivery.Delivery(TakeFromNearby())}, root / "en")
    metrics.conservation(base, k, w, e)
    s = k.tables["shipments"]
    s = s[(s["kind"].astype(str) == "opening_transfer") & (s["destination"] == m) & (s["source"] >= 0)]
    assert len(s) and (s["arrival_day"] == a).all()


def test_an_unannounced_closure_shows_as_open_in_the_plan(w):
    e = next(e for e in c.EVENTS.values() if e.kind == c.CLOSURE and e.store in set(w.stores["store_id"]))
    m = sim.store_index(w, e.store)
    closing, decision = forecast.closing_day(w, m), sim.decision_day(w, e)

    class View:
        world = w
        day = decision - 30
    cells = w.cell_store == m
    assert forecast.plan_range(w, closing, closing + 28)[cells].sum() == 0
    p = delivery.open_plan(View)(w, closing, closing + 28)
    before = forecast.plan_range(w, closing - 28, closing)[cells].sum()
    assert 0.3 * before < p[cells].sum() < 3 * before
    others = np.flatnonzero(~np.isin(w.cell_store, [x[0] for x in delivery.unannounced(w, View.day)]))
    np.testing.assert_array_equal(p[others], forecast.plan_range(w, closing, closing + 28)[others])
    View.day = decision
    assert m not in [x[0] for x in delivery.unannounced(w, decision)]
    assert engine.day_index(w.calendar["date"].iloc[0]) == 0


def test_the_wait_is_for_the_opening_transfer_only(w):
    original = engine.journey_rule()
    delivery.arrive_at_opening(w, 0, 2)
    with pytest.raises(RuntimeError, match="did not meet"):
        engine.journey_rule()(np.array([-1.0]), depo=False)
    assert engine.journey_rule() is original
    assert opening.Rule().parameters() == delivery.Delivery(opening.Rule()).parameters()["inner"]
