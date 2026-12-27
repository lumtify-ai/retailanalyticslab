import numpy as np
import pytest

from helpers import view_at
from opening_closing import constants as c
from opening_closing import engine, forecast, opening
from opening_closing import simulation as sim


@pytest.fixture(scope="module")
def moment(w):
    return view_at(w, "S037")


def test_greedy():
    """Row 1 (30 + 40 = 70) starts; the need left is [30, 5]: row 2 gives 30 + 2 = 32, row 0 could give 30."""
    surplus = np.array([[60, 0], [30, 40], [55, 2]])
    need = np.array([60, 45])
    np.testing.assert_array_equal(opening.greedy(surplus, need, 50), [[0, 0], [30, 40], [0, 0]])
    np.testing.assert_array_equal(opening.greedy(surplus, need, 25), [[0, 0], [30, 40], [30, 2]])
    assert opening.greedy(surplus, need, 1000).sum() == 0


@pytest.mark.parametrize("policy", [opening.SimilarDC(), opening.Rule(route_threshold=5), opening.Opt()])
def test_the_sources_hold_enough_and_the_destination_is_the_new_store(moment, policy):
    view, m = moment
    w = view.world
    t = policy(view, m)
    assert len(t.units) and (t.destination == m).all() and (t.units > 0).all()
    for v in np.unique(t.source):
        k = t.source == v
        given = np.bincount(t.sku[k], weights=t.units[k], minlength=len(w.products))
        if v < 0:
            assert (given <= view.dc_stock).all()
        else:
            cells = np.flatnonzero((w.cell_store == v) & ~w.cell_outlet_transfer)
            stock = np.bincount(w.cell_sku[cells], weights=view.store_stock[cells], minlength=len(w.products))
            assert (given <= stock).all()
            assert w.options["seasonal"].to_numpy()[w.sku_option[t.sku[k]]].all()


def test_the_rule_protects_the_sending_store_and_does_not_exceed_the_need(moment):
    view, m = moment
    w = view.world
    t = opening.Rule(route_threshold=5)(view, m)
    cells = forecast.opening_cells(w, m)
    a = forecast.opening_day(w, m)
    arriving = np.bincount(t.sku, weights=t.units, minlength=len(w.products))[w.cell_sku[cells]]
    needed = np.rint(forecast.need(view, m, cells, a, a + c.HORIZON))
    s = opening.seasonal_cell(w, cells)
    assert (arriving[s] <= needed[s]).all()
    senders = np.unique(t.source[t.source >= 0])
    assert senders.size
    for v in senders:
        k = t.source == v
        assert t.units[k].sum() >= 5
        cv = np.flatnonzero((w.cell_store == v) & ~w.cell_outlet_transfer)
        left = view.store_stock[cv] - np.bincount(t.sku[k], weights=t.units[k], minlength=len(w.products))[w.cell_sku[cv]]
        gave = np.isin(w.cell_sku[cv], t.sku[k])
        assert (left[gave] + 1e-6 >= forecast.ahead(view, cv, view.day, view.day + c.HORIZON)[gave]).all()


def test_the_reserve_closes_the_dcs_share(w):
    m = sim.store_index(w, "S037")
    a = forecast.opening_day(w, m)
    decision = sim.decision_day(w, c.EVENTS["S037"])
    monday = a - 12
    monday -= (w.calendar["date"].iloc[monday]).dayofweek
    view, _ = view_at(w, "S037", day=int(monday))
    r = opening.Reserve(m, decision)
    share = r.share(view)
    assert share.sum() > 0 and (share <= view.dc_stock).all()
    request, lumoda = r.replenishment(view), engine.lumoda("replenishment")(view)
    assert (request <= lumoda).all() and (request < lumoda).any()
    total = np.bincount(w.cell_sku, weights=request, minlength=len(w.products))
    assert (total <= view.dc_stock - share).all()
    np.testing.assert_array_equal(opening.Reserve(m, view.day + 7).replenishment(view), lumoda)
