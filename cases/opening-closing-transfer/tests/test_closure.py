import numpy as np
import pytest

from helpers import view_at
from opening_closing import closure, engine, forecast
from opening_closing import constants as c
from opening_closing import simulation as sim


def _by_sku(w, t, mask):
    return np.bincount(t.sku[mask], weights=t.units[mask], minlength=len(w.products))


@pytest.fixture(scope="module", params=["S077", "S006", "S005"])
def moment(w, request):
    return view_at(w, request.param)


@pytest.mark.parametrize("policy", [closure.Distribute(route_threshold=5), closure.DistributeOpt()])
def test_every_unit_has_one_destination(moment, policy):
    view, m = moment
    w = view.world
    t = policy(view, m)
    cells = np.flatnonzero(w.cell_store == m)
    shelf = np.bincount(w.cell_sku[cells], weights=view.store_stock[cells], minlength=len(w.products))
    assert (t.source == m).all() and (t.destination != m).all()
    np.testing.assert_array_equal(_by_sku(w, t, np.ones(len(t.sku), bool)), shelf)
    continuity = ~w.options["seasonal"].to_numpy(dtype=bool)[w.sku_option[t.sku]]
    assert (t.destination[continuity] == -1).all()
    open_ = np.append(np.asarray(view.store_open) & ~np.asarray(view.closing_decided), True)
    assert open_[t.destination].all()


def test_the_rule_does_not_exceed_the_receivers_need_and_the_remnant_rule(moment):
    view, m = moment
    w = view.world
    t = closure.Distribute(route_threshold=5)(view, m)
    kind = w.stores["type"].to_numpy()
    days_left = w.options["exit_day"].to_numpy()[w.sku_option[t.sku]] - view.day
    for r in np.unique(t.destination[t.destination >= 0]):
        v = t.destination == r
        if kind[r] == "Outlet":
            assert (days_left[v] <= c.REMNANT_OUTLET_DAYS).all()
            continue
        assert t.units[v].sum() >= 5
        cells = np.flatnonzero((w.cell_store == r) & ~w.cell_outlet_transfer)
        after = (view.store_stock + view.in_transit)[cells] + _by_sku(w, t, v)[w.cell_sku[cells]]
        took = np.isin(w.cell_sku[cells], t.sku[v])
        assert (after[took] <= forecast.ahead(view, cells, view.day, view.day + c.HORIZON)[took] + 1e-6).all()


def test_the_replenishment_modes(w):
    event = c.EVENTS["S006"]
    m = sim.store_index(w, "S006")
    day = forecast.closing_day(w, m) - 14
    day -= w.calendar["date"].iloc[day].dayofweek
    view, _ = view_at(w, "S006", day=int(day))
    lumoda = engine.lumoda("replenishment")
    lum = lumoda(view)
    cut = closure.Replenishment("cut", m)(view)
    reduce = closure.Replenishment("reduce", m)(view)
    mine = w.cell_store == m
    assert lum[mine].sum() > 0 and cut[mine].sum() == 0
    assert (reduce[mine] <= lum[mine]).all() and reduce[mine].sum() < lum[mine].sum()
    np.testing.assert_array_equal(cut[~mine], lum[~mine])
    np.testing.assert_array_equal(reduce[~mine], lum[~mine])
    decision = sim.decision_day(w, event)
    before, _ = view_at(w, "S006", day=int(decision - 1 - w.calendar["date"].iloc[decision - 1].dayofweek))
    np.testing.assert_array_equal(closure.Replenishment("cut", m)(before), lumoda(before))
