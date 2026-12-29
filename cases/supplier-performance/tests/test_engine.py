"""Shared luck, a fixed ticket (the SMALL world; the chain does not run)."""

import numpy as np
import pytest

from supplier_performance import engine


@pytest.fixture(scope="module")
def lum():
    return engine.world(None, 1, "small")


def _initial(w):
    return {x["option"]: (x["actual_day"], x["units"].tolist(), np.asarray(x["defective"]).tolist()) for x in w.initial_orders}


def test_one_option_does_not_move_the_others(lum):
    k = np.flatnonzero(engine.decision_options(lum))
    a = lum.supplier_index.copy()
    o = k[0]
    a[o] = (a[o] + 7) % 18
    w = engine.world(a, 1, "small")
    x, y = _initial(lum), _initial(w)
    # Those that share capacity in the same season may change in units; the delivery day never changes.
    assert all(x[i][0] == y[i][0] for i in x if i != o)
    h = np.arange(len(a)) != o
    assert (w.rpt_deviation[h] == lum.rpt_deviation[h]).all() and (w.continuous_deviation == lum.continuous_deviation).all()
    assert (w.options["list_price"] == lum.options["list_price"]).all()
    assert w.options["cost_price"][o] != lum.options["cost_price"][o]


def test_outside_the_decision_cannot_change(lum):
    a = lum.supplier_index.copy()
    o = np.flatnonzero(~engine.decision_options(lum))[0]
    a[o] = (a[o] + 1) % 18
    with pytest.raises(ValueError):
        engine.world(a, 0, "small")


def test_the_deviation_has_the_generators_distribution(lum):
    r, n = np.random.default_rng(5), 40_000
    for t in (0, 3, 10, 14, 16):
        a = engine.deviation(lum.hidden_suppliers, np.array([t]), r.random((1, n)))[0]
        b = engine.generator_deviation(r, lum, np.array([t]), n)[0]
        g = np.arange(-3, 22)
        assert np.abs((a[:, None] == g).mean(0) - (b[:, None] == g).mean(0)).max() < 0.012


def test_paths_differ_arms_do_not(lum):
    y = _initial(engine.world(None, 2, "small"))
    k = np.flatnonzero(engine.decision_options(lum))
    assert any(y[o][0] != _initial(lum)[o][0] for o in k)


def test_the_world_speaks_english(lum):
    assert set(lum.hidden_suppliers["origin"]) == {"Domestic", "Nearshore", "Far East"}
    assert list(lum.hidden_suppliers["supplier_id"]) == list(lum.suppliers["supplier_id"]) and lum.suppliers["supplier_id"][0] == "SUP01"
    assert set(lum.initial_orders[0]) == set(engine.ORDER_FIELDS.values()) and lum.initial_orders[0]["kind"] == "initial"
