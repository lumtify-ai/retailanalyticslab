import dataclasses

import numpy as np
import pandas as pd
import pytest

from opening_closing import constants as c
from opening_closing import engine, metrics
from opening_closing import simulation as sim
from opening_closing.closure import Distribute, DistributeOpt, Replenishment
from opening_closing.opening import Opt, Reserve, Rule, SimilarDC


def test_transport_by_hand(w):
    """10 units from the DC, store 0 → store 1 in two rows the same day (one route), store 1 → the DC the next day."""
    cost = w.products["cost_price"].to_numpy(dtype=float)
    s = pd.DataFrame({"day": [5, 5, 5, 6], "source": [-1, 0, 0, 1], "destination": [1, 1, 1, -1],
                      "sku": [0, 1, 2, 3], "units": [10, 2, 3, 4]})
    r = metrics.transport(s, w, c.CostPackage(10.0, 500.0, 0.05))
    assert (r["units"], r["routes"]) == (19, 2)
    assert r["try"] == pytest.approx(190 + 1000 + 0.05 * (2 * cost[1] + 3 * cost[2] + 4 * cost[3]))


def test_net_by_hand(w, base):
    """One seasonal sale (200 TRY) and one continuity sale (150 TRY) added to the base run: net = 200 + (150 − cost)."""
    event = c.EVENTS["S037"]
    b = base.run(event, w)
    seasonal = w.options["seasonal"].to_numpy(dtype=bool)[w.cell_option]
    c1, c2 = int(np.flatnonzero(seasonal)[0]), int(np.flatnonzero(~seasonal)[0])
    extra = pd.DataFrame({"day": [b.start] * 2, "cell": [c1, c2], "units": [1, 1], "revenue": [200.0, 150.0]})
    k = dataclasses.replace(b, name="by hand", tables={**b.tables, "sales": pd.concat([b.tables["sales"], extra])})
    r = metrics.measure(base, k, w, event)
    cost = float(w.products["cost_price"].iloc[w.cell_sku[c2]])
    assert r["d_seasonal_revenue"] == pytest.approx(200) and r["d_continuity_profit"] == pytest.approx(150 - cost)
    assert r["net_medium"] == pytest.approx(350 - cost) and r["net_seasonal"] == pytest.approx(200)


def test_a_run_that_parts_before_the_decision_is_invalid(w, base):
    event = c.EVENTS["S037"]
    with pytest.raises(RuntimeError, match="before the decision"):
        metrics.conservation(base, dataclasses.replace(base.run(event, w), before="x"), w, event)


def _arms(w, store):
    event = c.EVENTS[store]
    m = sim.store_index(w, store)
    lumoda_closure = engine.lumoda("closure")
    if event.kind == c.OPENING:
        r = Reserve(m, sim.decision_day(w, event))
        return {"similar_dc": {"opening": SimilarDC()}, "reserve": {"opening": r, "replenishment": r.replenishment},
                "rule": {"opening": Rule(route_threshold=5)}, "opt": {"opening": Opt()}}
    return {"cut": {"replenishment": Replenishment("cut", m), "closure": lumoda_closure},
            "reduce_distribute": {"replenishment": Replenishment("reduce", m), "closure": Distribute(route_threshold=5)},
            "reduce_opt": {"replenishment": Replenishment("reduce", m), "closure": DistributeOpt()}}


@pytest.mark.parametrize("store", ["S037", "S006"])
def test_the_arms_pass_conservation(w, base, root, store):
    event = c.EVENTS[store]
    r = {name: metrics.measure(base, sim.arm(base, event, name, y, root / "en"), w, event) for name, y in _arms(w, store).items()}
    ref = sim.arm(base, event, "lumoda_itself", {"closure": engine.lumoda("closure")}, root / "en")
    holding = metrics.seasonal_holding(ref, w)
    assert {x["holding"] for x in r.values()} == {holding}                # the same goods
    assert len({x["demand_seasonal"] for x in r.values()}) == 1          # the same customers
    assert metrics.measure(base, ref, w, event)["net_medium"] == 0
