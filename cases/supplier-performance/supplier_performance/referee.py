"""The referee: the generator's hidden supplier profile. Only the measures and the oracle arms read it; the scorecard and selection
modules do not import it."""

import numpy as np

from supplier_performance import constants as c
from supplier_performance import engine
from supplier_performance.scorecard import specialist


def truth(w, opt) -> dict:
    """What the oracle arms know: the multiplier [n, S], the defect rate [n, S], the expected days past launch [S]."""
    g, sup = w.hidden_suppliers, w.suppliers
    u = specialist(sup, opt["subcategory"])
    S = len(sup)
    chance = np.tile((np.arange(4000) + 0.5) / 4000, (S, 1))
    overrun = np.maximum(engine.deviation(g, np.arange(S), chance) - c.DELIVERY_LEAD, 0).mean(axis=1)
    return {"multiplier": g["cost_multiplier"].to_numpy()[None, :] * np.where(u, engine.SPECIALIST_COST_MULTIPLIER, 1.0),
            "defect": g["defect_rate"].to_numpy()[None, :] * np.where(u, engine.SPECIALIST_DEFECT_MULTIPLIER, 1.0), "overrun": overrun}
