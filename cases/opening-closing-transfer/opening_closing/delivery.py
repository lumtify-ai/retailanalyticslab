"""Two corrections for the opening decisions that take goods from stores (made after the review).

1. Goods do not arrive before the opening. The engine asks for the opening decision as many days ahead as the road from the DC
   takes (2 days for Antalya and Adana); goods from a store within 150 km arrive in 1 day, find the door closed and go back to the
   DC. Here the dispatch is held so that it arrives on the opening day: the goods leave the donor's shelf on the decision day and
   are delivered on the opening day.
2. The plan knows the stores' own closure and refurbishment calendar (the generator's design). A closure whose decision has not
   been announced yet shows as zero in the plan and makes the store's goods look like "surplus". Here the plan of those days is put
   back, from the store's previous 28 days and the option's course in the chain.

The module is not in `simulation.CODE`; its digest goes into the arm's parameters and from there into the run key.
"""

import hashlib
from functools import lru_cache
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from opening_closing import engine, forecast

DIGEST = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
HISTORY = 28


def unannounced(w, day: int) -> list[tuple[int, int, int]]:
    """[(store, first closed day, last + 1)]: the closures and refurbishments whose decision will be announced after `day`."""
    place = {store_id: i for i, store_id in enumerate(w.stores["store_id"])}
    result = []
    for r in w.store_events.itertuples():
        if r.event in ("closure", "refurbishment") and engine.day_index(r.decision_date) > day:
            end = engine.day_index(r.event_end_date) if r.event == "refurbishment" else w.n_days + 366
            result.append((place[r.store_id], engine.day_index(r.event_date), end))
    return result


def open_plan(view):
    """In the place of `forecast.plan_range`: the unannounced closed days as if the store were open."""
    original, events = forecast.plan_range, unannounced(view.world, int(view.day))

    @lru_cache(maxsize=None)          # one decision asks for the same range for every store
    def plan(w, start: int, end: int) -> np.ndarray:
        p = original(w, start, end)
        for m, b, s in events:
            i, k = max(start, b), min(end, s)
            if i >= k:
                continue
            cells = np.flatnonzero(w.cell_store == m)
            before = w.forward_plan_option(b - HISTORY, HISTORY)
            ratio = np.divide(w.forward_plan_option(i, k - i), before, out=np.zeros(len(before)), where=before > 0)
            p = p.copy()
            p[cells] += original(w, b - HISTORY, b)[cells] * ratio[w.cell_option[cells]]
        return p
    return plan


def arrive_at_opening(w, m: int, wait: int) -> None:
    """The engine's next store-to-store journey takes at least `wait` days; after that the engine is as it was."""
    engine.wait_until(w, m, wait)


class Delivery:
    """Applies `decision` (an opening policy that takes goods from stores) with the two corrections."""

    def __init__(self, decision):
        self.decision = decision

    def parameters(self) -> dict:
        return {"delivery": DIGEST, "decision": type(self.decision).__qualname__, "inner": self.decision.parameters()}

    def __call__(self, view, m: int):
        with mock.patch.object(forecast, "plan_range", open_plan(view)):
            t = self.decision(view, m)
        if (np.asarray(t.units)[np.asarray(t.source) >= 0] > 0).any():
            arrive_at_opening(view.world, m, forecast.opening_day(view.world, m) - int(view.day))
        return t


def returned_early(w, m: int, shipments: pd.DataFrame) -> int:
    """Units that reached the new store before it opened and went back to the DC: must be 0."""
    s = shipments
    return int(s["units"][(s["kind"].astype(str) == "reroute") & (s["source"] == m) & (s["day"] < forecast.opening_day(w, m))].sum())
