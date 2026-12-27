"""Catching the view of a decision moment: the engine runs with Lumoda's rules up to that day."""

from opening_closing import constants as c
from opening_closing import engine
from opening_closing import simulation as sim


class _Stop(Exception):
    pass


def view_at(w, store: str, day: int | None = None):
    """(view, store index) at the opening or closure decision of `store`; with `day`, at that Monday's replenishment."""
    m = sim.store_index(w, store)
    hook = c.EVENTS[store].kind if day is None else "replenishment"
    lumoda = engine.lumoda(hook)
    kept = []

    def catch(view, *mm):
        if (day is None and mm == (m,)) or view.day == day:
            kept.append(engine.frozen(view))
            raise _Stop
        return lumoda(view, *mm)

    try:
        engine.simulate(w, {hook: catch}, w.n_days, None)
    except _Stop:
        pass
    return kept[0], m
