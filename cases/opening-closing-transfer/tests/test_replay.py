import numpy as np
import pandas as pd
import pytest

from opening_closing import constants as c
from opening_closing import engine
from opening_closing import simulation as sim
from opening_closing.opening import Rule
from opening_closing.replay import Replayer


def test_lumoda_replayed_is_lumoda_itself(w, base):
    raw = engine.simulate(w, {}, sim.data_end(), None)
    for name, d in engine.thin(raw).items():
        pd.testing.assert_frame_equal(d.astype({a: object for a in d if a == "kind"}),
                                      base.tables[name].astype({a: object for a in d if a == "kind"}))


def test_the_lumoda_arm_is_the_base_runs_window(w, base, root):
    """An arm whose decision is Lumoda's is the base run cut to the window, row for row: neither the replay nor the short run changes
    anything."""
    event = c.EVENTS["S077"]
    k = sim.arm(base, event, "same", {"closure": engine.lumoda("closure")}, root / "en")
    b = base.run(event, w)
    assert k.before == b.before
    for name in sim.TABLES:
        np.testing.assert_array_equal(k.tables[name].drop(columns="kind", errors="ignore").to_numpy(),
                                      b.tables[name].drop(columns="kind", errors="ignore").to_numpy())


def test_the_cache_and_its_key(w, base, root):
    event = c.EVENTS["S037"]
    a = sim.arm(base, event, "rule", {"opening": Rule()}, root / "en")
    b = sim.arm(base, event, "rule", {"opening": Rule()}, root / "en")
    assert a.meta["key"] == b.meta["key"]
    pd.testing.assert_frame_equal(a.tables["sales"], b.tables["sales"])
    other = sim.arm(base, event, "rule", {"opening": Rule(route_threshold=1)}, root / "en")
    assert other.meta["key"] != a.meta["key"]


def test_a_day_with_no_record_raises():
    class View:
        day = 3
    with pytest.raises(KeyError):
        Replayer({})(View())
