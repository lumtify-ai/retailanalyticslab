"""Lock: the game's runs are tied to reality and the difference between arms comes from
decisions only.

Marked `data`: path 0's preparation and runs (`game.preparation(0)`; from the cache,
otherwise ~25 min + ~4 min per run; the results stay in `output/runs/`).

* The preparation run is the very run that produces the published v4 (the same key;
  its equality with the published data is
  `test_engine.py::test_current_arm_equals_the_published_tables`).
* The wrappers do not break the engine: the `current` arm (it wraps Lumoda's RPT) +
  allocation rule a (it wraps Lumoda's replenishment) = the preparation run.
* Without an RPT the allocation rule has no effect (every rule on SMALL in
  `test_allocation.py`; here on FULL the most complex one, d).
* No noise between arms: no_rpt run twice with the same seed is identical; before the
  game season's first launch every arm is the same.
"""

import numpy as np
import pandas as pd
import pytest

from repeat_order import engine, game

LARGE = ("sales", "shipment", "dc_stock", "stock", "purchase_order", "price")


@pytest.fixture(scope="module")
def path0():
    if not engine.DATA_PATH.exists():
        pytest.skip("no v4 data")
    return game.preparation(0)


def _same(a, b, tables=LARGE, truth=True):
    for name in tables:
        pd.testing.assert_frame_equal(a.table(name), b.table(name), obj=name)
    if truth:
        pd.testing.assert_frame_equal(a.table(engine.TRUTH), b.table(engine.TRUTH), obj=engine.TRUTH)


@pytest.mark.data
def test_preparation_run_is_the_published_world(path0):
    k = engine.run(name="lumoda", parameters={}, lazy=True)
    assert path0.run.meta["key"] == k.meta["key"]
    assert path0.demand_seed is None and path0.run.meta["demand_seed"] is None


@pytest.mark.data
def test_wrappers_do_not_break_the_engine(path0):
    """The current arm + rule a (two wrappers, each with its own cache key) = Lumoda's
    default run: every table and the hidden truth identical."""
    k = game.run_arm(path0, "current", "a")
    assert k.meta["key"] != path0.run.meta["key"]
    _same(k, path0.run, tables=sorted(k.meta["tables"]))
    assert len(k.logs["rpt"]) > 50          # Banu's RPTs to the game options


@pytest.mark.data
@pytest.mark.parametrize("rule", ["d"])
def test_rule_has_no_effect_on_the_no_rpt_arm(path0, rule):
    """The rules touch only a game option that received an RPT: no difference on
    no_rpt."""
    _same(game.run_arm(path0, "no_rpt", rule), game.run_arm(path0, "no_rpt", "a"))


@pytest.mark.data
def test_same_seed_same_run(path0):
    """no_rpt twice with the same seed (the second run without the cache) is
    identical."""
    a = game.run_arm(path0, "no_rpt", "a")
    b = engine.run(rpt=game.arm_policy(path0, "no_rpt"),
                   replenishment=game.allocation_policy(path0, "a"), name="second", parameters={},
                   cache=None)
    for name in LARGE:
        pd.testing.assert_frame_equal(a.table(name), b.table(name), obj=name)
    pd.testing.assert_frame_equal(a.table(engine.TRUTH), b.table(engine.TRUTH), obj=engine.TRUTH)


@pytest.mark.data
def test_arms_identical_before_the_game(path0):
    """Before the game's first launch (AW24) the recommend arm and no_rpt see exactly
    the same sales, stock and demand: the operations and customer randomness is
    independent of the policy."""
    opt = path0.learnt.options
    limit = pd.Timestamp(opt.loc[opt["season_code"] == game.GAME[0], "launch_date"].min())
    a = game.run_arm(path0, "no_rpt", "a")
    b = game.run_arm(path0, "recommend", "a")
    for name in ("sales", "stock", engine.TRUTH):
        x, y = a.table(name), b.table(name)
        x = x[pd.to_datetime(x["date"]) < limit].reset_index(drop=True)
        y = y[pd.to_datetime(y["date"]) < limit].reset_index(drop=True)
        assert len(x) > 1_000_000
        pd.testing.assert_frame_equal(x, y, obj=name)
    # ...and in the game it makes a difference (recommend gives RPTs)
    assert len(b.logs["rpt"]) > 0
    assert not np.array_equal(a.table("purchase_order")["units"].to_numpy(),
                              b.table("purchase_order")["units"].to_numpy())
