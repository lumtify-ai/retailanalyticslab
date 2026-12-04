"""The arms (the v4 `rpt` hook) and the oracle: with SMALL engine runs.

Leak shield: the arms other than the oracle do not see future demand — not through an
import (policy does not import the oracle; the scan is transitive), not through an
argument (their constructors take no demand), not through the view (the View holds
nothing of today or later). The oracle is in its own module and is tested to see the
future (the shield's cross-check).

The SMALL runs call the generator directly (`simule_et`, `Politikalar`), with the
English arm injected through the engine's wrapper (`engine._Hook`: the arm sees the
English view). The generator's raw output speaks the generator's own names; the few raw
keys the tests read are named once below, as in `engine.py`.
"""

import inspect

import numpy as np
import pandas as pd
import pytest
from conftest import FixedModel, small_learnt
from perakende_veri.v4.motor import simule_et
from perakende_veri.v4.politika import Politikalar

from repeat_order import engine, oracle, policy

N_DAYS = 900   # SMALL: AW24 launches 777, 812, 847; decision weeks h = 2…6 → 791…889
GAME = ("AW24", "SS25")

# The generator's raw output (its own names): the order list and the frames the tests
# compare (sales, shipments, the hidden loss)
RAW_ORDERS = "siparis"
RAW_FRAMES = ("satis", "sevkiyat", "gizli_kayip")
_ORDER = {en: tr for tr, en in engine.ORDER_FIELDS.items()}          # English → the generator's field
_REPEAT = {en: tr for tr, en in engine.ORDER_KINDS.items()}["repeat"]


def _w():
    return engine.world("small")


def _game(w):
    opt = w.options
    return (opt["line"] == "Collection").to_numpy() & opt["season_code"].isin(GAME).to_numpy()


def _rpt(raw, mask=None):
    """The RPT orders of a raw run: sorted (option, order day, units)."""
    return sorted((int(s[_ORDER["option"]]), int(s[_ORDER["order_day"]]), int(np.sum(s[_ORDER["units"]])))
                  for s in raw[RAW_ORDERS]
                  if s[_ORDER["kind"]] == _REPEAT and (mask is None or mask[s[_ORDER["option"]]]))


def _run(rpt, n_days=N_DAYS):
    w = _w()
    return simule_et(w.native, Politikalar(**{engine.HOOKS["rpt"]: engine._Hook(rpt, w)}), gun_sayisi=n_days,
                     gecmis_kaydi=bool(getattr(rpt, "needs_history", False)))


@pytest.fixture(scope="module")
def lumoda():
    return simule_et(_w().native, gun_sayisi=N_DAYS)


@pytest.fixture(scope="module")
def learnt():
    return small_learnt(_w())


@pytest.fixture(scope="module")
def recommend(learnt):
    arm = policy.Recommend(engine.lumoda("rpt"), learnt)
    return _run(arm), arm


def test_arms():
    assert set(policy.ARMS) == {"no_rpt", "current", "frr", "recommend"}
    assert not hasattr(policy, "Oracle")
    assert issubclass(oracle.Oracle, policy.ArmRPT)


def test_current_arm_equals_lumoda(lumoda):
    """`current` = v4 `LumodaRPT`: exactly the default engine (the published world)."""
    arm = policy.Current(engine.lumoda("rpt"))
    raw = _run(arm)
    assert _rpt(raw) == _rpt(lumoda)
    for name in RAW_FRAMES:
        pd.testing.assert_frame_equal(raw[name], lumoda[name])
    k = arm.log_table()
    game = _game(_w())
    assert sorted(zip(k["option"], k["day"], k["units"])) == _rpt(lumoda, game)


def test_no_rpt_gives_no_rpt_in_the_game(lumoda):
    w = _w()
    game = _game(w)
    raw = _run(policy.NoRPT(engine.lumoda("rpt")))
    assert _rpt(raw, game) == [] and _rpt(lumoda, game)
    # in the seasons closed before the game, Lumoda's decisions as they are
    past = w.options["season_code"].isin(("SS24", "AW23")).to_numpy()
    assert _rpt(raw, past) == _rpt(lumoda, past) and _rpt(lumoda, past)


def test_at_most_one_rpt(recommend, learnt, lumoda):
    """Every arm gives at most one RPT per game option; the recommend arm only in the
    decision weeks (h = 2…6), consistent with its own log."""
    w = _w()
    game = _game(w)
    launch = w.options["launch_day"].to_numpy()
    raw_r, arm = recommend
    raw_f = _run(policy.FRR(engine.lumoda("rpt"), learnt))
    for raw in (raw_r, raw_f, lumoda):
        r = _rpt(raw, game)
        assert r and len({o for o, _, _ in r}) == len(r)
    r = _rpt(raw_r, game)
    h = [(d - launch[o]) / 7 for o, d, _ in r]
    assert set(h) <= {2, 3, 4, 5, 6}
    k = arm.log_table()
    assert sorted(zip(k["option"], k["day"], k["units"])) == r
    assert (k["p"] >= learnt.threshold).all() and (k["D"] >= k["x"]).all()


def test_recommend_without_probability_above_threshold_gives_no_rpt(learnt):
    o = policy.Learnt(**{**learnt.__dict__, "models": {s: FixedModel(0.0) for s in GAME}})
    raw = _run(policy.Recommend(engine.lumoda("rpt"), o), n_days=830)
    assert _rpt(raw, _game(_w())) == []


def test_parameters_reflect_the_learnt(learnt):
    """Every part learnt offline enters the arm's `parameters` (the run cache key)."""
    base = engine.lumoda("rpt")
    p0 = policy.Recommend(base, learnt).parameters()
    changed = {
        "models": {s: FixedModel(0.9) for s in GAME},
        "threshold": 0.6,
        "p_md": learnt.p_md * 0.9,
        "multipliers": dict(list(learnt.multipliers.items())[:-1]),
        "uncertainty": {**learnt.uncertainty, "AW24": learnt.uncertainty["SS25"].__class__(
            mu={2: 0.1}, sigma={2: 0.2}, n={2: 1}, seasons=())},
    }
    for name, value in changed.items():
        o = policy.Learnt(**{**learnt.__dict__, name: value})
        assert policy.Recommend(base, o).parameters() != p0, name
    assert policy.Recommend(base, learnt, model="logistic").parameters() != p0
    assert policy.Recommend(base, learnt).parameters() == p0
    key = lambda p: engine.cache_key(  # noqa: E731
        name="recommend", parameters=p, demand_seed=None, operations_seed=engine.SEED, scale="small",
        n_days=N_DAYS, types={})
    o = policy.Learnt(**{**learnt.__dict__, "threshold": 0.7})
    assert key(p0) != key(policy.Recommend(base, o).parameters())


def test_content_hash_from_content():
    """`content_hash` from the content: a difference in pickle's sharing (memo) does not
    change the digest; a change of content does. (Over a round trip the same text
    becomes two separate objects.)"""
    import pickle

    from conftest import flat_curve

    name = "".join(["adj", "usted"])                     # an object separate from the compiler's shared constant
    e = {"AW24": flat_curve("exit", [1, 2]), "SS25": flat_curve("exit", [1, 2], method=name)}
    back = pickle.loads(pickle.dumps({"x": e, "y": [name, "adjusted"]}))["x"]
    assert policy.content_hash(back) == policy.content_hash(e)
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    assert policy.content_hash(df) == policy.content_hash(pickle.loads(pickle.dumps(df)))
    assert policy.content_hash(df) != policy.content_hash(df.assign(a=[1, 3]))
    assert policy.content_hash({(np.int64(1),): 1.0}) == policy.content_hash({(1,): 1.0})
    e2 = {"AW24": flat_curve("exit", [1, 2], weeks=29), "SS25": e["SS25"]}
    assert policy.content_hash(e2) != policy.content_hash(e)


def test_identity_fixed_digest(learnt):
    """`freeze()`: the content digests are taken once and written into the identity;
    after a pickle round trip (a DataFrame / model pickle may not come back byte for
    byte the same) `parameters()` stays the same. An object without identity digests
    its content; different content gives a different identity."""
    import pickle

    s = learnt.freeze()
    assert s.identity and s.parameters() != learnt.parameters()
    assert set(s.parameters()) == set(learnt.parameters())
    back = pickle.loads(pickle.dumps(s))
    assert back.parameters() == s.parameters()
    assert back.freeze().identity == s.identity                     # a frozen object is not digested again
    o = policy.Learnt(**{**learnt.__dict__, "threshold": 0.7})
    assert o.freeze().identity != s.identity
    k = oracle.Oracle(pd.DataFrame({"date": [], "product_id": [], "demand": []}), engine.lumoda("rpt"), s,
                      demand_identity="x")
    assert k.parameters()["p_md"] == s.parameters()["p_md"]


def test_arms_other_than_the_oracle_do_not_use_future_demand(learnt, recommend):
    from test_leak import PACKAGE, violations

    # 1) import: policy (and allocation) reach the oracle neither directly nor transitively
    found = violations(PACKAGE, decision=("policy", "allocation", "snapshot"))
    assert not found, found
    # 2) argument: the constructors of the arms other than the oracle take no demand
    for name, arm in policy.ARMS.items():
        params = set(inspect.signature(arm.__init__).parameters)
        assert not {p for p in params if "demand" in p or "true" in p or "truth" in p}, name
    assert "true_demand" in inspect.signature(oracle.Oracle.__init__).parameters

    # 3) view: at every call the history is only before today
    class Watcher(policy.Recommend):
        def __call__(self, g):
            assert g.sales_history.shape[0] == g.day == g.before_sales_history.shape[0]
            assert g.in_stock_history.shape[0] == g.day
            assert all(p[0] < g.day for p in g.price_history)
            assert all(p[0] <= g.day for p in g.stock_snapshots)
            return super().__call__(g)

    cut = 840
    raw_short = _run(Watcher(engine.lumoda("rpt"), learnt), n_days=cut)
    # 4) prefix: the decisions given up to the cut are the same, even if the run goes on
    raw_full, _ = recommend
    assert _rpt(raw_short) == [r for r in _rpt(raw_full) if r[1] < cut]
    assert [r for r in _rpt(raw_short, _game(_w()))]


def test_oracle_sees_the_future(learnt):
    """The shield's cross-check: the oracle's decision depends on the demand after the
    cut."""
    k = engine.run(name="lumoda", parameters={}, cache=None, scale="small", n_days=N_DAYS)
    demand = k.truth[["date", "product_id", "demand"]]
    cut = pd.Timestamp(engine.day_dates([800])[0])
    broken = demand.copy()
    broken.loc[broken["date"] >= cut, "demand"] *= 3
    base = engine.lumoda("rpt")
    k1, k2 = oracle.Oracle(demand, base, learnt), oracle.Oracle(broken, base, learnt)
    assert k1.parameters() != k2.parameters()
    game = _game(_w())
    r1, r2 = _rpt(_run(k1), game), _rpt(_run(k2), game)
    assert r1 and len({o for o, _, _ in r1}) == len(r1)
    assert r1 != r2
    assert _rpt(_run(k1), game) == r1          # the same object in a second run: the plan resets
    # the decisions given before the cut change too: the oracle sees the future
    assert [r for r in r1 if r[1] < 805] != [r for r in r2 if r[1] < 805]


def test_run_key_sees_the_policys_own_identity(tmp_path, learnt):
    """The `engine.run` key does not trust the caller's `parameters`: the injected
    policy's `parameters()` and the type / identity of the `base` it wraps enter too.
    When the allocation rule, the `base` rule or a learnt part changes, the key changes;
    the same is read from the cache."""
    from conftest import flat_curve

    from repeat_order import allocation

    base_r, base_d = engine.lumoda("rpt"), engine.lumoda("replenishment")

    def other_base(g):
        return base_d(g)

    cx = {s: flat_curve("exit", [1, 2, 3]) for s in GAME}

    def run(rpt, rep):
        return engine.run(rpt=rpt, replenishment=rep, name="identity", parameters={}, cache=tmp_path,
                          scale="small", n_days=40)

    learnt2 = policy.Learnt(**{**learnt.__dict__, "models": {s: FixedModel(0.3) for s in GAME}})
    cases = {
        "base_case": (policy.Recommend(base_r, learnt), allocation.RULES["b"](base_d, cx)),
        "rule": (policy.Recommend(base_r, learnt), allocation.RULES["c"](base_d, cx)),
        "base": (policy.Recommend(base_r, learnt), allocation.RULES["b"](other_base, cx)),
        "learnt": (policy.Recommend(base_r, learnt2), allocation.RULES["b"](base_d, cx)),
    }
    key = {name: run(*p).meta["key"] for name, p in cases.items()}
    assert len(set(key.values())) == len(key), key
    again = run(policy.Recommend(base_r, learnt), allocation.RULES["b"](base_d, cx))
    assert again.from_cache and again.meta["key"] == key["base_case"]
    k = again.meta["policies"]
    assert k["replenishment"]["base_policy"]["class_name"].endswith("lumoda_replenishment")
    assert k["rpt"]["parameters"]["learnt"] == learnt.parameters()
    # The content of Lumoda's default run carries no policy identity (its key does not change)
    assert "policies" not in engine.run(name="lumoda", parameters={}, cache=None, scale="small",
                                        n_days=20).meta
