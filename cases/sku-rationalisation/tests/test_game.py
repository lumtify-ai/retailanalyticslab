"""`sku_rationalisation.game`: the grid, the arms' inputs, the path's learning, `measure` running nothing, the R19
stop.

The SMALL world, a temporary cache (the session's `cache`: the path 0 Lumoda run is there) and a temporary output
folder. At SMALL path 0 also learns not from the published v4 but from the published form of its own Lumoda run
(the FULL v4 is another world).

Ported from the Turkish `tests/test_oyun.py`.
"""

import json
import shutil

import duckdb
import pandas as pd
import pytest
from initial_allocation import engine

from sku_rationalisation import constants, demand_transfer, game, model, referee, rule, simulation, source


@pytest.fixture(scope="module")
def setup(cache, tmp_path_factory):
    return game.Setup(scale="small", cache=cache, output=tmp_path_factory.mktemp("game_output"))


@pytest.fixture(scope="module")
def P0(setup):
    return game.GamePath(0, setup)


@pytest.fixture(scope="module")
def P1(setup):
    return game.GamePath(1, setup)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


def test_grid_list():
    p0, paths, depth = (game.grid(b) for b in ("path0", "paths", "depth"))
    assert len(p0) == 1 + 4 * 2 and len(paths) == 4 * (1 + 4 * 2) and len(depth) == 2 * 5 * 2
    assert p0[0] == game.RunSpec(path=0, season=None, arm="lumoda", depth=None) and p0[0].name == "lumoda"
    assert {k.path for k in p0} == {0} and {k.path for k in paths} == {1, 2, 3, 4}
    assert {k.path for k in depth} == set(constants.PATHS)
    for specs in (p0, paths):
        assert {k.arm for k in specs} == set(constants.ARMS)
        assert all(k.depth is None for k in specs)
        assert {k.season for k in specs if k.arm != "lumoda"} == set(constants.GAME_SEASONS)
    assert {k.arm for k in depth} == {"rule"} and {k.depth for k in depth} == {0.05, 0.20}
    names = [k.name for b in game.BLOCKS for k in game.grid(b)]
    assert len(names) == len(set(names)) == 65
    assert game.RunSpec(2, "SS25", "oracle_demand").name == "p2_oracle_demand_SS25"
    assert game.RunSpec(0, "AW24", "rule", 0.05).name == "rule_d05_AW24"
    assert game.RunSpec(3, "AW24", "rule", 0.2).name == "p3_rule_d20_AW24"
    assert game.RunSpec(4, None, "lumoda").name == "p4_lumoda"
    with pytest.raises(ValueError):
        game.grid("not_all")
    for wrong in (dict(path=0, season="AW23", arm="rule"), dict(path=0, season="AW24", arm="lumoda"),
                  dict(path=0, season=None, arm="rule"), dict(path=5, season="AW24", arm="rule"),
                  dict(path=0, season="AW24", arm="model", depth=0.05),
                  dict(path=0, season="AW24", arm="rule", depth=constants.RULE_DEPTH),
                  dict(path=0, season="AW24", arm="rule", depth=0.3), dict(path=0, season="AW24", arm="none")):
        with pytest.raises(ValueError):
            game.RunSpec(**wrong)


# ---------------------------------------------------------------------------
# The arms' inputs
# ---------------------------------------------------------------------------


def test_oracle_input_from_the_referee(P0):
    """The `oracle_demand` arm's `Inputs.demand` is `referee.true_demand` of the path's Lumoda run; the `model`
    arm's is None (its own estimate), its share the path's `transfer_share`; `oracle_share`'s share is
    `referee.true_share()`, its demand None."""
    s = "AW24"
    gm, gd, gs = (P0.inputs(game.RunSpec(0, s, arm)) for arm in ("model", "oracle_demand", "oracle_share"))
    assert gm.demand is None and gs.demand is None
    pd.testing.assert_series_equal(gd.demand, referee.true_demand(P0.lumoda, s))
    pd.testing.assert_frame_equal(gm.share, P0.share(s))
    pd.testing.assert_frame_equal(gd.share, P0.share(s))
    pd.testing.assert_frame_equal(gs.share, referee.true_share())
    assert set(P0.share(s)["source"]) <= {"subcategory", "chain"}
    for g in (gd, gs):
        pd.testing.assert_frame_equal(g.candidates, gm.candidates)
        pd.testing.assert_series_equal(g.margin, gm.margin)
    # The multiplier: the model arm's is the model's own multiplier; the rule's rule.cut
    assert game.build_multipliers(game.RunSpec(0, s, "model"), P0) == model.multipliers(gm, model.value(gm))
    assert game.build_multipliers(game.RunSpec(0, s, "rule"), P0) == rule.cut(gm.candidates)
    assert game.build_multipliers(game.RunSpec(0, s, "rule", 0.2), P0) == rule.cut(gm.candidates, 0.2)
    assert game.build_multipliers(game.RunSpec(0, None, "lumoda"), P0) is None


def test_path_learns_from_its_own_lumoda(P0, P1, tmp_path):
    """On path p every input of the decision (candidates, history, margin, transfer share) comes from the
    published form of that path's Lumoda run: identical to the same form built independently, different from path
    0's (another customer stream)."""
    s = "AW24"
    assert P1.lumoda.meta["demand_seed"] is not None and P1.lumoda.meta["key"] != P0.lumoda.meta["key"]
    assert P1.source_identity == f"run:{P1.lumoda.meta['key']}"
    assert P0.source_identity == f"run:{P0.lumoda.meta['key']}"        # SMALL: not the published v4
    con = duckdb.connect(str(simulation.published(P1.lumoda, tmp_path)), read_only=True)
    try:
        t = source.decision_day(con, s)
        share = demand_transfer.transfer_share(source.group_states(con, t), source.daily_sales(con, t))
        g = model.build_inputs(con, s, share=share)
    finally:
        con.close()
    g1, g0 = P1.inputs(game.RunSpec(1, s, "model")), P0.inputs(game.RunSpec(0, s, "model"))
    pd.testing.assert_frame_equal(P1.share(s), share)
    pd.testing.assert_frame_equal(g1.candidates, g.candidates)
    pd.testing.assert_frame_equal(g1.history, g.history)
    pd.testing.assert_series_equal(g1.margin, g.margin)
    assert not g1.history["sales_units_t"].equals(g0.history["sales_units_t"])
    pd.testing.assert_series_equal(P1.inputs(game.RunSpec(1, s, "oracle_demand")).demand,
                                   referee.true_demand(P1.lumoda, s))
    # The transfer inputs per (path, season) are on disk: a second GamePath reads them, gives the same share
    pd.testing.assert_frame_equal(game.GamePath(1, P1.setup).share(s), share)


# ---------------------------------------------------------------------------
# Grid run and measurement
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def path0_measured(setup):
    game.run_grid("path0", setup, stop=False)
    game.measure(setup, path=0, blocks=("path0",))
    return json.loads(setup.game_path.read_text(encoding="utf-8"))


def test_path0_measurement(path0_measured, setup):
    o = path0_measured
    names = {k.name for k in game.grid("path0")}
    assert names <= set(o["runs"])
    lum = o["runs"]["lumoda"]
    assert set(lum["seasons"]) == set(constants.GAME_SEASONS)
    for s in constants.GAME_SEASONS:
        assert all(lum["seasons"][s]["conservation"].values())
        k = o["runs"][f"rule_{s}"]
        assert k["cut_count"] == len(k["cut"]) > 0 and not k["same_as_lumoda"]
        assert all(k["conservation"].values()) and set(k["conservation"]) >= {"cut_empty", "cut_not_marked_down"}
        assert k["increase"]["options_increased"] == 0           # the rule does not change the kept options' buys
        assert k["contribution_gap"] == pytest.approx(
            k["contribution"]["contribution"] - lum["seasons"][s]["contribution"]["contribution"])
        assert k["diagnosis"]["cut_count"] == k["cut_count"]
        for arm in ("model", "oracle_demand", "oracle_share"):
            m = o["runs"][f"{arm}_{s}"]
            assert m["value_summary"]["n"] > 0 and m["value_summary"]["cut"] == m["cut_count"]
            assert m["conservation"] and all(m["conservation"].values())
            if m["cut_count"] == 0:                              # an arm that cuts nothing is Lumoda itself
                assert m["same_as_lumoda"] and m["key"] == lum["key"] and m["contribution_gap"] == 0.0
        b = o["cost"]["rule"][s]
        assert b["gaps"] == {"0": pytest.approx(k["contribution_gap"])} and b["paths"] == 1
    assert set(o["paths"]["0"]["transfer_error"]) == set(constants.GAME_SEASONS)
    # Ruling R20: in the SMALL world oracle_demand cuts nothing; that is a finding, not a stop (recorded like
    # model, oracle_share)
    assert o["stop"] == []
    rows = [json.loads(x) for x in setup.progress_path.read_text(encoding="utf-8").splitlines()]
    assert {r["name"] for r in rows} >= names


def test_measure_runs_nothing(path0_measured, setup, tmp_path):
    """`measure` does not run a run missing from the cache: it errs and adds no folder to the cache. On copies,
    so the session's cache and output are not spoilt."""
    setup = game.Setup(scale=setup.scale, cache=shutil.copytree(setup.cache, tmp_path / "runs"),
                       output=shutil.copytree(setup.output, tmp_path / "output"))
    game.measure(setup, path=0, blocks=("path0",))                  # everything in place in the copy: it measures
    folders = sorted(p.name for p in setup.cache.iterdir())
    with pytest.raises(LookupError, match="rule_d05_AW24"):
        game.measure(setup, path=0)                                  # the depth block was not run: no decision record
    rule_ss = [p for p in setup.cache.iterdir() if p.name.startswith("rule_SS25_")]
    assert len(rule_ss) == 1
    shutil.rmtree(rule_ss[0])
    with pytest.raises(LookupError, match="rule_SS25"):
        game.measure(setup, path=0, blocks=("path0",), force=True)
    assert sorted(p.name for p in setup.cache.iterdir()) == sorted(set(folders) - {rule_ss[0].name})


def test_oracle_decision_bound_to_the_lumoda_key(P0, setup):
    """The decision record is bound to the path's Lumoda key: at FULL path 0 the source identity is the v4 file's,
    but `oracle_demand`'s demand comes from the Lumoda run. If Lumoda gets a new key (even with the same source
    identity) the record is stale; so is an old record with no key."""
    spec = game.RunSpec(0, "AW24", "oracle_demand")
    k = P0.decision(spec)
    assert k["lumoda_key"] == P0.lumoda_key == P0.lumoda.meta["key"]
    assert P0.saved_decision(spec) == k
    P = game.GamePath(0, setup)
    P.__dict__["source_identity"] = P0.source_identity              # like FULL path 0: the source independent of Lumoda
    assert P.saved_decision(spec) == k
    P.__dict__["lumoda_key"] = "0" * 64                              # the simulation code changed: Lumoda's new key
    assert P.saved_decision(spec) is None
    old = {a: v for a, v in k.items() if a != "lumoda_key"}
    path = P0.decision_path(spec)
    backup = path.read_text(encoding="utf-8")
    try:
        path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
        assert P0.saved_decision(spec) is None                       # an old record with no Lumoda key is stale
    finally:
        path.write_text(backup, encoding="utf-8")


def test_r19_stops(setup, monkeypatch):
    """Ruling R19/R20: only if `rule` cuts nothing does the grid stop; a zero cut of `model`, `oracle_share` and
    `oracle_demand` is a finding, it does not stop (if a conservation fails it still stops)."""
    assert game.STOPPING_ARMS == ("rule",)
    monkeypatch.setattr(rule, "cut", lambda candidates, depth=constants.RULE_DEPTH: {})
    s = game.Setup(scale=setup.scale, cache=setup.cache, output=setup.output / "r19")
    with pytest.raises(game.Stop, match="rule_AW24"):
        game.run_grid("path0", s)
    assert game.stops({"runs": {"model_AW24": {"arm": "model", "cut_count": 0,
                                                "conservation": {"a": True}}}}) == []
    for arm in ("oracle_demand", "oracle_share"):
        assert game.stops({"runs": {f"{arm}_SS25": {"arm": arm, "cut_count": 0,
                                                    "conservation": {"a": True}}}}) == []
    assert game.stops({"runs": {"rule_SS25": {"arm": "rule", "cut_count": 0,
                                              "conservation": {"a": True}}}}) == ["rule_SS25: cut no option"]
    assert game.stops({"runs": {"x": {"arm": "oracle_share", "cut_count": 3,
                                      "conservation": {"cut_empty": False}}}}) != []


def test_main_cli_arguments():
    a = game.argument_parser().parse_args(["grid", "--block", "paths", "--block", "depth", "--measure"])
    assert a.block == ["paths", "depth"] and a.measure and a.scale == "FULL"
    a = game.argument_parser().parse_args(["measure", "--path", "0", "--scale", "small"])
    assert a.path == 0 and a.scale == "SMALL"
    assert engine.SCALES  # the scale names are the engine's
