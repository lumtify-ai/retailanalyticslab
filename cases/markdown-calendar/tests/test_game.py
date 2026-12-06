"""`markdown_calendar.game`: run names, the grid list (91 runs), the calibration choice, building the arms, a
path's own learning (path p's cache identity is that path's Lumoda run), renewing the measurement from the run
cache.

Full-window runs in the SMALL world (SS25's 32 Collection options; ~7 s): path 0's and path 1's Lumoda, one
uniform arm on path 0. The cache, the learning cache and the output in the module's temporary folder. The
calibration choice is tested on toy records (the 18 runs are not run here; the SMALL end-to-end run is in the
report).

Ported from the Turkish `tests/test_oyun.py`: the same tests and numbers.
"""

import datetime
import json

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine

from markdown_calendar import (constants, game, learning, metrics, policy, policy_ablation, referee, simulation,
                               source)
from markdown_calendar.learning import Learnt

SEASON = "SS25"


def _same(a, b) -> bool:
    """Equal in JSON form (metrics with NaN cannot be compared with `==`)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def synthetic_learnt(season=SEASON) -> Learnt:
    empty = {c: pd.Series(dtype=t) for c, t in (("season_type", str), ("level", str), ("group", str),
                                                ("wave", "int64"), ("week", "int64"), ("multiplier", float),
                                                ("source", str))}
    return Learnt(
        test_season=season, end=datetime.date(2025, 5, 5), seasons=("SS23", "SS24"),
        eps_promotion={"*": 1.8}, eps_markdown={"*": 1.28}, eps_plain=0.2, life_cycle=pd.DataFrame(empty),
        weekday={}, special_day={},
        size_share=pd.DataFrame({c: pd.Series(dtype=t) for c, t in (("store_id", str), ("option_id", str),
                                                                     ("product_id", str), ("share", float))}),
        salvage=0.13, returns={"store": 0.06, "online": 0.27}, transaction_discount=0.02)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("markdown_game")
    return game.Setup(scale="small", cache=root / "runs", output=root / "output", learning=root / "learning")


CAL = {"scale": "small", "rule": {"alpha": 1.25}, "uniform": {"rate": 0.30}}


# ---------------------------------------------------------------------------
# Names and the grid
# ---------------------------------------------------------------------------


def test_arm_names():
    assert game.run_name(0, "lumoda") == "lumoda" and game.run_name(3, "lumoda") == "p3_lumoda"
    assert game.run_name(0, "opt", "SS25") == "opt_SS25"
    assert game.run_name(2, "oracle", "AW24") == "p2_oracle_AW24"
    assert game.run_name(0, "rule", "SS24", 1.25) == "cal_rule_a125_SS24"
    assert game.run_name(0, "rule", "AW23", 1.0) == "cal_rule_a100_AW23"
    assert game.run_name(0, "rule", "AW23", 0.6) == "cal_rule_a060_AW23"
    assert game.run_name(0, "rule", "SS24", 0.8) == "cal_rule_a080_SS24"
    assert game.run_name(0, "uniform", "AW23", 0.30) == "cal_uniform_30_AW23"
    assert game.run_name(0, "uniform", "SS24", 0.5) == "cal_uniform_50_SS24"
    with pytest.raises(KeyError):
        game.run_name(0, "none", "SS25")
    with pytest.raises(ValueError):
        game.run_name(0, "lumoda", "SS25")             # Lumoda has no season
    with pytest.raises(ValueError):
        game.run_name(0, "opt", None)                  # a decision arm one season
    with pytest.raises(ValueError):
        game.run_name(1, "rule", "SS24", 1.25)         # the calibration on path 0 only
    with pytest.raises(ValueError):
        game.run_name(0, "opt", "SS24", 1.0)           # the calibration only rule and uniform
    with pytest.raises(ValueError):
        game.run_name(0, "opt", "SS24")                # a test arm in a test season
    with pytest.raises(ValueError):
        game.run_name(0, "rule", "SS25", 1.25)         # the calibration in a calibration season
    # The arms spec §3.4; the conservation mode from policy.MODES
    assert tuple(game.ARMS) == ("uniform", "rule", "opt_trap", "opt", "opt_calendar", "opt_no_early",
                                "opt_floor", "oracle", "rule_calendar", "rule_no_dc")
    assert game.PATH0_ARMS == tuple(game.ARMS)[:8] and game.ABLATION_ARMS == ("rule_calendar", "rule_no_dc")
    assert game.run_name(0, "rule_calendar", "SS25") == "rule_calendar_SS25"
    with pytest.raises(ValueError):
        game.run_name(1, "rule_no_dc", "SS25")        # the decomposition on path 0 only
    assert {k.mode for k in game.ARMS.values()} <= set(policy.MODES)
    assert game.PATH_ARMS == ("uniform", "rule", "opt_trap", "opt", "opt_calendar", "oracle")


def test_grid_list():
    cal, p0, pp, ab = (game.grid_list(b) for b in ("calibration", "path0", "paths", "ablation"))
    assert len(cal) == 18 and len(p0) == 1 + 16 and len(pp) == 4 * 13 and len(ab) == 4
    every = cal + p0 + pp + ab
    names = [k.name for k in every]
    assert len(names) == 91 and len(set(names)) == 91
    assert {(k.arm, k.season, k.path) for k in ab} == {(arm, s, 0) for arm in game.ABLATION_ARMS
                                                       for s in constants.TEST_SEASONS}
    assert all(engine._NAME_PATTERN.match(a) for a in names)
    assert p0[0].name == "lumoda" and p0[0].season is None and p0[0].arm == "lumoda"
    assert {(k.arm, k.season) for k in p0[1:]} == {(arm, s) for arm in game.PATH0_ARMS for s in constants.TEST_SEASONS}
    assert all(k.path == 0 and k.value is not None and k.season in constants.CALIBRATION_SEASONS for k in cal)
    assert sorted({(k.arm, k.value) for k in cal}) == sorted(
        [("rule", a) for a in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0)] + [("uniform", r) for r in (0.30, 0.40, 0.50)])
    for p in range(1, 5):
        path = [k for k in pp if k.path == p]
        assert len(path) == 13 and path[0].name == f"p{p}_lumoda"            # the path's Lumoda first
        assert {k.arm for k in path[1:]} == set(game.PATH_ARMS)
        assert all(k.name.startswith(f"p{p}_") for k in path)
    assert [k.name for k in game.grid_list("paths", path=2)] == [k.name for k in pp if k.path == 2]
    assert game.grid_list(game.ALL) == p0 + pp
    with pytest.raises(ValueError):
        game.grid_list("path0", path=1)


# ---------------------------------------------------------------------------
# The calibration choice (toy)
# ---------------------------------------------------------------------------


def _records(contribution: dict, invalid=()) -> dict:
    """{(arm, value, season): contribution} → game.json records."""
    out = {}
    for (arm, d, s), v in contribution.items():
        name = game.run_name(0, arm, s, d)
        out[name] = {"name": name, "arm": arm, "value": d, "season": s, "path": 0, "metrics": {"contribution": v},
                     "valid": name not in invalid, "key": f"k-{name}"}
    return out


def _toy(alpha_contribution: dict, rate_contribution: dict) -> dict:
    k = {}
    for a, (aw, ss) in alpha_contribution.items():
        k[("rule", a, "AW23")], k[("rule", a, "SS24")] = aw, ss
    for r, (aw, ss) in rate_contribution.items():
        k[("uniform", r, "AW23")], k[("uniform", r, "SS24")] = aw, ss
    return k


def test_calibration_choice():
    """The value with the largest sum of the two seasons' contribution is chosen (one value for both seasons):
    α 1.5 is not the best in AW23 but the best in total; an invalid (conservation broken) candidate is skipped;
    on a tie the grid's first value; a missing run is an error."""
    alpha = {0.6: (80.0, 40.0), 0.8: (85.0, 45.0), 1.0: (100.0, 50.0), 1.25: (90.0, 70.0), 1.5: (95.0, 80.0),
             2.0: (120.0, 20.0)}
    rate = {0.30: (10.0, 10.0), 0.40: (12.0, 9.0), 0.50: (30.0, 1.0)}
    choice = game.choose_calibration(_records(_toy(alpha, rate)))
    assert choice["rule"]["alpha"] == 1.5 and choice["uniform"]["rate"] == 0.50
    t = {r["value"]: r for r in choice["rule"]["table"]}
    assert t[1.5]["total"] == pytest.approx(175.0) and t[2.0]["AW23"] == 120.0 and t[1.0]["valid"]
    assert choice["uniform"]["at_grid_edge"] and not choice["rule"]["at_grid_edge"]
    assert t[1.25]["runs"] == ["cal_rule_a125_AW23", "cal_rule_a125_SS24"]

    # An invalid candidate is skipped (even if it is the best in total)
    choice = game.choose_calibration(_records(_toy(alpha, rate), invalid={"cal_rule_a150_SS24"}))
    assert choice["rule"]["alpha"] == 1.25
    assert {r["value"]: r["valid"] for r in choice["rule"]["table"]}[1.5] is False

    # A tie: the grid's first value
    equal = {a: (50.0, 50.0) for a in alpha}
    assert game.choose_calibration(_records(_toy(equal, rate)))["rule"]["alpha"] == 0.6

    # A missing run; every candidate invalid
    missing = _records(_toy(alpha, rate))
    del missing["cal_uniform_40_SS24"]
    with pytest.raises(KeyError):
        game.choose_calibration(missing)
    every = _records(_toy(alpha, rate), invalid={game.run_name(0, "uniform", "AW23", r) for r in rate})
    with pytest.raises(ValueError):
        game.choose_calibration(every)


def test_read_calibration(setup, tmp_path):
    """The test arms read the chosen values from `calibration.json`; missing or at another scale, an error."""
    o = game.Setup(scale="small", cache=setup.cache, output=tmp_path / "c", learning=setup.learning)
    with pytest.raises(FileNotFoundError):
        game.read_calibration(o)
    o.calibration_path.parent.mkdir(parents=True)
    o.calibration_path.write_text(json.dumps({**CAL, "scale": "full"}), encoding="utf-8")
    with pytest.raises(ValueError):
        game.read_calibration(o)
    o.calibration_path.write_text(json.dumps(CAL), encoding="utf-8")
    assert game.read_calibration(o) == {"rule": 1.25, "uniform": 0.30}


# ---------------------------------------------------------------------------
# Building the arms and the path's learning
# ---------------------------------------------------------------------------


def test_arm_setup(setup, monkeypatch):
    """Every arm is built with spec §3.4's class, mode and ε source; the calibration value (in a test arm from
    `calibration.json`, in the calibration the run spec's own value) enters the arm's `parameters()`, that is
    the key; the oracle takes the path's (shared) oracle input. No simulation runs."""
    P = game.GamePath(0, setup)
    monkeypatch.setattr(P, "learnt", lambda season: synthetic_learnt(season))
    monkeypatch.setattr(P, "oracle_input", lambda season: referee.oracle_input(P.w, P.test_idx(season)))
    cal = {"rule": 1.25, "uniform": 0.40}
    base = engine.lumoda("markdown")
    expected = {"uniform": (policy.Uniform, None, None), "rule": (policy.Rule, None, None),
                "opt_trap": (policy.Optimisation, "free", "markdown"),
                "opt": (policy.Optimisation, "free", "promotion"),
                "opt_calendar": (policy.Optimisation, "calendar", "promotion"),
                "opt_no_early": (policy.Optimisation, "no_early", "promotion"),
                "opt_floor": (policy.Optimisation, "floor", "promotion"),
                "oracle": (policy.Oracle, "free", "promotion")}
    for arm, (cls, mode, eps) in expected.items():
        k = game.RunSpec(game.run_name(0, arm, SEASON), 0, arm, SEASON)
        p = P.build_arm(k, cal)(base)
        assert type(p) is cls and p.base is base, arm
        assert np.array_equal(p.test_idx, source.season_options(P.w.options, SEASON))
        prm = p.parameters()
        if mode is not None:
            assert (prm["mode"], prm["eps"]) == (mode, eps) and game.ARMS[arm].mode == mode
    assert P.build_arm(game.RunSpec("x", 0, "rule", SEASON), cal)(base).parameters()["alpha"] == 1.25
    for arm, cls in policy_ablation.ARMS.items():
        p = P.build_arm(game.RunSpec(game.run_name(0, arm, SEASON), 0, arm, SEASON), cal)(base)
        assert type(p) is cls and p.parameters()["alpha"] == 1.25 and p.parameters()["arm"] == arm
        with pytest.raises(ValueError):
            P.build_arm(game.RunSpec("x", 0, arm, SEASON), None)                # α from the calibration
    assert P.build_arm(game.RunSpec("x", 0, "uniform", SEASON), cal)(base).parameters()["rate"] == 0.40
    kk = game.RunSpec(game.run_name(0, "rule", "SS24", 2.0), 0, "rule", "SS24", 2.0)
    assert P.build_arm(kk, None)(base).parameters()["alpha"] == 2.0             # the calibration: its own value
    with pytest.raises(ValueError):
        P.build_arm(game.RunSpec("x", 0, "rule", SEASON), None)                 # a test arm needs the calibration


def test_path_own_learning(setup, monkeypatch):
    """Path p > 0 (and SMALL path 0) learns from the published form of its own Lumoda run and the learning
    cache's source identity is that run's key (T5: otherwise path p would silently read path 0's learning); both
    test seasons on one connection, once. FULL path 0 from the published file (the default identity). The oracle
    input is shared across the paths (λ is the same)."""
    calls = []

    def fake(con, season, end, cache=None, source_identity=None):
        tables = {r[0]: con.execute(f"select count(*) from {r[0]}").fetchone()[0]
                  for r in con.execute("show tables").fetchall()}
        calls.append((season, str(end), cache, source_identity, tables))
        return synthetic_learnt(season)

    monkeypatch.setattr(learning, "learn", fake)
    shared = {}
    P0, P1 = game.GamePath(0, setup, shared), game.GamePath(1, setup, shared)
    for P in (P0, P1):
        for s in constants.TEST_SEASONS:
            assert P.learnt(s).test_season == s
        P.learnt(SEASON)                                                     # a second call does not learn
    assert len(calls) == 4
    assert P0.lumoda.meta["key"] != P1.lumoda.meta["key"]
    for (season, end, cache, identity, tables), P in zip(calls, (P0, P0, P1, P1)):
        assert end == constants.LEARNING_END[season] and cache == setup.learning
        assert identity == P.lumoda.meta["key"]
        assert {a: len(df) for a, df in simulation.published(P.lumoda).items()} == tables   # the same content
    assert P1.source_name == f"case:{P1.lumoda.folder.name}"
    assert game.Setup(scale="full").is_published(0) and not game.Setup(scale="full").is_published(1)
    assert not setup.is_published(0)
    assert P0.oracle_input(SEASON) is P1.oracle_input(SEASON)


# ---------------------------------------------------------------------------
# The measurement cache
# ---------------------------------------------------------------------------


def test_measure_code_scope():
    """The measure code digest is built once at import; it covers the metrics and referee modules and game's
    measurement functions; it changes when the source or `MEASURE_VERSION` changes."""
    assert game.measure_code() == game.MEASURE_DIGEST
    m = game.measure_texts()
    assert {"metrics.py", "referee.py", "measurement_record", "lumoda_seasons"} <= set(m)
    base = game.measure_digest(m, game.MEASURE_VERSION)
    assert base == game.MEASURE_DIGEST
    assert game.measure_digest(m | {"measurement_record": "changed"}, game.MEASURE_VERSION) != base
    assert game.measure_digest(m, game.MEASURE_VERSION + 1) != base


def test_measure_from_the_cache(setup, monkeypatch):
    """Path 0's Lumoda and the uniform arm (SS25) end to end: the `game.json` record (metrics, quartiles,
    conservation, side effects, validity), the option table, `progress.jsonl`; a second call neither runs nor
    measures; when the measure code changes it only measures again (the run from the cache)."""
    setup.calibration_path.parent.mkdir(parents=True, exist_ok=True)
    setup.calibration_path.write_text(json.dumps(CAL), encoding="utf-8")
    names = {"lumoda", "uniform_SS25"}
    record = game.run_all("path0", setup, names=names)
    t = record["runs"]["uniform_SS25"]
    lum = record["runs"]["lumoda"]
    assert set(record["runs"]) == names
    assert t["arm"] == "uniform" and t["season"] == SEASON and t["path"] == 0 and t["valid"]
    assert t["parameters"]["rate"] == 0.30 and t["parameters"]["test_option_count"] == 32
    assert all(t["conservation"].values()) and len(t["quartiles"]) == 4
    assert t["metrics"]["option_count"] == 32 and np.isnan(t["accuracy"]["wape"])
    assert {"revenue_gap_non_test", "manual_transfer_gap"} <= set(t["side_effects"])
    assert set(lum["metrics"]) == set(constants.TEST_SEASONS + constants.CALIBRATION_SEASONS)
    assert t["lumoda_key"] == lum["key"]
    # the option table on disk; it rebuilds the metrics
    tab = pd.read_parquet(setup.output / t["option_table"])
    assert metrics.summarise(tab)["contribution"] == pytest.approx(t["metrics"]["contribution"])
    # Lumoda's quartiles sum to the whole
    assert sum(c["contribution"] for c in lum["quartiles"][SEASON]) == pytest.approx(lum["metrics"][SEASON]["contribution"])
    # The sum of the two test seasons (Lumoda's two seasons in one run; uniform's AW24 was not run)
    tot = record["totals"]["0"]
    assert set(tot) == {"lumoda"} and tot["lumoda"]["valid"]
    assert tot["lumoda"]["metrics"]["contribution"] == pytest.approx(
        sum(lum["metrics"][s]["contribution"] for s in constants.TEST_SEASONS))
    disk = json.loads(setup.game_path.read_text(encoding="utf-8"))
    assert disk["runs"]["uniform_SS25"]["key"] == t["key"] and disk["scale"] == "small"
    rows = [json.loads(s) for s in setup.progress_path.read_text(encoding="utf-8").splitlines()]
    assert any(s["name"] == "uniform_SS25" and not s["from_cache"] for s in rows)
    folders = sorted(p.name for p in setup.cache.iterdir())

    second = game.run_all("path0", setup, names=names)["runs"]
    assert _same(second["uniform_SS25"], t) and _same(second["lumoda"], lum)            # not measured again
    monkeypatch.setattr(game, "measure_code", lambda: "other")
    third = game.run_all("path0", setup, names=names)["runs"]["uniform_SS25"]
    assert third["measure_code"] == "other" and third["key"] == t["key"]
    assert _same(third["metrics"], t["metrics"]) and third["measure_seconds"] is not None
    last = json.loads(setup.progress_path.read_text(encoding="utf-8").splitlines()[-1])
    assert last["name"] == "uniform_SS25" and last["from_cache"]
    assert sorted(p.name for p in setup.cache.iterdir()) == folders           # no new simulation


def test_invalid_run_marked(setup, monkeypatch):
    """A run whose conservation broke raises no error; it is marked `valid: False` (the report rejects it)."""
    monkeypatch.setattr(game, "measure_code", lambda: "broken")
    real_conservation = metrics.conservation
    monkeypatch.setattr(metrics, "conservation", lambda *a, **k: {**real_conservation(*a, **k), "rpt_identical": False})
    t = game.run_all("path0", setup, names={"uniform_SS25"})["runs"]["uniform_SS25"]
    assert t["valid"] is False and t["conservation"]["rpt_identical"] is False
