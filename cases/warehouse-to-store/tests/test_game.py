"""`warehouse_to_store.game` and `warehouse_to_store.paths`.

The grid (R28) with pure tests; the runner, the preparation and the measurement with short
runs on the SMALL world (the window and the horizon narrowed, `game.Setup`). The link of the
calibration runner (`calibration_runner`: `RuleArm` + engine + metrics) is here too: the
window is moved to autumn 2023 for the test (`Settings.window`; the calibration itself
always passes CAL_*, `tests/test_calibration.py`)."""

import json
import math
from datetime import date

import pandas as pd
import pytest

from warehouse_to_store import forecast, game, paths, policy
from warehouse_to_store.allocation import PackRule
from warehouse_to_store.calibration import Calibration
from warehouse_to_store.constants import BUY_LEVELS, DEMAND_SEED_BASE, GAME_END, GAME_START
from warehouse_to_store.need import SafetyStock
from warehouse_to_store.policy import ARMS, Settings

WINDOW = (date(2023, 9, 4), date(2023, 10, 1))     # four Mondays
LAST = date(2023, 10, 2)                           # the run's last day (snapshot on the morning of 10-02)


def _cal(cap=25826):
    return Calibration(
        safety_stock={"fixed": SafetyStock("fixed", 4.0), "ros": SafetyStock("ros", 6.0),
                      "statistical": SafetyStock("statistical")},
        pack={"A": PackRule("A", alpha=0.4, beta=3), "B": PackRule("B", gamma=0.5),
              "C": PackRule("C", alpha=0.4, beta=3, gamma=0.5)},
        chosen_family="fixed", chosen_pack="A", cap=cap, target_availability=67.1,
        table=pd.DataFrame())


# ---------------------------------------------------------------- grid (pure)


def test_grid_names_unique():
    names = [s.name for b in game.GRID.values() for s in b]
    path_names = [s.name for p in range(1, game.N_PATHS) for _, s in game.path_list(p)]
    assert len(names) == len(set(names))
    assert not set(names) & set(path_names) and len(path_names) == len(set(path_names))
    for a in names + path_names:
        assert game.engine._NAME_PATTERN.match(a), a


def test_grid_budget():
    assert game.run_count() <= 75
    assert game.run_count() == 1 + 27 + 20 + 3 + 4 * 5


def test_grid_r28():
    g = game.GRID
    assert [s.name for s in g["equivalence"]] == ["lumoda_unconstrained"]
    demo = g["demo"]
    assert len(demo) == 27
    assert {s.buy_level for s in demo} == set(BUY_LEVELS)
    assert {s.arm for s in demo} == {"rule", "forecast_floor", "forecast"}
    assert sum(s.unconstrained for s in demo) == 9
    assert {s.cap_multiple for s in demo if not s.unconstrained} == {1.6, 0.6}
    sweep = {s.name: s for s in g["sweep"]}
    assert len(sweep) == 20
    assert sweep["rule_ref"] == game.RunSpec("rule_ref", "rule")
    assert {s.priority for s in sweep.values() if s.buy_level == 0.4} == {"cover", "need", "equal"}
    assert {s.pack for s in sweep.values()} >= {"none", "B", "C"}
    assert {s.safety_stock for s in sweep.values()} >= {"ros", "statistical"}
    assert {s.cap_multiple for s in sweep.values()} >= {0.4, math.inf}
    horizon = [(s.safety_stock, s.safety_stock_value) for a, s in sweep.items() if a.startswith("rule_horizon_")]
    assert horizon == [("ros", 14.0), ("ros", 21.0), ("ros", 28.0)]
    assert {s.arm for s in sweep.values()} == set(ARMS)
    assert {s.buy_level for s in g["sweep_scarce"]} == {0.2}


def test_path_list():
    p0 = dict(game.path_list(0))
    assert [s.name for s in p0.values()] == list(game.PATH_ARMS)
    p2 = game.path_list(2)
    assert [a for a, _ in p2] == list(game.PATH_ARMS)
    for a, s in p2:
        assert s.name == f"p2_{a}" and s.path == 2
        assert s.__dict__ | {"name": a, "path": 0} == p0[a].__dict__
    assert game.demand_seed(0) is None and game.demand_seed(3) == DEMAND_SEED_BASE + 3


def test_build_settings_reference_and_deviations():
    cal = _cal()
    ref = game.build_settings(game.RunSpec("rule_ref", "rule"), cal)
    assert ref == Settings(pack=PackRule("A", alpha=0.4, beta=3), cap=25826.0, safety_stock=SafetyStock("fixed", 4.0),
                           priority="cover", window=(GAME_START, GAME_END))
    assert game.build_settings(game.RunSpec("x", "rule", cap_multiple=1.6), cal).cap == math.floor(25826 * 1.6)
    assert game.build_settings(game.RunSpec("x", "rule", cap_multiple=math.inf), cal).cap == math.inf
    k = game.build_settings(game.RunSpec("x", "rule", unconstrained=True, cap_multiple=math.inf), cal)
    assert (k.unconstrained and k.cap == math.inf and k.pack_rule().name == "unconstrained"
            and k.safety_stock.family == "fixed")
    assert game.build_settings(game.RunSpec("x", "rule", pack="none"), cal).pack_rule().name == "none"
    assert game.build_settings(game.RunSpec("x", "rule", pack="C"), cal).pack == PackRule("C", alpha=0.4, beta=3,
                                                                                          gamma=0.5)
    assert game.build_settings(game.RunSpec("x", "rule", safety_stock="ros"), cal).safety_stock == SafetyStock("ros", 6.0)
    with pytest.raises(ValueError):
        game.RunSpec("x", "unknown")


def test_scarcity_decision():
    def e(b):
        return {"metrics": {"availability": b, "dc_empty_loss_share_pct": 1.0, "cut_share_pct": 2.0}}

    k = {"rule_ref": e(70.0), "rule_priority_need": e(69.0), "rule_priority_equal": e(70.5),
         "rule_a040_priority_cover": e(60.0), "rule_a040_priority_need": e(60.2),
         "rule_a040_priority_equal": e(60.1)}
    decision = game.scarcity_decision(k)
    assert decision["a100"]["range"] == pytest.approx(1.5)
    assert decision["a040"]["range"] == pytest.approx(0.2)
    assert decision["binding"] is False
    k["rule_a040_priority_equal"] = e(61.0)
    assert game.scarcity_decision(k)["binding"] is True


def test_paths_summarise():
    def y(b_rule, b_forecast, c_rule, c_forecast):
        o = {m: 1.0 for m in paths.SUMMARY_METRICS}
        return {"runs": {"rule_ref": {"metrics": o | {"availability": b_rule, "picking_cost_try": c_rule}},
                         "forecast_ref": {"metrics": o | {"availability": b_forecast,
                                                          "picking_cost_try": c_forecast}}}}

    sm = paths.summarise({"0": y(70, 72, 100, 90), "1": y(71, 70, 100, 110), "2": y(69, 75, 100, 95)})
    assert sm["arms"]["forecast_ref"]["availability"] == {"min": 70.0, "median": 72.0, "max": 75.0, "n": 3}
    assert sm["ahead"]["forecast_ref|rule_ref"] == {"path": 3, "availability": 2, "picking_cost_try": 2,
                                                    "store_stock_end": 0, "lost_sales_rate": 0}
    assert sm["ahead"]["forecast_floor_ref|rule_ref"]["path"] == 0
    # the arms in the Turkish edition's order (rule before forecast; their English names sort the other way)
    assert list(sm["arms"]) == ["rule_ref", "forecast_ref"]


def test_unknown_subcommand():
    with pytest.raises(SystemExit):
        game.main(["unknown"])


# ---------------------------------------------------------------- calibration runner (SMALL)


def _n(last):
    from warehouse_to_store import engine

    w = engine.world("small")
    return int((pd.Timestamp(last) - pd.Timestamp(w.calendar["date"].iloc[0])).days) + 1


@pytest.fixture(scope="module")
def run_fn():
    return game.calibration_runner(scale="small", cache=None, n_days=_n(LAST), progress=None)


@pytest.mark.parametrize("settings", [
    Settings(unconstrained=True, window=WINDOW),
    Settings(pack=PackRule("A", alpha=0.6, beta=2), cap=40.0, window=WINDOW),
], ids=["unconstrained", "constrained"])
def test_calibration_runner_measures(run_fn, settings):
    o = run_fn("t_cal", settings)
    assert set(o) >= {"availability", "picking_cost_try", "store_stock_end", "loose_units", "carton_count"}
    assert 0 < o["availability"] <= 100
    assert o["store_stock_end"] > 0
    assert o["shipped_units"] > 0
    assert o["picking_cost_try"] == o["loose_units"] * 10 + o["carton_count"] * 20
    if not settings.unconstrained:
        assert o["carton_count"] > 0


# ---------------------------------------------------------------- preparation, run, path (SMALL)

GAME_WINDOW = (date(2025, 9, 1), date(2025, 9, 28))      # four Mondays, after TRAINING_END


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    d = tmp_path_factory.mktemp("game")
    return game.Setup(scale="small", cache=d / "runs", output=d, window=GAME_WINDOW,
                      n_days=_n(date(2025, 9, 29)),
                      forecast_parameters={**forecast.PARAMETERS, "n_estimators": 20})


@pytest.fixture(scope="module")
def preparation1(setup):
    return game.preparation(1, setup)


def test_preparation_path_trains_on_its_own_data(preparation1, setup):
    H = preparation1
    assert H.demand_seed == DEMAND_SEED_BASE + 1
    assert H.db == setup.path_dir(1) / "lumoda-v4.duckdb" and H.db.exists()
    assert H.lumoda.meta["demand_seed"] == DEMAND_SEED_BASE + 1
    assert H.training_source == H.lumoda.meta["key"]
    model = setup.output / "forecast" / "path1.json"
    assert model.exists() and H.forecast_summary["identity"] == H.forecaster.identity
    # a second call does not train again: the same identity, the model file unchanged
    stamp = model.stat().st_mtime_ns
    H2 = game.preparation(1, setup)
    assert H2.forecaster.identity == H.forecaster.identity and model.stat().st_mtime_ns == stamp


@pytest.mark.parametrize("short", ["rule_ref", "forecast_floor_ref", "lumoda_ref", "lumoda_unconstrained"])
def test_run_one_measures_and_checks(preparation1, setup, short):
    s = dict(game.path_list(1))[short]
    k, e = game.run_one(s, preparation1, _cal(cap=60), setup)
    o = e["metrics"]
    assert 0 < o["availability"] <= 100 and o["demand_units"] > 0
    assert o["shipped_units"] > 0 and o["week_count"] == 4
    assert o["picking_cost_try"] == o["loose_units"] * 10 + o["carton_count"] * 20
    assert o["in_stock_pairs"] > 0 and 0 <= o["broken_pair_share_pct"] <= 100
    assert o["shipped_sold"] + o["shipped_unsold"] <= o["shipped_units"]
    assert e["key"] == k.meta["key"] and k.meta["demand_seed"] == DEMAND_SEED_BASE + 1
    if short == "lumoda_unconstrained":
        assert e["shipment_diff"] is None and e["settings"] is None
        assert k.meta["key"] == preparation1.lumoda.meta["key"]     # the preparation's run
    else:
        assert e["shipment_diff"] == 0
        assert e["settings"]["cap"] == 60.0 and e["settings"]["pack"]["name"] == "A"
        assert policy.compare_with_shipments(k).empty
    if short == "forecast_floor_ref":
        assert k.meta["parameters"] == {"training": preparation1.lumoda.meta["key"]}
    assert {r["line"] for r in e["line"]} >= {"Collection", "NOS"}
    # a second call: the run from the cache, the old record not measured again
    k2, e2 = game.run_one(s, preparation1, _cal(cap=60), setup, previous=e)
    assert k2.from_cache and e2 is e
    lines = [json.loads(x) for x in (setup.output / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(r["name"] == s.name and r["from_cache"] for r in lines)


def test_run_one_path_mismatch(preparation1, setup):
    with pytest.raises(ValueError):
        game.run_one(game.RunSpec("rule_ref", "rule"), preparation1, _cal(), setup)


def test_rule_simple_multipliers_from_the_paths_daily_table(preparation1, setup):
    s = game.RunSpec("p1_rule_simple_ref", "rule_simple", path=1)
    k, e = game.run_one(s, preparation1, _cal(cap=60), setup)
    assert (setup.path_dir(1) / "daily.parquet").exists()
    assert e["shipment_diff"] == 0 and 0 < e["metrics"]["availability"] <= 100
    assert k.meta["policies"]["replenishment"]["parameters"]["multipliers"] == \
        policy.multiplier_digest(preparation1.multipliers())


def test_equality_check(setup):
    """Path 0 (SMALL: its own DuckDB) the two ways' features on a pre-game Monday."""
    result = game.equality_check(setup)
    f = result["physical"]
    assert set(f) == set(forecast.FEATURES)
    for s in ("holiday_days", "bf_days", "line", "category", "store_type"):
        assert f[s]["equal_share"] == 1.0, s
    assert f["lag1"]["equal_share"] > 0.95
    assert (setup.output / "equality.json").exists()


def test_paths_decomposition():
    def y(rule, floor, fc):
        def o(b):
            return {"metrics": {m: 1.0 for m in paths.SUMMARY_METRICS}
                    | {"availability": b, "lost_sales_rate": 100 - b, "store_stock_end": 10 * b}}
        return {"runs": {"rule_ref": o(rule), "forecast_floor_ref": o(floor), "forecast_ref": o(fc)}}

    a = paths.summarise({"0": y(70, 72, 71), "1": y(70, 69, 68), "2": y(70, 73, 74)})["decomposition"]
    fe = a["forecast_effect"]["availability"]
    assert fe["paths"] == {"0": 2, "1": -1, "2": 3} and fe["median"] == 2 and (fe["positive"], fe["negative"]) == (2, 1)
    pe = a["policy_effect"]["lost_sales_rate"]
    assert pe["paths"] == {"0": 1, "1": 1, "2": -1} and pe["median"] == 1
    assert a["policy_effect"]["store_stock_end"]["median"] == pytest.approx(-10)


def test_build_settings_horizon_value():
    a = game.build_settings(game.RunSpec("rule_horizon_21", "rule", safety_stock="ros", safety_stock_value=21.0), _cal())
    assert a.safety_stock == SafetyStock("ros", 21.0)
    assert a.cap == 25826.0 and a.pack == PackRule("A", alpha=0.4, beta=3) and a.priority == "cover"


# ---------------------------------------------------------------- story input (Task 11, SMALL)


def test_story_runs_r31():
    every = game.all_specs()
    k = game.STORY_RUNS
    assert k == {"lumoda": "lumoda_unconstrained", "rule": "demo_rule_a100_unconstrained"}
    assert every[k["rule"]].unconstrained and every[k["rule"]].buy_level == 1.0 and every[k["rule"]].arm == "rule"
    from warehouse_to_store import story
    assert story.RUNS == k                                  # the two modules read the same runs


def test_story_input(preparation1, setup):
    """Input from path 1's unconstrained Lumoda and an unconstrained rule run; an error if the
    `game.json` key does not match; `story.read_input` reads it back."""
    from warehouse_to_store import engine, story

    cal = _cal(cap=60)
    specs = {"lumoda": dict(game.path_list(1))["lumoda_unconstrained"],
             "rule": game.RunSpec("p1_rule_unconstrained", "rule", unconstrained=True, path=1)}
    record, runs = {}, {}
    for role, s in specs.items():
        runs[role], record[s.name] = game.run_one(s, preparation1, cal, setup)
    names = {role: s.name for role, s in specs.items()}
    game_json = setup.output / "game.json"
    game._json_write(game_json, {"runs": record})
    folder = game.write_story_input(setup, cal, specs)
    start, end = setup.window

    lum = runs["lumoda"]
    assert lum.meta["key"] == preparation1.lumoda.meta["key"]
    g = game.story_inputs(lum, runs["rule"], engine.world("small"), start, end)
    req, sv, ko = g["requests"], g["shipments"], g["rule_metrics"]
    assert list(req.columns) == ["date", "store_id", "product_id", "request"]
    assert (req["date"].dt.dayofweek == 0).all() and req["date"].nunique() == 4
    assert (req["store_id"] != "ONL").all() and (req["request"] > 0).all()
    # cell mapping: every shipment of the unconstrained Lumoda falls on a request and does not exceed it;
    # there is a cut
    a = ["date", "store_id", "product_id"]
    m = sv.merge(req, on=a, how="left")
    assert m["request"].notna().all() and (m["request"] >= m["units"]).all()
    assert req["request"].sum() > sv["units"].sum()
    assert sv["units"].sum() == record[specs["lumoda"].name]["metrics"]["shipped_units"]
    # option metrics: the demand-weighted total gives the run metric
    assert set(ko.columns) == {"option_id", "availability_rule", "availability_lumoda", "lost_sales_rate_rule",
                               "lost_sales_rate_lumoda", "demand_units_rule", "demand_units_lumoda"}
    for role, s in specs.items():
        o = record[s.name]["metrics"]
        assert ko[f"demand_units_{role}"].sum() == o["demand_units"]
        loss = (ko[f"lost_sales_rate_{role}"] * ko[f"demand_units_{role}"]).sum() / ko[f"demand_units_{role}"].sum()
        assert loss == pytest.approx(o["lost_sales_rate"])

    # the written input is the same tables; story reads it with checks
    read = story.read_input(folder, game_json, runs=names)
    for name in ("requests", "shipments", "rule_metrics"):
        pd.testing.assert_frame_equal(read[name], g[name])
    assert read["source"]["runs"] == {role: {"name": s.name, "key": record[s.name]["key"]}
                                      for role, s in specs.items()}
    with pytest.raises(RuntimeError):
        story.read_input(folder, game_json)                         # not R31's runs
    # another key in game.json: the input is not built
    game._json_write(game_json, {"runs": {**record, specs["rule"].name: {**record[specs["rule"].name],
                                                                          "key": "other"}}})
    with pytest.raises(RuntimeError, match="game.json"):
        game.write_story_input(setup, cal, specs)
