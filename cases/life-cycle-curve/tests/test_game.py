"""Injection and the game (`game.py`): the curve entering the run key, the grid lists, the accuracy grid.

**Why the key test is the most important one in this file.** The whole money measurement rests on one
assumption: the `opt` arm run with two different curves is two **different** runs. If the key does not
carry the curve, the second arm reads the first one's cache, the measurement silently gives a gap of 0 and
a four-hour grid is wasted. So the key is tested in both directions: it separates, and (on the same curve)
it does not; on the `rule` arm it is tested **not to change** (K5/F5: the rule never consumes the curve),
and the same test shows that the same pair of curves does change the `opt` key — otherwise "it did not
change" would also be satisfied by an injection that never worked.

The SMALL world and a temporary folder; the FULL grid runs with the README's commands. Learning is given as
a synthetic `Learnt` (`base_learnt`): what is tested is the injection entering the key, not the learning.

Ported from the Turkish `tests/test_oyun.py`. Not one to one, on purpose (the port runs no world beyond the
toy fixtures in its fast suite):

- the tests that build the SMALL world or run a SMALL simulation (the key tests, the money-grid runs, the
  world-sharing check of the referee cache) carry `slow` here; in the Turkish suite they are unmarked;
- the tests whose subject is not the source key replace `game._source_key` (it builds the SMALL world to
  prepare the path's Lumoda key) with a toy key (`toy_source_key`); the real `_source_key` is checked in
  `test_source_key_is_the_lumoda_key` (`slow`);
- the Turkish `test_hakem_onbellegi_yoldan_bagimsiz` is split: the signature checks stay fast
  (`test_referee_cache_does_not_depend_on_the_path`), the five-path world identity is `slow`
  (`test_five_paths_share_one_world`).
"""

import dataclasses
import datetime
import functools
import inspect
import json
import logging
import math
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from initial_allocation import game as ia_game
from markdown_calendar import game as md_game
from markdown_calendar import learning, simulation
from markdown_calendar.learning import Learnt

from life_cycle_curve import constants, curve, game, metrics, referee
from life_cycle_curve import environment as environment_module
from life_cycle_curve.datatypes import Records

SEASON = "SS25"
COLUMNS = ["season_type", "level", "group", "wave", "week", "multiplier", "source"]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    """A SMALL setup in the module's own temporary folder (apart from Markdown calendar's and the case's
    caches)."""
    root = tmp_path_factory.mktemp("life_cycle_curve_game")
    return md_game.Setup(scale="small", cache=root / "runs", output=root / "output", learning=root / "learning")


@pytest.fixture
def toy_source_key(monkeypatch):
    """The path's source key without the world (the real one prepares the path's Lumoda key, which builds
    the SMALL world): a toy key per (path, scale)."""
    monkeypatch.setattr(game, "_source_key", lambda path, setup: f"toysource{int(path)}{setup.scale}")


def curve_table(base: float, season_type: str = SEASON[:2], length: int = 8) -> pd.DataFrame:
    """A made-up curve in the `Learnt.life_cycle` schema: `base ** week` on every level."""
    rows = []
    for level, groups in (("subcategory", ("T-shirt", "Trousers")), ("category", ("Tops",)),
                          ("line", ("Collection",))):
        for group in groups:
            for wave in (1, 2, 3):
                rows += [(season_type, level, group, wave, h, base ** h, level) for h in range(length)]
    t = pd.DataFrame(rows, columns=COLUMNS)
    t["wave"] = t["wave"].astype(np.int64)
    t["week"] = t["week"].astype(np.int64)
    return t


def synthetic_learnt(season: str = SEASON) -> Learnt:
    """A `Learnt` with no learning (Markdown calendar's `tests/test_game.py` pattern); `life_cycle` is left
    empty on purpose so that no life-cycle curve other than the injected one enters any run."""
    empty = {c: pd.Series(dtype=t) for c, t in zip(COLUMNS, (str, str, str, "int64", "int64", float, str))}
    return Learnt(
        test_season=season, end=datetime.date(2025, 5, 5), seasons=("SS23", "SS24"),
        eps_promotion={"*": 1.8}, eps_markdown={"*": 1.28}, eps_plain=0.2, life_cycle=pd.DataFrame(empty),
        weekday={}, special_day={},
        size_share=pd.DataFrame({c: pd.Series(dtype=t) for c, t in
                                 (("store_id", str), ("option_id", str), ("product_id", str), ("share", float))}),
        salvage=0.13, returns={"store": 0.06, "online": 0.27}, transaction_discount=0.02)


def base(seasons=constants.TEST_SEASONS) -> dict:
    return {s: synthetic_learnt(s) for s in seasons}


def curve_path(setup, curve_name: str, base_value: float, **extra) -> game.CurvePath:
    curves = {s: curve_table(base_value, s[:2]) for s in constants.TEST_SEASONS}
    return game.CurvePath(0, setup, curve_name, curves, base_learnt=base(), **extra)


def fake_path_input(path, seasons=constants.TEST_SEASONS, setup=None, P=None) -> game.PathInput:
    """A synthetic `PathInput` in place of the path's curve inputs: the real one opens the published
    connection (the published form of path p's Lumoda run, ~40 s on SMALL, minutes on FULL)."""
    empty = pd.DataFrame({"cell": pd.Series(dtype="int64")})
    exp = pd.DataFrame({"exposure": pd.Series(dtype=float)})
    records = {s: Records(path=int(path), season=s, end=datetime.date(2025, 5, 5),
                          seasons=("SS23", "SS24"), learnt=synthetic_learnt(s),
                          records=empty, raw=empty) for s in seasons}
    return game.PathInput(int(path), records, {s: exp for s in seasons})


def spec(arm: str, curve_name: str | None = None, path: int = 0, season: str = SEASON) -> md_game.RunSpec:
    return md_game.RunSpec(game.run_name(path, arm, season, curve_name), path, arm, season)


CAL = {"rule": 1.25, "uniform": 0.30}


# ---------------------------------------------------------------------------
# The key: Review Focus
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_injected_curve_changes_the_key(setup):
    """Same arm, same season, same path: two **different** curves give two different keys; the same curve
    the same key (the key depends on the curve's content, not on the arm's label — `Learnt.identity()` is
    a content digest). `simulation.prepare` does not run, it only builds the key."""
    ks = spec("opt", "E1")
    a1 = game.run_key(curve_path(setup, "E1", 0.90), ks, None)
    a2 = game.run_key(curve_path(setup, "E2a", 0.80), ks, None)
    a3 = game.run_key(curve_path(setup, "E1", 0.90), ks, None)
    a4 = game.run_key(curve_path(setup, "E2b", 0.90), ks, None)   # another label, the same curve
    assert a1 != a2, "the curve changed, the key did not: two arms read the same cache, the cost comes out 0"
    assert a1 == a3, "the same curve gave two keys: the cache never holds, the grid runs every run again"
    assert a1 == a4, "the key depends on the curve's label: the same curve would be simulated twice"
    # The run's **name** is in the key too (`engine.key_content(name=...)`, measured): so two arms having
    # different keys does not show the injection works — the proof is `a1 != a2` above (the same name,
    # a different curve). The overlap check reads the curve identity for the same reason.
    assert game.run_key(curve_path(setup, "E1", 0.90), spec("opt", "E2a"), None) != a1
    # The curve must really be injected (not the empty `life_cycle`): otherwise the gap above came from elsewhere
    lt = curve_path(setup, "E1", 0.90).learnt(SEASON)
    assert len(lt.life_cycle) > 0 and lt.life_cycle.equals(curve_table(0.90, SEASON[:2]))


@pytest.mark.slow
def test_rule_control_does_not_see_the_curve(setup):
    """K5/F5: `rule` never consumes the curve (`policy.Rule` takes no `Learnt`), so its key **does not
    change** when the curve changes and it carries the same key as Markdown calendar's own `rule` run.
    So that the claim is not empty, the same pair of curves is checked to change the `opt` key."""
    Y1, Y2 = curve_path(setup, "E1", 0.90), curve_path(setup, "E2a", 0.80)
    rule = spec("rule")
    k1, k2 = game.run_key(Y1, rule, CAL), game.run_key(Y2, rule, CAL)
    assert k1 == k2, "the rule arm's key changed with the curve: the control arm would depend on the curve"
    # The same pair separates on `opt`: the equality above does not come from the injection not working
    opt = spec("opt", "E1")
    assert game.run_key(Y1, opt, CAL) != game.run_key(Y2, opt, CAL)
    # A run that sees no curve is exactly Markdown calendar's own run: the same α is the same run
    plain = md_game.GamePath(0, setup)
    assert game.run_key(plain, rule, CAL) == k1


@pytest.mark.slow
def test_nothing_but_learnt_changes(setup):
    """`CurvePath` changes only `learnt`: `test_idx`, `schedule`, `oracle_input`, the Lumoda run and
    `source_name` are the same as the plain `GamePath`'s; every field of the `Learnt` it returns other than
    `life_cycle` is the same as **the given base `Learnt`**'s (`life_cycle` differs). That the base itself
    equals the plain `GamePath`'s is tested apart (`test_inherited_learning_does_not_call_the_parent`: with
    no base the parent learns), because real learning takes minutes even on SMALL."""
    shared = {}
    plain = md_game.GamePath(0, setup, shared)
    E = game.CurvePath(0, setup, "E1", {s: curve_table(0.9, s[:2]) for s in constants.TEST_SEASONS},
                       shared, base_learnt=base())
    for s in constants.TEST_SEASONS:
        assert np.array_equal(E.test_idx(s), plain.test_idx(s))
        lt0, lt1 = synthetic_learnt(s), E.learnt(s)
        for f in dataclasses.fields(Learnt):
            a, b = getattr(lt0, f.name), getattr(lt1, f.name)
            if f.name == "life_cycle":
                assert not a.equals(b), "life_cycle unchanged: the injection would never have happened"
            elif isinstance(a, pd.DataFrame):
                assert a.equals(b), f.name
            else:
                assert a == b, f.name
        assert E.oracle_input(s).identity() == plain.oracle_input(s).identity()
    assert E.lumoda.meta["key"] == plain.lumoda.meta["key"]
    assert E.schedule.identity == plain.schedule.identity
    assert E.source_name == plain.source_name


@pytest.mark.slow
def test_choose_arm_changes_only_the_learnt(setup):
    """One `CurvePath` runs every arm of a path (the published form and the RPT schedule are built once
    per path): `choose_arm` touches nothing that does not depend on the curve."""
    E = curve_path(setup, "E1", 0.90)
    lumoda, schedule, idx = E.lumoda, E.schedule, E.test_idx(SEASON)
    opt, rule = spec("opt", "E1"), spec("rule")
    opt_before, rule_before = game.run_key(E, opt, CAL), game.run_key(E, rule, CAL)
    E.choose_arm("E2a", {s: curve_table(0.80, s[:2]) for s in constants.TEST_SEASONS})
    assert E.lumoda is lumoda and E.schedule is schedule and np.array_equal(E.test_idx(SEASON), idx)
    assert E.curve_name == "E2a" and E.learnt(SEASON).life_cycle.equals(curve_table(0.80, SEASON[:2]))
    assert game.run_key(E, opt, CAL) != opt_before
    assert game.run_key(E, rule, CAL) == rule_before


def test_missing_season_curve_is_not_silent(setup):
    """If a season's curve was not given the run is not built: running silently with the base (empty)
    curve would leave the measured arm undefined."""
    E = game.CurvePath(0, setup, "E1", {"SS25": curve_table(0.9, "SS")}, base_learnt=base())
    with pytest.raises(KeyError, match="AW24"):
        E.learnt("AW24")


def test_inherited_learning_does_not_call_the_parent(setup, monkeypatch):
    """With `base_learnt` given the parent's (expensive) learning step never runs; without it, it does.
    Otherwise the published form would be built three times per path (~15 min × 2)."""
    calls = []
    monkeypatch.setattr(md_game.GamePath, "learnt",
                        lambda self, season: (calls.append(season), synthetic_learnt(season))[1])
    E = curve_path(setup, "E1", 0.9)
    E.learnt(SEASON)
    assert calls == []
    game.CurvePath(0, setup, "E1", {SEASON: curve_table(0.9)}).learnt(SEASON)
    assert calls == [SEASON]


# ---------------------------------------------------------------------------
# Grid lists
# ---------------------------------------------------------------------------


def test_grid_list_arm_season_path():
    """The money grid (spec §8 R5): per path Lumoda + season × (`opt` with a `MONEY_ARMS` curve + the `rule`
    control). Names unique, a curve only on the `opt` runs, the order grouped by path (learning once per
    path)."""
    grid = game.grid_list()
    assert len(grid) == len(constants.PATHS) * (1 + len(constants.TEST_SEASONS)
                                                * (len(constants.MONEY_ARMS) + 1)) == 55
    assert len({k.spec.name for k in grid}) == len(grid)
    assert [k.spec.path for k in grid] == sorted(k.spec.path for k in grid)
    for k in grid:
        assert (k.curve is not None) == (k.spec.arm == constants.CONSUMER)
        assert k.curve is None or k.curve in constants.MONEY_ARMS
    # The first run per path is Lumoda (the RPT schedule and the learning source come from it)
    for path in constants.PATHS:
        its = [k for k in grid if k.spec.path == path]
        assert its[0].spec.arm == md_game.LUMODA and its[0].spec.season is None
        assert sum(k.spec.arm == constants.CONTROL for k in its) == len(constants.TEST_SEASONS)
    names = {k.spec.name for k in grid}
    assert {"lumoda", "E1_opt_AW24", "E2b_opt_SS25", "rule_AW24"} <= names
    assert {"p3_lumoda", "p3_E2a_opt_AW24", "p3_rule_SS25"} <= names
    for name in names:                                      # must be a file name (the engine pattern)
        assert simulation.engine._NAME_PATTERN.match(name), name


def test_grid_list_filters():
    assert {k.spec.path for k in game.grid_list(paths=(2,))} == {2}
    assert {k.spec.season for k in game.grid_list(seasons=("AW24",))} == {None, "AW24"}
    arms = {k.curve for k in game.grid_list(arms=("E1", "E3"))}
    assert arms == {None, "E1", "E3"}
    assert not [k for k in game.grid_list(control=False) if k.spec.arm == constants.CONTROL]
    assert len(game.grid_list(control=False)) == 45
    with pytest.raises(ValueError, match="path"):
        game.grid_list(paths=(7,))
    with pytest.raises(ValueError, match="season"):
        game.grid_list(seasons=("AW25",))
    with pytest.raises(ValueError, match="arm"):
        game.grid_list(arms=("E0",))                        # E0 is not a money arm


def test_accuracy_arms_ablation_and_sweep():
    """Beside the five arms the accuracy grid runs the two ablations (R2) and E2a's `{2,4} × {200,50}`
    sweep (R3); the default E2a is the sweep's (4, 200) cell and **the defaults do not change**."""
    assert game.ACCURACY_ARMS[:len(constants.ARMS)] == constants.ARMS
    assert set(curve.ABLATIONS) < set(game.ACCURACY_ARMS)
    sweep = {game.sweep_label(d, e) for d, e in game.E2A_SWEEP}
    assert sweep == {"E2a_b2_t200", "E2a_b4_t200", "E2a_b2_t50", "E2a_b4_t50"} <= set(game.ACCURACY_ARMS)
    assert game.resolve_arm("E2a") == ("E2a", {})
    assert game.resolve_arm("E2a_b2_t50") == ("E2a", {"bin_count": 2, "threshold": 50})
    assert game.resolve_arm("E2b_diff") == ("E2b_diff", {})
    # The default cell really is the default's parameters (otherwise the sweep's comparison is meaningless)
    assert game.resolve_arm(game.sweep_label(constants.EXPOSURE_BINS, constants.EXPOSURE_THRESHOLD)) == \
        ("E2a", {"bin_count": constants.EXPOSURE_BINS, "threshold": constants.EXPOSURE_THRESHOLD})
    with pytest.raises(ValueError):
        game.resolve_arm("E2a_b9_t9")


# ---------------------------------------------------------------------------
# The accuracy grid
# ---------------------------------------------------------------------------


def toy_trend(season: str = "AW24", weeks: int = 24) -> referee.Trend:
    """A closed-form `Trend`: cell scale × 0.85^week; the true curve is therefore exactly `0.85^h`."""
    rows = []
    for no, (sub, cat, wave, scale) in enumerate([("T-shirt", "Tops", 1, 1.0),
                                                  ("T-shirt", "Tops", 2, 3.0),
                                                  ("Trousers", "Bottoms", 1, 2.0)]):
        for h in range(weeks):
            b = {name: 1.0 for name in referee.COMPONENTS}
            b["static"], b["life"] = scale, 0.85 ** h
            trend = 7 * math.prod(b[name] for name in referee.TREND_COMPONENTS)
            rows.append({"cell": no, "subcategory": sub, "category": cat, "wave": wave,
                         "week": h, "days": 7, "lam0_trend": trend, "lam0": trend, **b})
    return referee.Trend(pd.DataFrame(rows), {"season": season, "measured_cell_days": 3 * weeks * 7})


@pytest.fixture
def fake_accuracy_inputs(monkeypatch, toy_source_key):
    """Fakes the accuracy grid's inputs (making the curves and the referee need real data): a known curve
    per arm, a toy trend per season. The `true_curve` calls are counted."""
    counter = {"true_curve": 0, "get_curves": []}
    base_value = {name: 0.85 + 0.01 * (i + 1) for i, name in enumerate(game.ACCURACY_ARMS)}
    base_value["E3"] = 0.85                                 # the oracle: the truth itself

    def fake_curves(path, season, arms, setup=None, given=None):
        counter["get_curves"].append((path, season, tuple(arms)))
        return {name: curve_table(base_value[name], season[:2], length=24) for name in arms}

    real = referee.true_curve

    def counting_true(e, season_type, column="lam0_trend"):
        counter["true_curve"] += 1
        return real(e, season_type, column)

    monkeypatch.setattr(game, "get_curves", fake_curves)
    monkeypatch.setattr(game, "path_input", fake_path_input)
    monkeypatch.setattr(game, "get_trend", lambda path, season, setup=None: toy_trend(season))
    assert metrics.referee is referee   # one module object: one patch is enough
    monkeypatch.setattr(referee, "true_curve", counting_true)
    return counter


def test_accuracy_grid_rows(setup, fake_accuracy_inputs):
    """The row set is path × season × arm; the oracle (E3) has no error; the larger the curve's base, the
    larger the WAPE."""
    t = game.accuracy_grid(paths=(0, 1), seasons=("AW24", "SS25"), setup=setup)
    assert len(t) == 2 * 2 * len(game.ACCURACY_ARMS)
    assert set(t["arm"]) == set(game.ACCURACY_ARMS)
    assert set(zip(t["path"], t["season"])) == {(0, "AW24"), (0, "SS25"), (1, "AW24"), (1, "SS25")}
    e3 = t[t["arm"] == "E3"]
    assert (e3["wape"] < 1e-12).all() and (e3["symmetric_wape"] < 1e-12).all()
    one = t[(t["path"] == 0) & (t["season"] == "AW24")].set_index("arm")
    # The fixture's base rises above the truth (0.85) in arm order: the WAPE grows in the same order
    assert 0 < one.loc["E0", "wape"] < one.loc["E1", "wape"] < one.loc["E2b_level", "wape"]
    for s in ("phase1_forecast", "phase2_forecast", "bias_phase2", "coverage", "lam0", "last_week_min"):
        assert s in t.columns and t[s].notna().all()


def test_accuracy_grid_shares_the_true_curve(setup, fake_accuracy_inputs):
    """A carried finding (G6): `true_curve` is heavy, it is computed **once** per (path, season) and given
    to every arm with `actual=`. 11 arms × 1 computation, not 11."""
    game.accuracy_grid(paths=(0,), seasons=("AW24",), setup=setup)
    # 1 shared true curve + `decompose`'s step curves (one per component, not depending on the arm)
    assert fake_accuracy_inputs["true_curve"] == 1 + len(referee.TREND_COMPONENTS)
    assert fake_accuracy_inputs["get_curves"] == [(0, "AW24", tuple(game.ACCURACY_ARMS))]


def test_accuracy_grid_e2a_default_equals_sweep_cell(setup, fake_accuracy_inputs):
    """The sweep's (4, 200) cell is the default E2a itself: the two rows' measures must be exactly equal,
    otherwise the sweep comparison compares with something else."""
    t = game.accuracy_grid(paths=(0,), seasons=("AW24",), setup=setup).set_index("arm")
    # (the fake maker gives a curve by arm name, so only the parameter resolution is tested here)
    assert game.resolve_arm("E2a_b4_t200")[1] == {"bin_count": constants.EXPOSURE_BINS,
                                                  "threshold": constants.EXPOSURE_THRESHOLD}
    assert t.loc["E2a", "base_arm"] == t.loc["E2a_b4_t200", "base_arm"] == "E2a"
    assert math.isnan(t.loc["E2a", "bin_count"]) and t.loc["E2a_b4_t200", "bin_count"] == 4


def test_accuracy_grid_writes_game_json(setup, fake_accuracy_inputs):
    """The report (Task 8) reads `output/game.json`: the flat table `accuracy.rows`, the breakdowns
    `accuracy.detail`; an existing `runs` record is not deleted."""
    ia_game.write_json(setup.game_path, {"scale": "small", "runs": {"x": {"name": "x"}}})
    game.accuracy_grid(paths=(0,), seasons=("AW24",), setup=setup)
    d = json.loads(Path(setup.game_path).read_text(encoding="utf-8"))
    assert d["runs"]["x"]["name"] == "x"
    assert len(d["accuracy"]["rows"]) == len(game.ACCURACY_ARMS)
    detail = d["accuracy"]["detail"]["0_AW24"]
    assert set(detail["arms"]) == set(game.ACCURACY_ARMS)
    assert "T-shirt" in detail["arms"]["E1"]["sub"] and "weekly" in detail["arms"]["E1"]
    # `decompose` does not depend on the arm (G6 tested): written once per (path, season), not per arm
    assert "components" in detail["decomposition"]["phase1"]
    assert "decomposition" not in detail["arms"]["E1"]


# ---------------------------------------------------------------------------
# The money grid: cache discipline
# ---------------------------------------------------------------------------


def folders(root: Path) -> list[str]:
    """The folder's subfolder names (an empty list if there is no folder): independent of test order."""
    root = Path(root)
    return sorted(d.name for d in root.iterdir() if d.is_dir()) if root.is_dir() else []


def tree(root: Path) -> dict | None:
    """The folder's file list, sizes and modification times (None if missing)."""
    root = Path(root)
    if not root.exists():
        return None
    return {str(y.relative_to(root)): (y.stat().st_size, y.stat().st_mtime_ns)
            for y in sorted(root.rglob("*")) if y.is_file()}


@pytest.fixture
def fake_curves(monkeypatch):
    """Fakes the money grid's curve inputs: a known curve per arm, a synthetic base learning (real learning
    and exposure need the published connection; they are not what is tested)."""
    def fake(path, season, arms, setup=None, given=None):
        return {name: curve_table(0.95 - 0.05 * constants.MONEY_ARMS.index(name), season[:2])
                for name in arms}

    monkeypatch.setattr(game, "get_curves", fake)
    monkeypatch.setattr(game, "path_input", fake_path_input)


@pytest.mark.slow
def test_markdown_cache_not_written(setup, fake_curves):
    """The case does **not write** to Markdown calendar's `output/` (plan Global Constraints): after a real
    SMALL run Markdown calendar's tree is the same byte for byte, the run folders are only in the case's
    cache. So that "it did not change" is not empty, the run is checked to have really written a folder."""
    md = environment_module.markdown_output()
    before = {y: tree(y) for y in (md, simulation.RUN_DIR, Path(simulation.PACKAGE_ROOT))}
    ours_before = folders(setup.cache)
    game.money_grid(paths=(0,), seasons=(SEASON,), arms=("E1",), setup=setup, control=False)
    ours = folders(setup.cache)
    assert {y: tree(y) for y in before} == before, "Markdown calendar's tree changed"
    # So that "it did not change" is not empty: the run really wrote, but into the case's own cache
    assert len(ours) > len(ours_before), "the run wrote nothing: the equality above proves nothing"
    assert set(ours) >= set(ours_before) and any(f"E1_opt_{SEASON}" in d for d in ours)


@pytest.mark.slow
def test_money_grid_record_and_resume_from_cache(setup, fake_curves):
    """The record is written to `output/game.json` (run name, key, the injected curve's identity) and a
    restarted grid does not run: every run of the second call comes from the cache (`progress.jsonl`)."""
    k1 = game.money_grid(paths=(0,), seasons=(SEASON,), arms=("E1", "E2a"), setup=setup, control=False)
    names = {"lumoda", f"E1_opt_{SEASON}", f"E2a_opt_{SEASON}"}
    assert set(k1["runs"]) >= names
    r1, r2 = k1["runs"][f"E1_opt_{SEASON}"], k1["runs"][f"E2a_opt_{SEASON}"]
    assert r1["curve"] == "E1" and r2["curve"] == "E2a"
    assert r1["key"] != r2["key"] and r1["curve_identity"] != r2["curve_identity"]
    # End-to-end proof: the injected curve really changes the decision (the key changing is not enough,
    # because the run name is in the key too). Two arms run with the same curve give the same contribution
    # (the other test).
    assert r1["metrics"]["contribution"] != r2["metrics"]["contribution"]
    assert r1["arm"] == constants.CONSUMER and r1["season"] == SEASON
    rows = [json.loads(s) for s in Path(setup.progress_path).read_text(encoding="utf-8").splitlines()]
    game.money_grid(paths=(0,), seasons=(SEASON,), arms=("E1", "E2a"), setup=setup, control=False)
    new = [json.loads(s) for s in Path(setup.progress_path).read_text(encoding="utf-8").splitlines()]
    later = new[len(rows):]
    assert later and all(s["from_cache"] for s in later if s["name"] in names)
    assert all(not s.get("measured", False) for s in later if s["name"] in names)


@pytest.mark.slow
def test_same_curve_on_two_arms_is_warned(setup, fake_curves, monkeypatch, caplog):
    """If two arms give the same curve (e.g. a correction that corrected nothing) the gap between the two
    runs is 0 by definition. Not an error, but it must not stay silent: the warning enters the log and the
    record."""
    monkeypatch.setattr(game, "get_curves",
                        lambda path, season, arms, setup=None, given=None:
                        {name: curve_table(0.9, season[:2]) for name in arms})
    with caplog.at_level(logging.WARNING, logger=game.LOG.name):
        k = game.money_grid(paths=(0,), seasons=(SEASON,), arms=("E1", "E2a"), setup=setup, control=False)
    assert "carry the same curve" in caplog.text
    assert k["curve_overlap"] == [{"path": 0, "season": SEASON, "arms": ["E1", "E2a"]}]
    # The same curve gives the same decision: the contribution is exactly equal (the gap is 0 by definition)
    k1 = k["runs"][f"E1_opt_{SEASON}"]["metrics"]["contribution"]
    k2 = k["runs"][f"E2a_opt_{SEASON}"]["metrics"]["contribution"]
    assert k1 == k2


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_main_subcommands(monkeypatch):
    calls = []
    fake_table = pd.DataFrame([{"path": 0, "season": "AW24", "arm": "E1", "wape": 0.26,
                                "symmetric_wape": 0.195, "bias_phase1": 1.2, "bias_phase2": 1.5,
                                "tail_median": 1.1, "tail_mean_abs": 1.11, "coverage": 1.0,
                                "last_week_min": 20}])
    monkeypatch.setattr(game, "accuracy_grid", lambda **a: (calls.append(("accuracy", a)), fake_table)[1])
    monkeypatch.setattr(game, "money_grid", lambda **a: (calls.append(("money", a)), {})[1])
    monkeypatch.setattr(game, "ensure_calibration", lambda setup: calls.append(("calibration", {})))
    game.main(["accuracy", "--path", "2", "--season", "AW24", "--arm", "E1", "--arm", "E3"])
    assert calls[-1][0] == "accuracy"
    assert calls[-1][1]["paths"] == (2,) and calls[-1][1]["seasons"] == ("AW24",)
    assert calls[-1][1]["arms"] == ("E1", "E3")
    calls.clear()
    game.main(["money"])
    assert [a for a, _ in calls] == ["calibration", "money"]      # the calibration BEFORE the grid
    assert calls[-1][1]["paths"] == constants.PATHS
    assert calls[-1][1]["arms"] == constants.MONEY_ARMS
    calls.clear()
    game.main(["all", "--scale", "SMALL"])
    assert [a for a, _ in calls] == ["accuracy", "calibration", "money"]
    assert all(a[1]["setup"].scale == "small" for a in calls if a[1])
    calls.clear()
    game.main(["money", "--no-control"])          # spec §7: narrowing the grid
    assert [a for a, _ in calls] == ["money"] and calls[-1][1]["control"] is False


def test_main_unknown_arm_is_rejected(monkeypatch):
    monkeypatch.setattr(game, "money_grid", lambda **a: {})
    monkeypatch.setattr(game, "ensure_calibration", lambda setup: None)
    with pytest.raises(SystemExit):
        game.main(["money", "--arm", "E0"])


# ---------------------------------------------------------------------------
# Dependence on Markdown calendar's internal names (so it does not break silently)
# ---------------------------------------------------------------------------


def test_markdown_gate_is_as_we_expect():
    """`CurvePath` inherits only `learnt` from Markdown calendar's `GamePath` and changes it, and the
    `run_one` record carries `MEASURE_FIELDS`. If Markdown calendar renames these, it breaks loudly here,
    not silently in the money grid."""
    # `learnt` must be a PLAIN FUNCTION: were it a `cached_property`, `super().learnt(season)` could not be
    # called and the injection would break silently. The expected type is given from outside on purpose
    # (`types.FunctionType`); writing `type(md_game.GamePath.learnt)` would derive the claim from the object
    # itself and could reject no definition — not even the `cached_property` it must reject.
    assert isinstance(vars(md_game.GamePath).get("learnt"), types.FunctionType)
    for name in ("lumoda", "schedule", "w", "_learnt"):
        assert isinstance(vars(md_game.GamePath).get(name), functools.cached_property), name
    assert callable(md_game.run_one) and callable(md_game.read_calibration)
    # The Markdown calendar internals we depend on: if one is renamed the grid breaks here, not hours later
    for name in ("_run_arguments", "_connection"):
        assert callable(getattr(md_game.GamePath, name)), name
    for name in ("_tables_exist", "_plain"):
        assert callable(getattr(md_game, name)), name
    assert callable(metrics._weights)                     # `_window_weight`'s input
    assert constants.CONSUMER in md_game.ARMS and constants.CONTROL in md_game.ARMS
    # `opt` consumes the curve, `rule` does not: where the money measure is built (K5)
    assert md_game.ARMS[constants.CONSUMER].eps is not None
    assert md_game.ARMS[constants.CONTROL].eps is None


def test_referee_cache_does_not_depend_on_the_path():
    """A carried finding (G5): the `referee` cache is **shared** across the five paths (no path in its key),
    i.e. λ is assumed not to depend on the path (Markdown calendar's `GamePath.oracle_input` assumes so
    too), but this had not been tested for paths 1–4.

    It is tested here at every door through which λ **could see** the path: (1) λ is in the world and the
    world is `engine.world(scale)`, with no path in its signature; (2) Markdown calendar's `GamePath.w`
    does not read `self.path`, so the five paths share one world object (the path enters only the
    simulation's demand seed; the identity itself is `test_five_paths_share_one_world`); (3)
    `referee.compute(w, season)` is a function of these two only. If one changes it breaks here; so the
    `referee` cache not being split by path is not an assumption but the code's read structure. The
    `trend` cache key carries no path either (the file name is the same on all five paths)."""
    assert list(inspect.signature(simulation.engine.world).parameters) == ["scale"]
    w_source = inspect.getsource(vars(md_game.GamePath)["w"].func)
    assert "path" not in w_source, w_source
    assert list(inspect.signature(referee.compute).parameters) == ["w", "season"]
    # The inputs of the `trend` cache key too are only the setup and the season: the same file name on all paths
    assert list(inspect.signature(referee._key).parameters) == ["setup", "season"]


@pytest.mark.slow
def test_five_paths_share_one_world(setup):
    """The second half of the Turkish G5 test: the five paths' `GamePath.w` is one object (builds the SMALL
    world)."""
    worlds = [md_game.GamePath(p, setup).w for p in constants.PATHS]
    assert all(d is worlds[0] for d in worlds)


def test_phase_weeks_also_hold_in_ss25():
    """A carried finding (G6): the phase/window weeks were derived from the diagnosis note's **AW24**
    decision day and the same rule was applied to SS25 but not measured there. The structural half is
    here: the rule reproduces AW24's known decision day (9 December 2024) exactly and does not break on
    SS25 — the window and both phases not empty, in order, no negative week, and the decision day inside
    Markdown calendar's free decision window. The weight half (is there really λ0 in the window) is measured
    on the real data, in the accuracy grid."""
    aw = metrics.SEASON_DATES["AW24"][1]
    decision = pd.Timestamp(aw[1]) - pd.Timedelta(days=pd.Timestamp(aw[1]).weekday()
                                                  + 7 * metrics.DECISION_WEEKS_BEFORE)
    assert decision.date() == datetime.date(2024, 12, 9)          # the diagnosis note's decision day
    for season, waves in metrics.SEASON_DATES.items():
        for wave, (launch, markdown, exit_) in waves.items():
            e = metrics.PHASES[season][wave]
            decision = pd.Timestamp(markdown) - pd.Timedelta(days=pd.Timestamp(markdown).weekday()
                                                             + 7 * metrics.DECISION_WEEKS_BEFORE)
            assert decision.weekday() == 0, (season, wave)         # the decision day is a Monday
            assert pd.Timestamp(launch) + pd.Timedelta(days=42) <= decision < pd.Timestamp(markdown), \
                (season, wave)                                     # inside Markdown calendar's free window
            assert 0 <= e.window[0] < e.window[1] <= e.phase1[0], (season, wave)
            assert e.phase1[0] < e.phase1[1] <= e.phase2[0] < e.phase2[1], (season, wave)
            assert e.window[1] - e.window[0] == metrics.WINDOW_WEEKS, (season, wave)


# ---------------------------------------------------------------------------
# The curve cache (the measured 1 ULP problem)
# ---------------------------------------------------------------------------


def test_curve_cache_injects_the_same_bytes(setup, monkeypatch, toy_source_key):
    """The measured problem: `exposure` comes from DuckDB's **parallel** float sum, the summation order
    changes from run to run and part of the rows come out 1 ULP apart (measured 3.33e-16; 218 of 11,652
    rows on SMALL path 0 AW24). E1 and E2a are immune (one is a pandas sum, the other bins), **E2b** uses
    the exposure as a continuous variable, so its curve wobbled by 4.44e-16 and, `Learnt.identity()` being
    a bit-level content digest, the run key changed: in the second pass of the SMALL money grid 7 of the 10
    E2b runs did not come from the cache and were simulated again (the contributions came out exactly the
    same — what wobbles is not the result, only the key).

    The cache closes this: the second call does not compute the curve again, it reads the bytes on disk,
    so the injected `Learnt`'s identity (hence the run key) stays the same."""
    counter = []
    wobble = [0.9]

    def wobbling_make(name, k, exp=None, **options):
        """A maker whose last bit wobbles on every call: imitates E2b's measured behaviour."""
        counter.append(name)
        wobble[0] = np.nextafter(wobble[0], np.inf)
        return curve_table(wobble[0])

    monkeypatch.setattr(curve, "build", wobbling_make)
    given = fake_path_input(0, (SEASON,))
    one = game.get_curves(0, SEASON, ("E2b",), setup, given=given)["E2b"]
    two = game.get_curves(0, SEASON, ("E2b",), setup, given=given)["E2b"]
    assert counter == ["E2b"], "the second call computed again: the cache does not hold"
    assert one.equals(two)
    lt = synthetic_learnt(SEASON)
    assert dataclasses.replace(lt, life_cycle=one).identity() == dataclasses.replace(lt, life_cycle=two).identity()
    # The claim is not empty: without the cache the maker's wobble really would change the identity
    three = wobbling_make("E2b", None)
    assert not one.equals(three)
    assert dataclasses.replace(lt, life_cycle=one).identity() != dataclasses.replace(lt, life_cycle=three).identity()


def test_curve_cache_key_carries_code_and_source(setup, monkeypatch, toy_source_key):
    """The cache key carries the curve code's digest, the path's Lumoda key (v4 fingerprint + library
    versions + Markdown calendar's simulation code), the scale, the path, the season, the arm and the E2a
    options. When one changes the file name changes; otherwise a stale curve would be injected silently."""
    source = game._source_key(0, setup)
    y = game.curve_path(0, SEASON, "E2b", setup, source)
    assert y.name.startswith(f"E2b_{SEASON}_p0_") and y.suffix == ".parquet"
    assert y.parent == Path(setup.output) / "curves"
    others = [game.curve_path(1, SEASON, "E2b", setup, source),            # path
              game.curve_path(0, "AW24", "E2b", setup, source),            # season
              game.curve_path(0, SEASON, "E2a", setup, source),            # arm
              game.curve_path(0, SEASON, "E2b", setup, source + "x"),      # source
              game.curve_path(0, SEASON, "E2a_b2_t50", setup, source)]     # E2a options
    assert len({str(v) for v in [*others, y]}) == len(others) + 1
    # The sweep's default cell is the default E2a itself: it shares the same digest (the same curve).
    # This holds only while `curve`'s defaults equal `constants`'; that is tested too.
    sig = inspect.signature(curve.e2a_stratified).parameters
    assert sig["bin_count"].default == constants.EXPOSURE_BINS
    assert sig["threshold"].default == constants.EXPOSURE_THRESHOLD
    assert game.curve_path(0, SEASON, "E2a_b4_t200", setup, source).name.rsplit("_", 1)[1] == \
        game.curve_path(0, SEASON, "E2a", setup, source).name.rsplit("_", 1)[1]
    assert game.curve_path(0, SEASON, "E2a_b2_t200", setup, source).name.rsplit("_", 1)[1] != \
        game.curve_path(0, SEASON, "E2a", setup, source).name.rsplit("_", 1)[1]
    # The code digest: the list is complete (a new curve module must not silently fall out of scope) and
    # every module enters the digest. The English list adds `ordering` (the canonical label order the
    # curve side sorts by; the Turkish code sorts with the language itself).
    assert {m.__name__.rsplit(".", 1)[-1] for m in game.CURVE_MODULES} == \
        {"constants", "datatypes", "ordering", "records", "exposure", "curve", "referee"}
    before = game.curve_code_digest()
    for i in range(len(game.CURVE_MODULES)):
        missing = game.CURVE_MODULES[:i] + game.CURVE_MODULES[i + 1:]
        assert game.curve_code_digest(missing) != before, game.CURVE_MODULES[i].__name__
    # Markdown calendar's learning code is in the digest too (E1 is its product)
    monkeypatch.setattr(learning, "_code_digest", lambda *a, **k: "FAKE")
    assert game.curve_code_digest() != before


@pytest.mark.slow
def test_source_key_is_the_lumoda_key(setup):
    """The real `_source_key` (the faked one above stands in for it): the path's Lumoda key prefix, without
    running, different per path (builds the SMALL world)."""
    k0, k1 = game._source_key(0, setup), game._source_key(1, setup)
    assert len(k0) == 16 and k0 != k1
    lum = simulation.prepare(simulation.lumoda_name(0), None, 0, setup.scale, parameters={},
                             rpt_schedule=None, n_days=setup.n_days)
    assert k0 == lum.key[:16]


def test_accuracy_grid_opens_no_connection_with_cached_curves(setup, monkeypatch, toy_source_key):
    """With the curves cached the accuracy grid **never** opens the published connection (~8 min per path
    on FULL). The money grid must open it (the other fields of `Learnt` come from the learning), so the
    `curves_cached` short cut is used only here."""
    monkeypatch.setattr(game, "get_trend", lambda path, season, setup=None: toy_trend(season))
    monkeypatch.setattr(curve, "build", lambda name, k, exp=None, **o: curve_table(0.9, length=24))
    monkeypatch.setattr(referee, "e3_oracle", lambda path, season, setup=None: curve_table(0.85, length=24))
    input_calls = []

    def counting(path, seasons=constants.TEST_SEASONS, setup=None, P=None):
        input_calls.append(int(path))
        return fake_path_input(path, seasons)

    monkeypatch.setattr(game, "path_input", counting)
    arms = ("E1", "E2b", "E3")
    assert not game.curves_cached(0, ("AW24",), arms, setup)
    game.accuracy_grid(paths=(0,), seasons=("AW24",), arms=arms, setup=setup)
    assert input_calls == [0]
    assert game.curves_cached(0, ("AW24",), arms, setup)
    game.accuracy_grid(paths=(0,), seasons=("AW24",), arms=arms, setup=setup)
    assert input_calls == [0], "the second pass built the input again (opened the connection)"


@pytest.mark.data
@pytest.mark.slow
def test_inherited_base_learning_equals_markdowns(setup):
    """The base `Learnt` `path_input` gives must be **field by field** the one Markdown calendar's own
    `GamePath.learnt` returns: the money grid skips the parent's learning step (so the published form is
    built once per path) and that is right only while both call `learning.learn` with the same arguments.
    If one (end, source identity, cache) drifted, the injected base would silently differ from Markdown
    calendar's. Real learning runs in the SMALL world.

    Measured (paths 0 and 2, both seasons): the identities are the same, no field drifts."""
    for p in (0, 2):
        Y = md_game.GamePath(p, setup)
        given = game.path_input(p, constants.TEST_SEASONS, setup)
        for s in constants.TEST_SEASONS:
            a, b = Y.learnt(s), given.season_learnt[s]
            assert a is not b
            for f in dataclasses.fields(Learnt):
                x, y = getattr(a, f.name), getattr(b, f.name)
                if isinstance(x, pd.DataFrame):
                    assert x.equals(y), (p, s, f.name)
                else:
                    assert x == y, (p, s, f.name)
            assert a.identity() == b.identity(), (p, s)


# ---------------------------------------------------------------------------
# The money grid: THE PUBLISHED COMPOSITION (four arms + the rule control)
# ---------------------------------------------------------------------------


def write_calibration(setup) -> dict:
    """A fake `calibration.json` for the SMALL grid (the real 18-run calibration is not run in a test)."""
    ia_game.write_json(setup.calibration_path,
                       {"scale": setup.scale, "rule": {"alpha": 1.0}, "uniform": {"rate": 0.40}})
    return md_game.read_calibration(setup)


@pytest.fixture
def published_setup(tmp_path, fake_curves):
    """Its own folder for running the published composition: the run cache and `game.json` must not mix
    with the other tests (these tests run the `rule` arm and the calibration too)."""
    o = md_game.Setup(scale="small", cache=tmp_path / "runs", output=tmp_path / "output",
                      learning=tmp_path / "learning")
    write_calibration(o)
    return o


@pytest.mark.slow
def test_money_grid_published_composition(published_setup):
    """**The composition the money grid will really run**: the four curve arms (`constants.MONEY_ARMS`) and
    the `rule` control together. The narrowed tests (`control=False`, one arm) never entered the body of
    `cost_record` — with `arms != MONEY_ARMS` it short-cuts to a `{"note": ...}` — so the headline's
    build-up (the `metrics`→`contribution` and `side_effects`→`revenue_gap_non_test` key names,
    `_contribution_table`'s shape over the `totals_record` output) was guarded by no claim. Worse, that
    code path runs in the 5-hour grid only after a season's five paths are all done; a `KeyError` there
    would bring down the headline after every simulation had finished.

    One path × one season runs here: `cost[season]` must be a real dict (not a note, not None), the `rule`
    run must enter the record and the `rule` arm must never touch `learnt` (called after
    `choose_arm("", {})` it would raise `KeyError`)."""
    o = published_setup
    k = game.money_grid(paths=(0,), seasons=(SEASON,), arms=constants.MONEY_ARMS, setup=o, control=True)
    expected = {"lumoda", "rule_" + SEASON} | {a + "_opt_" + SEASON for a in constants.MONEY_ARMS}
    assert set(k["runs"]) == expected
    rule = k["runs"]["rule_" + SEASON]
    assert rule["arm"] == constants.CONTROL and rule["parameters"]["alpha"] == 1.0
    assert "curve" not in rule and "curve_identity" not in rule          # the control arm sees no curve
    assert set(k["totals"]["0"]) == {*constants.MONEY_ARMS, constants.CONTROL, md_game.LUMODA}
    # The BODY of `cost_record`: not a note, not None, the headline and the two corrections in their own keys
    b = k["cost"][SEASON]
    assert isinstance(b, dict) and "note" not in b, b
    assert set(b) == {"e3_minus_e1", "e2a_minus_e1", "e2b_minus_e1", "side_effects"}
    for name in ("e3_minus_e1", "e2a_minus_e1", "e2b_minus_e1"):
        assert set(b[name]) == {"median", "path_gaps", "direction", "direction_count", "path_count"}
        assert b[name]["path_count"] == 1 and list(b[name]["path_gaps"]) == ["0"]
        assert math.isfinite(b[name]["median"])
    assert b["side_effects"] is not None and math.isfinite(b["side_effects"]["e3_minus_e1"]["median"])
    # The headline really is E3 − E1: built by hand from the record's contributions and compared (with
    # wrong key names `cost_record` would either break or give another number)
    contribution = {a: k["runs"][a + "_opt_" + SEASON]["metrics"]["contribution"] for a in constants.MONEY_ARMS}
    assert b["e3_minus_e1"]["median"] == pytest.approx(contribution["E3"] - contribution["E1"])
    assert b["e2a_minus_e1"]["median"] == pytest.approx(contribution["E2a"] - contribution["E1"])
    assert b["e2b_minus_e1"]["median"] == pytest.approx(contribution["E2b"] - contribution["E1"])
    side = {a: k["runs"][a + "_opt_" + SEASON]["side_effects"]["revenue_gap_non_test"]
            for a in constants.MONEY_ARMS}
    assert b["side_effects"]["e3_minus_e1"]["median"] == pytest.approx(side["E3"] - side["E1"])
    # The two seasons' total is not required with one season: with a missing arm-path it stays `None`
    # (a half grid must not silently print a wrong headline)
    assert k["cost"]["total"] is not None


def test_money_grid_does_not_write_calibration_to_markdown(published_setup, monkeypatch):
    """`ensure_calibration` → `md_game.calibrate(setup)` is the one path that gives Markdown calendar's
    **own writer** a `Setup`, and it was outside the Markdown-tree test. Here that branch really runs
    (`calibration.json` is deleted so it enters the `FileNotFoundError` branch), Markdown calendar's tree is
    checked unchanged and the second call is shown not to run the 18 runs again."""
    o = published_setup
    Path(o.calibration_path).unlink()
    calls = []

    def fake_calibration(setup, *a, **k):
        calls.append(setup)
        ia_game.write_json(setup.calibration_path,
                           {"scale": setup.scale, "rule": {"alpha": 1.0}, "uniform": {"rate": 0.40}})
        return {}

    monkeypatch.setattr(md_game, "calibrate", fake_calibration)
    md = environment_module.markdown_output()
    before = {y: tree(y) for y in (md, simulation.RUN_DIR, Path(simulation.PACKAGE_ROOT))}
    cal = game.ensure_calibration(o)
    assert cal == {"rule": 1.0, "uniform": 0.40}
    assert [x.output for x in calls] == [o.output], "the calibration did not run into the case's output"
    assert {y: tree(y) for y in before} == before, "Markdown calendar's tree changed"
    assert game.ensure_calibration(o) == cal and len(calls) == 1      # the second reads the file


@pytest.mark.slow
def test_money_grid_summariser_error_does_not_stop_the_grid(published_setup, monkeypatch, caplog):
    """The run record is written to disk **first**, the summarisers (`totals_record`, `cost_record`,
    `_curve_overlap`) after it and their errors are swallowed: a reporting error cannot stop a 5-hour grid
    and lose the finished runs' record. The earlier order (`runs[name] = r` → three summarisers →
    `write_json`) threw away both the last run's record and the rest of the grid on an exception."""
    o = published_setup

    def breaking(*a, **k):
        raise KeyError("summariser error (fake)")

    monkeypatch.setattr(game, "cost_record", breaking)
    with caplog.at_level(logging.ERROR, logger=game.LOG.name):
        k = game.money_grid(paths=(0,), seasons=(SEASON,), arms=("E1", "E2a"), setup=o, control=False)
    names = {"lumoda", "E1_opt_" + SEASON, "E2a_opt_" + SEASON}
    assert set(k["runs"]) >= names, "the summariser error stopped the grid"
    on_disk = json.loads(Path(o.game_path).read_text(encoding="utf-8"))
    assert set(on_disk["runs"]) >= names, "the finished runs were not written to disk"
    assert "summary could not be built" in caplog.text and "KeyError" in caplog.text
    assert k.get("summary_error") and "cost" in k["summary_error"]


def test_curve_cache_recomputes_a_broken_file(monkeypatch, tmp_path, toy_source_key):
    """A half-written or broken cache file must **not corrupt** the injected curve: if it cannot be read
    the curve is computed again and the file is overwritten in its sound form. Writing is atomic (a
    temporary file + replace), so a hard-killed grid leaves no half file either; this test checks the
    second line of defence (reading withstands a broken file)."""
    o = md_game.Setup(scale="small", cache=tmp_path / "runs", output=tmp_path / "output",
                      learning=tmp_path / "learning")
    counter = []

    def counting_make(name, k, exp=None, **options):
        counter.append(name)
        return curve_table(0.9)

    monkeypatch.setattr(curve, "build", counting_make)
    given = fake_path_input(0, (SEASON,))
    one = game.get_curves(0, SEASON, ("E2b",), o, given=given)["E2b"]
    y = game.curve_path(0, SEASON, "E2b", o, game._source_key(0, o))
    assert y.exists() and counter == ["E2b"]
    # Atomic writing: no half-written temporary file in the folder (the name pattern of `_write_curve`)
    assert not list(y.parent.glob(".*writing*"))
    y.write_bytes(b"this is not a parquet")                 # a broken file
    two = game.get_curves(0, SEASON, ("E2b",), o, given=given)["E2b"]
    assert counter == ["E2b", "E2b"], "the broken file did not trigger a recomputation"
    assert two.equals(one) and pd.read_parquet(y).equals(one)   # the file is repaired
    # The third call now comes from the cache
    game.get_curves(0, SEASON, ("E2b",), o, given=given)
    assert counter == ["E2b", "E2b"]


@pytest.mark.slow
def test_money_grid_finished_run_on_disk_even_if_interrupted(published_setup, monkeypatch):
    """The summarisers' errors are swallowed (`except Exception`) but an interruption that **cannot** be
    swallowed (`KeyboardInterrupt`, `SystemExit`: `BaseException`) stops the grid. Even then the finished
    run's record must be on disk — exactly what writing the record **before** the summary defends.
    (`except Exception` alone does not defend this: the interruption skips it.)"""
    o = published_setup

    def interrupting(*a, **k):
        raise KeyboardInterrupt("interrupted by hand (fake)")

    monkeypatch.setattr(game, "totals_record", interrupting)
    with pytest.raises(KeyboardInterrupt):
        game.money_grid(paths=(0,), seasons=(SEASON,), arms=("E1",), setup=o, control=False)
    on_disk = json.loads(Path(o.game_path).read_text(encoding="utf-8"))
    assert "lumoda" in on_disk["runs"], "on an interruption the finished run's record was not written to disk"
    assert on_disk["runs"]["lumoda"]["key"]


# ---------------------------------------------------------------------------
# `cost_record`'s key names (synthetic: no simulation)
# ---------------------------------------------------------------------------


def cost_input(contribution: dict, revenue: dict, side: dict, season: str = SEASON, path: int = 0) -> tuple:
    """Four made-up arm records: `(runs, totals)`, in the smallest shape `cost_record` needs. The
    `contribution`, `total_revenue` and `side_effects` spreads are given **different from one another**."""
    runs, totals = {}, {str(path): {}}
    for arm in constants.MONEY_ARMS:
        name = game.run_name(path, constants.CONSUMER, season, arm)
        measure = {"contribution": float(contribution[arm]), "total_revenue": float(revenue[arm]),
                   "gross_profit": float(revenue[arm]) - 1.0, "supply_cost": 1.0}
        side_block = {"revenue_gap_non_test": float(side[arm]), "revenue_non_test_lumoda": 10.0}
        runs[name] = {"name": name, "path": path, "arm": constants.CONSUMER, "season": season,
                      "metrics": measure, "side_effects": side_block, "curve": arm}
        totals[str(path)][arm] = {"metrics": measure, "side_effects": side_block, "valid": True,
                                  "runs": [name]}
    return runs, totals


def test_cost_record_reads_contribution_not_revenue():
    """**Carried over from Task 7 (M15).** `cost_record` builds the headline from `metrics["contribution"]`.
    No end-to-end claim can tell it apart from `metrics["total_revenue"]`: by Markdown calendar's R4 the
    supply (`supply_cost`) is **byte-equal** across the arms, so the contribution gap = the revenue gap and
    the two keys give the same number in a real run (measured: an equivalent mutant). The key name was
    therefore pinned only up to that equivalence class.

    Here `cost_record` is called with a plain `runs` dict and the four made-up arm records' `contribution`
    and `total_revenue` spreads are given **different on purpose**: if the key name changes the headline
    becomes another number. No simulation, no 3 minutes — it bites in a second."""
    contribution = {"E1": 100.0, "E2a": 110.0, "E2b": 90.0, "E3": 150.0}
    revenue = {"E1": 1000.0, "E2a": 1500.0, "E2b": 1200.0, "E3": 1100.0}
    side = {"E1": 5.0, "E2a": 9.0, "E2b": 1.0, "E3": 40.0}
    runs, totals = cost_input(contribution, revenue, side)
    b = game.cost_record(runs, totals, (0,), (SEASON,), constants.MONEY_ARMS)
    assert "note" not in b[SEASON], b[SEASON]
    for season in (SEASON, "total"):
        for key, arm in (("e3_minus_e1", "E3"), ("e2a_minus_e1", "E2a"), ("e2b_minus_e1", "E2b")):
            expected = contribution[arm] - contribution["E1"]
            revenue_gap = revenue[arm] - revenue["E1"]
            assert expected != revenue_gap, "the fixture does not discriminate"
            assert b[season][key]["median"] == pytest.approx(expected), (season, key)
            assert b[season][key]["median"] != pytest.approx(revenue_gap)
            # The SIDE EFFECT is in its own key and is not the headline's number
            assert b[season]["side_effects"][key]["median"] == pytest.approx(side[arm] - side["E1"])
            assert b[season]["side_effects"][key]["median"] != pytest.approx(expected)


def test_cost_record_missing_arm_is_not_silent():
    """If an arm's record is missing the season's cost stays `None` (a half grid must not print a wrong
    headline) and `total` is not built either."""
    contribution = {"E1": 100.0, "E2a": 110.0, "E2b": 90.0, "E3": 150.0}
    runs, totals = cost_input(contribution, contribution, contribution)
    del runs[game.run_name(0, constants.CONSUMER, SEASON, "E2b")]
    del totals["0"]["E2b"]
    b = game.cost_record(runs, totals, (0,), (SEASON,), constants.MONEY_ARMS)
    assert b[SEASON] is None and b["total"] is None
