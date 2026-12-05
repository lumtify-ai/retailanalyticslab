"""`initial_allocation.game` and `initial_allocation.paths`: the grid's names and budget, resolution and
signature (the same run under two names), the best choice, the demo map; wiring in the SMALL world
(building the arm → the parameters of `engine.run` → the clipping check → measurement → `game.json`,
resuming where it stopped) and the calibration runner.

The SMALL tests really run the engine: the full window (game season SS25, ~10 s a run) or a short run
(300 days, SS23; the clipping check). The cache and outputs in a temporary folder.

The cluster arms need the English port of the Store Clustering case (`store_clustering`); their tests
skip without it.
"""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from initial_allocation import calibration, constants, engine, game, metrics, paths, source
from initial_allocation.policy import EqualArm, Settings

CAL = {"min_count": 80, "forecast_parameters": {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 400,
                                                "min_child_samples": 100},
       "cap": True, "gamma": 2.0, "uncertainty_measure": "lookalike_forecast_divergence",
       "uncertainty_spearman": 0.107, "tbar": 0.3}
CHOICE = {"arm": "forecast", "cap": False, "name": "share_forecast_uncapped"}     # Ruling R43: the uncapped best
# The ~10 clustered stores of the SMALL world do not fit the recommendation's rule (k ≥ 3, the smallest
# cluster ≥ 3) (Setup.cluster_recommendation)
SMALL_RECOMMENDATION = {"k_range": range(2, 6), "smallest": 2}
# the cluster share's choice without runs (by hand in the test; the real one in output/cluster_calibration.json):
# little history in SMALL, a fine level
CLUSTER_CAL = {"season": "SS24", "decision_day": "2024-02-09",
               "choice": {s: {"start": b, "min_count": 3, "wape": None}
                          for s, b in zip(game.CLUSTER_STRUCTURES, (0, 2, 3, 0, 1))}}
_NO_CLUSTERING = "the cluster arms need the English port of the Store Clustering case (store_clustering)"


def _clustering():
    return pytest.importorskip("store_clustering", reason=_NO_CLUSTERING)


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


def test_grid_names_unique():
    """Run names are unique across every block and path; they fit a file name; path 0's path arms are
    in the grid."""
    names = [s.name for b in game.GRID.values() for s in b]
    assert len(names) == len(set(names))
    path_names = [s.name for p in range(1, constants.PATH_COUNT) for _, s in game.path_list(p, CAL)]
    assert len(path_names) == len(set(path_names)) and not set(path_names) & set(names)
    assert all(engine._NAME_PATTERN.match(a) for a in names + path_names)
    assert [s.name for _, s in game.path_list(0, CAL)] == ["lumoda", "share_equal", "share_lookalike_uncapped",
                                                          "share_forecast_uncapped", "share_oracle", "cluster_ml",
                                                          "cluster_hidden", "cluster_k3"]
    # on the paths lookalike and forecast are uncapped (R44), whatever the calibration's cap; the same
    # resolution as path 0
    for p in range(constants.PATH_COUNT):
        for cal in (CAL, {**CAL, "cap": True}):
            c = {k: game.resolve(s, cal, None) for k, s in game.path_list(p, cal)}
            assert c["lookalike"]["cap"] is False and c["forecast"]["cap"] is False, p
            assert all(v["path"] == p and v["hold"] == 0.0 for v in c.values())
    y0 = {k: {**game.resolve(s, CAL, None), "path": 1} for k, s in game.path_list(0, CAL)}
    assert y0 == {k: game.resolve(s, CAL, None) for k, s in game.path_list(1, CAL)}
    assert list(game.GRID) == list(game.BLOCK_ORDER)
    hold = game.GRID["hold"]
    assert {(s.arm, s.hold, s.repl) for s in hold} == {
        (k, t, r) for k in ("lumoda_hold", "best") for t in constants.HOLD_LEVELS for r in ("lumoda", "ros")}
    assert game.GRID["equivalence"][0].name == "lumoda" and game.GRID["fixed_schedule"][0].name == "lumoda_scheduled"
    # matched hold-back: the uncapped arm, t from the record of the source (the same arm's capped share run) (R43)
    m = {s.name: s for s in game.GRID["matched"]}
    assert {a: (s.arm, s.cap, s.hold, s.hold_source) for a, s in m.items()} == {
        "matched_lookalike": ("lookalike", False, None, "share_lookalike_capped"),
        "matched_forecast": ("forecast", False, None, "share_forecast_capped")}
    assert all(s.hold_source in {k.name for k in game.GRID["share"]} for s in m.values())
    assert game.BLOCK_ORDER.index("matched") > game.BLOCK_ORDER.index("share")
    # the demo's forecast arms are uncapped
    assert all(s.cap is False for s in game.GRID["demo"] if s.arm in game.CAPPABLE)


def test_grid_budget():
    """Path 0 ≤ 45 run names (the same run under two names counts twice: an upper bound), total ≤ 80 (spec
    §4.5). After R43 37 names (matched 2 added), 3 of them aliases; paths 20. The cluster arms (Store
    Clustering spec §4.4): 5 on path 0 (cluster_k3, Ruling R21), 3 each on paths 1–4 (cluster_k3 too,
    Ruling R23): 42 names, paths 32; new FULL runs 5 + 12 = 17."""
    n = game.run_count()
    assert n["path0"] <= 45 and n["total"] <= 80
    assert (n["path0"], n["paths"], n["total"]) == (42, 32, 74)
    assert n["paths"] == (constants.PATH_COUNT - 1) * (len(game.PATH_ARMS) + len(game.PATH_CLUSTER_ARMS))
    assert len(game.GRID["cluster"]) + (constants.PATH_COUNT - 1) * len(game.PATH_CLUSTER_ARMS) == 17


def test_cluster_block_names():
    """The `cluster` block: cluster_k2 (sales volume grade), cluster_k1 (region), cluster_k3 (region ×
    sales volume grid: Lumoda's groups, Ruling R21), cluster_ml (the recommendation), cluster_hidden (the
    hidden segment, measurement only); all t = 0, uncapped, reactive (the same goods). Their resolutions
    differ from one another and from share_oracle (they are not aliases of the same run); the `cluster`
    field does not enter the other arms' resolution (their signatures do not change). On the paths
    cluster_ml, cluster_hidden and cluster_k3 (Ruling R23); k1, k2 only on path 0."""
    k = {s.name: s for s in game.GRID["cluster"]}
    assert list(k) == ["cluster_k2", "cluster_k1", "cluster_k3", "cluster_ml", "cluster_hidden"]
    assert {a: s.cluster for a, s in k.items()} == {"cluster_k2": "k2", "cluster_k1": "k1", "cluster_k3": "k3",
                                                    "cluster_ml": "ml", "cluster_hidden": "hidden"}
    assert game.BLOCK_ORDER[-1] == "cluster" and set(game.CLUSTER_STRUCTURES) == {"k2", "k1", "k3", "ml", "hidden"}
    assert game.PATH_CLUSTER_ARMS == ("cluster_ml", "cluster_hidden", "cluster_k3")    # k1, k2 only on path 0
    # on path 0 the paths use the grid's RunSpec (cluster_k3's key is the grid's: it opens from the cache)
    path0 = dict(game.path_list(0, CAL))
    assert all(path0[a] == k[a] for a in game.PATH_CLUSTER_ARMS)
    every = game.all_run_specs()
    for cal in (CAL, {**CAL, "cap": True}, {**CAL, "cap": False}):
        c = {a: game.resolve(s, cal, None) for a, s in k.items()}
        assert all(v["arm"] == "cluster" and v["hold"] == 0.0 and v["cap"] is False and v["repl"] == "lumoda"
                   and not v["schedule"] and v["path"] == 0 for v in c.values())
        sigs = {game.signature(v) for v in c.values()} | {game.signature(game.resolve(every["share_oracle"], cal, None))}
        assert len(sigs) == 6
    for a, s in every.items():
        if s.arm != "cluster" and s.hold_source is None:
            assert "cluster" not in game.resolve(s, CAL, CHOICE), a
    assert game.resolve(every["share_equal"], CAL, None) == {"arm": "equal", "base": None, "hold": 0.0, "cap": False,
                                                            "repl": "lumoda", "schedule": False, "path": 0}
    p3 = dict(game.path_list(3, CAL))
    assert p3["cluster_ml"].name == "p3_cluster_ml" and p3["cluster_hidden"].cluster == "hidden" and p3["cluster_ml"].path == 3
    with pytest.raises(ValueError, match="cluster field"):
        game.RunSpec("x", "cluster")
    with pytest.raises(ValueError, match="cluster field"):
        game.RunSpec("x", "equal", cluster="ml")
    with pytest.raises(ValueError, match="unknown"):
        game.RunSpec("x", "cluster", cluster="k9")
    with pytest.raises(ValueError, match="the same goods"):
        game.RunSpec("x", "cluster", cluster="ml", hold=0.15)


def test_cluster_hierarchy_same_as_lookalike():
    """The cluster share's hierarchy is the same as the Initial Allocation lookalike index's (spec §4.4: the
    same form)."""
    _clustering()
    from store_clustering import cluster_share

    from initial_allocation import lookalike

    assert cluster_share.HIERARCHY == lookalike.HIERARCHY and cluster_share.COLUMNS == lookalike.COLUMNS


def test_cluster_calibration_grid():
    """The cluster share's calibration grid without runs is fixed: the hierarchy's first level `start` every
    level (0 the finest … 4 overall only) × the minimum sample threshold the Initial Allocation lookalike
    grid (the R12 pattern). The Turkish edition derives the first from the clustering package at import;
    here it is written out and checked against `store_clustering` when installed."""
    from initial_allocation import lookalike

    assert game.CLUSTER_START_GRID == tuple(range(len(lookalike.HIERARCHY))) == (0, 1, 2, 3, 4)
    assert game.CLUSTER_MIN_COUNT_GRID == calibration.MIN_COUNT_GRID == (3, 5, 10, 20, 40, 80)


def test_cluster_calibration_grid_against_clustering():
    _clustering()
    from store_clustering import cluster_share

    assert game.CLUSTER_START_GRID == tuple(range(len(cluster_share.HIERARCHY)))


def _cal_row(start, min_count, wape, level):
    return {"structure": "ml", "start": start, "min_count": min_count, "wape": wape,
            "level_full": {str(k): v for k, v in level.items()}}


def test_cluster_at_grid_edge():
    """A choice at the edge of the grid and strictly better than its neighbour is "at the edge"; not if
    extending the grid cannot change the result: at the upper edge (the largest min_count) every option is
    already at the overall level, at the lower edge (the smallest min_count) already at the hierarchy's
    first (`start`) level. A tie is not an edge (the Ruling R24/R25 pattern)."""
    s = [_cal_row(0, 40, 0.25, {3: 100, 4: 110}), _cal_row(0, 80, 0.24, {4: 210}),
         _cal_row(1, 40, 0.25, {3: 100, 4: 110}), _cal_row(1, 80, 0.24, {3: 10, 4: 200}),
         _cal_row(3, 3, 0.20, {3: 210}), _cal_row(3, 5, 0.21, {3: 210}),
         _cal_row(2, 3, 0.20, {2: 200, 3: 10}), _cal_row(2, 5, 0.21, {2: 210}),
         _cal_row(4, 3, 0.20, {4: 210}), _cal_row(4, 5, 0.20, {4: 210}),
         _cal_row(0, 10, 0.19, {1: 210}), _cal_row(0, 5, 0.22, {1: 210})]
    edge = lambda b, e: game.cluster_at_grid_edge(s, next(r for r in s if (r["start"], r["min_count"]) == (b, e)))  # noqa: E731
    assert edge(0, 80) is False          # the upper edge but all overall: a larger threshold gives the same share
    assert edge(1, 80) is True           # the upper edge, part at category, better than the neighbour
    assert edge(3, 3) is False           # the lower edge but all at the first level (category): the same
    assert edge(2, 3) is True            # the lower edge, part at a more general level, better than the neighbour
    assert edge(4, 3) is False           # equal to its neighbour
    assert edge(0, 10) is False          # an inner point


def test_clusters_json_structures():
    """FULL path 0's clusters from `clusters.json` in git (Ruling R3): four structures on the scope's same 69
    stores; ML carries the new stores (S027, S041) by the static assignment; the hidden segment comes only
    through the measurement read and equals the ML partition on the clustered stores (Task 7 note: ARI
    1.000), diverging only at S027. An error if the decision day is not the game's."""
    _clustering()
    from store_clustering import game as clustering_game

    y = game.clusters_json_structures("2025-02-07")
    lab, b = y["label"], y["info"]
    assert set(lab) == set(game.CLUSTER_STRUCTURES)
    ids = sorted(lab["k1"].index)
    assert len(ids) == 69 and all(sorted(e.index) == ids for e in lab.values())
    # K3 (the region × sales volume grid, merged cells; Ruling R21) from the rule section of clusters.json, 12 groups
    k3 = clustering_game.read_clusters(measure=False)["rule"]["k3"]["label"]
    assert lab["k3"].astype(str).to_dict() == {m: str(c) for m, c in k3.items()} and b["k3"]["group"] == 12
    assert b["_scope"]["new"] == ["S027", "S041"] and b["_scope"]["clustered"] == 67
    assert {"S027", "S041"} <= set(b["ml"]["new_assignment"]) and b["ml"]["source"] == "clusters.json"
    k = clustering_game.read_clusters(measure=False)
    assert b["ml"]["recommendation_identity"] == k["ml"]["identity"] and clustering_game.HIDDEN_FIELD not in k
    # ML ↔ hidden: every ML cluster is a single segment (except S027)
    ml, hd = lab["ml"].astype(str), lab["hidden"].astype(str)
    match = pd.crosstab(ml.drop("S027"), hd.drop("S027"))
    assert ((match > 0).sum(axis=1) == 1).all() and ((match > 0).sum(axis=0) == 1).all()
    single = match.idxmax(axis=1)
    assert single[ml["S027"]] != hd["S027"]
    with pytest.raises(ValueError, match="decision day"):
        game.clusters_json_structures("2024-02-09")


def test_main_grid_block_cluster(monkeypatch):
    """`python -m initial_allocation.game grid --block cluster` runs the cluster block (the checker's command)."""
    calls = []
    monkeypatch.setattr(game, "keep_awake", lambda: None)
    monkeypatch.setattr(game, "run_all", lambda block, **k: calls.append((block, k)) or {})
    game.main(["grid", "--block", "cluster"])
    assert calls == [("cluster", {"keep": False, "names": None})]
    with pytest.raises(SystemExit):
        game.main(["grid", "--block", "clusters"])


def test_paths_code_digest_covers_the_clustering_package(monkeypatch):
    """The path record's code digest also carries the clustering package's code: on the paths the clusters
    are rebuilt with that package's functions; when the package changes the paths are measured again."""
    _clustering()
    import store_clustering.game as clustering_game

    before = paths.code_digest()
    monkeypatch.setattr(clustering_game, "code_digest", lambda *a, **k: "other")
    assert paths.code_digest() != before


@pytest.mark.data
def test_existing_runs_from_cache(monkeypatch):
    """The cluster arms do not break the Initial Allocation cache (spec §0/14): with the clustering package
    installed and the cluster block added, lumoda, share_equal, share_lookalike_uncapped,
    share_forecast_uncapped, share_oracle are built with today's code and OPEN from the cache (the engine
    cannot run); their keys are the keys before the cluster arms were added (game.json). In English the
    keys are recorded from the run's share block (`game.EXISTING_KEYS`, README); skipped until then."""
    if not game.EXISTING_KEYS:
        pytest.skip("game.EXISTING_KEYS not recorded yet (README, step 2)")
    assert set(game.EXISTING_KEYS) == set(game.EXISTING_KEY_RUNS)

    def no_run(*a, **k):
        raise AssertionError("the engine ran: the run is not in the cache (the key changed)")

    monkeypatch.setattr(engine, "_v4_simulate", no_run)
    cal = calibration.read()
    choice = json.loads((constants.OUTPUT / "choice.json").read_text(encoding="utf-8"))
    G = game.Inputs(0, game.Setup(progress=False), cal)
    every = game.all_run_specs()
    record = json.loads((constants.OUTPUT / "game.json").read_text(encoding="utf-8"))["runs"]
    for name, key in game.EXISTING_KEYS.items():
        k = G.setup.run(0, name, **game.build_policy(every[name], G, cal, choice))
        assert k.from_cache and k.meta["key"] == key == record[name]["key"], name


def test_existing_keys_mechanism():
    """The five runs whose keys the cluster block must not change; the keys themselves are recorded from
    the English run (empty until then; a recorded set names exactly these runs)."""
    assert set(game.EXISTING_KEY_RUNS) <= set(game.all_run_specs())
    assert not game.EXISTING_KEYS or set(game.EXISTING_KEYS) == set(game.EXISTING_KEY_RUNS)


def test_run_spec_checks():
    with pytest.raises(ValueError):
        game.RunSpec("x", "none")
    with pytest.raises(ValueError):
        game.RunSpec("x", "lumoda", hold=0.15)
    with pytest.raises(ValueError):
        game.RunSpec("x", "lumoda", repl="ros")
    with pytest.raises(ValueError, match="matched"):
        game.RunSpec("x", "lookalike", hold=None, cap=True, hold_source="share_lookalike_capped")
    with pytest.raises(ValueError, match="matched"):
        game.RunSpec("x", "equal", hold=None, cap=False, hold_source="share_equal")
    with pytest.raises(ValueError, match="empty"):
        game.RunSpec("x", "lookalike", hold=None)


def test_resolution_and_signature():
    """The best from `choice` (its arm and cap: uncapped in R43), the calibration's cap if cap is empty, the
    cap off in uncappable arms; no hold in uncertainty. The same resolution the same signature:
    hold_best_t00 = the share block's uncapped best, demo_<best>_t15 = hold_best_t15; the others
    differ. A matched hold-back cannot be signed before it is resolved."""
    every = game.all_run_specs()
    mt = {"matched_lookalike": 0.209, "matched_forecast": 0.341}
    every.update({a: replace(every[a], hold=v) for a, v in mt.items()})

    def sig(name, choice=CHOICE, cal=CAL):
        return game.signature(game.resolve(every[name], cal, choice))

    assert sig("hold_best_t00") == sig("share_forecast_uncapped")
    assert sig("hold_best_t00") != sig("share_forecast_capped")
    assert game.resolve(every["hold_best_t15"], CAL, CHOICE)["cap"] is False     # the calibration's cap True
    assert game.resolve(every["hold_best_t15"], CAL, {**CHOICE, "cap": True})["cap"] is True
    assert game.resolve(every["matched_forecast"], CAL, None) == {"arm": "forecast", "base": None, "hold": 0.341,
                                                                 "cap": False, "repl": "lumoda", "schedule": False,
                                                                 "path": 0}
    with pytest.raises(RuntimeError, match="not resolved"):
        game.resolve(game.all_run_specs()["matched_lookalike"], CAL, None)
    assert sig("demo_forecast_t15") == sig("hold_best_t15")
    lookalike = {**CHOICE, "arm": "lookalike"}
    assert sig("demo_lookalike_t30", lookalike) == sig("hold_best_t30", lookalike)
    assert sig("demo_forecast_t15", lookalike) != sig("hold_best_t15", lookalike)
    assert sig("share_forecast_uncapped") != sig("share_forecast_capped")
    assert sig("share_equal") != sig("fixed_equal") != sig("hold_lumoda_t00")
    c = game.resolve(every["uncertainty"], CAL, CHOICE)
    assert c == {"arm": "uncertainty", "base": "forecast", "hold": None, "cap": False, "repl": "lumoda",
                 "schedule": False, "path": 0}
    assert game.resolve(every["share_oracle"], CAL, None)["cap"] is False
    # the fixed schedule's lookalike and forecast are uncapped (R46), with the calibration's cap on too;
    # they differ from their reactive counterpart share_*_uncapped only in the schedule
    for k in ("lookalike", "forecast"):
        cs = game.resolve(every[f"fixed_{k}"], {**CAL, "cap": True}, None)
        assert cs["cap"] is False and cs["schedule"] is True
        assert {**cs, "schedule": False} == game.resolve(every[f"share_{k}_uncapped"], CAL, None)
    with pytest.raises(RuntimeError, match="best"):
        game.resolve(every["hold_best_t15"], CAL, None)
    sigs = {sig(a) for a in every}
    assert len(sigs) == len(every) - 3                 # 3 names are the second name of the same run


def _record(name, arm, cap, a, left):
    return name, {"group": "share", "resolution": {"arm": arm, "cap": cap, "hold": 0.0, "schedule": False,
                                                   "repl": "lumoda"}, "key": name,
                  "metrics": {"availability": a, "season_end_leftover_pct": left}}


def test_make_choice():
    """Uncapped lookalike and forecast (R43; whatever the calibration's cap); if the availability gap is
    under 0.3 points the one with less left over wins; capped arms and other arms are not candidates."""
    k = dict([_record("share_lookalike_uncapped", "lookalike", False, 75.0, 24.0),
              _record("share_forecast_uncapped", "forecast", False, 75.2, 25.0),
              _record("share_forecast_capped", "forecast", True, 80.0, 20.0),
              _record("share_equal", "equal", False, 90.0, 10.0)])
    s = game.make_choice(k, CAL)
    assert (s["arm"], s["name"], s["cap"]) == ("lookalike", "share_lookalike_uncapped", False)
    k["share_forecast_uncapped"]["metrics"]["availability"] = 75.4
    assert game.make_choice(k, CAL)["name"] == "share_forecast_uncapped"
    assert game.make_choice(k, {**CAL, "cap": False})["name"] == "share_forecast_uncapped"
    del k["share_lookalike_uncapped"]
    with pytest.raises(RuntimeError, match="missing"):
        game.make_choice(k, CAL)


def test_uncertainty_gamma():
    """If the measure's Spearman is ≤ 0 (or missing) γ = 0: the uncertainty arm holds a fixed t̄."""
    assert game.uncertainty_gamma(CAL) == 2.0
    assert game.uncertainty_gamma({**CAL, "uncertainty_spearman": 0.0}) == 0.0
    assert game.uncertainty_gamma({**CAL, "uncertainty_spearman": -0.2}) == 0.0
    assert game.uncertainty_gamma({**CAL, "uncertainty_spearman": None}) == 0.0
    assert game.uncertainty_gamma({**CAL, "uncertainty_spearman": float("nan")}) == 0.0


def test_demo_map():
    every = game.all_run_specs()
    runs = {}
    for name in ("lumoda", "share_equal", "share_lookalike_capped", "share_lookalike_uncapped",
                 "share_forecast_capped", "share_forecast_uncapped",
                 "hold_lumoda_t15", "hold_lumoda_t30", "hold_best_t15", "hold_best_t30", "hold_best_t15_ros",
                 "demo_equal_t15", "demo_equal_t30", "demo_lookalike_t15", "demo_lookalike_t30", "fixed_equal"):
        runs[name] = {"resolution": game.resolve(every[name], CAL, CHOICE)}
    h = game.demo_map(runs, CAL)
    assert h["lumoda"] == {"0": "lumoda", "0.15": "hold_lumoda_t15", "0.3": "hold_lumoda_t30"}
    assert h["equal"] == {"0": "share_equal", "0.15": "demo_equal_t15", "0.3": "demo_equal_t30"}
    assert h["lookalike"] == {"0": "share_lookalike_uncapped", "0.15": "demo_lookalike_t15", "0.3": "demo_lookalike_t30"}
    assert h["forecast"] == {"0": "share_forecast_uncapped", "0.15": "hold_best_t15", "0.3": "hold_best_t30"}


def test_demand_seed():
    assert game.demand_seed(0) is None
    assert game.demand_seed(3) == constants.DEMAND_SEED_BASE + 3


def test_paths_summarise():
    path = {str(p): {"runs": {k: {"metrics": {o: float(p + i) for o in paths.SUMMARY_METRICS + tuple(
        paths.HIGHER_IS_BETTER)}} for i, k in enumerate(game.PATH_ARMS)}} for p in range(3)}
    s = paths.summarise(path)
    assert s["arms"]["forecast"]["availability"] == {"min": 3.0, "median": 4.0, "max": 5.0, "n": 3}
    assert s["ahead"]["forecast|lumoda"]["availability"] == 3 and s["ahead"]["forecast|lumoda"]["lost_sales_rate"] == 0


def test_paths_arm_order_is_the_turkish_order():
    """The summary lists the arms as the Turkish edition (the Turkish short names sorted as text), not
    by their English names."""
    turkish = {"lumoda": "lumoda", "esit": "equal", "benzer": "lookalike", "tahmin": "forecast", "kahin": "oracle",
               "kume_ml": "cluster_ml", "kume_gizli": "cluster_hidden", "kume_k3": "cluster_k3"}
    assert paths.ARM_ORDER == tuple(turkish[t] for t in sorted(turkish))
    assert set(paths.ARM_ORDER) == set(game.PATH_ARMS) | set(game.PATH_CLUSTER_ARMS)
    path = {"0": {"runs": {k: {"metrics": {o: 1.0 for o in paths.SUMMARY_METRICS + tuple(paths.HIGHER_IS_BETTER)}}
                           for k in reversed(paths.ARM_ORDER)}}}
    assert list(paths.summarise(path)["arms"]) == list(paths.ARM_ORDER)


# ---------------------------------------------------------------------------
# SMALL world: wiring
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A full-window SMALL piece of the grid (SS25): the equivalence block (`run_all`), then the chosen run
    specs with `run_one` (learning from the published form of the path's lumoda run)."""
    d = tmp_path_factory.mktemp("game_small")
    setup = game.Setup(scale="small", cache=d / "runs", output=d / "output", cluster_recommendation=SMALL_RECOMMENDATION)
    game.run_all("equivalence", setup, CAL)
    G = game.Inputs(0, setup, CAL, cluster_calibration=CLUSTER_CAL)
    every = game.all_run_specs()
    runs = {"lumoda": G.lumoda}
    records = {}
    for name in ("share_equal", "share_oracle", "share_forecast_capped", "share_forecast_uncapped",
                 "hold_lumoda_t15_ros", "fixed_equal", "uncertainty"):
        k, e = game.run_one(every[name], G, CAL, CHOICE)
        runs[name], records[name] = k, e
    return SimpleNamespace(setup=setup, G=G, runs=runs, records=records, folder=d)


def test_small_wiring(small):
    """The arm is built and goes to `engine.run` with the right hooks and identity; the engine does not clip
    the arms, it clips Lumoda; the metrics are complete."""
    k, e = small.runs, small.records
    assert k["lumoda"].meta["types"] == {} and k["lumoda"].meta["parameters"] == {}
    assert k["share_equal"].meta["types"] == {"initial_allocation": "initial_allocation.policy.EqualArm"}
    assert k["hold_lumoda_t15_ros"].meta["types"] == {
        "initial_allocation": "initial_allocation.policy.LumodaHoldArm",
        "replenishment": "initial_allocation.policy.RosReplenishment"}
    assert set(k["fixed_equal"].meta["types"]) == {"initial_allocation", "rpt", "markdown"}
    p = k["hold_lumoda_t15_ros"].meta["policies"]
    assert p["initial_allocation"]["parameters"]["settings"] == {"season": "SS25", "hold": 0.15, "cap": False,
                                                                 "min_display": False}
    assert p["replenishment"]["parameters"]["season"] == "SS25"
    fc = k["share_forecast_capped"].meta["policies"]["initial_allocation"]["parameters"]
    assert fc["settings"]["cap"] is True and fc["forecaster"] == small.G.forecaster.identity
    unc = k["uncertainty"].meta["policies"]["initial_allocation"]["parameters"]
    assert unc["base"]["arm"] == "forecast" and len(unc["t_o"]) == len(small.G.options)
    assert unc["base"]["settings"]["cap"] is False                        # the uncapped best (R43)
    t = np.array([v for _, v in unc["t_o"]])
    assert t.min() >= 0 and t.max() <= 2 * constants.UNCERTAINTY_TBAR + 1e-12
    assert k["share_oracle"].meta["policies"]["initial_allocation"]["parameters"]["arm"] == "oracle"
    for name, record in e.items():
        assert record["metrics"]["clipped_units"] == 0.0, name
        assert record["resolution"] == game.resolve(game.all_run_specs()[name], CAL, CHOICE)
    lum = json.loads(small.setup.game_path.read_text(encoding="utf-8"))["runs"]["lumoda"]["metrics"]
    assert lum["clipped_units"] > 0                       # the engine clips Lumoda's packs
    assert set(lum) == set(e["share_equal"]["metrics"])
    assert {f"left_in_dc_size_{b}" for b in range(1, 6)} <= set(lum)
    # at t = 0.15 less of U goes; the same customer flow: demand not the same (price), orders not the same (RPT)
    assert e["hold_lumoda_t15_ros"]["metrics"]["initial_allocation_units"] < lum["initial_allocation_units"]
    # fixed schedule: the same RPT units as lumoda's
    assert e["fixed_equal"]["metrics"]["rpt_units"] == lum["rpt_units"]


def test_small_early_demand_the_same_across_arms(small):
    """The oracle's assumption in SMALL: whatever the allocation, replenishment and schedule, the primary
    demand in the early window is the same cell-day by cell-day (the data test checks the same on FULL)."""
    w, h = small.G.w, small.G.cmap
    a = metrics.early_cell_days(small.runs["lumoda"], w, h)
    assert len(a) > 1000
    for name in ("share_equal", "hold_lumoda_t15_ros", "fixed_equal", "uncertainty"):
        pd.testing.assert_frame_equal(metrics.early_cell_days(small.runs[name], w, h), a, obj=name)
    e = metrics.early_primary_demand(small.runs["lumoda"], w, h)
    assert set(small.G.oracle) == set(zip(e["option_id"], e["store_id"]))


def test_small_resumes(small, monkeypatch):
    """The second call does not run or measure (the cache + the measure code in game.json); the progress
    file records every run."""
    def no_measure(*a, **k):
        raise AssertionError("measured again")

    monkeypatch.setattr(metrics, "compute", no_measure)
    result = game.run_all("equivalence", small.setup, CAL)
    assert result["lumoda"].from_cache
    rows = [json.loads(s) for s in small.setup.progress_path.read_text(encoding="utf-8").splitlines()]
    assert [s["name"] for s in rows if s["name"] == "lumoda"] == ["lumoda", "lumoda"]
    assert rows[-1]["from_cache"] is True
    d = json.loads(small.setup.game_path.read_text(encoding="utf-8"))
    assert d["runs"]["lumoda"]["group"] == "equivalence" and d["season"] == "SS25"
    assert d["demo"]["lumoda"]["0"] == "lumoda"


def test_small_alias(small):
    """A second name with the same resolution is not run: its record is tied to the first through `same_as`."""
    setup = small.setup
    record = json.loads(setup.game_path.read_text(encoding="utf-8"))
    for name, e in small.records.items():
        record["runs"][name] = {"group": "share", **e}
    game.write_json(setup.game_path, record)
    game.write_json(setup.choice_path, CHOICE)
    s = game.RunSpec("hold_best_t00", "best")
    old = dict(game.GRID)
    try:
        game.GRID["demo"] = (s,)
        game.run_all("demo", setup, CAL, inputs=small.G)
    finally:
        game.GRID.clear()
        game.GRID.update(old)
    d = json.loads(setup.game_path.read_text(encoding="utf-8"))["runs"]
    assert d["hold_best_t00"]["same_as"] == "share_forecast_uncapped"
    assert d["hold_best_t00"]["key"] == d["share_forecast_uncapped"]["key"]
    assert not list((small.folder / "runs").glob("hold_best_t00_*"))


def _expected_matched(run, w):
    """An independent calculation in the test: 1 − Σ (packs × pack units) shipped ÷ Σ U × pack units."""
    from initial_allocation.apportion import pack_units

    r = run.logs["initial_allocation"]
    opt = set(source.game_options(w, "SS25").tolist())
    U = shipped = 0
    for o, g in r[r["arm"] & r["arg0"].isin(opt)].groupby("arg0"):
        pk = pack_units(w, int(o))
        U += int(g["U"].iloc[0]) * pk
        shipped += int(g["value"].sum()) * pk
    return round(1 - shipped / U, 3), U, shipped


def test_small_matched_hold(small):
    """The matched hold-back (R43): t from the source's (share_forecast_capped) log, written to game.json;
    matched_forecast, the uncapped forecast arm, runs with this t (in the log total = ⌊U(1 − t)⌋); the
    source run is checked from the cache."""
    setup, w = small.setup, small.G.w
    record = json.loads(setup.game_path.read_text(encoding="utf-8"))
    for name, e in small.records.items():
        record["runs"][name] = {"group": "share", **e}
    game.write_json(setup.game_path, record)
    game.write_json(setup.choice_path, CHOICE)
    t, U, shipped = _expected_matched(small.runs["share_forecast_capped"], w)
    assert game.matched_hold(small.runs["share_forecast_capped"], w, small.G.cmap)["hold"] == t
    with pytest.raises(ValueError, match="arm"):
        game.matched_hold(small.runs["lumoda"], w, small.G.cmap)
    result = game.run_all("matched", setup, CAL, inputs=small.G, names=["matched_forecast"])
    d = json.loads(setup.game_path.read_text(encoding="utf-8"))
    m = d["matched_hold"]["matched_forecast"]
    assert (m["source"], m["hold"], m["u_units"], m["shipped_units"]) == ("share_forecast_capped", t, U, shipped)
    assert m["key"] == small.records["share_forecast_capped"]["key"]
    e = d["runs"]["matched_forecast"]
    assert e["group"] == "matched" and e["run_spec"]["hold"] == t and e["run_spec"]["hold_source"] == "share_forecast_capped"
    assert e["resolution"] == {"arm": "forecast", "base": None, "hold": t, "cap": False, "repl": "lumoda",
                               "schedule": False, "path": 0}
    if t == 0.0:                                  # if the cap did not bind in SMALL it is the uncapped t 0 itself
        assert e["same_as"] == "share_forecast_uncapped"
    else:
        k = result["matched_forecast"]
        settings = k.meta["policies"]["initial_allocation"]["parameters"]["settings"]
        assert (settings["hold"], settings["cap"]) == (t, False)
        r = k.logs["initial_allocation"]
        s = r[r["arm"] & (r["t"] == t)].groupby("arg0").agg(U=("U", "first"), total=("total", "first"))
        assert len(s) and (s["total"] == np.floor(np.round(s["U"] * (1 - t), 9))).all()
        assert e["metrics"]["clipped_units"] == 0.0
    assert "uncertainty" in d["notes"] and "capped" in d["notes"]["uncertainty"]


def test_small_cluster_arms(small):
    """The cluster arms in SMALL (path 0 is not published: the clusters are rebuilt from the lumoda run's
    tables with the clustering package): `run_all("cluster")` runs the arms; the arm is an `OracleArm` and
    its identity is the digest of the cluster share dictionary; the dictionary carries EVERY candidate in
    the run's decisions (the new store included) with a positive share; the engine does not clip and the
    arm sends the same goods as Lumoda (⌊U⌋, share_equal's initial allocation); the levels and the
    clustering identity in game.json `inputs.cluster`; the dictionaries in `cluster_shares.json`; the share
    block's runs and keys in place."""
    _clustering()
    from initial_allocation.policy import OracleArm

    setup, G = small.setup, small.G
    record = json.loads(setup.game_path.read_text(encoding="utf-8"))
    for name, e in small.records.items():
        record["runs"][name] = {"group": "share", **e}
    game.write_json(setup.game_path, record)
    game.write_json(setup.choice_path, CHOICE)
    result = game.run_all("cluster", setup, CAL, inputs=G)
    assert list(result) == ["cluster_k2", "cluster_k1", "cluster_k3", "cluster_ml", "cluster_hidden"]
    d = json.loads(setup.game_path.read_text(encoding="utf-8"))
    shares = json.loads((setup.output / game.CLUSTER_SHARES_FILE).read_text(encoding="utf-8"))
    w = G.w
    oid = w.options["option_id"].astype(str).to_numpy()
    sid = w.stores["store_id"].astype(str).to_numpy()
    equal = small.records["share_equal"]["metrics"]
    new = set(G.cluster_structures["info"]["_scope"]["new"])
    assert new                                         # a new store in SMALL too (S027 and/or S041)
    for name, k in result.items():
        structure = name.removeprefix("cluster_")
        p = G.cluster_share(structure)
        par = k.meta["policies"]["initial_allocation"]["parameters"]
        assert k.meta["types"] == {"initial_allocation": "initial_allocation.policy.OracleArm"} and par["arm"] == "oracle"
        assert par["early_demand"] == OracleArm(None, None, early_demand=p).parameters()["early_demand"]
        assert par["early_demand"] == shares[name]["share"] == d["inputs"]["cluster"][structure]["share"]
        assert {(o, m): v for o, m, v in shares[name]["shares"]} == p
        r = k.logs["initial_allocation"]
        r = r[r["arm"].to_numpy(dtype=bool) & (r["index"] >= 0).to_numpy()]
        pairs = set(zip(oid[r["arg0"].to_numpy()], sid[r["index"].to_numpy()]))
        assert pairs and pairs <= set(p), name                   # every candidate in the dictionary
        assert all(p[c] > 0 for c in pairs), name
        assert {m for _, m in pairs} & new, name                 # a new store is a candidate and has a share
        assert not r["fallback"].any() and (r["level"] == -1).all()
        e = d["runs"][name]
        assert e["group"] == "cluster" and "same_as" not in e and e["resolution"]["cluster"] == structure
        assert e["metrics"]["clipped_units"] == 0.0
        assert e["metrics"]["initial_allocation_units"] == equal["initial_allocation_units"]     # the same goods: ⌊U⌋
        b = d["inputs"]["cluster"][structure]
        assert (b["start"], b["min_count"]) == (CLUSTER_CAL["choice"][structure]["start"], 3)
        assert sum(b["level"].values()) == len(G.options) and b["clustering"]["identity"]
        assert sum(b["level_full"].values()) == len(G.options)
        assert b["clustering"]["source"].startswith("rebuilt")
        assert new <= set(b["median_scaled"]) and all(v > 0 for v in b["median_scaled"].values())
    assert d["cluster_calibration"]["choice"] == CLUSTER_CAL["choice"]
    assert len({d["runs"][a]["key"] for a in result} | {small.records["share_oracle"]["key"]}) == 6
    for name, e in small.records.items():
        assert d["runs"][name]["key"] == e["key"]
    # the hidden arm carries the hidden segment, the ML arm the recommendation's clusters; both on the same stores of the scope
    lab = G.cluster_structures["label"]
    from store_clustering import referee

    assert (lab["hidden"] == referee.hidden_segment(w).loc[lab["hidden"].index]).all()
    assert (sorted(lab["ml"].index) == sorted(lab["hidden"].index) == sorted(lab["k1"].index)
            == sorted(lab["k2"].index) == sorted(lab["k3"].index))
    # running another block in a new process (Inputs without a cluster share) does not delete inputs.cluster
    game.run_all("equivalence", setup, CAL)
    d2 = json.loads(setup.game_path.read_text(encoding="utf-8"))
    assert d2["inputs"]["cluster"] == d["inputs"]["cluster"]


def test_small_path_cluster_arms(tmp_path, monkeypatch):
    """The cluster arms on path 1 (`paths.run_path`, SMALL; the other arms are not run in this test): the
    clusters and the learning are rebuilt from the path's own lumoda run's tables; run names with the p1_
    prefix, the path's demand seed; the cluster information in the record (level, clustering identity,
    share identity); the engine does not clip, the three arms send the same goods; the dictionaries in
    cluster_shares.json; the K3 grid from the path's tables with the `store_clustering` functions (Ruling
    R23)."""
    _clustering()
    setup = game.Setup(scale="small", cache=tmp_path / "runs", output=tmp_path / "output", progress=False,
                       cluster_recommendation=SMALL_RECOMMENDATION)
    game.write_json(setup.output / game.CLUSTER_CALIBRATION_FILE, CLUSTER_CAL)
    monkeypatch.setattr(game, "PATH_ARMS", ("lumoda",))
    record = paths.run_path(1, CAL, setup, {}, lambda: None)
    k = record["runs"]
    assert list(k) == ["lumoda", "cluster_ml", "cluster_hidden", "cluster_k3"]
    assert record["inputs"]["source"] == k["lumoda"]["key"]
    shares = json.loads((setup.output / game.CLUSTER_SHARES_FILE).read_text(encoding="utf-8"))
    assert set(shares) == {"p1_cluster_ml", "p1_cluster_hidden", "p1_cluster_k3"}
    for short in ("cluster_ml", "cluster_hidden", "cluster_k3"):
        e = k[short]
        assert e["name"] == f"p1_{short}" and e["demand_seed"] == game.demand_seed(1) and e["resolution"]["path"] == 1
        b = e["cluster"]
        assert b["clustering"]["source"].startswith("rebuilt") and b["pairs"] > 0 and b["zero_share"] == 0
        assert (b["start"], b["min_count"]) == (CLUSTER_CAL["choice"][short.removeprefix("cluster_")]["start"], 3)
        assert shares[e["name"]]["share"] == b["share"] and shares[e["name"]]["path"] == 1
        assert e["metrics"]["clipped_units"] == 0.0 and e["metrics"]["cap_left_units"] == 0.0
    assert (k["cluster_ml"]["metrics"]["initial_allocation_units"] == k["cluster_hidden"]["metrics"]["initial_allocation_units"]
            == k["cluster_k3"]["metrics"]["initial_allocation_units"])
    assert k["cluster_k3"]["cluster"]["clustering"]["group"] >= 1


def test_small_calibrate_clusters(small):
    """`calibrate_clusters` (without runs): for every structure start 0..4 × the min_count grid, WAPE
    `calibration.share_wape`; the chosen row the one with the smallest WAPE. Wiring in SMALL (the true
    share from the game season of the SMALL lumoda run)."""
    _clustering()
    G = small.G
    t = G._tables()
    truth = calibration.early_truth(t, G.w, "SS25")
    d = game.calibrate_clusters(G.learning_table, truth, G.cluster_structures, G.w, G.cmap, "SS25")
    table = pd.DataFrame(d["table"])
    assert len(table) == len(game.CLUSTER_STRUCTURES) * 5 * len(calibration.MIN_COUNT_GRID)
    assert table["wape"].between(0, 1).all()
    for s, ch in d["choice"].items():
        ts = table[table["structure"] == s]
        assert ch["wape"] == ts["wape"].min()
        best = ts[ts["wape"] == ts["wape"].min()].iloc[0]
        assert (ch["start"], ch["min_count"]) == (best["start"], best["min_count"])
        assert ch["hierarchy"][-1] == []


# ---------------------------------------------------------------------------
# SMALL short run: the clipping check, the calibration runner
# ---------------------------------------------------------------------------

SHORT = {"scale": "small", "n_days": 300}
SHORT_SEASON = "SS23"      # the season whose decision falls in the window in the SMALL short run


class _TooMuch(EqualArm):
    """An arm above U: 10⁴ packs to every candidate (the engine must clip)."""

    def _decision(self, view, o, candidate, U, t, total):
        return np.where(candidate, 10_000, 0), None, -1, False


def test_clipping_check_run_one(tmp_path, monkeypatch):
    """If the engine clips the arm's decision the run is invalid: `run_one` raises `RuntimeError` (Ruling R21)."""
    setup = game.Setup(cache=tmp_path / "runs", output=tmp_path, season=SHORT_SEASON, progress=False, **SHORT)
    G = game.Inputs(0, setup, CAL)
    too_much = _TooMuch(engine.lumoda("initial_allocation"), G.cmap, Settings(season=SHORT_SEASON))
    monkeypatch.setattr(game, "build_policy", lambda s, G, cal, choice: {"initial_allocation": too_much})
    with pytest.raises(RuntimeError, match="clipped"):
        game.run_one(game.RunSpec("too_much", "equal"), G, CAL, None)


def _small_index(w, h):
    """A fake history in the SMALL world (AW22 Collection, random early demand); it matches the SS23
    decisions."""
    from initial_allocation import learning, lookalike

    rng = np.random.default_rng(3)
    history = np.flatnonzero((w.options["season_code"] == "AW22").to_numpy()
                             & (w.options["line"] == "Collection").to_numpy())
    attrs = learning.option_attributes(w, history)
    rows = [{"option": int(o), "store": int(m), "in_stock_days": 30, "demand": float(rng.gamma(2.0, 15.0)),
             **attrs.iloc[i].to_dict()} for i, o in enumerate(history) for m in np.flatnonzero(h.store_physical)]
    return lookalike.learn(pd.DataFrame(rows), min_count=2)


def test_calibration_runner_small(tmp_path, monkeypatch):
    """`calibration_runner` (Task 7 note): `CalibrationArm` → the arm (the season from `Settings`) →
    `engine.run` (parameters `CalibrationArm.parameters()`, the arm's identity) → the clipping check → two
    metrics; the lumoda reference the cached `lumoda`. `RuntimeError` for an arm above U."""
    w = engine.world("small")
    h = source.build_map(w)
    offline = calibration.Offline(min_count=2, forecast_parameters={}, uncertainty_measure="lookalike_spread",
                                  table=pd.DataFrame(), index=_small_index(w, h))
    run_fn = game.calibration_runner(offline, w, h, cache=tmp_path, season=SHORT_SEASON, progress=None, **SHORT)
    spec = calibration.CalibrationArm("lookalike", Settings(season=SHORT_SEASON, cap=True))
    o = run_fn("cal_lookalike", spec)
    assert set(calibration.REQUIRED_METRICS) <= set(o) and o["from_cache"] is False
    meta = json.loads(next(tmp_path.glob("cal_lookalike_*/meta.json")).read_text(encoding="utf-8"))
    assert meta["parameters"] == spec.parameters()
    assert meta["types"] == {"initial_allocation": "initial_allocation.policy.LookalikeArm"}
    assert meta["policies"]["initial_allocation"]["parameters"]["settings"]["season"] == SHORT_SEASON
    assert meta["policies"]["initial_allocation"]["parameters"]["index"] == offline.index.freeze().identity
    assert 0 < o["availability"] <= 100
    r = run_fn("lumoda", calibration.CalibrationArm("lumoda", Settings(season=SHORT_SEASON)))
    assert r["key"] == engine.run(name="lumoda", parameters={}, cache=tmp_path, lazy=True, **SHORT).meta["key"]
    monkeypatch.setattr(calibration, "build_arm", lambda spec, offline, base, cmap: _TooMuch(base, cmap, spec.settings))
    with pytest.raises(RuntimeError, match="clipped"):
        run_fn("cal_too_much", spec)


def test_run_cluster_calibration_wrong_decision_day(tmp_path, monkeypatch):
    """`run_cluster_calibration`: if the calibration season's decision day is not the clustering case's
    `CALIBRATION_DECISION_DAY` it fails before learning and building the clusters, writes no file, closes
    the connection (the world and data fake)."""
    _clustering()
    closed = []
    monkeypatch.setattr(engine, "world", lambda scale: "world")
    monkeypatch.setattr(source, "build_map", lambda w: "map")
    monkeypatch.setattr(source, "connect", lambda: SimpleNamespace(close=lambda: closed.append(True)))
    monkeypatch.setattr(source, "published_tables", lambda con: {})
    monkeypatch.setattr(calibration, "decision_day", lambda t, w, season: pd.Timestamp("2024-02-16"))

    def forbidden(*a, **k):
        raise AssertionError("it should have stopped before the decision day check")

    from initial_allocation import learning

    monkeypatch.setattr(learning, "learning_table", forbidden)
    monkeypatch.setattr(game, "build_clusters", forbidden)
    with pytest.raises(ValueError, match="decision day 2024-02-16"):
        game.run_cluster_calibration(tmp_path)
    assert closed == [True] and not (tmp_path / game.CLUSTER_CALIBRATION_FILE).exists()
