"""`size_and_pack.game`: arm and run names, the grid budget, the path's own tables, the DC, the same goods
per option, the oracle kept to measurement, the SMALL end-to-end grid (the measurement cache, one run
under two names).

Full-window runs in the SMALL world (~15 s each): the validation arm of paths 0 and 1, p2 and p3_12;
the cache and the output in the module's temporary folder. The `data` tests check FULL path 0's designs
without runs (Initial allocation's cached `lumoda` in place of the validation arm; the two are the same
exactly).

Ported from the Turkish `tests/test_oyun.py`: the same checks and numbers, English names (the path prefix
`path<p>_` for the Turkish `y<p>_`; the store S027 for M027).
"""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine
from initial_allocation import game as ia_game

import size_and_pack
from size_and_pack import constants, game, pack_design, referee, runner, simulation


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("size_and_pack_game")
    return game.Setup(scale="small", cache=root / "runs", output=root / "output")


@pytest.fixture(scope="module")
def G0(setup):
    return game.PathInputs(0, setup)


@pytest.fixture(scope="module")
def G1(setup):
    return game.PathInputs(1, setup)


# ---------------------------------------------------------------------------
# Names and budget
# ---------------------------------------------------------------------------


def test_arm_names():
    """The arms are R10's set; run names unique, fit for a file name, `path<p>_` on path p; the validation
    arm's name is `simulation.validation_name` (the run of `runner validation`)."""
    assert set(game.ARMS) == {"validation", "p1", "p2", "p1_12", "p3_12", "pm_12", "p2_12", "p1_14", "p2_raw"}
    assert game.PATH0_ARMS == ("validation", "p1", "p2", "p1_12", "p3_12", "pm_12", "p2_12", "p1_14", "p2_raw")
    assert game.PATH_ARMS == ("validation", "p1", "p2", "p3_12")
    k = game.ARMS
    assert (k["p1"].K, k["p2"].K, k["p1_12"].K, k["p3_12"].K, k["pm_12"].K, k["p2_raw"].K) == (1, 2, 1, 3, "store", 2)
    assert {a for a, v in k.items() if v.units == 12} == {"p1_12", "p3_12", "pm_12", "p2_12"}
    assert {a for a, v in k.items() if v.units == 14} == {"p1_14"}
    assert k["p2_12"].K == 2 and k["p2_12"].curve == "corrected"
    assert k["p1_14"].K == "fixed" and k["p1_14"].pattern == (2, 2, 4, 4, 2) and "R22" in k["p1_14"].note
    assert list(k["p1_14"].pattern) == [2 * x for x in (1, 1, 2, 2, 1)]                 # P1 doubled
    assert all(v.pattern is None for a, v in k.items() if a != "p1_14")
    assert game.NS_ROUNDING == {14: "down"}
    assert k["p2_raw"].curve == "raw" and k["validation"].K is None
    names = [game.run_name(p, arm) for p, arm in game.grid_list()]
    assert len(names) == len(set(names))
    assert all(engine._NAME_PATTERN.match(a) for a in names)
    assert game.run_name(0, "p2") == "p2" and game.run_name(3, "p3_12") == "path3_p3_12"
    assert game.run_name(2, "validation") == simulation.validation_name(2) == "path2_validation"
    assert set(game.NOT_RUN) == {"p3", "p4", "pm", "po"} and not set(game.NOT_RUN) & set(game.ARMS)
    assert "R15" in game.NOT_RUN["po"] and "S027" in game.NOT_RUN["po"]
    with pytest.raises(KeyError):
        game.run_name(0, "p3")


def test_grid_budget(G0, setup):
    """Path 0: 9 runs (the validation arm is `runner validation`'s run: the same name, the same key, from
    the cache; p2_12 R21, p1_14 R22); paths 1–4: 4 each = 16; blocks main 8, ablation 1, paths 16."""
    everything = game.grid_list()
    assert len(everything) == 25
    assert [a for p, a in everything if p == 0] == list(game.PATH0_ARMS)
    assert sorted({p for p, _ in everything if p}) == [1, 2, 3, 4]
    assert all([a for p, a in everything if p == q] == list(game.PATH_ARMS) for q in (1, 2, 3, 4))
    assert [len(game.grid_list(b)) for b in game.BLOCK_ORDER] == [8, 1, 16]
    assert game.grid_list("main")[-2:] == [(0, "p2_12"), (0, "p1_14")]
    assert game.grid_list("main") + game.grid_list("ablation") == [s for s in everything if s[0] == 0]
    # the validation arm = the run of `python -m size_and_pack.runner validation`: the same key, from the cache
    h = simulation.prepare_validation(0, "small")
    assert G0.lumoda.meta["key"] == h.key and G0.lumoda.folder.name.startswith("validation_")
    assert simulation.in_cache(h, setup.cache)
    assert simulation.run_validation(0, "small", cache=setup.cache).from_cache


# ---------------------------------------------------------------------------
# Toy: pre-check, oracle
# ---------------------------------------------------------------------------


def test_pre_check_toy():
    """The per-option DC check: an option with Σ ns × pattern_b > dc_b counts; a store without an
    assignment stays out."""
    dc = pd.DataFrame([[2, 4, 4, 2, 2], [1, 4, 4, 4, 2]], index=["O1", "O2"], columns=game.COLUMNS)
    D = np.array([[1, 1, 2, 2, 1], [1, 2, 2, 1, 1]])
    assignment = pd.Series({"S1": 0, "S2": 1})
    ns = {("O1", "S1"): 1, ("O1", "S2"): 1, ("O2", "S1"): 2, ("O2", "S3"): 9, ("O9", "S1"): 5}
    r = game.pre_check(D, assignment, ns, dc)
    # O1: 1-1-2-2-1 + 1-2-2-1-1 = 2-3-4-3-2 ≤ 2-4-4-2-2? size 4: 3 > 2: exceeds (1 unit)
    # O2: 2 × 1-1-2-2-1 = 2-2-4-4-2 ≤ 1-4-4-4-2? size 1: 2 > 1: exceeds (1 unit); S3 has no assignment
    assert r == {"options": 2, "option_sizes": 2, "excess_units": 2, "checked_options": 2}
    assert game.pre_check(D, assignment, {("O1", "S1"): 1}, dc)["options"] == 0


def test_oracle_check_toy(G0):
    """Oracle: the patterns assigned by the true share; the stores that leave the design are listed, the
    mismatch against the true share computed for both assignments."""
    D = np.array([[1, 1, 2, 2, 1], [1, 2, 2, 1, 1]])
    ids = ["S1", "S2", "S3"]
    des = pack_design.Design(patterns=D, assignment=pd.Series([0, 0, 1], index=pd.Index(ids, name="store_id")),
                             total_mismatch=0.0, is_optimal=True, method="full")
    large, small = [0.07, 0.17, 0.28, 0.30, 0.18], [0.16, 0.28, 0.29, 0.19, 0.08]
    true = pd.DataFrame([large, small, small], index=ids, columns=game.COLUMNS)
    e = G0.curve
    fake = type(e)(store=e.store, profile=pd.Series({"S1": "l", "S2": "l", "S3": "s"}), chain=e.chain,
                   source={"S1": "store", "S2": "profile", "S3": "store"})
    r = game.oracle_check(des, fake, true, pd.Series({"S1": 1, "S2": -1, "S3": -1}), pd.Series(1.0, index=ids))
    assert r["differing_stores"] == ["S2"] and not r["same_assignment"] and r["stores"] == 3
    assert r["ari"] == 1.0 and r["ari_stores"] == 2                   # readable S1, S3
    assert r["mismatch_true_oracle"] < r["mismatch_true_design"]


def test_referee_only_in_measurement():
    """The hidden truth (`referee`) is read in the game module only in the oracle check: the design, ns,
    weight, DC and the run paths do not see the referee (the run-time check is in
    `test_grid_small_end_to_end`: the grid runs with the referee closed). The decision modules never
    import `game` or `referee` (`test_leak.py`)."""
    tree = ast.parse((Path(size_and_pack.__file__).resolve().parent / "game.py").read_text(encoding="utf-8"))
    users = set()

    def walk(node, path):
        for c in ast.iter_child_nodes(node):
            name = getattr(c, "name", None)
            sub = path + [name] if isinstance(c, (ast.FunctionDef, ast.ClassDef)) else path
            if isinstance(c, ast.Name) and c.id == "referee":
                users.add(".".join(path))
            walk(c, sub)

    walk(tree, [])
    assert users == {"PathInputs.oracle"}


# ---------------------------------------------------------------------------
# The path's inputs (SMALL)
# ---------------------------------------------------------------------------


def test_path_own_tables(G0, G1, setup, monkeypatch):
    """Path p's curve, ns and DC come from that path's validation run's tables (the path's demand seed);
    path 0 in SMALL from the validation run too (the published DuckDB only on FULL path 0). ns is the
    same on every path (spec §0/16), the curve differs with the path's sales."""
    assert setup.published(0) is False and game.Setup().published(0) and not game.Setup().published(1)
    assert G1.lumoda.folder.name.startswith("path1_validation_")
    assert G1.lumoda.meta["demand_seed"] == ia_game.demand_seed(1) and G0.lumoda.meta["demand_seed"] is None
    assert G1.source_name == f"case:{G1.lumoda.folder.name}"
    game_ids = set(G1.game_ids)
    assert G1.ns(7) == {a: v for a, v in runner.lumoda_shipped(G1.lumoda).items() if a[0] in game_ids}
    assert G1.ns(7) == G0.ns(7)                      # Lumoda's initial allocation does not depend on the demand path (§0/16)
    assert not G1.curve.n.equals(G0.curve.n)         # the curve from the path's sales
    # the published form is built from the path's own run
    seen = []
    original = simulation.published_form
    monkeypatch.setattr(game.simulation, "published_form",
                        lambda t, s, c: seen.append(t["sales"]) or original(t, s, c))
    fresh = game.PathInputs(1, setup)
    pd.testing.assert_frame_equal(fresh.curve.store, G1.curve.store)
    pd.testing.assert_frame_equal(seen[0], G1.lumoda.table("sales"))
    b = G1.info()
    assert b["source"] == G1.source_name and b["lumoda_key"] == G1.lumoda.meta["key"]


def test_dc_reproduces_lumoda(G0):
    """The DC (first order − defective) reproduces Lumoda's shipped packs exactly: in every five-size game
    option shipped = min(requested, min_b ⌊dc_b ÷ 1-2-2-1-1_b⌋); `dc_share(a, "dc")` = dc ÷ (a × Σ weight)."""
    w = G0.w
    log = G0.lumoda.logs["initial_allocation"]
    oid = w.options["option_id"].astype(str).to_numpy()
    requested = log[log["index"] >= 0].groupby("arg0")["value"].sum()
    requested.index = oid[requested.index]
    shipped = pd.Series(G0.ns(7)).groupby(level=0).sum()
    c = np.asarray(constants.LUMODA_PACK)
    for o in G0.five_size_options:
        cap = int(np.min(G0.dc.loc[o].to_numpy() // c))
        assert int(shipped.get(o, 0)) == min(int(requested.get(o, 0)), cap), o
    for a in (7, 12):
        np.testing.assert_allclose(G0.dc_share(a, "dc") * a * G0.weight(a).sum(), G0.dc.sum(axis=0).to_numpy())
    assert set(G0.weight(7).index) == set(G0.curve.store.index) and G0.weight(7).sum() > 0


def test_dc_share_before_the_decision(G0, G1):
    """The design's DC share comes from what is known before the decision: the first order's units
    (Ruling R16); the DC net of defects only in the pre-check. With both definitions every arm's design
    and links are the same (SMALL paths 0 and 1)."""
    for G in (G0, G1):
        for a in (7, 12):
            np.testing.assert_allclose(G.dc_share(a) * a * G.weight(a).sum(), G.order_dc.sum(axis=0))
            np.testing.assert_allclose(G.dc_share(a, "dc") * a * G.weight(a).sum(), G.dc.sum(axis=0))
        assert (G.order_dc >= G.dc).to_numpy().all()
        assert game.dc_definitions_agree(G) == {"same": True, "differing": []}


def test_measure_code_scope():
    """The measurement code digest is built once at import (a record measured by a process is named with
    that process's code even if a file changes meanwhile) and covers the game's measurement helpers; it
    changes with the source or `MEASURE_VERSION`."""
    assert {"measure_record", "PathInputs._shipped", "PathInputs.shipped_units", "PathInputs.five_size_options",
            "PathInputs.game_ids"} <= set(game.MEASURE_FUNCTIONS)
    assert game.measure_code() == game.MEASURE_DIGEST
    m = game.measure_texts()
    assert set(m) >= {"runner.py", "metrics.py", "measure_record", "PathInputs.shipped_units"}
    base = game.measure_digest(m, game.MEASURE_VERSION)
    assert base == game.MEASURE_DIGEST
    assert game.measure_digest(m | {"PathInputs.five_size_options": "changed"}, game.MEASURE_VERSION) != base
    assert game.measure_digest(m, game.MEASURE_VERSION + 1) != base


def test_same_arm_within_the_path_arms(G1):
    """`same_arm` links only to the arms of the path's arm set: on a path p1_12 is not designed for p3_12."""
    G1._designs.clear()
    assert game.same_arm(G1, "p3_12") is None
    assert (1, 12) not in {(K, a) for K, a, *_ in G1._designs}         # p1_12 is not an arm of the path
    assert game.same_arm(G1, "p2") is None and game.same_arm(G1, "p1") is None


def test_p1_14_fixed_pattern(G0, setup):
    """The decomposition check p1_14 (R22): no design search, 2-2-4-4-2 to every store (P1's size shares);
    the 14-unit ns conversion rounds down (per option 14 × Σ packs ≤ Σ Lumoda units, the difference < 14);
    the note in the record. The run: the pre-check 0 options, the engine clips in no option, `same_goods`."""
    t = G0.design("p1_14")
    assert t.patterns.tolist() == [[2, 2, 4, 4, 2]] and t.method == "fixed" and not t.is_optimal
    assert set(t.assignment) == {0} and list(t.assignment.index) == list(G0.curve.store.index)
    w = G0.weight(14)
    expected = sum(pack_design.mismatch([2, 2, 4, 4, 2], G0.curve.store.loc[m].to_numpy(), float(w[m]))
                   for m in w.index)
    assert t.total_mismatch == pytest.approx(expected) and t.dc_feasible
    five = set(G0.five_size_options)
    lumoda = pd.Series({a: v for a, v in G0.shipped_units.items() if a[0] in five}).groupby(level=0).sum()
    arm = pd.Series({a: v for a, v in G0.ns(14).items() if a[0] in five}).groupby(level=0).sum() * 14
    diff = lumoda - arm.reindex(lumoda.index, fill_value=0)
    assert ((diff >= 0) & (diff < 14)).all()
    assert G0.info()["conversion_14"]["option_max_diff"] == int(diff.max())
    r = game.design_record(G0, "p1_14")
    assert r["note"] == game.ARMS["p1_14"].note and r["patterns"] == ["2-2-4-4-2"] and r["pack_units"] == 14
    assert r["pre_check"]["options"] == 0 and game.same_arm(G0, "p1_14") is None
    record = game.run_all("main", setup, names={"p1_14"})["runs"]["p1_14"]
    assert record["note"] == r["note"] and record["pack_units"] == 14
    assert record["metrics"]["clipped_units"] == 0 and record["metrics"]["clipped_options"] == 0
    assert record["same_goods"] is True and record["metrics"]["pack_types"] == 1
    assert record["conversion"]["option_max_diff"] == int(diff.max())


def test_k_curve_small(G0):
    """The K curve: with 7 Lumoda + K = 1..4 + store, with 12 K = 1..4 + store; the mismatch does not grow
    with K; `same` points at the first smaller K giving the same patterns and assignment."""
    r = G0.k_curve()
    assert [(x["units"], x["K"]) for x in r] == [(7, "lumoda")] + [(a, K) for a in (7, 12) for K in (1, 2, 3, 4, "store")]
    for a in (7, 12):
        u = [x["total_mismatch"] for x in r if x["units"] == a and x["K"] != "lumoda"]
        assert all(y <= x + 1e-9 for x, y in zip(u, u[1:]))
        for x in r:
            if x["units"] == a and x["same"] is not None:
                assert x["patterns"] == next(y["patterns"] for y in r if y["units"] == a and y["K"] == x["same"])
    assert r[1]["patterns"] == [pack_design.pattern_name(G0.design("p1").patterns[0])]
    k = G0.oracle("p2")
    assert set(k) >= {"same_assignment", "differing_stores", "ari", "mismatch_true_oracle"}


# ---------------------------------------------------------------------------
# End to end (SMALL): the grid, the measurement cache, the same goods, one run under two names
# ---------------------------------------------------------------------------


def _closed(*a, **k):
    raise AssertionError("the grid read the referee")


def test_grid_small_end_to_end(setup, monkeypatch):
    """One arm (p2) from start to end: the design and the run with the referee closed, the `game.json`
    record, the `progress.jsonl` line; a second call neither runs nor measures; with another measurement
    code only the measurement is done again (the run from the cache, Ruling R14)."""
    for name in ("true_share", "shift", "world"):
        monkeypatch.setattr(referee, name, _closed)
    record = game.run_all("main", setup, names={"p2"})
    p2 = record["runs"]["p2"]
    assert set(record["runs"]) >= {"p2"} and "0" in record["paths"]
    assert p2["patterns"] == ["1-1-2-2-1", "1-2-2-1-1"] and p2["K"] == 2 and p2["pack_units"] == 7
    assert set(p2["assignment"]) == set(game.PathInputs(0, setup).curve.store.index)
    assert p2["curve_source"].startswith("case:validation_") and p2["ns_source"] == p2["curve_source"]
    assert p2["measure_code"] == game.measure_code() and p2["metrics"]["pack_types"] == 2
    disk = json.loads(setup.game_path.read_text(encoding="utf-8"))
    assert disk["runs"]["p2"]["key"] == p2["key"]
    lines = [json.loads(s) for s in setup.progress_path.read_text(encoding="utf-8").splitlines()]
    assert any(s["name"] == "p2" and not s["from_cache"] for s in lines)
    folders = sorted(p.name for p in setup.cache.iterdir())

    second = game.run_all("main", setup, names={"p2"})["runs"]["p2"]
    assert second == p2                                     # from the cache, not measured again (the same record)
    monkeypatch.setattr(game, "measure_code", lambda: "other")
    third = game.run_all("main", setup, names={"p2"})["runs"]["p2"]
    assert third["measure_code"] == "other" and third["key"] == p2["key"]
    assert third["metrics"] == p2["metrics"]
    last = json.loads(setup.progress_path.read_text(encoding="utf-8").splitlines()[-1])
    assert last["name"] == "p2" and last["from_cache"]
    assert sorted(p.name for p in setup.cache.iterdir()) == folders      # no new simulation


def test_same_goods_per_option(setup):
    """In SMALL the engine clips no game option in the 7- and 12-unit arms (the pre-check says 0 too); with
    7 the units shipped per (option, store) equal Lumoda's; if the store-specific 12-unit design equals
    p3_12's it is not run, its record links with `same`."""
    record = game.run_all("main", setup, names={"p2", "p3_12", "pm_12"})["runs"]
    for name in ("p2", "p3_12"):
        k = record[name]
        assert k["pre_check"]["options"] == 0 and k["pre_check"]["checked_options"] > 0
        assert k["metrics"]["clipped_units"] == 0 and k["metrics"]["clipped_options"] == 0
        assert k["same_goods"] is True
    assert record["p2"]["conservation"]["diff_units"] == 0 and record["p2"]["conservation"]["cells"] > 0
    assert record["p3_12"]["metrics"]["pack_types"] == len(record["p3_12"]["patterns"])
    # the 12-unit conversion keeps the option total: in every five-size option |12 × Σ packs − Σ Lumoda units| ≤ 6
    G = game.PathInputs(0, setup)
    lumoda = pd.Series({a: v for a, v in G.shipped_units.items() if a[0] in set(G.five_size_options)}).groupby(level=0).sum()
    arm = pd.Series({a: v for a, v in G.ns(12).items() if a[0] in set(G.five_size_options)}).groupby(level=0).sum() * 12
    diff = (arm.reindex(lumoda.index, fill_value=0) - lumoda).abs()
    assert len(diff) == len(G.five_size_options) and diff.max() <= 6
    d = record["p3_12"]["conversion"]
    assert d["option_max_diff"] == int(diff.max()) and d["options"] == len(diff)
    assert game.same_design(G.design("pm_12"), G.design("p3_12"))      # in the SMALL data
    assert record["pm_12"]["same"] == "p3_12" and record["pm_12"]["key"] == record["p3_12"]["key"]
    assert not any(p.name.startswith("pm_12_") for p in setup.cache.iterdir())


# ---------------------------------------------------------------------------
# Real data: FULL path 0's designs (no runs)
# ---------------------------------------------------------------------------


@pytest.mark.data
def test_full_path0_designs():
    """FULL path 0 (the published DuckDB; ns from Initial allocation's cached `lumoda`, the same as the
    validation arm exactly): the DC reproduces Lumoda; P1 1-1-2-2-1; P3_12 [1-2-3-4-2, 1-3-4-3-1, 2-3-4-2-1];
    no arm exceeds the DC in any option; with 7 K ≥ 3 and store equal P2; pm_12 = p3_12, p2_raw = p2 (not
    run in the grid); the oracle check."""
    k = runner.allocation_lumoda(0)
    if k is None:
        pytest.skip("no Initial allocation cache")
    G = game.PathInputs(0, game.Setup(progress=False))
    G.__dict__["lumoda"] = k
    assert G.source_name == "published" and len(G.five_size_options) == 193 and len(G.curve.store) == 69
    test_dc_reproduces_lumoda(G)
    expected = {"p1": ["1-1-2-2-1"], "p2": ["1-1-2-2-1", "1-2-2-1-1"], "p2_12": ["1-2-4-3-2", "2-3-4-2-1"],
                "p3_12": ["1-2-3-4-2", "1-3-4-3-1", "2-3-4-2-1"]}
    for arm in ("p1", "p2", "p1_12", "p3_12", "pm_12", "p2_12", "p2_raw"):
        r = game.design_record(G, arm)
        print(arm, r["patterns"], r["design"], r["pre_check"])
        assert r["pre_check"]["options"] == 0 and r["design"]["dc_feasible"]
        if arm in expected:
            assert r["patterns"] == expected[arm]
    # p1_14 (R22): fits the DC with the 14-unit ns rounded down (rounding to the nearest would exceed it in 103 options)
    r = game.design_record(G, "p1_14")
    print("p1_14", r["design"], r["pre_check"], G.info()["conversion_14"])
    assert r["pre_check"]["options"] == 0 and r["design"]["dc_feasible"]
    d14 = G.info()["conversion_14"]
    assert d14["option_max_diff"] <= d14["option_diff_limit"] == 13 and d14["diff_units"] <= 0
    rows = G.k_curve()
    for x in rows:
        print(x)
    assert [x["same"] for x in rows if x["units"] == 7 and x["K"] in (3, 4, "store")] == [2, 2, 2]
    # one run under two names (the grid's run count rests on it): pm_12 = p3_12, p2_raw = p2
    assert game.same_arm(G, "pm_12") == "p3_12" and game.same_arm(G, "p2_raw") == "p2"
    assert [game.same_arm(G, k) for k in ("p1", "p2", "p1_12", "p3_12", "p2_12", "p1_14")] == [None] * 6
    # R16: with the DC before the decision (order) and net of defects the designs and links are the same
    assert game.dc_definitions_agree(G) == {"same": True, "differing": []}
    oracle = G.oracle("p2")
    print(oracle)
    assert oracle["ari"] == 1.0 and oracle["differing_stores"] == ["S027"]          # Ruling R15
    print("12-unit conversion", G.info()["conversion_12"])
    assert G.info()["conversion_12"]["option_max_diff"] <= 6


@pytest.mark.data
def test_full_paths_dc_definition():
    """FULL paths 1–4: if the validation run is in the case's cache (read-only; no run, no delete), the
    designs and links are the same with both DC definitions (R16). A path not in the cache is skipped."""
    checked = []
    for p in game.PATHS:
        h = simulation.prepare_validation(p, "full")
        k = runner.read_only_record(engine._folder(simulation.RUN_DIR, h.name, h.key), h.key)
        if k is None:
            continue
        G = game.PathInputs(p, game.Setup(progress=False))
        G.__dict__["lumoda"] = k
        assert game.dc_definitions_agree(G) == {"same": True, "differing": []}, p
        checked.append(p)
    print("paths checked", checked)
    if not checked:
        pytest.skip("no FULL validation run of the paths in the cache")
