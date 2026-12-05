"""`broken_sizes.game`: the grid list (47 runs), the plan cache (key, code digest, the input's source), the oracle's
price order, the measurement code digest; in the SMALL world end to end the path 0 block, the measurement cache,
an invalid run, path 1's plan input and a smoke test of the oracle input with a real Lumoda run (`data`).

The SMALL runs cover the full window (~20 s); the cache, the learning cache, the plans and `game.json` in the
module's temporary folder (nothing is written to the default `output/runs/`).

Ported from the Turkish `tests/test_oyun.py`: the same tests and numbers. English differences: run names
`p<path>_<arm>_<season>` (Turkish `y<path>_…`), plan cache files `<arm>_<season>_p<path>_<key[:20]>`, the decision
closure adds the `ordering` modules (this case's, Initial allocation's, the Markdown calendar's), the measurement
code adds `ordering`.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine

from broken_sizes import constants, forecast, game, metrics, ordering, referee, simulation, source
from broken_sizes import plan as plan_module
from broken_sizes.plan import Plan

SEASON = "AW24"


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


def test_grid_47():
    """The FULL grid (K12): Lumoda 5 + {rule, opt, opt_set, oracle} × 2 seasons × 5 paths + rule_28 × 2 seasons
    (path 0) = 47; the names unique; the blocks path0 (9), ablation (2), paths (36; `--path P` 9) in turn are the
    grid itself. The SMALL grid the same."""
    specs = game.grid_list("full")
    assert len(specs) == 47 and len({s.name for s in specs}) == 47
    assert game.ARMS == ("rule", "rule_28", "opt", "opt_set", "oracle")
    count = pd.Series([s.arm for s in specs]).value_counts().to_dict()
    assert count == {"lumoda": 5, "rule": 10, "opt": 10, "opt_set": 10, "oracle": 10, "rule_28": 2}
    assert {s.path for s in specs if s.arm == "rule_28"} == {0}
    assert ({s.name for s in specs if s.arm == "lumoda"}
            == {"lumoda", "p1_lumoda", "p2_lumoda", "p3_lumoda", "p4_lumoda"})
    assert game.RunSpec("rule", "AW24", 0).name == "rule_AW24" and game.RunSpec("oracle", "SS25", 3).name == "p3_oracle_SS25"
    assert game.RunSpec("lumoda", None, 2).name == "p2_lumoda"
    blocks = {b: game.block_list(b) for b in game.BLOCKS}
    assert {b: len(v) for b, v in blocks.items()} == {"path0": 9, "ablation": 2, "paths": 36}
    assert blocks["path0"][0] == game.RunSpec("lumoda", None, 0)
    assert blocks["path0"] + blocks["ablation"] + blocks["paths"] == specs == game.block_list("all")
    p2 = game.block_list("paths", path=2)
    assert len(p2) == 9 and {s.path for s in p2} == {2} and p2[0].arm == "lumoda"
    assert game.grid_list("small") == specs
    with pytest.raises(ValueError, match="block"):
        game.block_list("calibration")
    with pytest.raises(ValueError, match="path 3"):
        game.block_list("path0", path=3)
    with pytest.raises(ValueError, match="scale"):
        game.grid_list("medium")
    for arm, season, path in (("rule_28", "AW24", 1), ("rule", "AW23", 0), ("other", "AW24", 0),
                              ("lumoda", "AW24", 0)):
        with pytest.raises(ValueError):
            game.RunSpec(arm, season, path).name


# ---------------------------------------------------------------------------
# Plan cache (toy: a fake plan in place of the plan computation)
# ---------------------------------------------------------------------------


def _fake_lumoda(path=0, key="a" * 64, scale="small"):
    return SimpleNamespace(meta={"types": {}, "parameters": {"path": path}, "scale": scale, "key": key})


def _fake_plan(arm, season):
    h = pd.DataFrame([("A", "A-2", 2, "S2", "S1", 2), ("A", "A-3", 3, "S3", "S1", 1)], columns=plan_module.COLUMNS)
    info = {"solution": "rule", "scores": [{"store_id": "S1", "option_id": "A", "score": 1.5}] * 3,
            "status": "optimal", "gap": np.float64(0.01)}
    return Plan(arm=arm, season=season, moves=h, info=info)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """The plan computation is counted and replaced with a fake plan; the setup in a temporary folder."""
    calls = []

    def compute(arm, season, inputs):
        calls.append((arm, season, inputs.path))
        return _fake_plan(arm, season)

    monkeypatch.setattr(game, "_compute_plan", compute)
    setup = game.Setup(scale="small", cache=tmp_path / "runs", output=tmp_path / "output")
    return SimpleNamespace(calls=calls, setup=setup)


def test_plan_cache_renewed_when_the_code_changes(fake, monkeypatch):
    """The plan is written as `output/plans/<arm>_<season>_p<path>_<key[:20]>` (.parquet + .json); a second call
    reads it from the cache (no computation, the same identity); when the decision closure's code digest or the
    Lumoda key changes, the key changes and the plan is computed again (the old file stays). JSON: key, content,
    identity, info (input; the rule's score table replaced by its count)."""
    setup, lum = fake.setup, _fake_lumoda()
    P = game.PathInputs(0, setup, lumoda=lum)
    p = game.build_plan("rule", SEASON, 0, "small", lum, setup=setup, inputs=P)
    assert fake.calls == [("rule", SEASON, 0)]
    content = game.plan_content("rule", SEASON, 0, "small", lum.meta["key"])
    key = game.plan_key(content)
    assert content["code"] == game.decision_code_digest("rule") and content["lumoda_key"] == "a" * 64
    stem = setup.plans / f"rule_{SEASON}_p0_{key[:20]}"
    assert stem.with_suffix(".parquet").exists()
    disk = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    assert disk["key"] == key and disk["identity"] == p.identity and disk["content"] == content
    assert disk["info"]["input"] == {"path": 0, "lumoda_key": "a" * 64}
    assert "scores" not in disk["info"] and disk["info"]["score_count"] == 3
    assert p.info == disk["info"] and p.info["gap"] == 0.01

    q = game.build_plan("rule", SEASON, 0, "small", lum, setup=setup, inputs=P)
    assert len(fake.calls) == 1 and q.identity == p.identity
    pd.testing.assert_frame_equal(q.moves, p.moves)
    assert game.build_plan("opt", SEASON, 0, "small", lum, setup=setup, build=False) is None   # without building: none

    real_code = game.decision_code_digest
    monkeypatch.setattr(game, "decision_code_digest", lambda arm: "changed")
    game.build_plan("rule", SEASON, 0, "small", lum, setup=setup, inputs=P)
    assert len(fake.calls) == 2
    assert len(list(setup.plans.glob("rule_*.json"))) == 2
    monkeypatch.setattr(game, "decision_code_digest", real_code)
    lum2 = _fake_lumoda(key="b" * 64)
    game.build_plan("rule", SEASON, 0, "small", lum2, setup=setup, inputs=game.PathInputs(0, setup, lumoda=lum2))
    assert len(fake.calls) == 3
    assert game.plan_key(game.plan_content("rule", SEASON, 1, "small", "a" * 64)) != key
    assert game.plan_key(game.plan_content("rule_28", SEASON, 0, "small", "a" * 64)) != key


def test_plan_input_checked(fake):
    """The plan's input is the path's own Lumoda: another path's Lumoda, another path's inputs, another Lumoda's
    inputs are a `ValueError`; a cached plan whose `info["input"]` is not the requested (path, Lumoda key) is not
    read, `ValueError` (path p's decision cannot have been built from path 0's data)."""
    setup = fake.setup
    lum0, lum1 = _fake_lumoda(0, "a" * 64), _fake_lumoda(1, "c" * 64)
    with pytest.raises(ValueError, match="path"):
        game.build_plan("rule", SEASON, 1, "small", lum0, setup=setup)
    with pytest.raises(ValueError, match="path"):
        game.build_plan("rule", SEASON, 1, "small", lum1, setup=setup, inputs=game.PathInputs(0, setup, lumoda=lum0))
    with pytest.raises(ValueError, match="Lumoda"):
        game.build_plan("rule", SEASON, 0, "small", lum0, setup=setup,
                        inputs=game.PathInputs(0, setup, lumoda=_fake_lumoda(0, "d" * 64)))
    with pytest.raises(ValueError, match="scales disagree"):
        game.build_plan("rule", SEASON, 0, "full", lum0, setup=setup)
    with pytest.raises(ValueError, match="Lumoda run"):
        game.PathInputs(0, setup, lumoda=SimpleNamespace(meta={**lum0.meta, "types": {"rpt": "x"}}))
    assert fake.calls == []

    game.build_plan("rule", SEASON, 1, "small", lum1, setup=setup, inputs=game.PathInputs(1, setup, lumoda=lum1))
    file = next(setup.plans.glob("rule_*_p1_*.json"))
    d = json.loads(file.read_text(encoding="utf-8"))
    d["info"]["input"] = {"path": 0, "lumoda_key": "a" * 64}
    file.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="input"):
        game.build_plan("rule", SEASON, 1, "small", lum1, setup=setup, build=False)


def test_decision_code_digest_scope(tmp_path):
    """The decision closure's files: the broken_sizes decision modules, the Markdown calendar learning / source /
    constants, their `retail_analytics` closure; for `oracle` also `referee.py`. English edition: the canonical
    `ordering` modules too (this case's, Initial allocation's, the Markdown calendar's). The digest from the
    content (line ends LF) and the file name."""
    k = game.decision_code_files("rule")
    assert {f"broken_sizes/{m}.py" for m in game.DECISION_MODULES} <= set(k)
    assert {"markdown_calendar/learning.py", "markdown_calendar/source.py", "markdown_calendar/constants.py"} <= set(k)
    assert {"broken_sizes/ordering.py", "initial_allocation/ordering.py", "markdown_calendar/ordering.py"} <= set(k)
    shared = {a for a in k if a.startswith("shared/")}
    assert {"shared/source.py", "shared/multipliers.py", "shared/prepare.py"} <= shared
    assert "broken_sizes/referee.py" not in k and "broken_sizes/simulation.py" not in k
    assert set(game.decision_code_files("oracle")) == set(k) | {"broken_sizes/referee.py"}
    assert game.decision_code_digest("oracle") != game.decision_code_digest("opt") == game.decision_code_digest("rule")

    copy = {}
    for name, path in k.items():
        y = tmp_path / name.replace("/", "_")
        y.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        copy[name] = y
    base = game.code_digest(copy)
    assert base == game.code_digest(k)
    y = copy["broken_sizes/model.py"]
    y.write_bytes(y.read_bytes().replace(b"\n", b"\r\n"))
    assert game.code_digest(copy) == base
    y = copy["markdown_calendar/learning.py"]
    y.write_bytes(y.read_bytes() + b"\n# changed\n")
    assert game.code_digest(copy) != base


def test_decision_code_digest_covers_the_games_decision_code(monkeypatch):
    """I1: the game code that shapes the plan (`DECISION_FUNCTIONS`: the arm wiring, `build_plan`'s info
    conversion, SMALL path 0's decision database, building the inputs) enters the decision code digest; when the
    source of `_compute_plan` changes, the digest and the plan key change."""
    m = game.decision_texts("opt")
    assert set(game.DECISION_FUNCTIONS) <= set(m)
    assert {"_compute_plan", "build_plan", "decision_database", "oracle_price_check"} <= set(game.DECISION_FUNCTIONS)
    assert set(game.decision_code_files("opt")) <= set(m)
    base = game.decision_code_digest("opt")
    key = game.plan_key(game.plan_content("opt", SEASON, 0, "small", "a" * 64))

    def _compute_plan(arm, season, inputs):                      # as if rule_28's window had changed
        return game.rule.rule_plan(inputs.decision_input(season), windows=(14,), arm=arm)

    monkeypatch.setattr(game, "_compute_plan", _compute_plan)
    assert game.decision_code_digest("opt") != base
    assert game.plan_key(game.plan_content("opt", SEASON, 0, "small", "a" * 64)) != key
    monkeypatch.undo()
    assert game.decision_code_digest("opt") == base


def test_oracle_price_order():
    """Ruling R17: in the oracle input price_full ≥ price_markdown ≥ 0 in every cell; the cells that break it by
    name, `ValueError`."""
    t = pd.DataFrame({"store_id": ["S1", "S2", "S3"], "product_id": ["P1", "P2", "P3"], "mu_full": 1.0,
                      "mu_markdown": 1.0, "price_full": [100.0, 50.0, 80.0], "price_markdown": [70.0, 60.0, -1.0]})
    game.oracle_price_check(t.iloc[:1])
    with pytest.raises(ValueError, match=r"2 cells.*S2.*P2.*S3.*P3"):
        game.oracle_price_check(t)
    with pytest.raises(ValueError, match="S1"):
        game.oracle_price_check(t.iloc[:1].assign(price_markdown=np.nan))


def test_measure_code_scope():
    """The measurement code digest, once at import: `metrics.py` and the broken_sizes modules it imports (English
    edition: and `ordering`), the game's measurement functions, `MEASURE_VERSION`; when one changes, it changes."""
    assert game.measure_code() == game.MEASURE_DIGEST and game.MEASURE_VERSION == 1
    m = game.measure_texts()
    imported = {a.split(".")[1] for a in engine.imports(game.PACKAGE_ROOT / "metrics.py", "broken_sizes")
                if a.startswith("broken_sizes.") and a.count(".") == 1}
    assert ({f"broken_sizes/{a}.py" for a in imported | {"metrics", "ordering"}} | set(game.MEASURE_FUNCTIONS)
            == set(m))
    base = game.measure_digest(m, game.MEASURE_VERSION)
    assert base == game.MEASURE_DIGEST
    assert game.measure_digest(m | {"measure_record": "changed"}, 1) != base
    assert game.measure_digest(m | {"broken_sizes/measures.py": "changed"}, 1) != base
    assert game.measure_digest(m, 2) != base


# ---------------------------------------------------------------------------
# SMALL world (data)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("broken_sizes_game")
    s = game.Setup(scale="small", cache=root / "runs", output=root / "output")
    assert s.cache != simulation.RUN_DIR
    return s


@pytest.fixture(scope="module")
def grid0(setup):
    """The SMALL path 0 block: Lumoda + 4 arms × 2 seasons (plans and runs), then the measurement."""
    runs = game.grid("path0", "small", setup=setup)
    record = game.measure(scale="small", setup=setup)
    return runs, record


def _leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{path}.{k}")
    else:
        yield path, x


def _same_measurement(a: dict, b: dict) -> bool:
    """Two measurements of the same run: the same fields, numbers within 1e-9 relative (DuckDB's parallel sum
    changes the last digits of TRY totals from call to call)."""
    x, y = dict(_leaves(a)), dict(_leaves(b))
    return x.keys() == y.keys() and all(
        x[k] == y[k] or (isinstance(x[k], float) and y[k] == pytest.approx(x[k], rel=1e-9, abs=1e-6)) for k in x)


def _lines(setup) -> list[dict]:
    return [json.loads(s) for s in setup.progress_path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.data
def test_small_grid_path0(grid0, setup):
    """End to end: 9 runs; the conservation of the 8 arm runs all True, valid and measured; the `game.json` record
    carries the run, Lumoda and plan identities and the measurement code; the plans in the cache, their input path
    0's Lumoda; the progress lines."""
    runs, record = grid0
    expected = [s.name for s in game.block_list("path0")]
    assert [k["name"] for k in runs] == expected
    lum = record["lumoda"]["0"]
    assert lum["name"] == "lumoda" and len(lum["key"]) == 64
    disk = json.loads(setup.game_path.read_text(encoding="utf-8"))
    assert disk == record and disk["scale"] == "small"
    assert sorted(record["runs"]) == sorted(expected[1:])
    P = game.PathInputs(0, setup)
    for name, r in record["runs"].items():
        assert r["valid"] is True and all(r["conservation"].values()), (name, r["conservation"])
        assert tuple(r["conservation"]) == metrics.CONSERVATION_CONDITIONS
        assert r["lumoda_key"] == lum["key"] and r["measure_digest"] == game.MEASURE_DIGEST
        assert r["path"] == 0 and f"{r['arm']}_{r['season']}" == name
        p = P.plan(r["arm"], r["season"], build=False)
        assert p is not None and p.identity == r["plan_identity"]
        assert p.info["input"] == {"path": 0, "lumoda_key": lum["key"]}
        o = r["measurement"]
        assert set(o) == {"season", "dates", "broken_sizes", "sell_through", "money", "stock", "side_effects", "plan"}
        assert o["plan"]["moves"] == len(p.moves) and o["plan"]["units"] == int(p.moves["units"].sum())
        assert o["stock"]["season"]["dead_stock"] is not None             # the full window: exit + 120 covered
        assert o["money"]["net"]["medium"] is not None
    assert any(record["runs"][f"{a}_{SEASON}"]["measurement"]["plan"]["moves"] > 0 for a in game.MAIN_ARMS)
    assert record["runs"]["oracle_AW24"]["measurement"]["plan"]["solver"]["status"] in ("optimal", "node_limit")
    assert len(list(setup.plans.glob("*.parquet"))) == len(list(setup.plans.glob("*.json"))) == 8
    lines = _lines(setup)
    kinds = {s.get("kind") for s in lines}
    assert {"run", "plan", "measure", "learning"} <= kinds
    assert all("process_peak_gb" in s for s in lines if s.get("kind") in ("run", "plan", "measure"))


@pytest.mark.data
def test_measurement_cache(grid0, setup, monkeypatch):
    """If the run, Lumoda and plan identities and the measurement code are the same, nothing is measured again;
    when the measurement code changes or with `force` it is measured again (the run read from the cache, no new
    simulation)."""
    _, first = grid0
    calls = []
    real_measure = metrics.measure
    monkeypatch.setattr(metrics, "measure", lambda *a, **k: calls.append(1) or real_measure(*a, **k))
    folders = sorted(p.name for p in setup.cache.iterdir())
    second = game.measure(scale="small", setup=setup)
    assert calls == [] and second["runs"] == first["runs"]
    real_code = game.measure_code
    monkeypatch.setattr(game, "measure_code", lambda: "other")
    third = game.measure(scale="small", setup=setup)
    assert len(calls) == 8 and all(r["measure_digest"] == "other" for r in third["runs"].values())
    assert all(_same_measurement(third["runs"][a]["measurement"], first["runs"][a]["measurement"])
               for a in first["runs"])
    game.measure(scale="small", setup=setup)
    assert len(calls) == 8
    monkeypatch.setattr(game, "measure_code", real_code)
    last = game.measure(force=True, scale="small", setup=setup)           # the code is back; force
    assert len(calls) == 16 and all(r["measure_digest"] == game.MEASURE_DIGEST for r in last["runs"].values())
    assert sorted(p.name for p in setup.cache.iterdir()) == folders
    last = [s for s in _lines(setup) if s.get("kind") == "measure" and "measured" in s][-1]
    assert last["measured"] is True
    skipped = {s["name"]: s["skipped"] for s in _lines(setup) if s.get("kind") == "measure" and "skipped" in s}
    assert skipped["rule_28_AW24"] == "plan not in the cache" and skipped["p1_lumoda"] == "Lumoda run not in the cache"


@pytest.mark.data
def test_invalid_run_not_measured(grid0, setup, monkeypatch):
    """If a plan row exceeds the donor's decision-day stock the engine cuts it: the conservation of the `rule_28`
    AW24 run (`plan_not_cut`) is False; the `game.json` record `valid: false`, no measurement (`metrics.measure`
    is not called)."""
    P = game.PathInputs(0, setup)
    g = P.decision_input(SEASON)
    P.release_inputs()
    cells = ordering.sort_frame(g.cells[g.cells["stock"] >= 1],
                                [("option_id", "option_id"), ("store_id", "store_id"), "size_order"])
    h = cells.iloc[0]
    receiver = ordering.sort_values(set(g.cells.loc[(g.cells["option_id"] == h.option_id), "store_id"])
                                    - {h.store_id}, "store_id")[0]
    cut = Plan(arm="rule_28", season=SEASON, moves=pd.DataFrame(
        [(h.option_id, h.product_id, int(h.size_order), h.store_id, receiver, int(h.stock) + 50)],
        columns=plan_module.COLUMNS), info={"input": {"path": 0, "lumoda_key": P.lumoda.meta["key"]}})
    content = game.plan_content("rule_28", SEASON, 0, "small", P.lumoda.meta["key"])
    game.write_plan(setup, cut, content)
    k = P.run(game.RunSpec("rule_28", SEASON, 0))
    assert k.meta["policies"]["manual_transfer"]["parameters"]["plan"] == cut.identity
    calls = []
    real_measure = metrics.measure
    monkeypatch.setattr(metrics, "measure", lambda *a, **kw: calls.append(a) or real_measure(*a, **kw))
    r = game.measure(scale="small", setup=setup)["runs"]["rule_28_AW24"]
    assert r["valid"] is False and r["measurement"] is None and r["conservation"]["plan_not_cut"] is False
    assert r["conservation"]["before_identical"] is True and r["plan_identity"] == cut.identity
    assert calls == []
    line = [s for s in _lines(setup) if s.get("name") == "rule_28_AW24" and s.get("kind") == "measure"][-1]
    assert line["valid"] is False


@pytest.mark.data
def test_plan_input_from_the_paths_lumoda(grid0, setup, monkeypatch):
    """Review Focus: path 1's plans are built from the published form of path 1's Lumoda run (the tables on the
    decision input's connection are as long as that run's published form) and `info["input"]["lumoda_key"]` is
    path 1's Lumoda's (not path 0's). `plans` does not simulate; without the Lumoda run a `ValueError`."""
    with pytest.raises(ValueError, match="not in the cache"):
        game.plans("paths", "small", path=2, setup=setup)
    lum1 = game.PathInputs(1, setup).lumoda
    lum0 = game.PathInputs(0, setup).lumoda
    assert lum1.meta["key"] != lum0.meta["key"] and lum1.meta["parameters"]["path"] == 1
    sizes = []
    real = source.decision_input

    def spy(con, season):
        sizes.append({r[0]: con.execute(f"select count(*) from {r[0]}").fetchone()[0]
                      for r in con.execute("show tables").fetchall()})
        return real(con, season)

    monkeypatch.setattr(source, "decision_input", spy)
    folders = sorted(p.name for p in setup.cache.iterdir())
    plans = game.plans("paths", "small", path=1, setup=setup)
    assert sorted(plans) == sorted(f"{a}_{s}_p1" for a in game.MAIN_ARMS for s in constants.TEST_SEASONS)
    for p in plans.values():
        assert p.info["input"] == {"path": 1, "lumoda_key": lum1.meta["key"]}
    assert len(sizes) == 2
    published = {a: len(df) for a, df in simulation.published(lum1).items()}
    assert all(b == published for b in sizes)
    assert sorted(p.name for p in setup.cache.iterdir()) == folders                 # no simulation
    with pytest.raises(ValueError, match="path"):
        game.build_plan("rule", SEASON, 1, "small", lum0, setup=setup)


@pytest.mark.data
def test_oracle_input_real_lumoda(grid0, setup):
    """Smoke test (Task 6 tested only with a toy schedule): `referee.oracle_input` with a real SMALL Lumoda run
    (from `engine.schedule`'s recorded markdown decisions) gives the forecast's cells in the same order; demand
    positive; the price order holds (R17); the markdown phase's price carries Lumoda's discount of at least 30%
    (below list × 0.70 × (1 − returns))."""
    P = game.PathInputs(0, setup)
    for season in constants.TEST_SEASONS:
        g, lt, demand = P.decision_input(season), P.learnt(season), P.demand(season)
        od = referee.oracle_input(P.w, P.lumoda, g, demand[["store_id", "product_id"]], lt.returns["store"])
        assert list(od.columns) == forecast.COLUMNS and len(od) == len(demand) > 0
        assert (od["store_id"].to_numpy() == demand["store_id"].to_numpy()).all()
        assert (od["product_id"].to_numpy() == demand["product_id"].to_numpy()).all()
        assert od["mu_full"].sum() > 0 and od["mu_markdown"].sum() > 0
        game.oracle_price_check(od)
        list_price = g.cells.drop_duplicates("product_id").set_index("product_id")["list_price"]
        upper = list_price.reindex(od["product_id"]).to_numpy() * 0.70 * (1 - lt.returns["store"])
        assert (od["price_markdown"].to_numpy() <= upper + 1e-6).all()
        assert (od["price_full"].to_numpy() > od["price_markdown"].to_numpy()).mean() > 0.9
    P.release_inputs()


@pytest.mark.data
def test_skipped_runs_old_record_invalid(grid0, setup):
    """I2: if the plan of a recorded, valid run leaves the cache, `measure` does not keep the old measurement: the
    record `valid: false`, no measurement, a `skipped` reason. If the Lumoda run leaves, the Lumoda record and the
    arm records of that path likewise. When the files come back they are measured again."""
    name = "rule_SS25"
    assert game.measure(scale="small", setup=setup)["runs"][name]["valid"] is True
    P = game.PathInputs(0, setup)
    p = P.plan("rule", "SS25", build=False)
    content = game.plan_content("rule", "SS25", 0, "small", P.lumoda.meta["key"])
    js = next(setup.plans.glob(f"rule_SS25_p0_{game.plan_key(content)[:20]}.json"))
    hidden = js.with_name(js.name + ".hidden")
    js.rename(hidden)
    try:
        r = game.measure(scale="small", setup=setup)["runs"][name]
        assert r["valid"] is False and r["measurement"] is None and r["skipped"] == "plan not in the cache"
        disk = json.loads(setup.game_path.read_text(encoding="utf-8"))["runs"][name]
        assert disk["valid"] is False and disk["measurement"] is None
    finally:
        hidden.rename(js)
    r = game.measure(scale="small", setup=setup)["runs"][name]
    assert r["valid"] is True and r["plan_identity"] == p.identity and "skipped" not in r

    meta = engine._folder(setup.cache, "lumoda", P.lumoda_prepared().key) / "meta.json"
    del P
    hidden = meta.with_name("meta.json.hidden")
    meta.rename(hidden)
    try:
        k = game.measure(scale="small", setup=setup)
        assert k["lumoda"]["0"]["valid"] is False and k["lumoda"]["0"]["skipped"] == "Lumoda run not in the cache"
        path0 = [r for r in k["runs"].values() if r["path"] == 0]
        assert path0 and all(r["valid"] is False and r["measurement"] is None for r in path0)
    finally:
        hidden.rename(meta)
    k = game.measure(scale="small", setup=setup)
    assert "skipped" not in k["lumoda"]["0"] and k["runs"][name]["valid"] is True


# ---------------------------------------------------------------------------
# Forecast accuracy (Ruling R27)
# ---------------------------------------------------------------------------


def test_accuracy_metrics():
    """Per phase Σ forecast, Σ oracle, WAPE and bias; the total the sum of the two phases; if the cells disagree a
    `ValueError`."""
    h = {"store_id": ["S1", "S1", "S2"], "product_id": ["P1", "P2", "P1"]}
    t = pd.DataFrame(h | {"mu_full": [2.0, 0.0, 1.0], "mu_markdown": [1.0, 1.0, 0.0], "price_full": 1.0,
                          "price_markdown": 1.0})
    k = pd.DataFrame(h | {"mu_full": [1.0, 1.0, 2.0], "mu_markdown": [1.0, 0.0, 0.0], "price_full": 1.0,
                          "price_markdown": 1.0})
    r = game.accuracy_metrics(t, k)
    assert r["cells"] == 3
    assert r["mu_full"] == {"forecast": 3.0, "oracle": 4.0, "wape": 3.0 / 4.0, "bias": -0.25}
    assert r["mu_markdown"] == {"forecast": 2.0, "oracle": 1.0, "wape": 1.0, "bias": 1.0}
    assert r["total"]["forecast"] == 5.0 and r["total"]["oracle"] == 5.0
    assert r["total"]["wape"] == pytest.approx((1 + 0 + 1) / 5) and r["total"]["bias"] == 0.0
    zero = game.accuracy_metrics(t.assign(mu_markdown=0.0), k.assign(mu_markdown=0.0))["mu_markdown"]
    assert zero["wape"] is None and zero["bias"] is None
    with pytest.raises(ValueError, match="same cells"):
        game.accuracy_metrics(t, k.iloc[::-1])


def test_decision_code_digest_unchanged(monkeypatch):
    """Forecast accuracy is on the measurement side: in `MEASURE_FUNCTIONS`, not in `DECISION_FUNCTIONS`. When its
    source changes the measurement digest changes, the decision code digest and the plan key do not (the grid's
    plans stay valid)."""
    for name in ("forecast_accuracy", "accuracy_metrics"):
        assert name in game.MEASURE_FUNCTIONS and name not in game.DECISION_FUNCTIONS
    assert "_measure_forecast" not in game.DECISION_FUNCTIONS
    assert not any("forecast_accuracy" in m or "accuracy_metrics" in m
                   for m in game.decision_texts("oracle").values())
    base = {a: game.decision_code_digest(a) for a in ("rule", "oracle")}
    key = game.plan_key(game.plan_content("opt", SEASON, 0, "small", "a" * 64))
    measure = game.measure_digest(game.measure_texts(), game.MEASURE_VERSION)

    def forecast_accuracy(P, season, opt_plan):                     # as if the measurement code had changed
        return {}

    monkeypatch.setattr(game, "forecast_accuracy", forecast_accuracy)
    assert {a: game.decision_code_digest(a) for a in ("rule", "oracle")} == base
    assert game.plan_key(game.plan_content("opt", SEASON, 0, "small", "a" * 64)) == key
    assert game.measure_digest(game.measure_texts(), game.MEASURE_VERSION) != measure


@pytest.mark.data
def test_forecast_accuracy_small(grid0, setup, monkeypatch):
    """SMALL path 0: `measure` writes both seasons' forecast accuracy to `forecast["0"][season]` (the Lumoda key,
    the opt plan's identity, the measurement and oracle decision code); the value equal to a recomputation by
    `forecast_accuracy`; the receiver cells a subset of all the cells; not recomputed if the inputs are the same,
    recomputed when the measurement code changes. No record for the paths without a Lumoda."""
    _, record = grid0
    assert set(record["forecast"]) == {"0"} and set(record["forecast"]["0"]) == set(constants.TEST_SEASONS)
    P = game.PathInputs(0, setup)
    for season in constants.TEST_SEASONS:
        r = record["forecast"]["0"][season]
        pl = P.plan("opt", season, build=False)
        assert r["valid"] is True and r["plan_identity"] == pl.identity
        assert r["lumoda_key"] == P.lumoda.meta["key"] and r["measure_digest"] == game.MEASURE_DIGEST
        assert r["decision_code"] == game.decision_code_digest("oracle")
        b, a = r["accuracy"]["all"], r["accuracy"]["receiver"]
        assert b["cells"] == len(P.demand(season)) > a["cells"] == r["accuracy"]["receiver_cells"] > 0
        for field in game.ACCURACY_FIELDS:
            assert b[field]["forecast"] > 0 and b[field]["oracle"] > 0 and b[field]["wape"] >= 0
            assert b[field]["bias"] == pytest.approx(b[field]["forecast"] / b[field]["oracle"] - 1)
            assert 0 < a[field]["oracle"] < b[field]["oracle"]
        again = json.loads(json.dumps(game.forecast_accuracy(P, season, pl)))
        assert _same_measurement(again, r["accuracy"])
    P.release_inputs()
    calls = []
    real = game.forecast_accuracy
    monkeypatch.setattr(game, "forecast_accuracy", lambda P_, z, p: calls.append((P_.path, z)) or real(P_, z, p))
    game.measure(scale="small", setup=setup)
    assert calls == []
    monkeypatch.setattr(game, "measure_code", lambda: "other")
    k = game.measure(scale="small", setup=setup)
    assert ({c for c in calls if c[0] == 0} == {(0, z) for z in constants.TEST_SEASONS}
            and len(calls) == len(set(calls)))
    assert {(int(p), z) for p, t in k["forecast"].items() for z, x in t.items() if x["valid"]} == set(calls)
    assert all(x["measure_digest"] == "other" for x in k["forecast"]["0"].values())
    monkeypatch.undo()
    game.measure(scale="small", setup=setup)                                # the digest is back: recomputed
