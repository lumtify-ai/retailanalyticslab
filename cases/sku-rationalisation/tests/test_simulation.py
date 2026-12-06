"""`sku_rationalisation.simulation`: the code digest lists, the key (the multiplier identity), the cache refusal,
Lumoda equivalence on the SMALL world and the cut (no goods reach a cut option by any path), the published form.
FULL equivalence with the published v4 is `test_equivalence_full` (`data` and slow; ~4 min, ~8 GB): skipped
unless the `-m` expression names `slow` (`-m "data and slow"`).

Ported from the Turkish `tests/test_simulasyon.py`.
"""

import shutil
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from initial_allocation import engine
from initial_allocation import game as ia_game

import sku_rationalisation
from sku_rationalisation import simulation

SMALL = {"scale": "small"}

PACKAGE = Path(sku_rationalisation.__file__).resolve().parent


# ---------------------------------------------------------------------------
# Code digest and key
# ---------------------------------------------------------------------------


def _in_package(path: Path) -> set[str]:
    return {a.split(".")[1] for a in engine.imports(path, "sku_rationalisation")
            if a.startswith("sku_rationalisation.") and (PACKAGE / f"{a.split('.')[1]}.py").is_file()}


def test_code_digest_lists(tmp_path):
    """Every module is in `SIMULATION_MODULES` or `RUN_EXCLUDED`, not both; the simulation's import closure
    inside the package is in the key; when a module outside the simulation changes the case digest stays the
    same, when a simulation module changes it differs."""
    present = {y.stem for y in PACKAGE.glob("*.py")}
    inside, outside = set(simulation.SIMULATION_MODULES), set(simulation.RUN_EXCLUDED)
    assert not inside & outside
    assert present <= inside | outside, sorted(present - inside - outside)
    closure, queue = set(), ["simulation"]
    while queue:
        m = queue.pop()
        if m not in closure:
            closure.add(m)
            queue += sorted(_in_package(PACKAGE / f"{m}.py"))
    assert closure | {"__init__"} == inside
    assert {f"sku_rationalisation/{m}.py" for m in inside} <= set(simulation.case_code_files())

    copy = tmp_path / "sku_rationalisation"
    copy.mkdir()
    for y in PACKAGE.glob("*.py"):
        (copy / y.name).write_bytes(y.read_bytes())
    before = simulation.case_code_digest(copy)
    assert before == simulation.case_code_digest()
    (copy / "run_excluded_trial.py").write_text("# measurement\n", encoding="utf-8")
    assert simulation.case_code_digest(copy) == before
    for name in inside:
        y = copy / f"{name}.py"
        old = y.read_bytes()
        y.write_bytes(old + b"\n# decision\n")
        assert simulation.case_code_digest(copy) != before, name
        y.write_bytes(old)


# Three option ids in the real format: the multiplier identity is the generator's, over the Turkish ids the
# English ones translate back to (`simulation.turkish_option_id`); the Turkish test's made-up `O1`..`O3` have none
O1, O2, O3 = "MDL0001-BLK", "MDL0002-BLK", "MDL0003-BLK"


def test_multiplier_changes_the_key(monkeypatch):
    """Review Focus: the same name, two different multipliers → different keys (two arms do not read the same
    cache folder); the same multiplier in another order → the same key; None and an empty map are the same (an
    arm that cuts nothing is Lumoda). The key carries the multiplier identity, the cut options, the path and the
    case code digest; it is worked out without building the world."""
    def h(multipliers, path=0, name="arm", parameters=None):
        return simulation.prepare(name, path=path, multipliers=multipliers, parameters=parameters or {}, **SMALL)

    a = {O1: 0.0, O2: 1.25, O3: 1.0}
    b = {O3: 1.0, O1: 0.0, O2: 1.25}
    ha, hb = h(a), h(b)
    assert ha.key == hb.key
    assert ha.content["initial_buy_multiplier"] is not None and ha.content["cut"] == [O1]
    different = [h({O1: 0.0, O2: 1.3, O3: 1.0}), h({O1: 1.0, O2: 1.25, O3: 0.0}),
                 h({O1: 0.0}), h(None), h(a, path=1), h(a, parameters={"season": "AW24"})]
    keys = {ha.key} | {x.key for x in different}
    assert len(keys) == 1 + len(different)
    assert h(None).key == h({}).key
    assert h(None).content["initial_buy_multiplier"] is None and h(None).content["types"] == {}
    assert set(ha.content["types"]) == set(simulation.CUT_HOOKS)
    assert h({O2: 1.25}).content["types"] == {}                 # a multiplier that cuts nothing wraps nothing
    assert h(a, path=2).demand_seed == ia_game.demand_seed(2) is not None
    assert ha.demand_seed is None
    assert ha.content["case"] == simulation.case_code_digest()
    monkeypatch.setattr(simulation, "case_code_digest", lambda root=None: "other")
    assert h(a).key != ha.key
    monkeypatch.undo()

    for bad in ({O1: -1.0}, {O1: float("nan")}, {O1: float("inf")}):
        with pytest.raises(ValueError):
            h(bad)
    with pytest.raises(ValueError, match="path"):
        h(a, path=7)
    with pytest.raises(ValueError, match="path"):
        h(a, parameters={"path": 2})
    with pytest.raises(ValueError):
        h(a, name="bad name/")


def test_not_written_to_the_allocation_cache():
    """Nothing is written to Initial allocation's or the Markdown calendar's output folder (or below it);
    refused before running."""
    ia = engine.RUN_DIR.resolve().parent                                     # cases/initial-allocation/output
    md = engine.PACKAGE_ROOT.parents[1] / "markdown-calendar" / "output"     # cases/markdown-calendar/output
    for root in (ia, md):
        before = root.exists()
        for place in (root / "runs", root / "sku_rationalisation_trial"):
            with pytest.raises(ValueError, match="read-only"):
                simulation.run("lumoda", path=0, multipliers=None, parameters={}, cache=place, **SMALL)
            assert not (root / "sku_rationalisation_trial").exists()
        assert root.exists() == before
    with pytest.raises(ValueError, match="lazy"):
        simulation.run("lumoda", path=0, multipliers=None, parameters={}, cache=None, lazy=True, **SMALL)


# ---------------------------------------------------------------------------
# SMALL runs
# ---------------------------------------------------------------------------


def _same_run(a, b):
    assert sorted(a.meta["tables"]) == sorted(b.meta["tables"])
    for name in a.meta["tables"]:
        pd.testing.assert_frame_equal(a.table(name), b.table(name), obj=name)
    pd.testing.assert_frame_equal(a.table(engine.TRUTH), b.table(engine.TRUTH), obj=engine.TRUTH)
    assert sorted(a.logs) == sorted(b.logs)
    for name in a.logs:
        pd.testing.assert_frame_equal(a.logs[name], b.logs[name], obj=name)


def test_equivalence_small(lumoda, cache):
    """`multipliers=None`: table by table, the hidden truth and the logs identical to Initial allocation's
    `engine.run` Lumoda; a second call reads the same record from the cache (lazily too)."""
    assert lumoda.meta["types"] == {} and lumoda.meta["initial_buy_multiplier"] is None
    print(f"\nSMALL Lumoda: engine {lumoda.meta['engine_seconds']} s, total {lumoda.meta['total_seconds']} s")
    _same_run(lumoda, engine.run(name="lumoda", parameters={}, cache=None, **SMALL))
    again = simulation.run("lumoda", path=0, multipliers={}, parameters={}, cache=cache, lazy=True, **SMALL)
    assert again.from_cache and again.meta["key"] == lumoda.meta["key"]
    assert isinstance(again, engine.RunRecord)


def test_no_goods_reach_the_cut_option(cut_run, lumoda, cut_option, w):
    """Review Focus: no cell of the cut option has an order, a shipment (initial allocation, replenishment, RPT,
    opening/closing/manual transfer, outlet transfer, return), stock (store and DC) or a sale (substitute sales
    included); it has demand and none of it was met. In Lumoda the same option had all of them."""
    o, oid = cut_option
    skus = w.products.loc[w.products["option_id"].astype(str) == oid, "product_id"].astype(str).tolist()
    assert skus
    assert cut_run.meta["cut"] == [oid]
    assert set(cut_run.meta["types"]) == set(simulation.CUT_HOOKS)
    for run, present in ((lumoda, True), (cut_run, False)):
        sh = run.table("shipment", products=skus)
        st = run.table("stock", ["units"], products=skus)
        dc = run.table("dc_stock", ["units"], products=skus)
        sa = run.table("sales", ["units"], products=skus)
        po = run.table("purchase_order", products=skus)
        measures = [len(sh), int(st["units"].sum()), int(dc["units"].sum()), len(sa), len(po)]
        if present:
            assert all(x > 0 for x in measures), measures
        else:
            assert measures == [0, 0, 0, 0, 0], measures
    g = cut_run.table(engine.TRUTH, products=skus)
    assert int(g["demand"].sum()) > 0
    assert int(g["own_sales"].sum()) == 0
    assert (g["unmet_demand"] == g["demand"]).all()
    assert int(g["substituted"].sum()) > 0                         # its share moved to the group's stocked options
    # Logs: no initial allocation or RPT decision for the cut option (the wrapped decision is logged)
    ia = cut_run.logs["initial_allocation"]
    assert not ((ia["arg0"] == o) & (ia["value"] > 0)).any()
    assert "index" not in cut_run.logs["rpt"] or not (cut_run.logs["rpt"]["index"] == o).any()
    print(f"\nSMALL cut: {oid} demand {int(g['demand'].sum())}, substituted {int(g['substituted'].sum())}, "
          f"engine {cut_run.meta['engine_seconds']} s")


def test_no_markdown_on_the_cut(cut_run, lumoda, cut_option, w):
    """Ruling R16: the cut option's price is at list on every lane (no rate > 0); Lumoda's markdown marked it
    down. Its demand is not inflated by a discount: on the days before Lumoda's first markdown it is identical in
    both runs (a common customer stream), after it less than Lumoda's; in total less too."""
    o, oid = cut_option
    pl, pc = (k.table("price", ["week_start", "option_id", "markdown_rate"]) for k in (lumoda, cut_run))
    pl, pc = (f[f["option_id"].astype(str) == oid] for f in (pl, pc))
    assert (pl["markdown_rate"] > 0).any()
    assert (pc["markdown_rate"] == 0).all()
    first_md = pd.to_datetime(pl.loc[pl["markdown_rate"] > 0, "week_start"]).min()
    md = cut_run.logs["markdown"]
    assert md[(md["index"] == o) & (md["value"] > 0)].empty
    skus = w.products.loc[w.products["option_id"].astype(str) == oid, "product_id"].astype(str).tolist()
    tl, tc = (k.table(engine.TRUTH, ["date", "store_id", "product_id", "demand"], products=skus)
              for k in (lumoda, cut_run))
    before_l, before_c = (t[pd.to_datetime(t["date"]) < first_md] for t in (tl, tc))
    key = ["date", "store_id", "product_id"]
    pd.testing.assert_frame_equal(before_c.sort_values(key).reset_index(drop=True),
                                  before_l.sort_values(key).reset_index(drop=True))
    after_l, after_c = (int(t.loc[pd.to_datetime(t["date"]) >= first_md, "demand"].sum()) for t in (tl, tc))
    assert after_c < after_l
    print(f"\nSMALL R16: {oid} demand in the cutting run {int(tc['demand'].sum())}, Lumoda {int(tl['demand'].sum())} "
          f"(after Lumoda's first markdown {after_c} ↔ {after_l})")


def test_initial_allocation_of_the_uncut_unchanged(cut_run, lumoda, cut_option, w):
    """A cut changes only the cut: the other options' initial allocation decisions and initial orders are
    identical to Lumoda's (common random numbers; RPT may react to substitution, not tested)."""
    o, oid = cut_option
    a, b = cut_run.logs["initial_allocation"], lumoda.logs["initial_allocation"]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b[b["arg0"] != o].reset_index(drop=True))
    sku_opt = w.products.set_index(w.products["product_id"].astype(str))["option_id"].astype(str)

    def initial(run):
        s = run.table("purchase_order")
        s = s[(s["type"].astype(str) == "initial") & (s["product_id"].astype(str).map(sku_opt) != oid)]
        return s.drop(columns=["order_id"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(initial(cut_run), initial(lumoda))


def test_scope_single_game_season(w, cache):
    """The multiplier carries only the Collection options of a single game season; if `parameters['season']` is
    given, the same season. Otherwise `ValueError` (before running, while the world is built)."""
    opt = w.options
    ids = lambda m: opt.loc[m, "option_id"].astype(str).tolist()  # noqa: E731
    aw = ids((opt["season_code"] == "AW24") & (opt["line"] == "Collection"))
    ss = ids((opt["season_code"] == "SS25") & (opt["line"] == "Collection"))
    out = ids((opt["season_code"] == "AW24") & (opt["line"] == "Outlet"))
    aw25 = ids((opt["season_code"] == "AW25") & (opt["line"] == "Collection"))
    for multipliers, p in (({aw[0]: 0.0, ss[0]: 0.0}, {}), ({out[0]: 0.0}, {}), ({aw25[0]: 0.0}, {}),
                           ({aw[0]: 0.0}, {"season": "SS25"})):
        with pytest.raises(ValueError, match="season|Collection"):
            simulation.run("scope", path=0, multipliers=multipliers, parameters=p, cache=cache, **SMALL)
    assert not list(Path(cache).glob("scope_*"))


def test_published_small(lumoda, cut_run, tmp_path):
    """The Lumoda run's published form is written to a temporary DuckDB: 18 tables, the same row counts as
    `engine.published_form`. The cutting run's published form is not asked for (the learning input is
    Lumoda)."""
    path = simulation.published(lumoda, tmp_path)
    assert path.is_file() and path.parent == tmp_path
    expected = engine.published_form({a: lumoda.table(a) for a in lumoda.meta["tables"]}, "small")
    con = duckdb.connect(str(path), read_only=True)
    try:
        tables = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
        assert tables == set(expected) and len(tables) == 18
        for name, df in expected.items():
            assert con.execute(f"select count(*) from {name}").fetchone()[0] == len(df), name
        assert con.execute("select sum(units) from sales").fetchone()[0] == int(expected["sales"]["units"].sum())
    finally:
        con.close()
    with pytest.raises(ValueError, match="Lumoda"):
        simulation.published(cut_run, tmp_path)
    default = simulation.published(lumoda)
    try:
        assert default.is_file()
    finally:
        shutil.rmtree(default.parent, ignore_errors=True)


# ---------------------------------------------------------------------------
# FULL (the supervisor runs it)
# ---------------------------------------------------------------------------


@pytest.mark.data
@pytest.mark.slow
def test_equivalence_full(request, tmp_path):
    """Path 0, `multipliers=None` → its published form is the published v4: the row counts of the 18 tables and
    Σ sales units identical to the published data in DuckDB (one FULL run, ~4 min, ~8 GB; cached). Slow: runs
    only if the `-m` expression names `slow` (`-m "data and slow"`)."""
    if "slow" not in (request.config.getoption("markexpr") or ""):
        pytest.skip('slow: run with -m "data and slow"')
    from retail_analytics import source
    if not Path(source.DEFAULT_PATH).exists():
        pytest.skip("no published v4 (LUMODA_V4_DB)")
    k = simulation.run("lumoda", path=0, multipliers=None, parameters={}, lazy=True)
    print(f"\nrun: {'from the cache' if k.from_cache else 'new'}; engine {k.meta.get('engine_seconds')} s, "
          f"total {k.meta.get('total_seconds')} s; peak memory {k.meta.get('peak_memory_gb')} GB")
    path = simulation.published(k, tmp_path)
    a, b = duckdb.connect(str(path), read_only=True), source.connect()
    try:
        tables = sorted(r[0] for r in a.execute("select table_name from information_schema.tables").fetchall())
        assert len(tables) == 18
        for name in tables:
            assert (a.execute(f"select count(*) from {name}").fetchone()[0]
                    == b.execute(f"select count(*) from {name}").fetchone()[0]), name
        assert (int(a.execute("select sum(units) from sales").fetchone()[0])
                == int(b.execute("select sum(units) from sales").fetchone()[0]))
    finally:
        a.close()
        b.close()
    assert sorted(k.logs) == ["initial_allocation", "markdown", "rpt"]
