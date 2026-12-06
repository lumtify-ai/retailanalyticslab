"""`markdown_calendar.simulation` and `markdown_calendar.referee`: the code-digest lists, the key, the cache
rejection, equivalence in the SMALL world, the RPT schedule (the same goods), the oracle input, the true ε, the
metrics' consistency on a real run.

The SMALL world (20 stores + ONL, 357 options, 1277 days; SS25's 32 Collection options; the free decision
window 1036–1064, markdown 1092, exit 1148): a full-window run ~6–7 s. Once per module: Initial allocation's
engine Lumoda (`engine.run`, no cache), the case's Lumoda run, a Lumoda run replaying its RPT schedule, the
free optimisation arm and the rule arm (in a temporary cache). The optimisation arm's learnt object is
synthetic (ε̂ 1.8, a flat life cycle, chain size shares): what is tested is the same goods, not accuracy.
FULL equivalence with the published v4 is `test_equivalence_full` (`data`; the supervisor runs it).

Ported from the Turkish `tests/test_simulasyon.py`: the same tests and numbers.
"""

import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine
from initial_allocation import metrics as ia_metrics
from initial_allocation import source as ia_source

import markdown_calendar
from markdown_calendar import metrics, policy, referee, simulation, source
from markdown_calendar.forecast import Forecaster
from markdown_calendar.learning import Learnt

SMALL = {"scale": "small"}
SEASON = "SS25"
PACKAGE = Path(markdown_calendar.__file__).resolve().parent


def synthetic_learnt() -> Learnt:
    empty = {c: pd.Series(dtype=t) for c, t in (("season_type", str), ("level", str), ("group", str),
                                                ("wave", "int64"), ("week", "int64"), ("multiplier", float),
                                                ("source", str))}
    return Learnt(
        test_season=SEASON, end=datetime.date(2025, 5, 5), seasons=("SS23", "SS24"),
        eps_promotion={"*": 1.8}, eps_markdown={"*": 1.28}, eps_plain=0.2, life_cycle=pd.DataFrame(empty),
        weekday={}, special_day={},
        size_share=pd.DataFrame({c: pd.Series(dtype=t) for c, t in (("store_id", str), ("option_id", str),
                                                                     ("product_id", str), ("share", float))}),
        salvage=0.13, returns={"store": 0.06, "online": 0.27}, transaction_discount=0.02)


@pytest.fixture(scope="module")
def w():
    return engine.world("small")


@pytest.fixture(scope="module")
def idx(w):
    return source.season_options(w.options, SEASON)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


@pytest.fixture(scope="module")
def lumoda_engine():
    return engine.run(name="lumoda", parameters={}, cache=None, **SMALL)


@pytest.fixture(scope="module")
def lumoda(cache):
    return simulation.run("lumoda", None, parameters={}, rpt_schedule=None, cache=cache, **SMALL)


@pytest.fixture(scope="module")
def schedule(lumoda):
    return simulation.rpt_schedule(lumoda)


def _opt(idx):
    lt = synthetic_learnt()
    return lambda base: policy.Optimisation(base, idx, lt, mode="free", eps="promotion")


@pytest.fixture(scope="module")
def opt(idx, schedule, cache):
    return simulation.run("opt_SS25", _opt(idx), parameters={"season": SEASON}, rpt_schedule=schedule,
                          cache=cache, **SMALL)


# ---------------------------------------------------------------------------
# Code digest and key
# ---------------------------------------------------------------------------


def _in_package(path: Path) -> set[str]:
    return {a.split(".")[1] for a in engine.imports(path, "markdown_calendar")
            if a.startswith("markdown_calendar.") and (PACKAGE / f"{a.split('.')[1]}.py").is_file()}


def test_code_digest_lists(tmp_path, monkeypatch):
    """Every module is in `SIMULATION_MODULES` or in `RUN_EXCLUDED`, not in both; the in-package import closure
    of the simulation and of the arms (`policy`: the caller builds the arms, the simulation does not import it)
    is in the key; the shared-package closure (learning) too; when measurement code (referee, metrics) changes
    the case digest stays, when a simulation module changes it differs."""
    from test_leak import ABLATION_MODULES
    present = {y.stem for y in PACKAGE.glob("*.py")}
    inside, outside, abl = set(simulation.SIMULATION_MODULES), set(simulation.RUN_EXCLUDED), set(ABLATION_MODULES)
    assert not inside & outside and not abl & (inside | outside)
    assert present <= inside | outside | abl, sorted(present - inside - outside - abl)
    # Ruling R24: the decomposition arms are not in the case digest (the running grid's key does not change);
    # their own digest is in the arm's parameters (tests/test_policy_ablation.py)
    assert not any(f"markdown_calendar/{m}.py" in simulation.case_code_files() for m in abl)
    assert {"referee", "metrics"} <= outside and inside <= present
    closure, queue = set(), ["simulation", "policy"]
    while queue:
        m = queue.pop()
        if m not in closure:
            closure.add(m)
            queue += sorted(_in_package(PACKAGE / f"{m}.py"))
    assert closure | {"__init__"} == inside
    files = simulation.case_code_files()
    assert {f"markdown_calendar/{m}.py" for m in inside} <= set(files)
    assert {"shared/source.py", "shared/prepare.py", "shared/multipliers.py"} <= set(files)   # learning's closure

    copy = tmp_path / "markdown_calendar"
    copy.mkdir()
    for y in PACKAGE.glob("*.py"):
        (copy / y.name).write_bytes(y.read_bytes())
    before = simulation.case_code_digest(copy)
    assert before == simulation.case_code_digest()
    for name in ("referee", "metrics"):
        (copy / f"{name}.py").write_text((copy / f"{name}.py").read_text(encoding="utf-8") + "\n# measurement\n",
                                         encoding="utf-8")
    assert simulation.case_code_digest(copy) == before
    for name in ("policy", "forecast", "model", "learning"):
        y = copy / f"{name}.py"
        old = y.read_bytes()
        y.write_bytes(old + b"\n# decision\n")
        assert simulation.case_code_digest(copy) != before, name
        y.write_bytes(old)


def _schedule(w, day=1036, o=0, units=10):
    return engine.Schedule(rpt={day: {o: units}}, markdown={}, option_count=len(w.options)).freeze()


def test_key_components(w, idx, monkeypatch):
    """The key carries the arm's parameters (α), the `base`'s type, the RPT schedule's identity, the test
    season, the path and the case code digest; a decision arm cannot be built without a schedule, without a
    season, with a wrong season or without its `base`."""
    sc = _schedule(w)

    def rule(a, i=idx):
        return lambda t: policy.Rule(t, i, alpha=a)

    def h(arm=rule(1.0), season=SEASON, schedule=sc, path=0):
        return simulation.prepare("k", arm, path, parameters={"season": season}, rpt_schedule=schedule, **SMALL)

    base = h()
    mk = base.content["policies"]["markdown"]
    assert mk["parameters"]["alpha"] == 1.0 and mk["base_policy"]["class_name"].endswith("LumodaMarkdown")
    assert base.content["policies"]["rpt"]["base_policy"]["parameters"]["schedule"] == sc.identity
    assert base.content["parameters"] == {"season": SEASON, "path": 0, simulation.CASE: simulation.case_code_digest()}
    aw = source.season_options(w.options, "AW24")
    different = [h(arm=rule(1.25)), h(schedule=_schedule(w, units=11)), h(season="AW24", arm=rule(1.0, aw)),
                 h(path=1), h(arm=lambda t: policy.Uniform(t, idx, 0.3))]
    keys = {base.key} | {x.key for x in different}
    assert len(keys) == 1 + len(different)
    assert h(path=1).demand_seed == 20261020 and base.demand_seed is None
    monkeypatch.setattr(simulation, "case_code_digest", lambda root=None: "other")
    assert h().key != base.key
    monkeypatch.undo()

    with pytest.raises(ValueError, match="RPT schedule"):
        h(schedule=None)
    with pytest.raises(ValueError, match="season"):
        simulation.prepare("k", rule(1.0), parameters={}, rpt_schedule=sc, **SMALL)
    with pytest.raises(ValueError, match="R5"):
        h(season="AW24")                                  # an AW24 run with the SS25 options
    with pytest.raises(ValueError, match="R5"):
        h(arm=rule(1.0, idx[:-1]))
    with pytest.raises(ValueError, match="base"):
        h(arm=lambda t: policy.Rule(lambda g: t(g), idx, alpha=1.0))   # another object wrapping the base
    with pytest.raises(ValueError, match="option count"):
        h(schedule=engine.Schedule(rpt={}, markdown={}, option_count=3))
    with pytest.raises(ValueError, match="path"):
        simulation.prepare("k", None, 0, parameters={"path": 2}, rpt_schedule=None, **SMALL)
    with pytest.raises(ValueError, match="Lumoda run"):
        simulation.rpt_schedule(engine.Run(tables={}, truth=pd.DataFrame(), meta={"types": {"rpt": "x"}}))


def test_cache_rejection(tmp_path):
    """Nothing is written into Initial allocation's output folder (or below it); rejected without running."""
    for place in (engine.RUN_DIR, engine.RUN_DIR.parent / "markdown_trial"):
        with pytest.raises(ValueError, match="read-only"):
            simulation.run("lumoda", None, parameters={}, rpt_schedule=None, cache=place, **SMALL)
        assert not (engine.RUN_DIR.parent / "markdown_trial").exists()
    with pytest.raises(ValueError, match="lazy"):
        simulation.run("lumoda", None, parameters={}, rpt_schedule=None, cache=None, **SMALL)


# ---------------------------------------------------------------------------
# SMALL runs
# ---------------------------------------------------------------------------


def _same_run(a, b, logs=True):
    assert sorted(a.meta["tables"]) == sorted(b.meta["tables"])
    for name in a.meta["tables"]:
        pd.testing.assert_frame_equal(a.table(name), b.table(name), obj=name)
    pd.testing.assert_frame_equal(a.table("truth"), b.table("truth"), obj="truth")
    if logs:
        assert sorted(a.logs) == sorted(b.logs)
        for name in a.logs:
            pd.testing.assert_frame_equal(a.logs[name], b.logs[name], obj=name)


def test_equivalence_small(lumoda, lumoda_engine, cache):
    """`build_arm=None`: table by table, the hidden truth and the logs identical to Initial allocation's
    `engine.run` Lumoda; the key carries the case digest; a second call reads the same record from the cache."""
    assert lumoda.meta["types"] == {} and lumoda.meta["parameters"][simulation.CASE] == simulation.case_code_digest()
    assert sorted(lumoda.logs) == ["initial_allocation", "markdown", "rpt"]
    print(f"\nSMALL Lumoda: engine {lumoda.meta['engine_seconds']} s, total {lumoda.meta['total_seconds']} s")
    _same_run(lumoda, lumoda_engine)
    again = simulation.run("lumoda", None, parameters={}, rpt_schedule=None, cache=cache, **SMALL)
    assert again.from_cache and again.meta["key"] == lumoda.meta["key"]
    assert simulation.lumoda_name(0) == "lumoda" and simulation.lumoda_name(3) == "p3_lumoda"


def test_schedule_lumoda_small(lumoda, schedule, cache):
    """Lumoda's markdown + Lumoda's RPT schedule (every option) = the Lumoda run exactly; the RPT log is what
    the schedule replays (the same as Lumoda's log)."""
    assert len(schedule.rpt) > 0
    k = simulation.run("lumoda_schedule", None, parameters={}, rpt_schedule=schedule, cache=cache, **SMALL)
    assert k.meta["policies"]["rpt"]["base_policy"]["parameters"]["schedule"] == schedule.identity
    _same_run(k, lumoda)
    assert simulation.rpt_schedule(lumoda).identity == schedule.identity


def test_rpt_same_small(opt, lumoda, w, idx):
    """The free optimisation arm + Lumoda's RPT schedule: the RPT rows of `purchase_order`, the test options'
    initial-allocation shipments and supply identical to Lumoda's; the arm really decided differently (an
    option marked down before the markdown, sales changed); the arm's contracts hold in the log and in the
    applied price."""
    log = opt.logs["markdown"]
    assert list(log.columns) == list(policy.LOG_COLUMNS)
    markdown = w.options["markdown_day"].to_numpy()[log["option"].to_numpy()]
    early = log[(log["rate"] > 0) & (log["day"] < markdown)]
    print(f"\nSMALL opt: engine {opt.meta['engine_seconds']} s; marked down before the markdown "
          f"{early['option'].nunique()}/{len(idx)} options")
    assert early["option"].nunique() > 0
    assert set(log["option"]) <= set(idx.tolist())
    k = metrics.conservation(opt, lumoda, "free", w)
    assert all(k.values()), k
    pd.testing.assert_frame_equal(opt.logs["rpt"], lumoda.logs["rpt"])
    pd.testing.assert_frame_equal(opt.logs["initial_allocation"], lumoda.logs["initial_allocation"])
    assert not opt.table("sales")["units"].equals(lumoda.table("sales")["units"])
    # Lumoda's markdown changed by the arm's decision on the test options, the same on the others
    fa, fl = opt.table("price"), lumoda.table("price")
    test_id = set(w.options["option_id"].astype(str).to_numpy()[idx])
    outside = ~fa["option_id"].astype(str).isin(test_id) | (fa["price_lane"].astype(str) == "outlet")
    pd.testing.assert_frame_equal(fa[outside].reset_index(drop=True),
                                  fl[outside.to_numpy()].reset_index(drop=True))


def test_metrics_small_consistency(opt, lumoda, w):
    """On a real run: markdown TRY and the full-price STR the same as Initial allocation's `_money` (the same
    scope); the supply and the contribution gap = the revenue gap (the same goods); the quartiles sum to the
    whole; accuracy and side effects finite."""
    a, b = metrics.compute(opt, w, SEASON), metrics.compute(lumoda, w, SEASON)
    for r in (a, b):
        assert r["option_count"] == 32 and np.isfinite(r["contribution"])
    assert a["supply_units"] == b["supply_units"] and a["supply_cost"] == b["supply_cost"]
    assert a["contribution"] - b["contribution"] == pytest.approx(a["total_revenue"] - b["total_revenue"])
    assert a["marked_down_options"] >= 1 and a["first_markdown_week_median"] < 0 < a["mean_deepest"]

    cmap = ia_source.build_map(w)
    for run, r in ((opt, a), (lumoda, b)):
        k = ia_metrics.Scope(w, cmap, source.season_options(w.options, SEASON))
        sales = run.table("sales", ia_metrics.SALES_COLUMNS, products=k.skus)
        po = run.table("purchase_order", ia_metrics.ORDER_COLUMNS, products=k.skus)
        received = ia_metrics._received(po, run.table("quality_control", ["order_id", "defective"]), k)
        p = ia_metrics._money(sales, run.table("price", metrics.PRICE), k, received["order"])
        assert r["markdown_try"] == pytest.approx(p["markdown_try"])
        assert r["markdown_try_online"] == pytest.approx(p["markdown_try_online"])
        assert r["full_price_str"] == pytest.approx(p["full_price_str"])
        assert r["supply_units"] == received["order"]

    s = metrics.markdown_start_str(lumoda, w, SEASON)
    c = metrics.quartiles(opt, w, SEASON, s)
    for name in ("total_revenue", "markdown_try", "exit_left_units", "dead_stock_units", "contribution"):
        assert c[name].sum() == pytest.approx(a[name]), name
    assert c["option_count"].tolist() == [8, 8, 8, 8]
    i = metrics.accuracy(opt, w)
    assert i["rows"] > 0 and np.isfinite(i["wape"])
    y = metrics.side_effects(opt, lumoda, w, SEASON)
    assert np.isfinite(y["revenue_gap_non_test"]) and y["substitute_received"] >= 0
    print(f"\nSMALL opt − Lumoda: revenue {a['total_revenue'] - b['total_revenue']:,.0f}, markdown TRY "
          f"{a['markdown_try'] - b['markdown_try']:,.0f}, accuracy WAPE {i['wape']:.1f}, non-test revenue "
          f"{y['revenue_gap_non_test']:,.0f}, manual transfer gap {y['manual_transfer_gap']:,.0f}")


class _RuleSpy(policy.Rule):
    """The rule arm; on every decision it probes the in-stock history of the ONL cells (the last `RATE_DAYS` days)."""

    def sales_rate(self, g):
        c, _position, online, _s, _sp = self._cell_structure(g.world)
        d = int(g.day)
        start = max(0, d - policy.RATE_DAYS)
        on = c[online]
        st = np.asarray(g.in_stock_history[start:d, on], dtype=bool)
        sold = np.asarray(g.sales_history[start:d, on])
        self.probes.append((d, int(st.sum()), st.size, int((sold[~st] > 0).sum()),
                            float(sold[st].sum())))
        return super().sales_rate(g)


def test_rule_onl_in_stock_small(idx, schedule, cache, lumoda, w):
    """T4: the rule's rate relies on the engine's in-stock flag in the ONL cell (ONL in stock ⇔ the SKU's DC
    stock before that day's sales > 0; dongu.py steps 14/17). In a SMALL run: no sales on an out-of-stock ONL
    day, the ONL cells have in-stock days and sales in the decision window (the rate really includes ONL). The
    rule arm runs end to end in the engine and keeps the same goods."""
    arms = []

    def build(t):
        k = _RuleSpy(t, idx, alpha=1.0)
        k.probes = []
        arms.append(k)
        return k

    k = simulation.run("rule_spy", build, parameters={"season": SEASON}, rpt_schedule=schedule,
                       cache=cache, lazy=False, **SMALL)
    y = np.array(arms[0].probes)
    assert len(y) > 0
    assert (y[:, 3] == 0).all(), "sales on an out-of-stock ONL day"
    assert y[:, 1].sum() > 0 and y[:, 4].sum() > 0
    print(f"\nSMALL rule: ONL in-stock cell-day share {y[:, 1].sum() / y[:, 2].sum():.3f}, "
          f"{len(y)} decisions")
    assert all(metrics.conservation(k, lumoda, "free", w).values())


# ---------------------------------------------------------------------------
# Referee
# ---------------------------------------------------------------------------


def test_oracle_input_shape(w, idx):
    """The cells are the test options' cells outside the outlet transfer (the same set as the forecaster's),
    the days `[min free window, max exit)`; base = λ (float32), ε = the cell ε; the oracle finds every option's
    cells and horizon in the input; a day outside the horizon is an error."""
    g = referee.oracle_input(w, idx)
    win = source.decision_window(w.options, idx, "free")
    exit_ = w.options["exit_day"].to_numpy()[idx]
    assert g.days[0] == win.min() and g.days[-1] == exit_.max() - 1
    assert g.base.shape == (len(g.days), len(g.cell)) and g.eps.shape == (len(g.cell),)
    t = Forecaster(synthetic_learnt(), idx)
    t._world(w)
    every = np.sort(np.concatenate([t._opt[int(o)].cell for o in idx]))
    np.testing.assert_array_equal(g.cell, every)
    for u in (0, len(g.days) // 2, len(g.days) - 1):
        np.testing.assert_array_equal(g.base[u], w.native.lam.gun(int(g.days[u]))[g.cell].astype(np.float32))
    np.testing.assert_array_equal(g.eps, np.asarray(w.native.esneklik_hucre)[g.cell])
    for o in idx:
        g.columns(t._opt[int(o)].cell)
        g.rows(np.arange(int(win[list(idx).index(o)]), int(exit_.max())))
    short = referee.oracle_input(w, idx, np.arange(1092, 1099))
    assert short.base.shape == (7, len(g.cell))
    with pytest.raises(ValueError, match="day range"):
        referee.oracle_input(w, idx, np.array([w.native.lam.gun_sayisi]))


def test_oracle_small(idx, schedule, cache, lumoda, w):
    """The oracle arm runs end to end in the engine with the referee's input (every decision's horizon and
    cells in the input), keeps the same goods; the input's identity is in the key."""
    g = referee.oracle_input(w, idx)
    lt = synthetic_learnt()
    k = simulation.run("oracle_SS25", lambda t: policy.Oracle(t, idx, lt, g), parameters={"season": SEASON},
                       rpt_schedule=schedule, cache=cache, **SMALL)
    assert k.meta["policies"]["markdown"]["parameters"]["oracle_input"] == g.identity()
    assert (k.logs["markdown"]["rate"] > 0).any()
    assert all(metrics.conservation(k, lumoda, "free", w).values())


def test_true_eps(lumoda, w):
    """The sales-weighted cell ε in the test options' markdown period: the same as an independent join."""
    sales = lumoda.table("sales", ["date", "store_id", "product_id", "units"])
    r = referee.true_eps(w, sales, SEASON)
    opt = w.options
    u = w.products.assign(sku=np.arange(len(w.products)))
    cell = pd.DataFrame({"store_id": w.stores["store_id"].astype(str).to_numpy()[w.cell_store],
                         "product_id": w.products["product_id"].astype(str).to_numpy()[w.cell_sku],
                         "eps": np.asarray(w.native.esneklik_hucre)})
    s = sales.astype({"store_id": str, "product_id": str}).merge(u[["product_id", "option_id"]], on="product_id")
    s = s.merge(opt[["option_id", "line", "season_code", "markdown_day", "exit_day", "category"]],
                on="option_id")
    day = (pd.to_datetime(s["date"]) - pd.Timestamp("2022-07-04")).dt.days
    s = s[(s["line"] == "Collection") & (s["season_code"] == SEASON) & (s["units"] > 0)
          & (day >= s["markdown_day"]) & (day < s["exit_day"])].merge(cell, on=["store_id", "product_id"])
    s["ae"] = s["units"] * s["eps"]
    assert r["*"] == pytest.approx(s["ae"].sum() / s["units"].sum())
    for cat, d in s.groupby("category"):
        assert r[cat] == pytest.approx(d["ae"].sum() / d["units"].sum()), cat
    assert set(r) == set(s["category"]) | {"*"}
    assert 1.0 < r["*"] < 3.0
    assert referee.true_eps(w, sales.iloc[:0], SEASON) == {}


# ---------------------------------------------------------------------------
# FULL (the supervisor runs it)
# ---------------------------------------------------------------------------


@pytest.mark.data
def test_equivalence_full():
    """Path 0 Lumoda (`build_arm=None`) → its published form is the published v4: the row counts of the 18
    tables and Σ sales units identical to the published data in DuckDB (one FULL run, ~4–6 min, ~8 GB; cached)."""
    if not Path(source.DATABASE).exists():
        pytest.skip("no published v4")
    k = simulation.run(simulation.lumoda_name(0), None, parameters={}, rpt_schedule=None)
    print(f"\nrun: {'from the cache' if k.from_cache else 'new'}; engine {k.meta.get('engine_seconds')} s, "
          f"total {k.meta.get('total_seconds')} s; peak memory {k.meta.get('peak_memory_gb')} GB")
    t = simulation.published(k)
    assert len(t) == 18
    con = source.connect()
    try:
        for name in sorted(t):
            assert len(t[name]) == con.execute(f"select count(*) from {name}").fetchone()[0], name
        assert int(t["sales"]["units"].sum()) == int(con.execute("select sum(units) from sales").fetchone()[0])
    finally:
        con.close()
    assert sorted(k.logs) == ["initial_allocation", "markdown", "rpt"]
    assert len(simulation.rpt_schedule(k).rpt) > 0
