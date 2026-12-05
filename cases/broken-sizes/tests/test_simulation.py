"""`broken_sizes.policy` and `broken_sizes.simulation`: the hook (`BrokenTransfer`), plan → engine rows, the key,
the code digest, conservation in the SMALL world, the decision database, FULL equivalence with the published v4.

The fast tests run no engine (the SMALL world is only built, ~3 s). The SMALL tests marked `data` run the engine
up to 8 days after the AW24 decision day (`N_DAYS`; the path's Lumoda and a run with a toy plan, in a temporary
cache, ~10 s each). `test_equivalence_full` is marked `data` and `slow` (a FULL run ~4 min, ~8 GB): skipped by
default, run with `-m "data and slow"` (`conftest.py`).

Ported from the Turkish `tests/test_simulasyon.py`: the same tests and numbers.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from initial_allocation import engine
from initial_allocation.engine import Transfers

import broken_sizes
from broken_sizes import constants, ordering, simulation, source
from broken_sizes import plan as plan_module
from broken_sizes.plan import Plan
from broken_sizes.policy import BrokenTransfer, TransferPlan

SMALL = {"scale": "small"}
SEASON = "AW24"
PACKAGE = Path(broken_sizes.__file__).resolve().parent
DECISION_DAY = simulation.decision_day(SEASON)
N_DAYS = DECISION_DAY + 8
_SA = {"season": SEASON, "arm": "rule"}


# ---------------------------------------------------------------------------
# Hook: BrokenTransfer (no engine run)
# ---------------------------------------------------------------------------


def _tr(*rows) -> Transfers:
    """`Transfers` from (source, destination, sku, units) rows."""
    a = np.array(rows, dtype=np.int64).reshape(-1, 4)
    return Transfers(a[:, 0], a[:, 1], a[:, 2], a[:, 3])


def _rows(t: Transfers) -> list[tuple]:
    return list(zip(t.source.tolist(), t.destination.tolist(), t.sku.tolist(), t.units.tolist(), strict=True))


class _Base:
    """A fake standing in for Lumoda's manual transfer: the same two rows every day; it records the days it is
    called on."""

    def __init__(self):
        self.calls = []

    def __call__(self, view):
        self.calls.append(int(view.day))
        return _tr((7, 8, 9, 1), (7, 6, 5, 2))


def _plan_rows() -> TransferPlan:
    return TransferPlan(source=[1, 1], destination=[2, 3], sku=[10, 11], units=[4, 5], identity="p" * 64, **_SA)


def _view(day: int):
    return SimpleNamespace(day=day)


def test_broken_transfer_decision_day_only():
    """On every day other than the decision day only `base(view)` (the same rows); on the decision day the plan's
    rows too."""
    base = _Base()
    arm = BrokenTransfer(base, _plan_rows(), decision_day=100)
    for day in (0, 99, 101, 107, 1000):
        assert _rows(arm(_view(day))) == [(7, 8, 9, 1), (7, 6, 5, 2)], day
    decision = _rows(arm(_view(100)))
    assert len(decision) == 4 and (1, 2, 10, 4) in decision and (1, 3, 11, 5) in decision
    assert base.calls == [0, 99, 101, 107, 1000, 100]                  # base is called every day (the same draw)


def test_plan_rows_first():
    """On the decision day the order: the plan first, then `base` (the engine takes the same source's stock in
    turn); the type `Transfers`, the array type int64."""
    arm = BrokenTransfer(_Base(), _plan_rows(), decision_day=100)
    t = arm(_view(100))
    assert isinstance(t, Transfers)
    assert _rows(t) == [(1, 2, 10, 4), (1, 3, 11, 5), (7, 8, 9, 1), (7, 6, 5, 2)]
    assert all(a.dtype == np.int64 for a in (t.source, t.destination, t.sku, t.units))
    # a numpy integer decision day and day match too
    assert len(BrokenTransfer(_Base(), _plan_rows(), np.int64(100))(_view(np.int64(100))).source) == 4


def test_empty_plan_leaves_base_unchanged():
    arm = BrokenTransfer(_Base(), TransferPlan([], [], [], [], identity="b" * 64, **_SA), decision_day=100)
    assert _rows(arm(_view(100))) == [(7, 8, 9, 1), (7, 6, 5, 2)]


def test_parameters_plan_identity():
    """`parameters()` only the plan's identity and the decision day; `base` shows in the identity by its type."""
    arm = BrokenTransfer(engine.lumoda("manual_transfer"), _plan_rows(), decision_day=100)
    assert arm.parameters() == {"plan": "p" * 64, "decision_day": 100}
    k = engine.policy_identity(arm)
    assert k["parameters"] == {"plan": "p" * 64, "decision_day": 100}
    assert k["base_policy"]["class_name"].endswith("LumodaElleTransfer")   # the generator's own class name
    different = BrokenTransfer(engine.lumoda("manual_transfer"), _plan_rows(), decision_day=101)
    assert engine.policy_identity(different) != k


def test_transfer_plan_structure():
    """int64, a read-only copy; equal lengths; the identity cannot be empty."""
    source_ = np.array([1, 2], dtype=np.int32)
    p = TransferPlan(source_, [3, 4], [5, 6], [7, 8], identity="k", **_SA)
    assert all(a.dtype == np.int64 and not a.flags.writeable for a in (p.source, p.destination, p.sku, p.units))
    source_[0] = 99
    assert p.source.tolist() == [1, 2]                                  # a defensive copy
    assert len(p) == 2
    with pytest.raises(ValueError, match="same length"):
        TransferPlan([1], [2, 3], [4], [5], identity="k", **_SA)
    with pytest.raises(ValueError, match="identity"):
        TransferPlan([], [], [], [], identity="", **_SA)
    for name in ("season", "arm"):
        with pytest.raises(ValueError, match=name):
            TransferPlan([], [], [], [], identity="k", **{**_SA, name: ""})


# ---------------------------------------------------------------------------
# Plan → engine rows
# ---------------------------------------------------------------------------


def _moves(*rows) -> pd.DataFrame:
    """`Plan.moves` from (option_id, product_id, size_order, donor, receiver, units) rows."""
    return pd.DataFrame(rows, columns=plan_module.COLUMNS)


def _toy_world() -> SimpleNamespace:
    return SimpleNamespace(
        stores=pd.DataFrame({"store_id": ["S001", "S002", "S003", "ONL"]}),
        products=pd.DataFrame({"product_id": ["P1", "P2", "P3"]}))


def test_transfer_plan_maps_and_fixes_the_order():
    """store_id → a `w.stores` row, product_id → a `w.products` row; the identity the plan's; the rows in the
    order of the plan's identity (option_id, receiver, donor, size_order), whatever the input order."""
    w = _toy_world()
    rows = [("O1", "P3", 3, "S001", "S003", 2), ("O1", "P1", 1, "S002", "S001", 1),
            ("O1", "P2", 2, "S002", "S003", 4), ("O2", "P1", 1, "S003", "S002", 7)]
    p = Plan(arm="rule", season=SEASON, moves=_moves(*rows))
    tp = simulation.transfer_plan(p, w)
    assert tp.identity == p.identity and (tp.season, tp.arm) == (SEASON, "rule")
    # the simulation orders the rows with the plan's own canonical sort (English edition: `plan.sort_moves`
    # over `plan.ORDER` with canonical id keys, in place of the Turkish `PLAN_SIRASI is plan.SIRA`)
    assert simulation.sort_moves is plan_module.sort_moves
    assert plan_module.ORDER == ["option_id", "receiver", "donor", "size_order"]
    # the order: (option_id, receiver, donor, size_order)
    assert _rows(Transfers(tp.source, tp.destination, tp.sku, tp.units)) == [
        (1, 0, 0, 1), (0, 2, 2, 2), (1, 2, 1, 4), (2, 1, 0, 7)]
    reverse = Plan(arm="rule", season=SEASON, moves=_moves(*rows[::-1]))
    assert reverse.identity == p.identity
    tr = simulation.transfer_plan(reverse, w)
    for a in ("source", "destination", "sku", "units"):
        np.testing.assert_array_equal(getattr(tr, a), getattr(tp, a))


def test_transfer_plan_empty_plan():
    tp = simulation.transfer_plan(plan_module.empty("rule", SEASON, {}), _toy_world())
    assert len(tp) == 0 and tp.identity


def test_transfer_plan_unknown_id():
    w = _toy_world()
    for row, name in ((("O1", "P1", 1, "S999", "S001", 1), "donor"), (("O1", "P1", 1, "S001", "S999", 1), "receiver"),
                      (("O1", "P9", 1, "S001", "S002", 1), "product_id")):
        p = Plan(arm="rule", season=SEASON, moves=_moves(row))
        with pytest.raises(ValueError, match=name):
            simulation.transfer_plan(p, w)


# ---------------------------------------------------------------------------
# Code digest, decision day, key (the SMALL world is only built)
# ---------------------------------------------------------------------------


def test_decision_day():
    from perakende_veri.v4.takvim import gun_indisi as v4_day_index      # the generator's own day index
    assert simulation.decision_day("AW24") == v4_day_index(constants.DECISION["AW24"])
    assert (simulation.decision_day("SS25") == v4_day_index(constants.DECISION["SS25"])
            > simulation.decision_day("AW24"))
    with pytest.raises(ValueError, match="AW25"):
        simulation.decision_day("AW25")


def test_code_digest_lists(tmp_path):
    """Every module is in `SIMULATION_MODULES` or in `RUN_EXCLUDED`, not in both; the case digest depends only on
    the bytes of the simulation modules: it stays when a decision or measurement module (`rule`, `model`,
    `referee`) changes, it differs when `policy` or `simulation` changes."""
    present = {y.stem for y in PACKAGE.glob("*.py")}
    inside, outside = set(simulation.SIMULATION_MODULES), set(simulation.RUN_EXCLUDED)
    assert simulation.SIMULATION_MODULES == ("__init__", "policy", "simulation")
    assert not inside & outside and present <= inside | outside, sorted(present - inside - outside)
    assert inside <= present
    files = simulation.case_code_files()
    assert {f"broken_sizes/{m}.py" for m in inside} <= set(files)
    assert not any(f"broken_sizes/{m}.py" in files for m in outside)

    copy = tmp_path / "broken_sizes"
    copy.mkdir()
    for y in PACKAGE.glob("*.py"):
        (copy / y.name).write_bytes(y.read_bytes())
    before = simulation.case_code_digest(copy)
    assert before == simulation.case_code_digest()
    for name in ("rule", "model", "referee", "forecast", "plan"):
        y = copy / f"{name}.py"
        y.write_bytes(y.read_bytes() + b"\n# decision\n")
    assert simulation.case_code_digest(copy) == before
    for name in ("policy", "simulation", "__init__"):
        y = copy / f"{name}.py"
        old = y.read_bytes()
        y.write_bytes(old + b"\n# simulation\n")
        assert simulation.case_code_digest(copy) != before, name
        y.write_bytes(old)
    # line ends turned to LF
    y = copy / "policy.py"
    y.write_bytes(y.read_bytes().replace(b"\n", b"\r\n"))
    assert simulation.case_code_digest(copy) == before


@pytest.fixture(scope="module")
def w():
    return engine.world("small")


def _toy_plan_small(w, rows=2) -> TransferPlan:
    """A plan valid in the SMALL world, built without running the engine: 1 unit each between two physical
    stores that have a cell of an AW24 Collection SKU (cell: `w.cell_store`/`w.cell_sku`)."""
    products = w.products
    sku = np.flatnonzero((products["season_code"] == SEASON).to_numpy()
                         & (products["line"] == constants.LINE).to_numpy())
    phys = np.flatnonzero(w.stores["type"].isin(constants.PHYSICAL_TYPES).to_numpy())
    cs, ck = np.asarray(w.cell_store), np.asarray(w.cell_sku)
    s, d, k = [], [], []
    for u in sku:
        m = np.intersect1d(cs[ck == u], phys)
        if len(m) >= 2:
            s.append(m[0]), d.append(m[1]), k.append(u)
        if len(s) == rows:
            break
    assert len(s) == rows
    return TransferPlan(s, d, k, [1] * rows, identity="toy-" + "0" * 60, **_SA)


def _prepare(w, plan=None, identity=None, decision=DECISION_DAY, season=SEASON, arm="rule", **extra):
    tp = _toy_plan_small(w) if plan is None else plan
    tp = TransferPlan(tp.source, tp.destination, tp.sku, tp.units,
                      identity=tp.identity if identity is None else identity,
                      season=season, arm=arm)                            # the plan from the run's season and arm
    sc = engine.Schedule(rpt={1036: {0: 10}}, markdown={}, option_count=len(w.options)).freeze()
    return simulation.prepare("k", 0, plan=tp, schedule=extra.pop("schedule", sc), decision_day=decision,
                              parameters={"season": season, "arm": arm}, **SMALL, **extra)


def test_key_components(w):
    """The key carries the plan's identity, the decision day, the schedule's identity, `base`'s type, the arm's
    name, the path and the case digest; the hooks manual_transfer, rpt, markdown."""
    h = _prepare(w)
    assert sorted(h.policies) == ["manual_transfer", "markdown", "rpt"]
    assert h.content["types"]["manual_transfer"].endswith("BrokenTransfer")
    mt = h.content["policies"]["manual_transfer"]
    assert mt["parameters"] == {"plan": "toy-" + "0" * 60, "decision_day": DECISION_DAY}
    assert mt["base_policy"]["class_name"].endswith("LumodaElleTransfer")
    sp = h.content["policies"]["rpt"]["base_policy"]["parameters"]
    assert sp["schedule"] == h.policies["rpt"].base.schedule.identity and sp["options"] == list(range(len(w.options)))
    assert h.content["policies"]["markdown"]["base_policy"]["parameters"]["schedule"] == sp["schedule"]
    assert h.content["parameters"] == {"season": SEASON, "arm": "rule", "path": 0}
    assert h.content["case"] == simulation.case_code_digest()
    assert h.demand_seed is None
    p1 = simulation.prepare("k", 1, plan=h.policies["manual_transfer"].plan, schedule=h.policies["rpt"].base.schedule,
                            decision_day=DECISION_DAY, parameters={"season": SEASON, "arm": "rule"}, **SMALL)
    assert p1.demand_seed == 20261020 and p1.key != h.key and p1.content["parameters"]["path"] == 1


def test_lumoda_prepared_without_hooks(w):
    h = simulation.prepare("lumoda", 0, parameters={}, **SMALL)
    assert h.policies == {} and h.content["types"] == {} and "policies" not in h.content
    assert h.content["case"] == simulation.case_code_digest()
    assert simulation.lumoda_name(0) == "lumoda" and simulation.lumoda_name(3) == "p3_lumoda"
    assert simulation.prepare("lumoda", 2, parameters={}, **SMALL).key != h.key


def test_key_changes_with_the_plan(w):
    """The plan's identity, the decision day (season), the schedule's content, the path, the arm's name and the
    number of days change the key; the same input gives the same key."""
    base = _prepare(w)
    assert _prepare(w).key == base.key
    sc2 = engine.Schedule(rpt={1036: {0: 11}}, markdown={}, option_count=len(w.options)).freeze()
    different = [_prepare(w, identity="other-" + "1" * 58), _prepare(w, schedule=sc2), _prepare(w, arm="opt"),
                 _prepare(w, season="SS25", decision=simulation.decision_day("SS25")), _prepare(w, n_days=N_DAYS)]
    assert len({base.key} | {x.key for x in different}) == 6
    # the same identity, different rows: the same key (the identity stands for the content; the rows derive from it)
    empty = TransferPlan([], [], [], [], identity="toy-" + "0" * 60, **_SA)
    assert _prepare(w, plan=empty).key == base.key


def test_key_unchanged_when_the_decision_module_changes(w, monkeypatch, tmp_path):
    """When a decision module (`rule.py` bytes) changes, the case digest and the key stay: a decision change
    enters through the plan's identity. When a simulation module (`policy.py`) changes, the key changes."""
    copy = tmp_path / "broken_sizes"
    copy.mkdir()
    for y in PACKAGE.glob("*.py"):
        (copy / y.name).write_bytes(y.read_bytes())
    base = _prepare(w)
    real_digest = simulation.case_code_digest
    monkeypatch.setattr(simulation, "case_code_digest", lambda root=None: real_digest(copy))
    assert _prepare(w).key == base.key                                   # the copy is identical
    (copy / "rule.py").write_bytes((copy / "rule.py").read_bytes() + b"\n# changed\n")
    assert _prepare(w).key == base.key                                   # the decision module is not in the key
    (copy / "policy.py").write_bytes((copy / "policy.py").read_bytes() + b"\n# changed\n")
    assert _prepare(w).key != base.key


def test_prepare_checks(w):
    tp = _toy_plan_small(w)
    sc = engine.Schedule(rpt={}, markdown={}, option_count=len(w.options)).freeze()
    par = {"season": SEASON, "arm": "rule"}

    def h(**extra):
        arg = {"plan": tp, "schedule": sc, "decision_day": DECISION_DAY, "parameters": par, **SMALL, **extra}
        return simulation.prepare("k", **arg)

    h()
    with pytest.raises(ValueError, match="schedule"):
        h(schedule=None)
    with pytest.raises(ValueError, match="decision_day"):
        h(decision_day=None)
    with pytest.raises(ValueError, match="season"):
        h(parameters={"arm": "rule"})
    with pytest.raises(ValueError, match="season"):
        h(parameters={"season": "AW25", "arm": "rule"})
    with pytest.raises(ValueError, match="arm"):
        h(parameters={"season": SEASON})
    with pytest.raises(ValueError, match="must equal the AW24 decision day"):
        h(decision_day=DECISION_DAY + 7)
    with pytest.raises(ValueError, match="does not reach the decision day"):
        h(n_days=DECISION_DAY)
    with pytest.raises(ValueError, match="option count"):
        h(schedule=engine.Schedule(rpt={}, markdown={}, option_count=3))
    with pytest.raises(ValueError, match="outside the world"):
        h(plan=TransferPlan([0], [10_000], [0], [1], identity="k", **_SA))
    with pytest.raises(ValueError, match="positive"):
        h(plan=TransferPlan([0], [1], [0], [0], identity="k", **_SA))
    # the parameters' key set is strict: in a plan run exactly {season, arm} (+ path), in Lumoda only path
    with pytest.raises(ValueError, match="parameters"):
        h(parameters={**par, "threshold": 2})
    h(parameters={**par, "path": 0})
    with pytest.raises(ValueError, match="parameters"):
        simulation.prepare("lumoda", 0, parameters={"season": SEASON}, **SMALL)
    simulation.prepare("lumoda", 0, parameters={"path": 0}, **SMALL)
    # the plan's season and arm must be the run's parameters'
    for name, value in (("season", "SS25"), ("arm", "opt")):
        wrong = TransferPlan(tp.source, tp.destination, tp.sku, tp.units, identity=tp.identity,
                             **{**_SA, name: value})
        with pytest.raises(ValueError, match=f"the plan's {name}"):
            h(plan=wrong)
    with pytest.raises(ValueError, match="path"):
        h(parameters={**par, "path": 2})
    with pytest.raises(ValueError, match="scale"):
        simulation.prepare("k", 0, "medium", parameters={})
    with pytest.raises(ValueError, match="run name"):
        simulation.prepare("a/b", 0, parameters={}, **SMALL)
    with pytest.raises(ValueError, match="Lumoda"):
        simulation.prepare("lumoda", 0, schedule=sc, parameters={}, **SMALL)
    with pytest.raises(ValueError, match="Lumoda run"):
        simulation.schedule(engine.Run(tables={}, truth=pd.DataFrame(), meta={"types": {"rpt": "x"}}))


def test_cache_rejection(tmp_path):
    """Nothing is written into Initial allocation's output folder (or below it); rejected without running."""
    for place in (engine.RUN_DIR, engine.RUN_DIR.parent / "broken_sizes_trial"):
        with pytest.raises(ValueError, match="read-only"):
            simulation.run("lumoda", parameters={}, cache=place, **SMALL)
        assert not (engine.RUN_DIR.parent / "broken_sizes_trial").exists()
    with pytest.raises(ValueError, match="lazy"):
        simulation.run("lumoda", parameters={}, cache=None, **SMALL)


# ---------------------------------------------------------------------------
# SMALL runs (up to 8 days after the AW24 decision day)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


@pytest.fixture(scope="module")
def lumoda(cache):
    return simulation.run("lumoda", parameters={}, cache=cache, n_days=N_DAYS, **SMALL)


@pytest.fixture(scope="module")
def schedule(lumoda):
    return simulation.schedule(lumoda)


def _small_plan(lumoda, w, rows=2) -> tuple[TransferPlan, list[tuple]]:
    """A toy plan: from the (physical store, AW24 Collection SKU) cells with at least 2 units in the decision-day
    stock snapshot, 1 unit each to another physical store that has a cell of the same SKU. Returns (engine rows,
    `Plan.moves` rows). The cells are taken in the Turkish edition's order (canonical id keys)."""
    decision = pd.Timestamp(constants.DECISION[SEASON])
    store, product, stock = lumoda.table("store"), lumoda.table("product"), lumoda.table("stock")
    phys = set(store.loc[store["type"].isin(constants.PHYSICAL_TYPES), "store_id"].astype(str))
    sku = set(product.loc[(product["season_code"] == SEASON) & (product["line"] == constants.LINE),
                          "product_id"].astype(str))
    st = stock[stock["date"] == decision].astype({"store_id": str, "product_id": str})
    st = ordering.sort_frame(st[st["store_id"].isin(phys) & st["product_id"].isin(sku)],
                             [("product_id", "product_id"), ("store_id", "store_id")])
    rows_ = []
    for r in st[st["units"] >= 2].itertuples():
        receivers = ordering.sort_values(set(st.loc[st["product_id"] == r.product_id, "store_id"]) - {r.store_id},
                                         "store_id")
        if receivers:
            this = product["product_id"].astype(str) == r.product_id
            opt = str(product.loc[this, "option_id"].iloc[0])
            size = int(product.loc[this, "size_order"].iloc[0])
            rows_.append((opt, r.product_id, size, r.store_id, receivers[0], 1))
        if len(rows_) == rows:
            break
    assert len(rows_) == rows, "not enough cells in the decision-day snapshot"
    return simulation.transfer_plan(Plan(arm="toy", season=SEASON, moves=_moves(*rows_)),
                                    engine.world("small")), rows_


@pytest.fixture(scope="module")
def toy(lumoda, w):
    return _small_plan(lumoda, w)


@pytest.fixture(scope="module")
def arm(lumoda, schedule, toy, cache):
    return simulation.run("rule_AW24", plan=toy[0], schedule=schedule, decision_day=DECISION_DAY,
                          parameters={"season": SEASON, "arm": "toy"}, cache=cache, n_days=N_DAYS, **SMALL)


def _same_run(a, b, logs=True):
    assert sorted(a.meta["tables"]) == sorted(b.meta["tables"])
    for name in a.meta["tables"]:
        pd.testing.assert_frame_equal(a.table(name), b.table(name), obj=name)
    pd.testing.assert_frame_equal(a.table("truth"), b.table("truth"), obj="truth")
    if logs:
        assert sorted(a.logs) == sorted(b.logs)
        for name in a.logs:
            pd.testing.assert_frame_equal(a.logs[name], b.logs[name], obj=name)


@pytest.mark.data
def test_equivalence_small(lumoda, cache):
    """A run without a plan: no hook injected; table by table, the hidden truth and the logs identical to Initial
    allocation's `engine.run` Lumoda; the key carries the case digest; a second call reads the same record from
    the cache."""
    assert lumoda.meta["types"] == {} and lumoda.meta["case"] == simulation.case_code_digest()
    assert sorted(lumoda.logs) == ["initial_allocation", "markdown", "rpt"]
    print(f"\nSMALL Lumoda ({N_DAYS} days): engine {lumoda.meta['engine_seconds']} s, "
          f"total {lumoda.meta['total_seconds']} s")
    reference = engine.run(name="lumoda", parameters={}, cache=None, n_days=N_DAYS, **SMALL)
    _same_run(lumoda, reference)
    again = simulation.run("lumoda", parameters={}, cache=cache, n_days=N_DAYS, **SMALL)
    assert again.from_cache and again.meta["key"] == lumoda.meta["key"]


@pytest.mark.data
def test_small_arm_run_conservation(lumoda, arm, toy, schedule):
    """SMALL path 0, AW24, a toy plan: up to the decision day `sales`, `stock`, `shipment` identical to the path's
    Lumoda run; the RPT and price logs, `purchase_order` and `price` identical over the whole run (the same
    goods); the plan's rows show in the decision day's `shipment` as `manual_transfer` and the run really
    departs from Lumoda."""
    _plan, rows = toy
    decision = pd.Timestamp(constants.DECISION[SEASON])
    assert sorted(arm.meta["types"]) == ["manual_transfer", "markdown", "rpt"]
    assert arm.meta["policies"]["rpt"]["base_policy"]["parameters"]["schedule"] == schedule.identity
    print(f"\nSMALL plan run: engine {arm.meta['engine_seconds']} s, total {arm.meta['total_seconds']} s")

    for name in ("sales", "stock", "shipment"):
        a, b = arm.table(name), lumoda.table(name)
        a, b = a[a["date"] < decision].reset_index(drop=True), b[b["date"] < decision].reset_index(drop=True)
        assert len(a) > 0
        pd.testing.assert_frame_equal(a, b, obj=name)
    # the hidden truth before the decision day the same too (demand, substitution, loss)
    ta, tb = arm.table("truth"), lumoda.table("truth")
    pd.testing.assert_frame_equal(ta[ta["date"] < decision].reset_index(drop=True),
                                  tb[tb["date"] < decision].reset_index(drop=True), obj="truth")
    # the same goods: orders and price over the whole run, the RPT and markdown logs the same as Lumoda's
    for name in ("purchase_order", "price"):
        pd.testing.assert_frame_equal(arm.table(name), lumoda.table(name), obj=name)
    for name in ("rpt", "markdown", "initial_allocation"):
        pd.testing.assert_frame_equal(arm.logs[name], lumoda.logs[name], obj=f"log {name}")
    assert len(schedule.rpt) > 0

    # the plan's row in the decision day's shipment as manual_transfer
    sh = arm.table("shipment")
    day = sh[(sh["date"] == decision) & (sh["type"].astype(str) == "manual_transfer")].astype(
        {"source": str, "destination": str, "product_id": str})
    for _opt, product, _s, donor, receiver, units in rows:
        present = day[(day["source"] == donor) & (day["destination"] == receiver) & (day["product_id"] == product)]
        assert int(present["units"].sum()) == units, (donor, receiver, product)
    lum_sh = lumoda.table("shipment")
    lum_day = lum_sh[(lum_sh["date"] == decision) & (lum_sh["type"].astype(str) == "manual_transfer")]
    assert len(day) == len(lum_day) + len(rows)                          # Lumoda's manual transfers still there
    assert not arm.table("shipment").equals(lumoda.table("shipment"))


@pytest.mark.data
def test_decision_database_small(lumoda):
    """Path p > 0: the published form of the SMALL Lumoda run is written to a temporary DuckDB under `%TEMP%`,
    `decision_input` reads it, the file is deleted on exit; the identity is the Lumoda run's key. A wrong path and
    a run that is not Lumoda are rejected."""
    path = 3
    lum = SimpleNamespace(meta={**lumoda.meta, "parameters": {**lumoda.meta["parameters"], "path": path}},
                          table=lumoda.table)
    with simulation.decision_database(lum, path) as (con, identity):
        assert identity == lumoda.meta["key"]
        file = Path(con.execute("select path from duckdb_databases() where not internal and path is not null")
                    .fetchone()[0])
        assert file.exists() and Path(file).parent.name.startswith("broken_sizes_path_")
        tables = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
        assert {"stock", "dc_stock", "product", "purchase_order", "store", "store_event", "season", "sales",
                "calendar", "promotion", "pack"} <= tables and len(tables) == 18
        g = source.decision_input(con, SEASON)
        assert g.decision == constants.DECISION[SEASON] and len(g.cells) > 0 and g.cells["stock"].sum() > 0
        assert len(g.sales) > 0 and len(g.in_stock) > 0 and g.stores["eligible"].any()
    assert not file.exists() and not file.parent.exists()
    with pytest.raises(ValueError, match="path"):
        with simulation.decision_database(lum, path + 1):
            pass
    with pytest.raises(ValueError, match="Lumoda run"):
        with simulation.decision_database(SimpleNamespace(meta={"types": {"rpt": "x"}}), 1):
            pass


def test_decision_database_path_zero_lumoda_check():
    """On path 0, if `lumoda_run` is given it must be path 0's Lumoda run (checked before connecting)."""
    arm = SimpleNamespace(meta={"types": {"rpt": "x"}, "parameters": {"path": 0}})
    with pytest.raises(ValueError, match="Lumoda run"):
        with simulation.decision_database(arm, 0):
            pass
    p2 = SimpleNamespace(meta={"types": {}, "parameters": {"path": 2}})
    with pytest.raises(ValueError, match="path 2"):
        with simulation.decision_database(p2, 0):
            pass


@pytest.mark.data
def test_decision_database_published_path_zero(data_con):
    """Path 0: the published v4 file, read-only; identity None (learning finds the file's identity itself)."""
    with simulation.decision_database(None, 0) as (con, identity):
        assert identity is None
        assert con.execute("select count(*) from sales").fetchone()[0] > 0
        with pytest.raises(Exception, match="read-only|read only|Cannot execute"):
            con.execute("create table x as select 1")
    lum0 = SimpleNamespace(meta={"types": {}, "parameters": {"path": 0}})
    with simulation.decision_database(lum0, 0) as (con, identity):        # path 0's Lumoda is accepted
        assert identity is None and con.execute("select count(*) from store").fetchone()[0] > 0


# ---------------------------------------------------------------------------
# FULL (the supervisor runs it)
# ---------------------------------------------------------------------------


@pytest.mark.data
@pytest.mark.slow
def test_equivalence_full():
    """Path 0 Lumoda (no plan) → its published form is the published v4: the row counts of the 18 tables and Σ
    sales units identical to the published data in DuckDB (one FULL run, ~4 min, ~8 GB; cached)."""
    if not Path(source.DATABASE).exists():
        pytest.skip("no published v4")
    k = simulation.run(simulation.lumoda_name(0), parameters={})
    print(f"\nrun: {'from the cache' if k.from_cache else 'new'}; engine {k.meta.get('engine_seconds')} s, "
          f"total {k.meta.get('total_seconds')} s; peak memory {k.meta.get('peak_memory_gb')} GB")
    assert k.meta["types"] == {}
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
    assert len(simulation.schedule(k).rpt) > 0
