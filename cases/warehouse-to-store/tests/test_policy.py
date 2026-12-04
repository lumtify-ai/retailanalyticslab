"""`warehouse_to_store.policy`: the v4 arms (the engine's `replenishment(View) -> [C]`
callables) and the post-run check.

Short runs in the SMALL world: the game window is moved forward for the test
(`Settings.window`, autumn 2023; nine Mondays) and the run ends one week after the
window (~3 s). Each arm runs once (module cache) wrapped in an auditor that checks
during the run that the engine will not cut inside the window (request per SKU ≤ DC,
off-mask and online cells 0) and that outside the window the output equals Lumoda's.
In the test the forecaster is trained with a small model from the `View` history of the
window's first Monday (its identity from content).

The tests may import the engine and `perakende_veri`; `policy` may not
(`test_policy_reads_no_hidden_field`, `tests/test_leak.py`). Where a test calls the
generator itself (`simule_et`) the English policy is injected through the engine's
wrapper (`engine._Hook`); a view is changed by replacing fields of the engine's own view
(`View.raw`) and wrapping it again.
"""

import copy
import dataclasses
from datetime import date
from math import inf
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from retail_analytics.multipliers import Multipliers
from test_leak import hidden_accesses, violations

from warehouse_to_store import engine, forecast, policy, source
from warehouse_to_store.allocation import PACK_RULES, UNCONSTRAINED, PackRule, engine_mask
from warehouse_to_store.need import SafetyStock
from warehouse_to_store.policy import ARMS, Settings

WINDOW = (date(2023, 9, 4), date(2023, 10, 30))     # nine Mondays
AFTER = date(2023, 11, 6)                           # the Monday after the window (the run's last day)
FORECAST_PARAMETERS = {**forecast.PARAMETERS, "n_estimators": 20}
_RAW = {en: tr for tr, en in engine.VIEW_FIELDS.items()}


def _day(w, d) -> int:
    t0 = pd.Timestamp(w.calendar["date"].iloc[0])
    return int((pd.Timestamp(d) - t0).days)


def _replace(view, **fields):
    """The view with English fields replaced (on the engine's view, wrapped again)."""
    return engine.View(dataclasses.replace(view.raw, **{_RAW[k]: v for k, v in fields.items()}), view.world)


@pytest.fixture(scope="module")
def w():
    return engine.world("small")


class _Done(Exception):
    pass


@pytest.fixture(scope="module")
def forecaster(w):
    """A small model trained with the `View` history of the window's first Monday."""
    from perakende_veri.v4.motor import simule_et
    from perakende_veri.v4.politika import Politikalar

    d0 = _day(w, WINDOW[0])
    captured = {}
    base = engine.lumoda("replenishment")

    def capture(view):
        if view.day == d0:
            captured["view"] = view
            raise _Done
        return base(view)

    with pytest.raises(_Done):
        simule_et(w.native, Politikalar(**{engine.HOOKS["replenishment"]: engine._Hook(capture, w)}),
                  kayit_talep=False)
    view = captured["view"]
    h = source.build_cell_map(w)
    X, y = forecast.training_set(view.sales_history, view.in_stock_history, h, forecast.view_attributes(w, h), d0)
    return forecast.Forecaster.fit(X, y, FORECAST_PARAMETERS).freeze()


class _Auditor:
    """Wraps the arm; passes on the methods the engine sees (`attach`, `needs_history`,
    `parameters`, `log_table`). Inside the window: request per SKU ≤ DC (the engine's
    proportional cut does not step in), off the engine mask and online cells 0. Outside
    the window: the output exactly Lumoda's."""

    def __init__(self, arm):
        self.arm = self.base = arm
        self.lumoda = engine.lumoda("replenishment")
        self.window_days, self.outside, self.violations = [], 0, []

    @property
    def needs_history(self):
        return self.arm.needs_history

    def attach(self, k):
        self.arm.attach(k)

    def parameters(self):
        return self.arm.parameters()

    def log_table(self):
        return self.arm.log_table()

    def __call__(self, view):
        dc = np.array(view.dc_stock)
        r = np.asarray(self.arm(view))
        w = view.world
        if WINDOW[0] <= pd.Timestamp(view.date).date() <= WINDOW[1]:
            self.window_days.append(int(view.day))
            cs = np.asarray(w.cell_sku)
            if (np.bincount(cs, r, minlength=len(dc)) > dc).any():
                self.violations.append((view.day, "dc"))
            if r[~engine_mask(view)].any():
                self.violations.append((view.day, "mask"))
            if r[np.asarray(w.cell_online)].any():
                self.violations.append((view.day, "online"))
            if (r < 0).any():
                self.violations.append((view.day, "negative"))
        else:
            self.outside += 1
            if not np.array_equal(r, np.asarray(self.lumoda(view))):
                self.violations.append((view.day, "not Lumoda outside the window"))
        return r


RUNS = {
    "lumoda": ("lumoda", {}),
    "rule": ("rule", {}),
    "rule_simple": ("rule_simple", {}),
    "forecast": ("forecast", {}),
    "forecast_floor": ("forecast_floor", {}),
    "rule_tight": ("rule", {"cap": 40.0, "pack": "A"}),     # binds the loose cap, cartons go
    "rule_unconstrained": ("rule", {"unconstrained": True}),
}


def _arm(name, w, forecaster):
    kind, settings = RUNS[name]
    s = Settings(window=WINDOW, **settings)
    extra = {"rule_simple": {"multipliers": Multipliers()}, "forecast": {"forecaster": forecaster},
             "forecast_floor": {"forecaster": forecaster}}.get(kind, {})
    return ARMS[kind](engine.lumoda("replenishment"), s, **extra)


@pytest.fixture(scope="module")
def runs(w, forecaster):
    cache = {}
    n = _day(w, AFTER) + 1

    def get(name):
        if name not in cache:
            if name == "reference":
                cache[name] = (engine.run(name="reference", parameters={}, cache=None, scale="small",
                                          n_days=n), None)
            else:
                aud = _Auditor(_arm(name, w, forecaster))
                r = engine.run(aud, name=f"t_{name}", parameters={}, cache=None, scale="small", n_days=n)
                cache[name] = (r, aud)
        return cache[name]

    return get


# ---------------------------------------------------------------- run tests


@pytest.mark.parametrize("name", ["rule", "rule_simple", "forecast_floor"])
def test_before_the_game_same_as_lumoda(runs, name):
    """Before the window the arm is Lumoda: with the same seeds the Lumoda run's tables are
    exactly the same up to the window start (during the run too: output outside the
    window = Lumoda)."""
    r, aud = runs(name)
    ref, _ = runs("reference")
    assert aud.outside > 0 and not aud.violations
    start = pd.Timestamp(WINDOW[0])
    for t in ("shipment", "sales", "stock", "dc_stock"):
        a = r.tables[t]
        b = ref.tables[t]
        pd.testing.assert_frame_equal(a[a["date"] < start].reset_index(drop=True),
                                      b[b["date"] < start].reset_index(drop=True))
    # inside the window the arm really decided otherwise
    sv, rv = r.tables["shipment"], ref.tables["shipment"]
    pick = lambda d: d[(d["type"] == "replenishment") & (d["date"] >= start)]["units"].sum()   # noqa: E731
    assert pick(sv) != pick(rv)


@pytest.mark.parametrize("name", list(RUNS))
def test_requests_equal_shipments(runs, name):
    """The request the policy logs = the run's `replenishment` shipments (Monday, store,
    product); nine window Mondays in the log."""
    r, aud = runs(name)
    diff = policy.compare_with_shipments(r)
    assert diff.empty, diff.head()
    req = policy.request_table(r)
    assert len(req) > 0 and (req["units"] > 0).all()
    week = policy.week_table(r)
    assert len(week) == 9 == len(aud.window_days)
    assert week["shipped_units"].sum() == req["units"].sum()


@pytest.mark.parametrize("name", list(RUNS))
def test_constrained_arm_engine_does_not_cut(runs, name):
    """Inside the window every Monday the request per SKU does not exceed the DC stock and
    there is no request off the engine mask: the engine's proportional cut and zeroing do
    not step in."""
    _, aud = runs(name)
    assert len(aud.window_days) == 9
    assert not aud.violations, aud.violations[:5]


def test_no_request_to_online_cells(runs, w):
    for name in ("rule", "forecast", "lumoda"):
        r, _ = runs(name)
        req = policy.request_table(r)
        online = set(w.stores.loc[w.stores["type"] == "Online", "store_id"].astype(str))
        assert not set(req["store_id"]) & online
        assert not np.asarray(w.cell_online)[req["cell"].to_numpy()].any()


def test_cap_and_cartons_in_the_log(runs):
    """With a tight cap the loose picking cap binds (fill near 1) and cartons go; with the
    default no cap the fill is 0; unconstrained, no cartons."""
    tight = policy.week_table(runs("rule_tight")[0])
    assert (tight["loose_units"] <= 40).all() and tight["cap_fill"].max() == pytest.approx(1.0)
    assert tight["carton_count"].sum() > 0
    assert (tight["shipped_units"] == tight["loose_units"] + tight["carton_units"]).all()
    default = policy.week_table(runs("rule")[0])
    assert (default["cap_fill"] == 0).all()
    unconstrained = policy.week_table(runs("rule_unconstrained")[0])
    assert (unconstrained["carton_count"] == 0).all()


def test_ledger_items_in_the_log(runs):
    """The reconciliation items in the week table: the start on the first Monday, then
    every Monday; the arm's own shipment is what the previous Monday shipped."""
    week = policy.week_table(runs("rule")[0])
    assert week["rec_start"].tolist() == [1] + [0] * 8
    assert (week["rec_own_shipped_units"].iloc[1:].to_numpy()
            == week["shipped_units"].iloc[:-1].to_numpy()).all()
    assert {"rec_delivered_units", "rec_online_units", "rec_unexplained_minus_units",
            "ledger_closed_units", "ledger_loose_units"} <= set(week.columns)


def test_week_table_columns_in_the_turkish_order(runs):
    """The week table's columns come in the Turkish edition's order (its pivot sorts the
    items by their Turkish names)."""
    week = policy.week_table(runs("rule")[0])
    items = [c for c in week.columns if c not in ("day", "date")]
    assert list(week.columns[:2]) == ["day", "date"]
    assert items == [c for c in policy.WEEK_TABLE_ORDER if c in items]


def test_rule_simple_needs_history_and_differs_from_rule(runs):
    assert ARMS["rule_simple"].needs_history and not ARMS["rule"].needs_history
    a = policy.week_table(runs("rule")[0])
    b = policy.week_table(runs("rule_simple")[0])
    assert not np.array_equal(a["target_units"].to_numpy(), b["target_units"].to_numpy())


# ---------------------------------------------------------------- unit tests


def test_policy_reads_no_hidden_field():
    """The policy reads no hidden field (`lam`, `gizli_*`, …); it imports neither the
    engine, the generator nor the referee (directly or through the package) (Task 3's
    scanner)."""
    path = Path(policy.__file__)
    assert hidden_accesses(path) == []
    assert "policy" not in violations(path.parent)


def test_in_window_without_attach_raises():
    arm = ARMS["rule"](engine.lumoda("replenishment"), Settings(window=WINDOW))
    view = SimpleNamespace(date=pd.Timestamp(WINDOW[0]), day=427)
    with pytest.raises(RuntimeError, match="attach"):
        arm(view)


def test_outside_window_base_needs_no_attachment():
    calls = []
    arm = ARMS["rule"](lambda view: calls.append(view.day) or np.array([7]), Settings(window=WINDOW))
    view = SimpleNamespace(date=pd.Timestamp("2023-08-28"), day=420)
    assert arm(view).tolist() == [7] and calls == [420]


def test_opening_pool_check():
    """An initial allocation record decided before or on the window start (d0) whose
    launch is after d0 inflates the ledger pool: error."""
    launch = np.array([10, 30])
    log = [{"day": 5, "args": (0,), "output": np.array([2, 0])},
           {"day": 18, "args": (1,), "output": np.array([0, 0])}]        # an empty record does not count
    policy.opening_pool_check(log, launch, 20)
    log.append({"day": 19, "args": (1,), "output": np.array([1, 0])})
    with pytest.raises(AssertionError, match="option 1"):
        policy.opening_pool_check(log, launch, 20)
    policy.opening_pool_check(log, launch, 30)               # launch = d0: no problem


def test_settings_validation():
    assert Settings().window[0].isoformat() == "2025-09-01"
    assert Settings().pack_rule() == PACK_RULES["A"]()
    assert Settings(unconstrained=True).pack_rule() is UNCONSTRAINED
    k = PackRule("B", gamma=0.5)
    assert Settings(pack=k).pack_rule() is k
    for bad in ({"pack": "Z"}, {"priority": "random"}, {"cap": -1.0},
                {"unconstrained": True, "cap": 100.0}, {"window": (date(2025, 9, 2), date(2025, 9, 1))},
                {"pack": UNCONSTRAINED}):
        with pytest.raises(ValueError):
            Settings(**bad)
    assert Settings(pack=UNCONSTRAINED, unconstrained=True).pack_rule() is UNCONSTRAINED


def test_parameters_carry_behaviour(forecaster):
    """Everything that changes behaviour is in `parameters()` and enters the engine key
    canonically: the Settings fields, the arm's kind, the forecaster's content identity,
    the multipliers' digest."""
    lum = engine.lumoda("replenishment")
    base = ARMS["rule"](lum, Settings()).parameters()
    engine._canonical(base)
    for other in (Settings(cap=500.0), Settings(pack="B"), Settings(priority="equal"), Settings(unconstrained=True),
                  Settings(safety_stock=SafetyStock("ros", 7)), Settings(window=WINDOW),
                  Settings(pack=PackRule("A", alpha=0.4, beta=3))):
        assert ARMS["rule"](lum, other).parameters() != base
    t1 = ARMS["forecast"](lum, Settings(), forecaster=forecaster).parameters()
    engine._canonical(t1)
    assert t1["forecaster"] == forecaster.identity
    assert ARMS["forecast_floor"](lum, Settings(), forecaster=forecaster).parameters() != t1
    b1 = ARMS["rule_simple"](lum, Settings(), multipliers=Multipliers()).parameters()
    b2 = ARMS["rule_simple"](lum, Settings(), multipliers=Multipliers(special_day={"holiday": 0.7})).parameters()
    engine._canonical(b1)
    assert b1 != b2 and b1 != base
    # LumodaArm always shares out proportionally (instead of Settings.priority)
    assert ARMS["lumoda"](lum, Settings(priority="cover")).parameters()["settings"]["priority"] == "proportional"


def test_arm_reset_when_attached_again(runs, w, forecaster):
    """The same arm object starts from scratch with `attach` in a second run: the log and
    the result exactly the first run's."""
    arm = _arm("rule", w, forecaster)
    n = _day(w, WINDOW[0]) + 15
    r1 = engine.run(arm, name="t_again", parameters={}, cache=None, scale="small", n_days=n)
    r2 = engine.run(arm, name="t_again", parameters={}, cache=None, scale="small", n_days=n)
    pd.testing.assert_frame_equal(policy.request_table(r1), policy.request_table(r2))
    assert len(policy.week_table(r2)) == 3


def test_arm_list():
    assert set(ARMS) == {"lumoda", "rule", "rule_simple", "forecast", "forecast_floor"}
    assert Settings().cap == inf


def test_comparison_catches_a_difference(runs):
    """One logged request one unit more, another as if it did not exist: two difference rows."""
    r, _ = runs("rule")
    log = r.logs["replenishment"].copy()
    req = np.flatnonzero((log["item"] == "request").to_numpy())
    log.loc[req[0], "value"] += 1
    log = log.drop(index=req[1])
    fake = SimpleNamespace(logs={"replenishment": log}, table=r.table)
    diff = policy.compare_with_shipments(fake)
    assert len(diff) == 2
    assert sorted((diff["request"] - diff["shipped"]).tolist()) == sorted(
        [1, -int(r.logs["replenishment"].loc[req[1], "value"])])


def test_lumoda_unconstrained_gives_the_engine_the_request_unchanged(runs, w, forecaster):
    """The unconstrained Lumoda arm gives Lumoda's request unchanged inside the window too
    (the engine's proportional cut splits it): the run is exactly the Lumoda run; the log
    is the masked request."""
    arm = ARMS["lumoda"](engine.lumoda("replenishment"), Settings(window=WINDOW, unconstrained=True))
    n = _day(w, WINDOW[0]) + 15
    r = engine.run(arm, name="t_lumoda_unconstrained", parameters={}, cache=None, scale="small", n_days=n)
    ref = engine.run(name="reference", parameters={}, cache=None, scale="small", n_days=n)
    for t in ("shipment", "sales", "stock", "dc_stock"):
        pd.testing.assert_frame_equal(r.tables[t], ref.tables[t])
    assert len(policy.week_table(r)) == 3 and len(policy.request_table(r)) > 0


# ---------------------------------------------------------------- correction round (R21)


def test_comparison_without_monday_raises(runs):
    """With no window Monday in the log the check does not come back empty (nothing was
    checked): error."""
    r, _ = runs("rule")
    empty = r.logs["replenishment"].iloc[:0]
    with pytest.raises(ValueError, match="Monday"):
        policy.compare_with_shipments(SimpleNamespace(logs={"replenishment": empty}, table=r.table))
    requests_only = r.logs["replenishment"]
    requests_only = requests_only[requests_only["item"] == "request"]
    with pytest.raises(ValueError, match="Monday"):
        policy.compare_with_shipments(SimpleNamespace(logs={"replenishment": requests_only}, table=r.table))


def test_multipliers_copied():
    """If the caller's multiplier object changes later, neither the arm's behaviour nor
    its key changes."""
    c = Multipliers(special_day={"holiday": 0.7})
    arm = ARMS["rule_simple"](engine.lumoda("replenishment"), Settings(), multipliers=c)
    before = arm.parameters()
    c.special_day["holiday"] = 0.1
    c.weekday[("store", 0)] = 2.0
    assert arm.parameters() == before
    assert arm.multipliers.special_day == {"holiday": 0.7} and arm.multipliers.weekday == {}
    assert policy.multiplier_digest(arm.multipliers) == before["multipliers"]


def test_no_target_in_lumoda_log(runs):
    """The Lumoda arm builds no target (its request is already the shortfall): no
    `target_units` column, it cannot be misread; the target arms have it, and the target
    is a separate quantity, not the shortfall."""
    lum = policy.week_table(runs("lumoda")[0])
    assert "target_units" not in lum.columns and (lum["request_units"] > 0).all()
    assert "target_units" in policy.week_table(runs("rule")[0]).columns


def test_lumoda_unconstrained_reused_without_recorders(w):
    """Unconstrained Lumoda needs no attachment: with `record=False` the same object works
    in two runs (the second run resets its state), the logs exactly the same. An arm that
    keeps a ledger raises a clear error when it enters the window with `record=False`."""
    arm = ARMS["lumoda"](engine.lumoda("replenishment"), Settings(window=WINDOW, unconstrained=True))
    n = _day(w, WINDOW[0]) + 8
    a = [engine.run(arm, name="t_lu", parameters={}, cache=None, scale="small", n_days=n,
                    record=False) for _ in range(2)]
    pd.testing.assert_frame_equal(policy.request_table(a[0]), policy.request_table(a[1]))
    assert len(policy.week_table(a[1])) == 2
    rule = ARMS["rule"](engine.lumoda("replenishment"), Settings(window=WINDOW))
    with pytest.raises(RuntimeError, match="record=True"):
        engine.run(rule, name="t_rr", parameters={}, cache=None, scale="small", n_days=n,
                   record=False)


class _Probe(_Auditor):
    """On chosen Mondays calls a copy of the arm's current state with a view that has a
    corrupted future (the world and the forecaster are shared), then the arm itself with
    the real view; keeps both outputs."""

    def __init__(self, arm, days, share=()):
        super().__init__(arm)
        self.days, self.share, self.result = set(days), list(share), {}

    def __call__(self, view):
        if view.day not in self.days:
            return self.arm(view)
        memo = {id(x): x for x in [view.world, *self.share]}
        clone = copy.deepcopy(self.arm, memo)
        S, F = np.asarray(view.sales_history), np.asarray(view.in_stock_history)
        extra = 21                                           # day t and the next three weeks
        corrupt = _replace(
            view, sales_history=np.concatenate([S, np.full((extra, S.shape[1]), 99, dtype=S.dtype)]),
            in_stock_history=np.concatenate([F, np.ones((extra, F.shape[1]), dtype=F.dtype)]))
        r_corrupt = np.array(clone(corrupt))
        r = np.asarray(self.arm(view))
        self.result[int(view.day)] = (np.array(r), r_corrupt)
        return r


@pytest.mark.parametrize("name", ["rule", "forecast"])
def test_request_does_not_see_the_future(w, forecaster, name):
    """Spec §4.2: the request of window Monday t is exactly the same from the same state
    when the (corrupted) sales / in-stock rows of day t and later are added to the View;
    the first Monday (one-off computations) and a later Monday (reconciliation)."""
    d0 = _day(w, WINDOW[0])
    days = (d0, d0 + 14)
    arm = _arm(name, w, forecaster)
    probe = _Probe(arm, days, share=[forecaster])
    engine.run(probe, name=f"t_leak_{name}", parameters={}, cache=None, scale="small",
               n_days=d0 + 15)
    assert set(probe.result) == set(days)
    for day, (r, r_corrupt) in probe.result.items():
        assert r.sum() > 0
        assert np.array_equal(r, r_corrupt), day


def test_log_cache_round_trip(w, forecaster, tmp_path):
    """The arm's log is written to the run cache and read back (full and lazy
    `RunRecord`); in the read run the check finds 0 differences, the request and week
    tables equal the in-memory run's."""
    arm = _arm("rule_tight", w, forecaster)
    n = _day(w, WINDOW[0]) + 15
    in_memory = engine.run(arm, name="t_cache", parameters={}, cache=None, scale="small", n_days=n)
    written = engine.run(arm, name="t_cache", parameters={}, cache=tmp_path, scale="small", n_days=n)
    lazy = engine.run(arm, name="t_cache", parameters={}, cache=tmp_path, scale="small", n_days=n,
                      lazy=True)
    assert not written.from_cache and lazy.from_cache and isinstance(lazy, engine.RunRecord)
    for r in (written, lazy):
        assert policy.compare_with_shipments(r).empty
        pd.testing.assert_frame_equal(policy.request_table(r), policy.request_table(in_memory))
        pd.testing.assert_frame_equal(policy.week_table(r), policy.week_table(in_memory))
    assert len(policy.week_table(lazy)) == 3
