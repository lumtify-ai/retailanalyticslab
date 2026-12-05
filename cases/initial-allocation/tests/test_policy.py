"""`initial_allocation.policy`: initial allocation arms, the `ros` replenishment, the fixed
schedule.

Toy world (`conftest`): option 2 (OPT-A, SS25 Collection, 5 sizes, initial buy 2100),
3 (OPT-B, SS25 Collection), 5 (OPT-X, SS25 Collection accessory, pack 6); 0 (SS23), 1 (SS24),
4 (SS25 Outlet) outside the game. Stores S1..S4 (physical, candidates), SO (Outlet), ONL.

The engine tests make a short run in the SMALL world (`DAYS` days; the window starts on day
181): the game season is moved to SS23 (`Settings(season="SS23")`; the decisions of its
three waves fall in the window), the arms decide with the real `View`.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from initial_allocation import apportion, constants, lookalike, policy
from initial_allocation.apportion import UNCAPPED
from initial_allocation.policy import (EqualArm, ForecastArm, LookalikeArm, LumodaHoldArm, OracleArm,
                                       RosReplenishment, ScheduledMarkdown, ScheduledRPT, Settings,
                                       UncertaintyArm)
from initial_allocation.source import build_map

M = 6
A, B, X = 2, 3, 5          # game options (toy)


def _view(w, dc=None, day=7, closing=(), closed=()):
    S, Mm = len(w.products), len(w.stores)
    k = np.zeros(Mm, dtype=bool)
    k[list(closing)] = True
    a = np.ones(Mm, dtype=bool)
    a[list(closed)] = False
    return SimpleNamespace(world=w, day=day, dc_stock=np.full(S, 10**6) if dc is None else dc,
                           closing_decided=k, store_open=a)


class _Base:
    """A fake rule in Lumoda's place: counts the calls; plan share 4:3:2:1 (candidate stores),
    the total Lumoda's expression (⌊initial buy × 0.70 ÷ pack units⌋), by largest remainder."""

    def __init__(self, h):
        self.h = h
        self.calls = []

    def __call__(self, view, o):
        self.calls.append(o)
        w = view.world
        total = int(w.initial_buy[o] * constants.LUMODA_INITIAL_SHARE // apportion.pack_units(w, o))
        candidate = apportion.candidate_mask(view, o, self.h)
        return apportion.apportion(total, np.array([4., 3., 2., 1., 0., 0.]), candidate, min_display=False)


@pytest.fixture
def h(world):
    return build_map(world)


@pytest.fixture
def base(h):
    return _Base(h)


def _table_row(o, m, demand, sub="T-shirt", seg="entry", fit="regular", cat="Tops", ib=2100.0,
               season="SS24"):
    return {"option": o, "store": m, "in_stock_days": 0 if np.isnan(demand) else 20, "demand": demand,
            "season_code": season, "subcategory": sub, "price_segment": seg, "fit": fit,
            "category": cat, "initial_buy": ib}


def _index(rows, min_count=1):
    return lookalike.learn(pd.DataFrame(rows), min_count=min_count)


def _oracle_demand():
    return {("OPT-A", "S1"): 60.0, ("OPT-A", "S2"): 30.0, ("OPT-A", "S3"): 10.0,
            ("OPT-A", "SO"): 999.0, ("OPT-B", "S4"): 5.0}


def _arms(base, h, settings=None, index=None):
    index = index or _index([_table_row(0, m, t) for m, t in enumerate([40., 30., 20., 10.])])
    return {
        "lumoda_hold": LumodaHoldArm(base, h, settings),
        "equal": EqualArm(base, h, settings),
        "lookalike": LookalikeArm(base, h, settings, index=index),
        "oracle": OracleArm(base, h, settings, early_demand=_oracle_demand()),
    }


# ---------------------------------------------------------------------------
# Contract: handing over, total
# ---------------------------------------------------------------------------


def test_arm_list():
    assert policy.ARMS == {"lumoda_hold", "equal", "lookalike", "forecast", "oracle", "uncertainty"}
    names = {k.name for k in (LumodaHoldArm, EqualArm, LookalikeArm, ForecastArm, OracleArm, UncertaintyArm)}
    assert names == policy.ARMS
    assert Settings() == Settings(constants.GAME_SEASON, 0.0, True, True)
    for t in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError, match="hold"):
            Settings(hold=t)


@pytest.mark.parametrize("name", ["lumoda_hold", "equal", "lookalike", "oracle"])
def test_other_season_hands_over_to_lumoda(world, h, base, name):
    """On an option outside the game season's Collection the arm returns `base(view, o)`
    unchanged (SS23, SS24, SS25 Outlet); on a game option the base is called only if it is
    the share source. The season comes from `Settings.season`: moved to SS23, the SS23 option
    is the arm's and the SS25 one Lumoda's."""
    g = _view(world)
    arm = _arms(base, h)[name]
    for o in (0, 1, 4):
        expected = _Base(h)(g, o)
        np.testing.assert_array_equal(arm(g, o), expected)
    assert base.calls == [0, 1, 4]
    arm(g, A)
    assert base.calls == [0, 1, 4] + ([A] if name == "lumoda_hold" else [])
    k = arm.log_table()
    assert list(k.columns) == policy.LOG_COLUMNS
    assert set(k.loc[~k["arm"], "arg0"]) <= {0, 1, 4} and set(k.loc[k["arm"], "arg0"]) == {A}
    assert (k.loc[~k["arm"], "U"] == -1).all()

    base.calls.clear()
    arm23 = _arms(base, h, Settings(season="SS23"))[name]
    np.testing.assert_array_equal(arm23(g, A), _Base(h)(g, A))
    assert arm23.is_own(0) and not arm23.is_own(A) and not arm23.is_own(4)
    arm23(g, 0)
    assert arm23.log_table().query("arm")["arg0"].unique().tolist() == [0]


@pytest.mark.parametrize("name", ["lumoda_hold", "equal", "lookalike", "oracle"])
@pytest.mark.parametrize("t", [0.0, 0.30])
def test_total_with_upper_bound(world, h, base, name, t):
    """The total shipped is ⌊U × (1 − t)⌋ packs (t = 0: ⌊U⌋, t = 0.30: ⌊0.7·U⌋; in integer
    arithmetic), U `upper_bound` (Lumoda's share or the smallest size in the DC binds). U and
    the total in the log."""
    S = len(world.products)
    small = np.full(S, 10**6)
    small[10] = 101          # OPT-A's size 1 (pack content 1): U = 101
    small[25] = 6 * 37 + 5   # OPT-X one size, pack 6: U = 37
    for dc in (None, small):
        g = _view(world, dc=dc)
        arm = _arms(base, h, Settings(cap=False, hold=t))[name]
        for o in (A, B, X):
            U = apportion.upper_bound(g, o, h)
            expected = U * round((1 - t) * 100) // 100
            assert arm(g, o).sum() == expected, (o, U)
        k = arm.log_table().groupby("arg0").first()
        assert (k["total"] == [U_ * round((1 - t) * 100) // 100 for U_ in k["U"]]).all()
        if dc is not None:
            assert k.loc[A, "U"] == 101 and k.loc[X, "U"] == 37


def test_lumoda_hold_t0_is_lumoda_itself(world, h, base):
    """t = 0 and U ≥ Lumoda's total: the output is Lumoda's store by store
    (Settings.min_display and cap without effect). When the DC binds (small U) Lumoda's packs
    are scaled to U: no store gets more than from Lumoda, the total is U."""
    g = _view(world)
    arm = LumodaHoldArm(base, h, Settings(cap=True, min_display=True))
    assert arm.parameters()["settings"] == {"season": "SS25", "hold": 0.0, "cap": False, "min_display": False}
    for o in (A, B, X):
        np.testing.assert_array_equal(arm(g, o), _Base(h)(g, o))
    dc = np.full(len(world.products), 10**6)
    dc[10] = 50
    g = _view(world, dc=dc)
    lum = _Base(h)(g, A)
    out = arm(g, A)
    assert out.sum() == 50 and (out <= lum).all()
    np.testing.assert_array_equal(out, apportion.apportion(50, lum.astype(float), lum > 0, min_display=False))


def test_equal_uncapped(world, h, base):
    """`equal` gives the candidate stores an equal share; no cap (Settings.cap without effect,
    spec §0/14). A store that is not a candidate (outlet, online) gets nothing."""
    g = _view(world)
    arm = EqualArm(base, h, Settings(cap=True))
    assert arm.parameters() == {"arm": "equal", "settings": {"season": "SS25", "hold": 0.0, "cap": False,
                                                            "min_display": True}}
    out = arm(g, A)
    U = apportion.upper_bound(g, A, h)
    assert out.sum() == U and out[4:].sum() == 0
    assert out[:4].max() - out[:4].min() <= 1
    k = arm.log_table()
    assert (k["at_cap"] == 0).all() and (k["level"] == -1).all()
    assert sorted(k["index"]) == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# lookalike, forecast, oracle, uncertainty
# ---------------------------------------------------------------------------


def _lookalike_index(initial_buy_multiple=1.0):
    """Two past options, both with OPT-A's attributes: P small (S2 strong), Q large (S2
    weak). S2's index is high, its absolute forecast low: the cap binds."""
    ib = 2100.0 * initial_buy_multiple
    P = [_table_row(0, m, t, ib=ib) for m, t in enumerate([1., 10., 1., 1.])]
    Q = [_table_row(1, m, t, ib=ib) for m, t in enumerate([1000., 10., 1000., 1000.])]
    return _index(P + Q, min_count=2)


def test_lookalike_cap_binds(world, h, base):
    """Share = the index; cap = ⌈absolute forecast × CAP_COVERAGE ÷ pack units⌉ (at least
    1). S2's cap binds, the spare packs go to the others; with the cap off S2 gets more. If
    everyone is at the cap the rest is not allocated (stays in the DC). If no candidate has
    a history (absolute forecast NaN) there is no cap."""
    g = _view(world)
    e = _lookalike_index()
    candidate = apportion.candidate_mask(g, A, h)
    index, level, absolute = e.index(policy._attributes(world, A).iloc[0], candidate)
    assert level == 0 and index[1] > index[0]
    cap = np.maximum(np.ceil(absolute[:4] * constants.CAP_COVERAGE / 7), 1).astype(int)
    assert cap[1] == 2

    arm = LookalikeArm(base, h, index=e)
    out = arm(g, A)
    U = apportion.upper_bound(g, A, h)
    assert out[1] == cap[1] and out.sum() == U and (out[:4] <= cap).all()
    k = arm.log_table()
    assert (k["at_cap"] == 1).all() and (k["level"] == 0).all()
    open_ = LookalikeArm(base, h, Settings(cap=False), index=e)(g, A)
    assert open_[1] > 20 and open_.sum() == U
    np.testing.assert_array_equal(open_, apportion.apportion(U, np.where(candidate, index, 0), candidate))

    # everyone at the cap: the past options' initial buy 100 times → the forecast a hundredth
    small = LookalikeArm(base, h, index=_lookalike_index(100.0))
    out = small(g, A)
    assert out.sum() < U and (out[:4] == 1).sum() >= 1
    k = small.log_table()
    assert (k["at_cap"] == 4).all() and (k["total"] == U).all()

    # no forecast: only SO, not a candidate, has a history
    none = _index([_table_row(0, 4, 50.0)])
    arm = LookalikeArm(base, h, index=none)
    np.testing.assert_array_equal(arm._share(g, A, candidate)[1][:4], [UNCAPPED] * 4)
    out = arm(g, A)
    assert out.sum() == U and out[:4].max() - out[:4].min() <= 1
    assert arm.parameters()["index"] == none.identity != e.identity


class _FakeForecaster:
    """The `Forecaster` interface: forecast = area_sqm ÷ 10 (shows that the feature rows are
    built from the candidate stores)."""

    def __init__(self):
        self.history_mix = pd.DataFrame({"store": np.array([], np.int64), "feature": [], "value": [],
                                         "share": np.array([], float)})
        self.identity = "fake"
        self.X = None

    def freeze(self):
        return self

    def predict(self, X):
        self.X = X
        return X["area_sqm"].to_numpy() / 10


def test_forecast_arm_from_forecast(world, h, base):
    """Share = forecast (from the candidate stores' feature rows, `forecast.features`); the
    cap the same way from the forecast. The forecaster's identity in the parameters."""
    from initial_allocation import forecast

    w = copy.copy(world)
    w.stores = world.stores.assign(area_sqm=[700, 300, 2000, 10, 500, 0], capacity=[1] * 6)
    g = _view(w)
    t = _FakeForecaster()
    arm = ForecastArm(base, h, forecaster=t)
    out = arm(g, A)
    assert list(t.X.columns) == forecast.FEATURES and len(t.X) == 4
    assert (t.X["list_price"] == 299.99).all() and t.X["store_city"].tolist() == ["Istanbul", "Ankara",
                                                                                  "Bursa", "Izmir"]
    cap = np.maximum(np.ceil(np.array([70., 30., 200., 1.]) / 7), 1).astype(int)    # [10, 5, 29, 1]
    U = apportion.upper_bound(g, A, h)
    np.testing.assert_array_equal(out[:4], cap)      # total > Σ cap: everyone at the cap
    assert out.sum() < U
    assert arm.parameters()["forecaster"] == "fake"
    open_ = ForecastArm(base, h, Settings(cap=False), forecaster=t)(g, A)
    assert open_.sum() == U and open_[2] > open_[0] > open_[1] > open_[3] >= 1


def test_oracle_from_measured_share(world, h, base):
    """Share = the measured early demand `(option_id, store_id)`; a store without a
    measurement 0, one that is not a candidate (SO) ignored; no cap. If the option has no
    measurement at all, equal (fallback, in the log). The identity from the dict's content
    (independent of the order)."""
    g = _view(world)
    arm = OracleArm(base, h, Settings(cap=True), early_demand=_oracle_demand())
    assert arm.parameters()["settings"]["cap"] is False
    out = arm(g, A)
    U = apportion.upper_bound(g, A, h)
    candidate = apportion.candidate_mask(g, A, h)
    np.testing.assert_array_equal(out, apportion.apportion(U, np.array([60., 30., 10., 0., 999., 0.]), candidate))
    assert out[3] == 0 and out[4] == 0 and out.sum() == U
    x = arm(g, X)
    assert x.sum() == apportion.upper_bound(g, X, h) and x[:4].max() - x[:4].min() <= 1
    k = arm.log_table().groupby("arg0")["fallback"].first()
    assert not k[A] and k[X]

    reverse = dict(reversed(list(_oracle_demand().items())))
    assert OracleArm(base, h, early_demand=reverse).parameters() == OracleArm(
        base, h, early_demand=_oracle_demand()).parameters()
    assert OracleArm(base, h, early_demand={**_oracle_demand(), ("OPT-A", "S4"): 1.0}).parameters() != \
        arm.parameters()
    with pytest.raises(ValueError, match="early_demand"):
        OracleArm(base, h, early_demand={("OPT-A", "S1"): -1.0})


def test_uncertainty_mean_tbar(world, h, base):
    """t per option from `t_o`; if the unit-weighted (U × pack units) mean of t_o is t̄ = 30%
    the total units shipped equal those of a fixed t = 30% (at most one pack of rounding per
    option). Share and cap from the base; an option missing from t_o `KeyError`, out of
    range `ValueError`."""
    g = _view(world)
    oid = world.options["option_id"]
    U = {o: apportion.upper_bound(g, o, h) for o in (A, B, X)}
    pk = {o: apportion.pack_units(world, o) for o in (A, B, X)}
    a = {o: U[o] * pk[o] for o in U}
    tbar = constants.UNCERTAINTY_TBAR
    t = {A: 0.45, X: 0.15}
    t[B] = (tbar * sum(a.values()) - sum(t[o] * a[o] for o in t)) / a[B]
    assert 0 <= t[B] <= 2 * tbar
    assert np.isclose(sum(t[o] * a[o] for o in a) / sum(a.values()), tbar)

    base_arm = EqualArm(base, h, Settings(min_display=False))
    arm = UncertaintyArm(base_arm, {oid[o]: t[o] for o in t})
    fixed = EqualArm(base, h, Settings(min_display=False, hold=tbar))
    units = fixed_units = 0
    for o in (A, B, X):
        out = arm(g, o)
        assert out.sum() == np.floor(round(U[o] * (1 - t[o]), 9))
        units += out.sum() * pk[o]
        fixed_units += fixed(g, o).sum() * pk[o]
    assert abs(units - fixed_units) <= sum(pk.values())
    k = arm.log_table().groupby("arg0")["t"].first()
    np.testing.assert_allclose(k.loc[[A, B, X]].to_numpy(), [t[A], t[B], t[X]])
    p = arm.parameters()
    assert p["arm"] == "uncertainty" and p["base"]["arm"] == "equal" and p["settings"]["hold"] is None
    assert len(p["t_o"]) == 3 and arm.base is base
    assert p["base"]["settings"]["hold"] is None
    # the base's hold is overridden by t_o: two arms that behave the same, the same identity
    t_o = {oid[o]: t[o] for o in t}
    other = UncertaintyArm(EqualArm(base, h, Settings(min_display=False, hold=0.15)), t_o)
    assert other.parameters() == p
    assert UncertaintyArm(EqualArm(base, h, Settings(min_display=True)), t_o).parameters() != p
    assert base_arm.log_table().empty           # the base's decision is in the uncertainty's log

    with pytest.raises(KeyError, match="OPT-B"):
        UncertaintyArm(base_arm, {oid[A]: 0.3})(g, B)
    with pytest.raises(ValueError, match="t_o"):
        UncertaintyArm(base_arm, {oid[A]: 1.2})
    # share and cap from the base: a lookalike-based uncertainty applies the cap
    bz = UncertaintyArm(LookalikeArm(base, h, index=_lookalike_index()), {oid[A]: 0.0})
    assert bz(g, A)[1] == 2 and bz.parameters()["settings"]["cap"] is True


def test_log_and_reuse(world, h, base):
    """The log in the `engine.Recorder` form (the clip table reads it); `attach` resets the
    log; if the day goes back (the object in a second run) `RuntimeError`. An empty log comes
    with its columns. Every arm's parameters enter the engine key (canonical JSON)."""
    from initial_allocation import engine

    arm = EqualArm(base, h)
    empty = arm.log_table()
    assert empty.empty and list(empty.columns) == policy.LOG_COLUMNS
    arm(_view(world, day=10), A)
    k = arm.log_table()
    assert k[["day", "arg0", "index", "value"]].dtypes.tolist() == [np.int64] * 4
    with pytest.raises(RuntimeError, match="second run"):
        arm(_view(world, day=9), A)
    arm.attach({})
    assert arm.log_table().empty
    arm(_view(world, day=9), A)

    # an own decision without a candidate store: a single sentinel row (index −1, 0 packs, summary filled)
    no_candidate = EqualArm(base, h)
    out = no_candidate(_view(world, closing=range(M)), A)
    assert not out.any()
    k = no_candidate.log_table()
    assert len(k) == 1 and k["index"].iloc[0] == -1 and k["value"].iloc[0] == 0 and k["arm"].iloc[0]
    assert k["U"].iloc[0] == apportion.upper_bound(_view(world), A, h) == k["total"].iloc[0]

    oid = world.options["option_id"]
    arms = list(_arms(base, h).values())
    arms += [ForecastArm(base, h, forecaster=_FakeForecaster()), UncertaintyArm(arm, {oid[A]: 0.2})]
    for p in arms:
        engine._canonical(p.parameters())
        assert engine.policy_identity(p)["base_policy"]["class_name"].endswith("_Base")
        assert p.freeze() is p


# ---------------------------------------------------------------------------
# ros replenishment
# ---------------------------------------------------------------------------


def _cell(w, store, product):
    m = w.stores["store_id"].tolist().index(store)
    s = w.products["product_id"].tolist().index(product)
    return int(np.flatnonzero((w.cell_store == m) & (w.cell_sku == s))[0])


def test_ros_replenishment_toy(world, h):
    """Request = max(⌈in-stock-day rate of the last 14 days × 28⌉ − stock − in transit, 0) in
    the game cells (initial allocation done, physical, open); without an in-stock day in the
    window since the initial allocation (R16); the other cells `base`'s request, the game
    cell's others 0."""
    w = world
    C, O, d = len(w.cell_store), len(w.options), 20
    sales = np.zeros((d, C), dtype=np.int16)
    in_stock = np.zeros((d, C), dtype=bool)
    stock, in_transit = np.zeros(C, dtype=np.int64), np.zeros(C, dtype=np.int64)
    c1, c2, c3 = _cell(w, "S1", "OPT-A-1"), _cell(w, "S2", "OPT-A-2"), _cell(w, "S3", "OPT-A-3")
    c4, c5 = _cell(w, "S4", "OPT-A-1"), _cell(w, "ONL", "OPT-A-1")
    cb, cg = _cell(w, "S1", "OPT-B-1"), _cell(w, "S1", "OPT-GA-1")
    in_stock[6:20, c1] = True                  # 14 in-stock days, 3 sales: rate 3/14, target ⌈6⌉ = 6
    sales[[7, 9, 12], c1] = 1
    stock[c1], in_transit[c1] = 1, 2           # request 6 − 3 = 3
    in_stock[2:6, c2] = True                   # no stock in the window; 4 days and 8 sales since the initial allocation
    sales[2:6, c2] = 2                         # rate 2, target 56
    in_stock[6:20, c4] = True
    sales[10, c4] = 9                          # S4 closed today: request 0
    in_stock[:, c5] = True
    sales[:, c5] = 5                           # ONL: request 0
    in_stock[6:20, cb] = True
    sales[10, cb] = 9                          # OPT-B's initial allocation not done: 0
    initial = np.full(O, 10**6)
    initial[A] = 1
    g = SimpleNamespace(world=w, day=d, sales_history=sales, in_stock_history=in_stock, store_stock=stock,
                        in_transit=in_transit, initial_allocation_day=initial,
                        store_open=np.array([1, 1, 1, 0, 1, 1], bool))

    def base(view):
        return np.arange(C, dtype=np.int64) + 1000

    r = RosReplenishment(base, h)
    assert r.parameters() == {"season": "SS25", "history_days": 14, "target_days": 28}
    request = r(g)
    assert request.dtype == np.int64 and request.shape == (C,)
    assert request[c1] == 3 and request[c2] == 56 and request[c3] == 0
    assert request[c4] == 0 and request[c5] == 0 and request[cb] == 0
    game = np.isin(w.cell_option, [A, B, X])
    assert (request[~game] == np.arange(C)[~game] + 1000).all() and request[cg] == cg + 1000
    assert set(np.flatnonzero(game & (request > 0))) == {c1, c2}
    assert r.cells(g)[[c1, c2, c3]].all() and not r.cells(g)[[c4, c5, cb]].any()
    # another season: all base
    np.testing.assert_array_equal(RosReplenishment(base, h, season="SS23")(g)[game], np.arange(C)[game] + 1000)


# ---------------------------------------------------------------------------
# Fixed schedule
# ---------------------------------------------------------------------------


def test_schedule_rpt_markdown_toy(world):
    """On `options` the day's record (RPT: zero units and SKU arrays kept; a day without a
    record no RPT; markdown: the day's recorded rate, a call day without a record 0), on the
    others `base`. The parameters are the schedule's content identity and the option list."""
    from initial_allocation import engine

    O = len(world.options)
    md = np.zeros((O, 3))
    md[A] = [0.2, 0.0, 0.2]
    md[0] = [0.5, 0.5, 0.5]
    tk = engine.Schedule(rpt={7: {A: 50, 0: 30, B: np.array([1, 2, 0, 0, 0]), X: 0}},
                         markdown={7: md}, option_count=O)

    def rpt(view):
        return {0: 99, 1: 11, A: 77}

    def markdown(view):
        return np.full((O, 3), 0.1)

    r = ScheduledRPT(rpt, tk, [X, A, B])
    c = r(SimpleNamespace(day=7))
    assert sorted(c) == [0, 1, A, B, X] and c[0] == 99 and c[1] == 11 and c[A] == 50 and c[X] == 0
    np.testing.assert_array_equal(c[B], [1, 2, 0, 0, 0])
    assert r(SimpleNamespace(day=14)) == {0: 99, 1: 11}
    assert r.parameters() == {"schedule": tk.identity, "options": [A, B, X]}
    assert r.base is rpt

    m = ScheduledMarkdown(markdown, tk, [A, B, X])
    c = m(SimpleNamespace(day=7))
    np.testing.assert_array_equal(c[A], [0.2, 0.0, 0.2])
    np.testing.assert_array_equal(c[[B, X]], np.zeros((2, 3)))
    np.testing.assert_array_equal(c[[0, 1, 4]], np.full((3, 3), 0.1))
    c = m(SimpleNamespace(day=14))
    assert not c[[A, B, X]].any() and (c[[0, 1, 4]] == 0.1).all()
    assert m.parameters()["schedule"] == tk.identity
    other = engine.Schedule(rpt={7: {A: 51}}, markdown={}, option_count=O)
    assert ScheduledRPT(rpt, other, [A]).parameters()["schedule"] != r.parameters()["schedule"]


# ---------------------------------------------------------------------------
# Inside the engine (SMALL world, short run)
# ---------------------------------------------------------------------------

DAYS = 300
SMALL = {"scale": "small", "n_days": DAYS, "cache": None}
SEASON = "SS23"     # the season whose decisions fall in the window of a SMALL short run


@pytest.fixture(scope="module")
def small():
    from initial_allocation import engine, source

    w = engine.world("small")
    return SimpleNamespace(w=w, h=source.build_map(w), game=source.game_options(w, SEASON),
                           lumoda=engine.lumoda("initial_allocation"))


class _Checker:
    """Wraps an arm: on every decision keeps `candidate_mask` with the real `View` and Lumoda's
    output, returns the arm's output (the log is the arm's)."""

    def __init__(self, arm, lumoda, h):
        self.arm, self.lumoda, self.h = arm, lumoda, h
        self.base = arm.base
        self.decisions = []

    def __call__(self, view, o):
        if self.arm.is_own(o):
            self.decisions.append((o, apportion.candidate_mask(view, o, self.h), self.lumoda(view, o).copy(),
                                   np.asarray(view.closing_decided).copy()))
        return self.arm(view, o)

    def parameters(self):
        return self.arm.parameters()

    def log_table(self):
        return self.arm.log_table()


def _game_clipping(k, small):
    from initial_allocation import engine

    t = engine.clip_table(k, small.w)
    game = set(small.w.options["option_id"].to_numpy()[small.game])
    return t[t["option_id"].isin(game)]


def test_candidate_mask_same_as_lumoda(small):
    """At the real decision moments (SMALL, SS23's three waves) the stores Lumoda gives packs
    are inside `candidate_mask`; when its total exceeds the number of candidates the sets are
    the same. When the equal arm sends packs to every candidate the engine zeroes no candidate
    store: the stores in the shipment are the stores the arm gave packs (log ↔ `shipment`)."""
    from initial_allocation import engine

    arm = _Checker(EqualArm(small.lumoda, small.h, Settings(season=SEASON)), small.lumoda, small.h)
    k = engine.run(arm, name="equal_check", parameters={}, **SMALL)
    assert {o for o, *_ in arm.decisions} == set(small.game.tolist())
    equal = 0
    for o, candidate, lum, _ in arm.decisions:
        assert not (lum > 0)[~candidate].any(), o
        if lum.sum() >= candidate.sum():
            np.testing.assert_array_equal(lum > 0, candidate)
            equal += 1
    assert equal >= len(small.game) // 2
    assert _game_clipping(k, small).empty
    log = k.logs["initial_allocation"]
    own = log[log["arm"]]
    shipped = own[own["value"] > 0].groupby("arg0")["index"].apply(set)
    candidates = {o: set(np.flatnonzero(a)) for o, a, *_ in arm.decisions}
    full = [o for o in shipped.index if len(shipped[o]) == len(candidates[o])]
    assert len(full) > 0
    s = k.tables["shipment"]
    s = s[s["type"].astype(str) == "initial_allocation"]
    opt = small.w.products.set_index("product_id")["option_id"]
    stores = small.w.stores["store_id"].tolist()
    for o in full:
        oid = small.w.options["option_id"].iloc[o]
        sent = set(s.loc[s["product_id"].astype(str).map(opt) == oid, "destination"].astype(str).map(stores.index))
        assert sent == candidates[o], oid


def _small_index(small):
    """A fake history in the SMALL world: random early demand of the AW22 Collection options in
    the physical stores (attributes from the world); the SS23 decisions match by the hierarchy."""
    from initial_allocation import learning

    w, rng = small.w, np.random.default_rng(3)
    past = np.flatnonzero((w.options["season_code"] == "AW22").to_numpy()
                          & (w.options["line"] == "Collection").to_numpy())
    attrs = learning.option_attributes(w, past)
    physical = np.flatnonzero(small.h.store_physical)
    rows = []
    for i, o in enumerate(past):
        for m in physical:
            rows.append({"option": int(o), "store": int(m), "in_stock_days": 30,
                         "demand": float(rng.gamma(2.0, 15.0)), **attrs.iloc[i].to_dict()})
    return lookalike.learn(pd.DataFrame(rows), min_count=2)


def _small_oracle(small):
    w, rng = small.w, np.random.default_rng(4)
    stores = w.stores["store_id"].to_numpy()[small.h.store_physical]
    return {(oid, m): float(rng.poisson(20) if rng.random() < 0.8 else 0)
            for oid in w.options["option_id"].to_numpy()[small.game] for m in stores}


@pytest.mark.parametrize("name,t", [("equal", 0.0), ("equal", 0.45), ("lumoda_hold", 0.0), ("lumoda_hold", 0.30),
                                    ("lookalike", 0.0), ("oracle", 0.15), ("uncertainty", None)])
def test_arm_not_clipped_by_engine(small, name, t):
    """A short SMALL run, the game season moved to SS23: every SS23 Collection decision of the
    arm fits U, the engine clips not a single pack (`clip_table` empty on the game options);
    in the same run Lumoda's decisions are clipped. The log carries every decision, the total
    shipped = ⌊U(1−t)⌋ (unless the cap binds)."""
    from initial_allocation import engine

    settings = Settings(season=SEASON, hold=t or 0.0)
    oids = small.w.options["option_id"].to_numpy()[small.game]
    t_o = dict(zip(oids, np.random.default_rng(5).uniform(0, 2 * constants.UNCERTAINTY_TBAR, len(oids))))
    arm = {"equal": lambda: EqualArm(small.lumoda, small.h, settings),
           "uncertainty": lambda: UncertaintyArm(EqualArm(small.lumoda, small.h, settings), t_o),
           "lumoda_hold": lambda: LumodaHoldArm(small.lumoda, small.h, settings),
           "lookalike": lambda: LookalikeArm(small.lumoda, small.h, settings, index=_small_index(small)),
           "oracle": lambda: OracleArm(small.lumoda, small.h, settings, early_demand=_small_oracle(small))}[name]()
    k = engine.run(arm, name=f"{name}_clipping", parameters={}, **SMALL)
    assert _game_clipping(k, small).empty
    log = k.logs["initial_allocation"]
    own = log[log["arm"]]
    assert set(own["arg0"]) == set(small.game.tolist())
    summary = own.groupby("arg0").agg(U=("U", "first"), total=("total", "first"), shipped=("value", "sum"),
                                      binding=("at_cap", "first"))
    if t is None:      # uncertainty: t_o per option
        t = own.groupby("arg0")["t"].first().to_numpy()
        np.testing.assert_allclose(t, [t_o[oids[list(small.game).index(o)]] for o in summary.index])
    assert (summary["total"] == np.floor(np.round(summary["U"] * (1 - t), 9))).all()
    assert (summary["shipped"] <= summary["total"]).all()
    assert (summary.loc[summary["binding"] == 0, "shipped"] == summary.loc[summary["binding"] == 0, "total"]).all()
    if name == "lookalike":
        assert (summary["binding"] > 0).any()
    # the decisions handed over to Lumoda (outside the game) are in the log; the engine may clip them
    assert (~log["arm"]).any()


def test_lumoda_run_clipped_in_game_season(small):
    """Counterpart: in the same short run the engine clips Lumoda's SS23 Collection decisions
    (so that the test that the arms fit U does not pass empty)."""
    from initial_allocation import engine

    k = engine.run(name="lumoda", parameters={}, **SMALL)
    assert len(_game_clipping(k, small)) > 0


def test_ros_replenishment_game_cells_only(small):
    """In a short SMALL run with `ros` (SS23): every Monday the other cells' request equals
    Lumoda's request on that `View`; the game cells' request is positive only in eligible cells
    (game, physical, open, initial allocation done); along the run there are eligible cells and
    requests."""
    from initial_allocation import engine

    lumoda_r = engine.lumoda("replenishment")
    game_c = np.isin(small.h.cell_option, small.game)
    summary = []

    class _Compare:
        def __init__(self):
            self.r = RosReplenishment(lumoda_r, small.h, season=SEASON)
            self.base = lumoda_r

        def __call__(self, view):
            a = self.r(view)
            b = np.asarray(lumoda_r(view), dtype=np.int64)
            np.testing.assert_array_equal(a[~game_c], b[~game_c])
            eligible = self.r.cells(view)
            assert not (a[game_c & ~eligible] != 0).any()
            summary.append((int(eligible.sum()), int((a[eligible] > 0).sum())))
            return a

    engine.run(EqualArm(small.lumoda, small.h, Settings(season=SEASON)), replenishment=_Compare(),
               name="ros", parameters={}, **SMALL)
    assert len(summary) > 10
    assert max(u for u, _ in summary) > 0 and sum(p for _, p in summary) > 0
