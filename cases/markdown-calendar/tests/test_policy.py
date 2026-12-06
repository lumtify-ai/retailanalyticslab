"""`markdown_calendar.policy`: the arms' contracts (spec §3.4–3.5; Rulings R6, R9, R12).

**The wrapper toy** (`_world`): four options, the day axis from 2022-07-04.

    0  SS25-a  wave 1  launch 2025-02-10  markdown 2025-06-30 (Mon)  exit 2025-08-25
               free window max(05-05, 03-24) = 2025-05-05
    1  SS25-e  wave 3  launch 2025-04-21  the same markdown/exit
               free window max(05-05, 06-02) = 2025-06-02 (the end of the RPT window)
    2  AW24-a  wave 1  launch 2024-08-19  markdown 2025-01-02 (Thursday)  exit 2025-02-24
               free window 2024-11-07 (Thursday) -> Monday 2024-11-11 (R9); calendar 2025-01-02
    3  BAS-1   Basic (not a test option)

The fake base (`_base`) writes, like Lumoda, 20% into the mainline/online column of every option and 50%
into the outlet column. Cells: option 0's S1, S2 and ONL cell (one SKU), the Basic's S1 cell.

The optimisation tests use the forecast toy (`_fc_world`, `_fc_view`, `_fc_learnt`; the same toy as
`test_forecast.py`, copied here so this file stands alone); the markdown day is moved to DAY + 28, the exit
to DAY + 84 (free window DAY − 28 ≤ DAY).

Ported from the Turkish `tests/test_politika.py`: the same tests and numbers.
"""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest
from conftest import OpenWorld, day_index, view

from markdown_calendar import constants, learning, model, policy
from markdown_calendar import forecast as fc
from markdown_calendar.constants import STEPS

L0, L1, L2 = day_index("2025-02-10"), day_index("2025-04-21"), day_index("2024-08-19")
MD_SS, EXIT_SS = day_index("2025-06-30"), day_index("2025-08-25")
MD_AW, EXIT_AW = day_index("2025-01-02"), day_index("2025-02-24")
WIN = {0: day_index("2025-05-05"), 1: day_index("2025-06-02"), 2: day_index("2024-11-11")}
TEST = np.array([0, 1, 2])


def _world() -> OpenWorld:
    opt = pd.DataFrame({
        "option_id": ["SS25-a", "SS25-e", "AW24-a", "BAS-1"],
        "season_code": ["SS25", "SS25", "AW24", "CONTINUITY"],
        "line": ["Collection"] * 3 + ["Basic"], "wave": [1, 3, 1, 0],
        "launch_day": [L0, L1, L2, 0], "markdown_day": [MD_SS, MD_SS, MD_AW, 10**6],
        "exit_day": [EXIT_SS, EXIT_SS, EXIT_AW, 10**6], "seasonal": [True, True, True, False],
        "category": ["Tops"] * 4, "subcategory": ["T-shirt"] * 4,
        "list_price": [500.0, 600.0, 700.0, 300.0],
    })
    return OpenWorld(options=opt, cell_option=np.array([0, 0, 0, 3]),
                     cell_sku=np.array([0, 0, 0, 3]), cell_store=np.array([0, 1, 2, 0]),
                     cell_online=np.array([False, False, True, False]),
                     cell_outlet_transfer=np.zeros(4, bool), sku_option=np.array([0, 1, 2, 3]))


def _base(g):
    y = np.array(g.price_rate, dtype=float, copy=True)
    y[:, [0, 2]] = 0.2
    y[:, 1] = 0.5
    return y


def _v(w, day, price_rate=None, **kw):
    C = len(w.cell_option)
    sh = kw.pop("sales_history", np.zeros((day, C), np.int64))
    ish = kw.pop("in_stock_history", np.zeros((day, C), bool))
    return view(day, kw.pop("stock", np.zeros(C, np.int64)), kw.pop("dc", np.zeros(4, np.int64)),
                sh, ish, np.zeros((4, 3)) if price_rate is None else price_rate, world=w, **kw)


def _run(arm, w, days):
    """Like the engine: calls the arm every day, its output becomes the next day's `price_rate`."""
    f = np.zeros((4, 3))
    out = {}
    for d in days:
        f = np.asarray(arm(_v(w, int(d), f)), dtype=float)
        out[int(d)] = f.copy()
    return out


def _mondays(start, end):
    return [d for d in range(start, end) if d % 7 == 0]


class _Counter:
    """A fixed-rate decision that counts its calls."""

    def __init__(self, rate):
        self.rate = rate
        self.calls = []

    def __call__(self, g, oo, rate):
        self.calls.append((int(g.day), tuple(int(o) for o in oo)))
        target = self.rate(int(g.day)) if callable(self.rate) else self.rate
        return np.full(len(oo), target, dtype=float), None


# ------------------------------------------------------------------ the forecast toy (as in test_forecast.py)

EPS = 1.8
LAUNCH = day_index("2025-02-10")
MARKDOWN = day_index("2025-06-30")
EXIT = day_index("2025-08-25")
DAY = LAUNCH + 7 * 10                      # the decision Monday
MD_START = DAY - 10                        # the start of the past 30% markdown
PROMO_PAST = (DAY - 20, DAY - 16)          # a past promotion (included)
PROMO_AHEAD = (DAY + 9, DAY + 12)          # a promotion in the horizon (included)
HOLIDAY = DAY + 3                          # a holiday in the horizon
STORES = ["S1", "S2", "S3", "ONL"]
REGIONS = ["Marmara", "Aegean", "Marmara", "Marmara"]
BASE = {"S1": 6.0, "S2": 4.0, "S3": 5.0, "ONL": 10.0}       # option-day base (I = 1, weekday = 1)
OPTIONS = [   # option_id, category, subcategory, list price
    ("SS25-a", "Tops", "T-shirt", 500.0),
    ("SS25-b", "Bottoms", "Trousers", 800.0),
    ("SS25-c", "Tops", "T-shirt", 400.0),
]
SHARE = (0.4, 0.6)
WEEKDAY = {"store": [0.9, 0.9, 0.9, 1.0, 1.1, 1.2, 1.0], "online": [1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 0.9]}
SPECIAL = {"holiday": 1.5}
SCALE = 100.0


def _date(day: int) -> pd.Timestamp:
    return pd.Timestamp(constants.DAY_ZERO) + pd.Timedelta(days=int(day))


def _fc_world():
    opt = pd.DataFrame({
        "option_id": [o[0] for o in OPTIONS] + ["BAS-1"],
        "season_code": ["SS25"] * 3 + ["CONTINUITY"], "line": ["Collection"] * 3 + ["Basic"],
        "wave": [1, 1, 1, 0], "launch_day": [LAUNCH] * 3 + [0],
        "markdown_day": [MARKDOWN] * 3 + [10**6], "exit_day": [EXIT] * 3 + [10**6],
        "seasonal": [True] * 3 + [False],
        "category": [o[1] for o in OPTIONS] + ["Tops"],
        "subcategory": [o[2] for o in OPTIONS] + ["T-shirt"],
        "list_price": [o[3] for o in OPTIONS] + [300.0],
    })
    products = pd.DataFrame({"product_id": [f"{o[0]}-{b}" for o in OPTIONS for b in "SM"] + ["BAS-1-S"],
                             "option_id": [o[0] for o in OPTIONS for _b in "SM"] + ["BAS-1"]})
    sku_option = np.array([0, 0, 1, 1, 2, 2, 3])
    cs, ck = [], []
    for s in range(6):
        for m in range(4):
            cs.append(m)
            ck.append(s)
    cs.append(0)
    ck.append(6)
    cs, ck = np.array(cs), np.array(ck)
    stores = pd.DataFrame({"store_id": STORES, "region": REGIONS, "type": ["Mall", "Mall", "High Street", "Online"]})
    promotions = pd.DataFrame({
        "promotion_id": ["K1", "K2", "K3"], "type": ["category", "category", "category"],
        "start_date": [_date(PROMO_PAST[0]), _date(PROMO_AHEAD[0]), _date(DAY + 40)],
        "end_date": [_date(PROMO_PAST[1]), _date(PROMO_AHEAD[1]), _date(DAY + 45)],
        "scope_category": ["Tops", "Tops", "Bottoms"], "scope_line": ["", "", ""],
        "scope_region": ["Marmara", "Marmara", ""], "discount_rate": [0.2, 0.2, 0.25],
    })
    calendar = pd.DataFrame({"date": pd.date_range(constants.DAY_ZERO, periods=EXIT + 200), "is_holiday": False})
    calendar.loc[HOLIDAY, "is_holiday"] = True
    return OpenWorld(
        options=opt, products=products, stores=stores, promotions=promotions, calendar=calendar,
        cell_store=cs, cell_sku=ck, cell_option=sku_option[ck], cell_online=cs == 3,
        cell_outlet_transfer=np.zeros(len(cs), bool), sku_option=sku_option,
        sku_size_share=np.array([0.4, 0.6, 0.5, 0.5, 0.4, 0.6, 1.0]))


def _curve() -> np.ndarray:
    return 0.97 ** np.arange(40)


def _fc_learnt(**change) -> learning.Learnt:
    e = _curve()
    life = pd.DataFrame({"season_type": "SS", "level": "subcategory", "group": "T-shirt", "wave": 1,
                         "week": np.arange(len(e)), "multiplier": e, "source": "subcategory"})
    o = learning.Learnt(
        test_season="SS25", end=pd.Timestamp("2025-05-05").date(), seasons=("SS23", "SS24"),
        eps_promotion={"*": EPS, "Tops": EPS, "Bottoms": EPS}, eps_markdown={"*": 1.2},
        eps_plain=0.2, life_cycle=life,
        weekday={(k, g): v for k, vs in WEEKDAY.items() for g, v in enumerate(vs)}, special_day=SPECIAL,
        size_share=pd.DataFrame({"store_id": ["*"] * 6, "option_id": [o[0] for o in OPTIONS for _ in "SM"],
                                 "product_id": [f"{o[0]}-{b}" for o in OPTIONS for b in "SM"],
                                 "share": [*SHARE, 0.5, 0.5, *SHARE]}),
        salvage=0.13, returns={"store": 0.06, "online": 0.27}, transaction_discount=0.024)
    return dataclasses.replace(o, **change)


def _promo(m: int, o: int, d: int) -> float:
    cat = OPTIONS[o][1] if o < 3 else "Tops"
    for a, b, k_cat, region in ((*PROMO_PAST, "Tops", "Marmara"), (*PROMO_AHEAD, "Tops", "Marmara")):
        if a <= d <= b and cat == k_cat and REGIONS[m] == region and STORES[m] != "ONL":
            return 0.2
    if DAY + 40 <= d <= DAY + 45 and cat == "Bottoms":
        return 0.25
    return 0.0


def _special(d: int) -> float:
    return SPECIAL["holiday"] if d == HOLIDAY else 1.0


def true_daily(w, o: int, days, md=0.0, no_price: bool = False) -> np.ndarray:
    """[U, C(o)] the true expected daily sales (price included; with `no_price` the full-price base)."""
    cell = np.flatnonzero(w.cell_option == o)
    e = _curve()
    out = np.zeros((len(days), len(cell)))
    md = np.broadcast_to(np.asarray(md, float), (len(days),))
    for j, c in enumerate(cell):
        m = int(w.cell_store[c])
        share = SHARE[int(w.cell_sku[c]) % 2] if o != 1 else 0.5
        channel = "online" if STORES[m] == "ONL" else "store"
        for i, d in enumerate(days):
            f = BASE[STORES[m]] * share * WEEKDAY[channel][d % 7] * _special(d) * e[min((d - LAUNCH) // 7, 39)]
            if not no_price:
                f *= (1 - max(md[i], _promo(m, o, d))) ** (-EPS)
            out[i, j] = f
    return out


def _history(w):
    """[DAY + 30, C] sales (×SCALE, rounded; junk after today) and in-stock flags."""
    C = len(w.cell_store)
    D = DAY + 30
    sh = np.zeros((D, C), np.int64)
    ish = np.zeros((D, C), bool)
    days = np.arange(DAY - 40, DAY)
    md = np.where(days >= MD_START, 0.3, 0.0)
    for o in range(3):
        cell = np.flatnonzero(w.cell_option == o)
        g = true_daily(w, o, days, md) * SCALE
        for j, c in enumerate(cell):
            ish[days, c] = True
            if o != 1:
                sh[days, c] = np.round(g[:, j])
    a = np.flatnonzero(w.cell_option == 0)
    s3 = a[w.cell_store[a] == 2]                      # option a, S3: no stock in 28 days
    ish[DAY - 28:, s3] = False
    sh[DAY - 28:, s3] = 0
    s2 = a[w.cell_store[a] == 1]                      # option a, S2: in stock only 15–28 days ago
    ish[DAY - 14:, s2] = False
    sh[DAY - 14:, s2] = 0
    sh[DAY:] = 7777                                   # today and later: must not be seen
    ish[DAY:] = True
    return sh, ish


def _price_rate():
    f = np.zeros((4, 3))
    f[:3, [0, 2]] = 0.3
    return f


def _price_history():
    """0 at launch, 30% from MD_START (mainline and online lane), and one after today (must not be seen)."""
    o = np.array([0, 0, 1, 1, 2, 2])
    h = np.array([0, 2, 0, 2, 0, 2])
    return ((LAUNCH, o, h, np.zeros(6)), (MD_START, o, h, np.full(6, 0.3)),
            (DAY + 1, o, h, np.full(6, 0.7)))


def _fc_view(w=None, **kw):
    w = w or _fc_world()
    sh, ish = _history(w)
    C = len(w.cell_store)
    stock = np.where(w.cell_online, 0, kw.pop("stock", np.full(C, 5, np.int64)))
    g = view(DAY, stock, kw.pop("dc", np.full(7, 100)), np.clip(sh, 0, 32000), ish, _price_rate(),
             world=w, in_transit=kw.pop("in_transit", np.zeros(C, np.int64)))
    # the fake view cuts the history at the day; give the raw arrays (junk after today) directly
    return dataclasses.replace(g, sales_history=np.clip(sh, 0, 32000).astype(np.int16),
                               in_stock_history=ish.copy(), price_history=_price_history(), **kw)


# ------------------------------------------------------------------ the wrapper


def test_handover_to_lumoda():
    """Every column of the non-test option and the test options' outlet column are the base's output."""
    w = _world()
    arm = policy.Wrapper(_base, TEST, _Counter(0.7))
    for d in (MD_AW, WIN[0] - 7, WIN[0]):
        y = arm(_v(w, d))
        np.testing.assert_array_equal(y[3], [0.2, 0.5, 0.2])
        np.testing.assert_array_equal(y[TEST, 1], 0.5)


def test_zero_before_the_window():
    """Before the window the test options' mainline/online rate is 0 (even though the base writes 20%); no
    decision is called."""
    w = _world()
    decision = _Counter(0.7)
    arm = policy.Wrapper(_base, TEST, decision)
    days = range(WIN[2] - 21, WIN[2])
    for d, y in _run(arm, w, days).items():
        np.testing.assert_array_equal(y[TEST][:, [0, 2]], 0.0, err_msg=str(d))
    assert decision.calls == []


def test_window_after_the_rpt():
    """The free window is the Monday of `max(markdown − 56, launch + 42)` (R9): the wave-3 option is not
    marked down until the end of its RPT window (06-02); AW24's Thursday is rounded to the next Monday.
    Decisions only on Mondays and inside the window; no decision after the exit."""
    w = _world()
    decision = _Counter(0.7)
    arm = policy.Wrapper(_base, TEST, decision)
    out = _run(arm, w, range(WIN[2] - 7, EXIT_SS + 14))
    for o in TEST:
        first = min(d for d, y in out.items() if y[o, 0] > 0)
        assert first == WIN[o], (o, first)
        assert out[first][o, 2] == 0.7
    for d, oo in decision.calls:
        assert d % 7 == 0
        for o in oo:
            assert WIN[o] <= d < (EXIT_AW if o == 2 else EXIT_SS)
    # the calendar window: the markdown day (no rounding); a Thursday is not a decision day -> the first decision a Monday
    arm = policy.Wrapper(_base, TEST, _Counter(0.4), window="calendar")
    out = _run(arm, w, range(MD_AW - 7, MD_AW + 14))
    first = min(d for d, y in out.items() if y[2, 0] > 0)
    assert first == MD_AW + (7 - MD_AW % 7) % 7 and first % 7 == 0


def test_calendar_floor():
    """The calendar floor from the markdown day (Thursday included) to the exit: at least 30%; 0 before."""
    w = _world()
    arm = policy.Wrapper(_base, TEST, _Counter(0.0), window="calendar", floor=0.3)
    out = _run(arm, w, range(MD_AW - 10, MD_AW + 10))
    for d, y in out.items():
        assert y[2, 0] == y[2, 2] == (0.3 if d >= MD_AW else 0.0), d
        assert y[0, 0] == 0.0                                 # SS25's markdown has not come yet
    out = _run(arm, w, range(MD_SS - 3, MD_SS + 3))
    assert all(y[0, 0] == (0.3 if d >= MD_SS else 0.0) for d, y in out.items())


def test_call_that_is_not_a_monday():
    """A call that is not a Monday (AW24's markdown Thursday): no decision; only the calendar arm's floor."""
    w = _world()
    assert MD_AW % 7 != 0
    decision = _Counter(0.7)
    free = policy.Wrapper(_base, TEST, decision)
    _run(free, w, [MD_AW - 3])                                # Monday: 0.7
    y = free(_v(w, MD_AW))
    assert decision.calls == [(MD_AW - 3, (2,))]
    np.testing.assert_array_equal(y[TEST, 0], [0.0, 0.0, 0.7])
    calendar = policy.Wrapper(_base, TEST, _Counter(0.0), window="calendar", floor=0.3)
    y = calendar(_v(w, MD_AW))
    np.testing.assert_array_equal(y[TEST, 0], [0.0, 0.0, 0.3])


def test_no_shallowing():
    """The internal state is never taken back: a shallower decision is ignored; the rate history records only
    the changes."""
    w = _world()
    decision = _Counter(lambda d: 0.5 if d < WIN[0] + 14 else 0.2)
    arm = policy.Wrapper(_base, TEST, decision)
    out = _run(arm, w, _mondays(WIN[0], WIN[0] + 35))
    assert [y[0, 0] for y in out.values()] == [0.5] * 5
    days, rates = arm.rate_history(0)
    np.testing.assert_array_equal(days, [WIN[0]])
    np.testing.assert_array_equal(rates, [0.5])
    days, rates = arm.rate_history(1)                          # wave 3: in its own window
    np.testing.assert_array_equal(days, [WIN[1]])
    with pytest.raises(KeyError):
        arm.rate_history(3)
    with pytest.raises(ValueError, match="back"):              # an arm is for one run
        arm(_v(w, WIN[0]))


def test_fitting_to_the_ladder():
    """A rate off the ladder is fitted to the step above (at most 70%)."""
    w = _world()
    for target, expected in ((0.25, 0.3), (0.65, 0.7), (0.9, 0.7), (0.0, 0.0), (0.2, 0.2)):
        arm = policy.Wrapper(_base, TEST, _Counter(target))
        assert arm(_v(w, WIN[0]))[0, 0] == expected
    assert set(np.round(policy.to_ladder(np.linspace(0, 1, 41)), 12)) <= set(STEPS)


def test_log_table():
    """Log: one row per (Monday, test option in the window); the rate the decision's result."""
    w = _world()

    def decision(g, oo, rate):
        n = len(oo)
        return np.full(n, 0.3), {"forecast_sales": np.arange(n) + 1.0, "sellable": np.full(n, 9.0),
                                 "expected_left": np.full(n, 2.0)}

    arm = policy.Wrapper(_base, TEST, decision)
    days = range(WIN[0] - 3, WIN[1] + 3)
    _run(arm, w, days)
    k = arm.log_table()
    assert list(k.columns) == list(policy.LOG_COLUMNS)
    expected = [(d, o) for d in _mondays(WIN[0] - 3, WIN[1] + 3)
                for o in TEST if WIN[o] <= d < (EXIT_AW if o == 2 else EXIT_SS)]
    assert list(zip(k["day"], k["option"])) == expected
    assert (k["rate"] == 0.3).all() and (k["sellable"] == 9.0).all()
    assert k["day"].dtype == np.int64 and k["option"].dtype == np.int64
    # a decision giving no extra information: the numeric columns NaN
    arm = policy.Wrapper(_base, TEST, _Counter(0.2))
    _run(arm, w, [WIN[0]])
    assert arm.log_table()["forecast_sales"].isna().all()


def test_uniform():
    """Uniform: the same rate from the markdown day (Thursday included) to the exit; 0 before; a rate off the
    ladder is rejected."""
    w = _world()
    arm = policy.Uniform(_base, TEST, 0.4)
    out = _run(arm, w, range(MD_AW - 5, MD_AW + 9))
    for d, y in out.items():
        assert y[2, 0] == (0.4 if d >= MD_AW else 0.0)
    assert set(arm.log_table()["day"]) == {d for d in out if d % 7 == 0 and d >= MD_AW}
    with pytest.raises(ValueError):
        policy.Uniform(_base, TEST, 0.35)


# ------------------------------------------------------------------ the rule


def _rule_v(w, day, *, dc=300, order=100, separate_rate=True, **kw):
    """Option 0: S1 sells 1 every day (14 days in stock), S2 in stock on 7 of the last 14 days and sells 2 on
    those days, ONL 1 every day. Rate 1 + 2 + 1 = 4/day. Shelf S1 10 (+5 in transit), S2 10; DC SKU 0 `dc`;
    an open RPT order of `order` units."""
    C = 4
    sh = np.zeros((day, C), np.int64)
    ish = np.zeros((day, C), bool)
    sh[day - 14:, 0], ish[day - 14:, 0] = 1, True
    if separate_rate:
        ish[day - 14:day - 7, 1] = True
        sh[day - 14:day - 7, 1] = 2
    sh[day - 14:, 2], ish[day - 14:, 2] = 1, True
    oo = ({"kind": "repeat", "option": 0, "order_day": day - 20, "planned_day": day + 10,
           "skus": np.array([0]), "units": np.array([order]), "supplier": 0},) if order else ()
    return _v(w, day, sales_history=sh, in_stock_history=ish, stock=kw.pop("stock", np.array([10, 10, 0, 3])),
              in_transit=np.array([5, 0, 0, 0]), dc=np.array([dc, 0, 0, 7]), open_orders=oo, **kw)


def test_rule_coverage():
    """Coverage = (shelf + in transit + DC + open orders) ÷ the in-stock-day rate; if its ratio to the days
    left exceeds α one step (the first markdown too), else stay; one that never exceeds is not marked down."""
    w = _world()
    d = WIN[0]
    left = EXIT_SS - d
    X = 10 + 5 + 10 + 300 + 100
    ratio = X / 4.0 / left                                    # 0.949
    assert 0.9 < ratio < 0.95
    k = policy.Rule(_base, TEST, alpha=0.9)
    assert k(_rule_v(w, d))[0, 0] == 0.2                      # the first markdown one step
    assert k(_rule_v(w, d + 7))[0, 0] == 0.3                  # at most one a week
    row = k.log_table().iloc[0]
    assert row["sellable"] == X
    assert row["forecast_sales"] == pytest.approx(min(X, 4.0 * left))
    assert row["expected_left"] == pytest.approx(X - min(X, 4.0 * left))
    assert policy.Rule(_base, TEST, alpha=1.0)(_rule_v(w, d))[0, 0] == 0.0     # ≤ α: stay
    # the open order and the DC count (Lumoda's blind spot): without the order the ratio is 0.726 ≤ 0.8
    assert policy.Rule(_base, TEST, alpha=0.8)(_rule_v(w, d))[0, 0] == 0.2
    assert policy.Rule(_base, TEST, alpha=0.8)(_rule_v(w, d, order=0))[0, 0] == 0.0
    # never exceeding: no DC and no order, coverage 25 ÷ 4 days; even the last Monday 6.25 ÷ 7 < 1
    k = policy.Rule(_base, TEST, alpha=1.0)
    for day in _mondays(d, EXIT_SS):
        assert k(_rule_v(w, day, dc=0, order=0))[0, 0] == 0.0
    # zero rate, stock present: coverage infinite -> deeper; zero stock: not deeper
    k = policy.Rule(_base, TEST, alpha=2.0)
    g0 = _rule_v(w, d)
    g0 = dataclasses.replace(g0, sales_history=np.zeros_like(g0.sales_history))
    assert k(g0)[0, 0] == 0.2
    k = policy.Rule(_base, TEST, alpha=0.1)
    assert k(_rule_v_empty(w, d))[0, 0] == 0.0


def _rule_v_empty(w, d):
    g = _rule_v(w, d, dc=0, order=0, stock=np.array([0, 0, 0, 3]))
    return dataclasses.replace(g, in_transit=np.zeros(4, np.int64))


# ------------------------------------------------------------------ the optimisation


def _opt_world():
    w = _fc_world()
    o = w.options
    o.loc[:2, "markdown_day"] = DAY + 28
    o.loc[:2, "exit_day"] = DAY + 84
    return w


@pytest.mark.parametrize("dc,marked", [(100, set()), (200_000, {0, 2})])
def test_optimisation_equals_solve(dc, marked):
    """The Monday decision is `model.solve`'s first week; the inputs from the forecaster built with the arm's
    own rate history (R12); the log row the solution's expected sales and leftover. With little stock no
    markdown; with much stock (DC 200 thousand) the two selling options are marked down, the one that does
    not sell (zero demand) is not."""
    w = _opt_world()
    lt = _fc_learnt()
    arm = policy.Optimisation(_base, [0, 1, 2], lt, mode="free", eps="promotion")
    y = arm(_fc_view(w, dc=np.full(7, dc)))
    assert {o for o in (0, 1, 2) if y[o, 0] > 0} == marked
    t = fc.Forecaster(lt, [0, 1, 2], rate_history=lambda o: (np.zeros(0, np.int64), np.zeros(0)))
    g = _fc_view(w, dc=np.full(7, dc))
    k = arm.log_table().set_index("option")
    for o in (0, 1, 2):
        horizon = np.arange(DAY, DAY + 84)
        h, d = t.base_demand(g, o, horizon)
        X0, share = t.sellable(g, o, h, d)
        c, e = t.multiplier(g, o, horizon, t.option_eps(g, o))
        z = model.solve(d, share, X0, float(w.options["list_price"][o]), c, e, 0,
                        np.ones_like(c, bool), t.return_share(g, o, h, d), lt.salvage)
        assert y[o, 0] == y[o, 2] == STEPS[z.steps[0]]
        assert k.loc[o, "forecast_sales"] == pytest.approx(z.expected_sales.sum())
        assert k.loc[o, "expected_left"] == pytest.approx(z.expected_left)
        assert k.loc[o, "sellable"] == pytest.approx(X0)


def test_optimisation_trap_elasticity(monkeypatch):
    """eps = "markdown": the conversion and the price multiplier with ε̂_markdown."""
    w = _opt_world()
    lt = _fc_learnt()
    used = []
    original = fc.Forecaster.multiplier

    def spy(self, g, o, horizon, eps, weight=None):
        used.append((self.eps_table, eps))
        return original(self, g, o, horizon, eps, weight)

    monkeypatch.setattr(fc.Forecaster, "multiplier", spy)
    policy.Optimisation(_base, [0, 1, 2], lt, mode="free", eps="markdown")(_fc_view(w))
    assert used and all(t == lt.eps_markdown and e == pytest.approx(1.2) for t, e in used)


@pytest.mark.parametrize("mode,decides,floor_week", [
    ("free", True, None), ("floor", True, 4), ("no_early", False, None), ("calendar", False, None)])
def test_optimisation_modes(monkeypatch, mode, decides, floor_week):
    """The meaning of a mode (spec §3.4): free and floor decide on DAY (4 weeks before the markdown); in the
    floor mode the weeks from the markdown day on ≥ 30%; no_early and calendar do not decide until the
    markdown day; on the markdown day the calendar arm ≥ 30%, no_early without a floor."""
    w = _opt_world()
    lt = _fc_learnt()
    masks = []
    original = model.solve

    def spy(*a, **k):
        masks.append(np.asarray(k["allowed"] if "allowed" in k else a[7]))
        return original(*a, **k)

    monkeypatch.setattr(policy.model, "solve", spy)
    arm = policy.Optimisation(_base, [0, 1, 2], lt, mode=mode, eps="promotion")
    y = arm(_fc_view(w))
    assert bool(masks) == decides
    if not decides:
        np.testing.assert_array_equal(y[:3, [0, 2]], 0.0)
    for m in masks:
        assert m.shape == (12, len(STEPS))
        if floor_week is None:
            assert m.all()
        else:
            assert m[:floor_week].all()
            np.testing.assert_array_equal(m[floor_week:], np.broadcast_to(
                np.array(STEPS) >= 0.3 - 1e-9, m[floor_week:].shape))
    # the markdown day (a Monday): the past sales arrays are junk after DAY (7777) but the mode's rule holds
    masks.clear()
    g = dataclasses.replace(_fc_view(w), day=DAY + 28, date=_fc_view(w).date + pd.Timedelta(days=28))
    y = arm(g)
    assert masks
    if mode in ("calendar", "floor"):
        assert (y[:3, 0] >= 0.3).all()
        assert all(np.array_equal(m, np.broadcast_to(np.array(STEPS) >= 0.3 - 1e-9, m.shape))
                   for m in masks)
    else:
        assert all(m.all() for m in masks)


def test_optimisation_rate_history_to_the_forecaster():
    """The arm's rate record goes to the forecaster (R12): the decision's rate in the next Monday's conversion."""
    w = _opt_world()
    arm = policy.Optimisation(_base, [0, 1, 2], _fc_learnt(), mode="free", eps="promotion")
    assert arm.forecaster.rate_history == arm.rate_history
    y = arm(_fc_view(w, dc=np.full(7, 200_000)))
    assert y[0, 0] > 0
    days, rates = arm.rate_history(0)
    np.testing.assert_array_equal(days, [DAY])
    np.testing.assert_array_equal(rates, [y[0, 0]])
    assert len(arm.rate_history(1)[0]) == 0


# ------------------------------------------------------------------ the oracle


def _input(w, base=1.0, eps=1.8, days=None, cell=None):
    cell = np.flatnonzero(np.isin(w.cell_option, [0, 1, 2]) & ~w.cell_outlet_transfer) \
        if cell is None else cell
    days = np.arange(DAY, DAY + 84) if days is None else days
    t = np.broadcast_to(np.asarray(base, float), (len(days), len(cell))).copy()
    return policy.OracleInput(cell=cell, days=days, base=t,
                              eps=np.broadcast_to(np.asarray(eps, float), (len(cell),)).copy())


def test_oracle_reads_nothing_hidden(monkeypatch):
    """The oracle takes demand and elasticity only from its argument (`OracleInput`): the forecaster's base
    demand estimate is not called; the DP's weekly demand is the input's sum; the price multiplier is the
    demand-weighted mean of the cell multipliers (not the multiplier of the mean ε); the world has only public
    fields (`OpenWorld`)."""
    w = _opt_world()
    lt = _fc_learnt()

    def forbidden(*a, **k):
        raise AssertionError("the oracle must not use the forecast")

    monkeypatch.setattr(fc.Forecaster, "base_demand", forbidden)
    caught = []
    original = model.solve
    monkeypatch.setattr(policy.model, "solve", lambda *a, **k: caught.append((a, k)) or original(*a, **k))
    cell = np.flatnonzero(np.isin(w.cell_option, [0, 1, 2]))
    eps = np.where(w.cell_option[cell] == 0, np.where(w.cell_online[cell], 3.0, 1.0), 2.0)
    base = np.where(w.cell_online[cell], 3.0, 1.0)[None, :] * np.ones((84, 1))
    given = policy.OracleInput(cell=cell, days=np.arange(DAY, DAY + 84), base=base, eps=eps)
    arm = policy.Oracle(_base, [0, 1, 2], lt, given)
    arm(_fc_view(w))
    assert len(caught) == 3
    d0 = caught[0][0][0]
    h0 = np.flatnonzero(w.cell_option == 0)
    np.testing.assert_allclose(d0, np.add.reduceat(base[:, np.isin(cell, h0)], np.arange(0, 84, 7)))
    # option 0: the ONL cells 3 times the demand, ε 3; physical ε 1 -> the demand-weighted mean of the cell
    # multipliers (the first week without a promotion); the multiplier of the mean ε (2.0) would stay lower at a deep step
    on = w.cell_online[h0]
    K = np.array(STEPS)
    a_on, a_ph = 3.0 * on.sum(), 1.0 * (~on).sum()
    expected = (a_on * (1 - K) ** -3.0 + a_ph * (1 - K) ** -1.0) / (a_on + a_ph)
    multiplier = caught[0][0][4]
    np.testing.assert_allclose(multiplier[0], expected, rtol=1e-12)
    mean_eps = (a_on * 3.0 + a_ph * 1.0) / (a_on + a_ph)
    assert (multiplier[0, 1:] > (1 - K[1:]) ** -mean_eps).all()


def test_oracle_input_missing_raises():
    w = _opt_world()
    lt = _fc_learnt()
    with pytest.raises(ValueError, match="days"):
        policy.Oracle(_base, [0, 1, 2], lt, _input(w, days=np.arange(DAY, DAY + 50)))(_fc_view(w))
    missing = np.flatnonzero(np.isin(w.cell_option, [0, 1]))
    with pytest.raises(ValueError, match="cells"):
        policy.Oracle(_base, [0, 1, 2], lt, _input(w, cell=missing))(_fc_view(w))
    with pytest.raises(ValueError):
        policy.OracleInput(cell=np.arange(3), days=np.arange(2), base=np.zeros((2, 2)), eps=np.ones(3))


def test_oracle_input_identity():
    w = _opt_world()
    a = _input(w)
    assert a.identity() == _input(w).identity()
    assert a.identity() != _input(w, base=1.0000001).identity()
    assert a.identity() != _input(w, eps=1.81).identity()
    assert a.identity() != _input(w, days=np.arange(DAY + 1, DAY + 85)).identity()


# ------------------------------------------------------------------ parameters


def test_parameters_canonical():
    """`parameters()` is a dict that goes to JSON and back; it changes with everything that changes the
    behaviour (the learnt content, mode, ε source, α, uniform rate, oracle input, test options)."""
    w = _opt_world()
    lt = _fc_learnt()

    def key(arm):
        p = arm.parameters()
        assert json.loads(json.dumps(p, sort_keys=True)) == p
        return json.dumps(p, sort_keys=True)

    base = key(policy.Optimisation(_base, [0, 1, 2], lt, mode="free", eps="promotion"))
    p = json.loads(base)
    assert p["arm"] == "optimisation" and p["mode"] == "free" and p["eps"] == "promotion"
    assert p["learnt"] == lt.identity() and p["test_options"] == [0, 1, 2]
    changed = dataclasses.replace(lt, salvage=lt.salvage + 1e-9)
    different = {
        key(policy.Optimisation(_base, [0, 1, 2], changed, mode="free", eps="promotion")),
        key(policy.Optimisation(_base, [0, 1, 2], lt, mode="calendar", eps="promotion")),
        key(policy.Optimisation(_base, [0, 1, 2], lt, mode="free", eps="markdown")),
        key(policy.Optimisation(_base, [0, 1], lt, mode="free", eps="promotion")),
        key(policy.Oracle(_base, [0, 1, 2], lt, _input(w))),
        key(policy.Oracle(_base, [0, 1, 2], lt, _input(w, base=2.0))),
        key(policy.Rule(_base, [0, 1, 2], alpha=1.25)),
        key(policy.Rule(_base, [0, 1, 2], alpha=1.5)),
        key(policy.Uniform(_base, [0, 1, 2], 0.3)),
        key(policy.Uniform(_base, [0, 1, 2], 0.4)),
    }
    assert len(different) == 10 and base not in different
    k = json.loads(key(policy.Oracle(_base, [0, 1, 2], lt, _input(w))))
    assert k["arm"] == "oracle" and k["oracle_input"] == _input(w).identity()
    with pytest.raises(ValueError):
        policy.Optimisation(_base, [0, 1, 2], lt, mode="wrong", eps="promotion")
    with pytest.raises(ValueError):
        policy.Optimisation(_base, [0, 1, 2], lt, mode="free", eps="plain")


def test_oracle_decision_from_the_input():
    """With the same stock the input's demand sets the decision: little demand a deep markdown, plenty none."""
    w = _opt_world()
    lt = _fc_learnt()
    g = _fc_view(w, dc=np.full(7, 2000))
    little = policy.Oracle(_base, [0, 1, 2], lt, _input(w, base=0.5))(g)
    plenty = policy.Oracle(_base, [0, 1, 2], lt, _input(w, base=5.0))(g)
    np.testing.assert_array_equal(little[:3, 0], 0.7)
    np.testing.assert_array_equal(plenty[:3, 0], 0.0)


def test_rule_open_orders_unchanged(monkeypatch):
    """R28 is only for the optimisation and the oracle: the rule counts every open order by its own definition
    (the one planned after the exit too) and does not use the forecaster's sellable stock."""
    monkeypatch.setattr(fc.Forecaster, "sellable", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("the rule must not use the forecaster")))
    w = _world()
    d = WIN[0]
    g = _rule_v(w, d)
    order = dict(g.open_orders[0], planned_day=EXIT_SS + 10)
    k = policy.Rule(_base, TEST, alpha=0.9)
    assert k(dataclasses.replace(g, open_orders=(order,)))[0, 0] == 0.2
    assert k.log_table().iloc[0]["sellable"] == 10 + 5 + 10 + 300 + 100
