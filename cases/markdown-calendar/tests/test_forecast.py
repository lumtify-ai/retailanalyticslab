"""`markdown_calendar.forecast.Forecaster`: full-price base demand, sellable stock, price multipliers.

**The forecast toy.** The world (`OpenWorld`, public fields only): S1 (Marmara), S2 (Aegean), S3 (Marmara),
ONL (Marmara, online; the last row). Three SS25 Collection options (two sizes) and one Basic:

    0  SS25-a  Tops / T-shirt         sells (no stock at S3 in the last 28 days)
    1  SS25-b  Bottoms / Trousers     in stock but never sells
    2  SS25-c  Tops / T-shirt         sells everywhere (for the store share)
    3  BAS-1   Basic                  (not served)

Cells: every size × {S1, S2, S3, ONL}. Promotion: Tops, Marmara, 20% (does not cover ONL), one window in
the past and one in the horizon. The sales history is generated from the true model:
`base_m × share × weekday × special day × life cycle × (1 − max(md, promotion))^(−ε)` (×100 scale before
rounding; fits int16), markdown 30% in the last 10 days (with `price_history` events).

Ported from the Turkish `tests/test_tahmin.py`: the same toy and numbers, English names and labels.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from conftest import OpenWorld, day_index, view

from markdown_calendar import constants, forecast, learning

EPS = 1.8
LAUNCH = day_index("2025-02-10")
MARKDOWN = day_index("2025-06-30")
EXIT = day_index("2025-08-25")
DAY = LAUNCH + 7 * 10                      # the decision Monday
assert DAY % 7 == 0
MD_START = DAY - 10                        # the start of the 30% markdown in the past
PROMO_PAST = (DAY - 20, DAY - 16)          # a past promotion (included)
PROMO_HORIZON = (DAY + 9, DAY + 12)        # a horizon promotion (included)
HOLIDAY = DAY + 3                          # a holiday in the horizon
STORE = ["S1", "S2", "S3", "ONL"]
REGION = ["Marmara", "Aegean", "Marmara", "Marmara"]
BASE = {"S1": 6.0, "S2": 4.0, "S3": 5.0, "ONL": 10.0}      # option-day base (I = 1, wd = 1)
OPTIONS = [   # option_id, category, subcategory, list
    ("SS25-a", "Tops", "T-shirt", 500.0),
    ("SS25-b", "Bottoms", "Trousers", 800.0),
    ("SS25-c", "Tops", "T-shirt", 400.0),
]
SHARE = (0.4, 0.6)
WD = {"store": [0.9, 0.9, 0.9, 1.0, 1.1, 1.2, 1.0], "online": [1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 0.9]}
SPECIAL = {"holiday": 1.5}
SCALE = 100.0


def _world():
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
    stores = pd.DataFrame({"store_id": STORE, "region": REGION,
                           "type": ["Mall", "Mall", "High Street", "Online"]})
    promotions = pd.DataFrame({
        "promotion_id": ["K1", "K2", "K3"], "type": ["category", "category", "category"],
        "start_date": [as_date(PROMO_PAST[0]), as_date(PROMO_HORIZON[0]), as_date(DAY + 40)],
        "end_date": [as_date(PROMO_PAST[1]), as_date(PROMO_HORIZON[1]), as_date(DAY + 45)],
        "scope_category": ["Tops", "Tops", "Bottoms"], "scope_line": ["", "", ""],
        "scope_region": ["Marmara", "Marmara", ""], "discount_rate": [0.2, 0.2, 0.25],
    })
    calendar = pd.DataFrame({"date": pd.date_range(constants.DAY_ZERO, periods=EXIT + 200),
                             "is_holiday": False})
    calendar.loc[HOLIDAY, "is_holiday"] = True
    return OpenWorld(
        options=opt, products=products, stores=stores, promotions=promotions, calendar=calendar,
        cell_store=cs, cell_sku=ck, cell_option=sku_option[ck], cell_online=cs == 3,
        cell_outlet_transfer=np.zeros(len(cs), bool), sku_option=sku_option,
        sku_size_share=np.array([0.4, 0.6, 0.5, 0.5, 0.4, 0.6, 1.0]))


def as_date(day: int) -> pd.Timestamp:
    return pd.Timestamp(constants.DAY_ZERO) + pd.Timedelta(days=int(day))


def _curve() -> np.ndarray:
    return 0.97 ** np.arange(40)


def _learnt(**change) -> learning.Learnt:
    e = _curve()
    life = pd.DataFrame({"season_type": "SS", "level": "subcategory", "group": "T-shirt", "wave": 1,
                         "week": np.arange(len(e)), "multiplier": e, "source": "subcategory"})
    o = learning.Learnt(
        test_season="SS25", end=pd.Timestamp("2025-05-05").date(), seasons=("SS23", "SS24"),
        eps_promotion={"*": EPS, "Tops": EPS, "Bottoms": EPS}, eps_markdown={"*": 1.2},
        eps_plain=0.2, life_cycle=life,
        weekday={(k, g): v for k, vs in WD.items() for g, v in enumerate(vs)}, special_day=SPECIAL,
        size_share=pd.DataFrame({"store_id": ["*"] * 6, "option_id": [o[0] for o in OPTIONS for _ in "SM"],
                                 "product_id": [f"{o[0]}-{b}" for o in OPTIONS for b in "SM"],
                                 "share": [*SHARE, 0.5, 0.5, *SHARE]}),
        salvage=0.13, returns={"store": 0.06, "online": 0.27}, transaction_discount=0.024)
    return dataclasses.replace(o, **change)


def _promo(m: int, o: int, d: int) -> float:
    category = OPTIONS[o][1] if o < 3 else "Tops"
    for a, b, k_category, region in ((*PROMO_PAST, "Tops", "Marmara"), (*PROMO_HORIZON, "Tops", "Marmara")):
        if a <= d <= b and category == k_category and REGION[m] == region and STORE[m] != "ONL":
            return 0.2
    if DAY + 40 <= d <= DAY + 45 and category == "Bottoms":
        return 0.25
    return 0.0


def _special(d: int) -> float:
    return SPECIAL["holiday"] if d == HOLIDAY else 1.0


def true_daily(w, o: int, days, md: float | np.ndarray = 0.0, no_price: bool = False) -> np.ndarray:
    """[U, C(o)] the true expected daily sales (price included; with `no_price` the full-price base)."""
    cell = np.flatnonzero(w.cell_option == o)
    e = _curve()
    out = np.zeros((len(days), len(cell)))
    md = np.broadcast_to(np.asarray(md, float), (len(days),))
    for j, c in enumerate(cell):
        m = int(w.cell_store[c])
        share = SHARE[int(w.cell_sku[c]) % 2] if o != 1 else 0.5
        channel = "online" if STORE[m] == "ONL" else "store"
        for i, d in enumerate(days):
            f = BASE[STORE[m]] * share * WD[channel][d % 7] * _special(d) * e[min((d - LAUNCH) // 7, 39)]
            if not no_price:
                f *= (1 - max(md[i], _promo(m, o, d))) ** (-EPS)
            out[i, j] = f
    return out


def _history(w, s3_out_of_stock=True, s2_old_only=True):
    """[DAY + 30, C] sales (×SCALE, rounded; after today garbage) and in-stock flags."""
    C = len(w.cell_store)
    D = DAY + 30
    sg = np.zeros((D, C), np.int64)
    st = np.zeros((D, C), bool)
    days = np.arange(DAY - 40, DAY)
    md = np.where(days >= MD_START, 0.3, 0.0)
    for o in range(3):
        cell = np.flatnonzero(w.cell_option == o)
        g = true_daily(w, o, days, md) * SCALE
        for j, c in enumerate(cell):
            st[days, c] = True
            if o != 1:
                sg[days, c] = np.round(g[:, j])
    a = np.flatnonzero(w.cell_option == 0)
    if s3_out_of_stock:                  # option a, S3: no stock in 28 days
        s3 = a[w.cell_store[a] == 2]
        st[DAY - 28:, s3] = False
        sg[DAY - 28:, s3] = 0
    if s2_old_only:                      # option a, S2: in stock only 15–28 days ago
        s2 = a[w.cell_store[a] == 1]
        st[DAY - 14:, s2] = False
        sg[DAY - 14:, s2] = 0
    sg[DAY:] = 7777                      # today and later: must not be seen
    st[DAY:] = True
    return sg, st


def _price_rate():
    f = np.zeros((4, 3))
    f[:3, [0, 2]] = 0.3
    return f


def _price_history():
    """0 at launch, 30% at MD_START (mainline and online lane), and one after today (must not be seen)."""
    o = np.array([0, 0, 1, 1, 2, 2])
    h = np.array([0, 2, 0, 2, 0, 2])
    return ((LAUNCH, o, h, np.zeros(6)), (MD_START, o, h, np.full(6, 0.3)),
            (DAY + 1, o, h, np.full(6, 0.7)))


def _v(w=None, sg=None, st=None, price_history="given", **kw):
    w = w or _world()
    if sg is None:
        sg, st = _history(w)
    C = len(w.cell_store)
    stock = kw.pop("stock", np.full(C, 5, np.int64))
    stock = np.where(w.cell_online, 0, stock)
    g = view(DAY, stock, kw.pop("dc", np.full(7, 100)), np.clip(sg, 0, 32000), st, _price_rate(),
             world=w, in_transit=kw.pop("in_transit", np.zeros(C, np.int64)))
    # the fake view cuts the history at the day; give the raw arrays (garbage after today) directly
    g = dataclasses.replace(g, sales_history=np.clip(sg, 0, 32000).astype(np.int16),
                            in_stock_history=st.copy(),
                            price_history=_price_history() if price_history == "given" else price_history,
                            **kw)
    return g


HORIZON = np.arange(DAY, EXIT)


def _weekly(x: np.ndarray) -> np.ndarray:
    return np.add.reduceat(x, np.arange(0, len(x), 7), axis=0)


# ------------------------------------------------------------------ base demand


def test_base_demand_converts_to_full_price():
    """At S1 and ONL the last 14 days suffice: the rate divided by the markdown (30%, the last 10 days)
    and the past promotion multiplier; carried forward with the weekday × special day (holiday) × life-cycle
    ratio."""
    w = _world()
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    cell, d = t.base_demand(_v(w), 0, HORIZON)
    expected = _weekly(true_daily(w, 0, HORIZON, no_price=True)) * SCALE
    np.testing.assert_array_equal(cell, np.flatnonzero(w.cell_option == 0))
    assert d.shape == (len(range(0, len(HORIZON), 7)), len(cell))
    for m in (0, 3):
        j = w.cell_store[cell] == m
        np.testing.assert_allclose(d[:, j], expected[:, j], rtol=0.01)
    # the holiday week: the special-day multiplier only on that day
    assert d[0, 0] / expected[0, 0] == pytest.approx(d[1, 0] / expected[1, 0], rel=1e-9)


def test_out_of_stock_cell():
    """S2 out of stock in the last 14 days, in stock 15–28 days ago: the long window. S3 out of stock for 28
    days: the option's chain rate × store share (the share from the test options' sales of the last 28 days)."""
    w = _world()
    g = _v(w)
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    cell, d = t.base_demand(g, 0, HORIZON)
    expected = _weekly(true_daily(w, 0, HORIZON, no_price=True)) * SCALE
    store = w.cell_store[cell]
    np.testing.assert_allclose(d[:, store == 1], expected[:, store == 1], rtol=0.01)
    # the chain: the sum of S1, S2, ONL's rates × S3's share ÷ (S1 + S2 + ONL's share)
    served = np.isin(w.cell_option, [0, 1, 2])
    sales = np.asarray(g.sales_history[DAY - 28:DAY], float)[:, served].sum(0)
    share_m = np.bincount(w.cell_store[served], sales, minlength=4)
    v = {m: BASE[STORE[m]] * SCALE for m in (0, 1, 3)}
    v3 = sum(v.values()) * share_m[2] / (share_m[0] + share_m[1] + share_m[3])
    j = store == 2
    ratio = d[:, j] / (expected[:, j] / BASE["S3"] * v3 / SCALE * 1.0)
    np.testing.assert_allclose(ratio, 1.0, rtol=0.02)
    assert (d[:, j] > 0).all()


def test_option_without_sales():
    """An option in stock but never selling: demand 0, no NaN; the sellable share from stock; the
    multiplier defined."""
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    g = _v()
    cell, d = t.base_demand(g, 1, HORIZON)
    assert np.isfinite(d).all() and (d == 0).all()
    X0, share = t.sellable(g, 1, cell, d)
    assert np.isfinite(share).all() and share.sum() == pytest.approx(1.0)
    assert X0 == pytest.approx(3 * 5 * 2 + 2 * 100)
    c, e = t.multiplier(g, 1, HORIZON, EPS)
    assert np.isfinite(c).all() and np.isfinite(e).all()


def test_no_data_at_all_zero_demand():
    """An option with no cell in stock in 28 days: no chain rate, demand 0 (not NaN)."""
    w = _world()
    sg, st = _history(w)
    a = np.flatnonzero(w.cell_option == 0)
    st[:DAY, a] = False
    sg[:DAY, a] = 0
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    _h, d = t.base_demand(_v(w, sg, st), 0, HORIZON)
    assert np.isfinite(d).all() and (d == 0).all()


def test_forecast_does_not_see_today():
    """The rows of today and later (sales, in stock, stock before sales, a price event) do not change the output."""
    w = _world()
    sg, st = _history(w)
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    g1 = _v(w, sg, st)
    sg2, st2 = sg.copy(), st.copy()
    sg2[DAY:] = 123
    st2[DAY:] = False
    g2 = _v(w, sg2, st2)
    g2 = dataclasses.replace(g2, price_history=_price_history() + ((DAY, np.array([0]), np.array([0]),
                                                                    np.array([0.5])),))
    for o in (0, 1, 2):
        h1, d1 = t.base_demand(g1, o, HORIZON)
        h2, d2 = forecast.Forecaster(_learnt(), options=[0, 1, 2]).base_demand(g2, o, HORIZON)
        np.testing.assert_array_equal(d1, d2)
        np.testing.assert_array_equal(t.sellable(g1, o, h1, d1)[1], t.sellable(g2, o, h2, d2)[1])
        np.testing.assert_array_equal(t.multiplier(g1, o, HORIZON, EPS)[0], t.multiplier(g2, o, HORIZON, EPS)[0])


def test_with_stock_before_sales_a_sold_out_day_is_left_out():
    """If `before_sales_history` is recorded a day that sold out during the day (sales ≥ stock before sales)
    does not count as in stock."""
    w = _world()
    sg, st = _history(w)
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    _h, d = t.base_demand(_v(w, sg, st), 0, HORIZON)
    so = np.where(st, sg + 1000, 0)
    a1 = np.flatnonzero((w.cell_option == 0) & (w.cell_store == 0))
    day = DAY - 3
    so[day, a1] = sg[day, a1]              # sold out: censored
    sg_b = sg.copy()
    sg_b[day, a1] = sg[day, a1] // 3       # a censored day's low sales: must stay out
    so[day, a1] = sg_b[day, a1]
    g = _v(w, sg_b, st, before_sales_history=so.astype(np.int32))
    _h, d_b = forecast.Forecaster(_learnt(), options=[0, 1, 2]).base_demand(g, 0, HORIZON)
    j = np.isin(np.flatnonzero(w.cell_option == 0), a1)
    np.testing.assert_allclose(d_b[:, j], d[:, j], rtol=0.01)


def test_without_price_history_today_s_rate():
    """With the history record off (`price_history` None) the past days' markdown counts as today's rate: if
    the rate did not change in the window the rate is converted correctly."""
    w = _world()
    C = len(w.cell_store)
    sg = np.zeros((DAY + 30, C), np.int64)
    st = np.zeros((DAY + 30, C), bool)
    days = np.arange(DAY - 40, DAY)
    for o in (0, 2):
        h = np.flatnonzero(w.cell_option == o)
        sg[np.ix_(days, h)] = np.round(true_daily(w, o, days, 0.3) * SCALE)
        st[np.ix_(days, h)] = True
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    cell, d = t.base_demand(_v(w, sg, st, price_history=None), 0, HORIZON)
    expected = _weekly(true_daily(w, 0, HORIZON, no_price=True)) * SCALE
    np.testing.assert_allclose(d, expected, rtol=0.01)


# ------------------------------------------------------------- sellable


def test_sellable_dc_split():
    """X0 = shelf + in transit + DC; the DC SKU goes to its cells by horizon demand share, ONL has no shelf."""
    w = _world()
    C = len(w.cell_store)
    shelf = np.arange(C) % 4 + 2
    in_transit = (np.arange(C) % 3).astype(np.int64)
    dc = np.array([50, 70, 10, 10, 30, 30, 5])
    g = _v(w, stock=shelf, in_transit=in_transit, dc=dc)
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    cell, d = t.base_demand(g, 0, HORIZON)
    X0, share = t.sellable(g, 0, cell, d)
    onl = w.cell_online[cell]
    expected_x0 = (shelf[cell][~onl] + in_transit[cell][~onl]).sum() + dc[0] + dc[1]
    assert X0 == pytest.approx(expected_x0)
    assert share.sum() == pytest.approx(1.0)
    D = d.sum(axis=0)
    sku = w.cell_sku[cell]
    for s in (0, 1):
        j = sku == s
        spread = dc[s] * D[j] / D[j].sum()
        own = np.where(onl[j], 0, shelf[cell][j] + in_transit[cell][j])
        np.testing.assert_allclose(share[j] * X0, own + spread, rtol=1e-12)


def test_sellable_without_demand_stock_share_then_equal():
    w = _world()
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    C = len(w.cell_store)
    shelf = np.zeros(C, np.int64)
    g = _v(w, stock=shelf, dc=np.zeros(7, np.int64))
    cell = np.flatnonzero(w.cell_option == 1)
    X0, share = t.sellable(g, 1, cell, np.zeros((3, len(cell))))
    assert X0 == 0 and np.allclose(share, 1 / len(cell))
    shelf[cell[0]] = 4
    g = _v(w, stock=shelf, dc=np.array([0, 0, 8, 0, 0, 0, 0]))
    X0, share = t.sellable(g, 1, cell, np.zeros((3, len(cell))))
    assert X0 == 12
    # SKU 2 (cell 0's SKU) takes the DC by its own shelf share: the only cell with a shelf of 4 takes it all
    assert share[0] * X0 == pytest.approx(12)


# ------------------------------------------------------------------ multiplier


def test_multiplier_promotion_and_transaction():
    w = _world()
    g = _v(w)
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    cell, d = t.base_demand(g, 0, HORIZON)
    c, e = t.multiplier(g, 0, HORIZON, EPS)
    K = np.array(forecast.STEPS)
    assert c.shape == e.shape == (d.shape[0], len(K))
    # in a week without a promotion: the multiplier (1 − r)^(−ε), the effective rate r; at r = 0 the transaction discount
    np.testing.assert_allclose(c[0], (1 - K) ** (-EPS), rtol=1e-12)
    np.testing.assert_allclose(e[0], np.where(K > 0, K, 0.024), rtol=1e-12)
    # the horizon promotion (week 2, the Marmara stores, 20%): at r = 0 a mix weighted by the forecast's own
    # base demand (the daily weights from one-day horizons)
    daily = np.vstack([t.base_demand(g, 0, [dd])[1] for dd in HORIZON[7:14]])
    assert (daily > 0).all()
    promo = np.array([[_promo(int(w.cell_store[c_]), 0, int(dd)) for c_ in cell] for dd in HORIZON[7:14]])
    m = (1 - promo) ** (-EPS)
    c, e = t.multiplier(g, 0, HORIZON, EPS)        # (the one-day calls changed the cache)
    assert c[1, 0] == pytest.approx((daily * m).sum() / daily.sum(), rel=1e-12)
    assert c[1, 0] > 1.0
    rate = np.where(promo > 0, promo, 0.024)
    assert e[1, 0] == pytest.approx((daily * m * rate).sum() / (daily * m).sum(), rel=1e-12)
    # 30% and above overrides the promotion: the same as the week without a promotion
    np.testing.assert_allclose(c[1, 2:], c[0, 2:], rtol=1e-12)
    assert (np.diff(c, axis=1) > 0).all()


# The generator's names of the promotion, store and option columns its `kampanya_orani` reads
# (glossary/columns.tsv; the values stay as they are: the rule only compares them)
_TR_COLUMNS = {"promotion_id": "kampanya_id", "type": "tip", "start_date": "baslangic", "end_date": "bitis",
               "scope_category": "kapsam_ust_kategori", "scope_line": "kapsam_line", "scope_region": "kapsam_bolge",
               "discount_rate": "oran", "store_id": "magaza_id", "region": "bolge", "category": "ust_kategori"}


def test_promotion_rate_equals_the_engine_s():
    """The forecast's promotion rate comes from the open `promotion` table; the same rule as the engine's
    `kampanya_orani`."""
    from perakende_veri.v4.kampanya import kampanya_orani
    w = _world()
    k = pd.concat([w.promotions, pd.DataFrame({
        "promotion_id": ["K4", "K5"], "type": ["second_item", "category"],
        "start_date": [as_date(DAY + 9), as_date(DAY + 10)],
        "end_date": [as_date(DAY + 11), as_date(DAY + 30)],
        "scope_category": ["", "Tops,Bottoms"], "scope_line": ["", "Collection"],
        "scope_region": ["", "Aegean"], "discount_rate": [0.25, 0.4]})], ignore_index=True)
    w = OpenWorld(**{**w.__dict__, "promotions": k})
    days = np.arange(DAY - 25, DAY + 50)
    k_tr = k.rename(columns=_TR_COLUMNS)
    stores_tr = w.stores.rename(columns=_TR_COLUMNS)
    options_tr = w.options.rename(columns=_TR_COLUMNS)
    for o in range(4):
        ours = forecast.promotion_rates(k, w.stores, w.options.iloc[o], days)
        engine = np.stack([kampanya_orani(k_tr, int(d), stores_tr, options_tr)[:, o] for d in days])
        np.testing.assert_allclose(ours, engine, err_msg=str(o))


def test_return_share_demand_weighted():
    w = _world()
    g = _v(w)
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    cell, d = t.base_demand(g, 0, HORIZON)
    D = d.sum(axis=0)
    onl = w.cell_online[cell]
    expected = (D[onl].sum() * 0.27 + D[~onl].sum() * 0.06) / D.sum()
    assert t.return_share(g, 0, cell, d) == pytest.approx(expected)
    _h, d1 = t.base_demand(g, 1, HORIZON)
    assert t.return_share(g, 1, _h, d1) == pytest.approx(0.06 * 3 / 4 + 0.27 / 4)   # no demand: the cell share


def test_empty_horizon():
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    g = _v()
    h, d = t.base_demand(g, 0, np.zeros(0, np.int64))
    assert d.shape == (0, len(h))
    c, e = t.multiplier(g, 0, np.zeros(0, np.int64), EPS)
    assert c.shape == e.shape == (0, len(forecast.STEPS))


def test_an_option_not_served_is_rejected():
    t = forecast.Forecaster(_learnt(), options=[0, 2])
    with pytest.raises(KeyError):
        t.base_demand(_v(), 1, HORIZON)


def test_rate_measurement_fast():
    """The budget of 210 options × one Monday: in the toy base demand + sellable + multiplier of 3 options < 50 ms."""
    import time
    g = _v()
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    t.base_demand(g, 0, HORIZON)
    t0 = time.perf_counter()
    for _ in range(10):
        for o in (0, 1, 2):
            h, d = t.base_demand(g, o, HORIZON)
            t.sellable(g, o, h, d)
            t.multiplier(g, o, HORIZON, EPS)
    assert (time.perf_counter() - t0) / 10 < 0.05


# ------------------------------------------------------------ rate history (R12)


def test_rate_history_from_the_arm_s_log():
    """Ruling R12: with the arm's own rate record (`rate_history`) the past days are converted to full price
    with that record. Seven days ago 0 → the 30% step: converting at today's rate (30% everywhere,
    `price_history` off) measures the rate wrong, with the arm's record the true full-price rate comes out."""
    w = _world()
    C = len(w.cell_store)
    sg = np.zeros((DAY + 30, C), np.int64)
    st = np.zeros((DAY + 30, C), bool)
    days = np.arange(DAY - 40, DAY)
    md = np.where(days >= DAY - 7, 0.3, 0.0)
    for o in (0, 2):
        h = np.flatnonzero(w.cell_option == o)
        sg[np.ix_(days, h)] = np.round(true_daily(w, o, days, md) * SCALE)
        st[np.ix_(days, h)] = True
    g = _v(w, sg, st, price_history=None)
    expected = _weekly(true_daily(w, 0, HORIZON, no_price=True)) * SCALE

    def record(o):
        # a future change (today and later) must not be read
        return np.array([DAY - 7, DAY, DAY + 3]), np.array([0.3, 0.7, 0.5])

    _h, d = forecast.Forecaster(_learnt(), options=[0, 1, 2], rate_history=record).base_demand(g, 0, HORIZON)
    np.testing.assert_allclose(d, expected, rtol=0.01)
    _h, d_wrong = forecast.Forecaster(_learnt(), options=[0, 1, 2]).base_demand(g, 0, HORIZON)
    assert np.abs(d_wrong / expected - 1).max() > 0.1      # converting at today's rate deviates
    # the record comes before `price_history`
    g2 = dataclasses.replace(g, price_history=((DAY - 30, np.array([0]), np.array([0]),
                                                np.array([0.5])),))
    _h, d2 = forecast.Forecaster(_learnt(), options=[0, 1, 2], rate_history=record).base_demand(g2, 0, HORIZON)
    np.testing.assert_array_equal(d2, d)


def test_multiplier_outside_weight():
    """`multiplier(..., weight=)`: an outside weight (the oracle) takes the place of the forecaster's demand."""
    w = _world()
    g = _v(w)
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    cell, _d = t.base_demand(g, 0, HORIZON)
    daily = np.vstack([t.base_demand(g, 0, [dd])[1] for dd in HORIZON])
    c1, e1 = t.multiplier(g, 0, HORIZON, EPS)
    c2, e2 = t.multiplier(g, 0, HORIZON, EPS, weight=daily)
    np.testing.assert_allclose(c2, c1, rtol=1e-12)
    np.testing.assert_allclose(e2, e1, rtol=1e-12)
    onl_only = np.where(w.cell_online[cell][None, :], 1.0, 0.0) * np.ones((len(HORIZON), 1))
    c3, _e3 = t.multiplier(g, 0, HORIZON, EPS, weight=onl_only)
    np.testing.assert_allclose(c3[1], (1 - np.array(forecast.STEPS)) ** (-EPS), rtol=1e-12)  # ONL without a promotion
    with pytest.raises(ValueError, match="weight"):
        t.multiplier(g, 0, HORIZON, EPS, weight=daily[:, :2])


def test_multiplier_cell_elasticity():
    """[N] cell ε: the week multiplier is the demand-weighted mean of the cell multipliers, not the
    multiplier of the mean ε (convexity); all at the same ε, identical to a single number; a wrong length
    raises."""
    w = _world()
    g = _v(w)
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    cell, _d = t.base_demand(g, 0, HORIZON)
    on = w.cell_online[cell]
    eps = np.where(on, 3.0, 1.0)
    weight = np.where(on, 2.0, 1.0)[None, :] * np.ones((len(HORIZON), 1))
    c, e = t.multiplier(g, 0, HORIZON, eps, weight=weight)
    K = np.array(forecast.STEPS)
    a_on, a_phys = 2.0 * on.sum(), 1.0 * (~on).sum()
    expected = (a_on * (1 - K) ** -3.0 + a_phys * (1 - K) ** -1.0) / (a_on + a_phys)
    np.testing.assert_allclose(c[0], expected, rtol=1e-12)                       # a week without a promotion
    mean = (a_on * 3.0 + a_phys * 1.0) / (a_on + a_phys)
    assert c[0, -1] > 1.05 * (1 - K[-1]) ** -mean                                 # a clear gap at 70%
    np.testing.assert_allclose(e[0], np.where(K > 0, K, 0.024), rtol=1e-12)
    c1, e1 = t.multiplier(g, 0, HORIZON, EPS)
    c2, e2 = t.multiplier(g, 0, HORIZON, np.full(len(cell), EPS))
    np.testing.assert_array_equal(c2, c1)
    np.testing.assert_array_equal(e2, e1)
    with pytest.raises(ValueError, match="eps"):
        t.multiplier(g, 0, HORIZON, eps[:3])


def _order(o, skus, units, planned):
    """The engine's open-order copy in English (`engine.ORDER_FIELDS`; no actual day, no quality)."""
    return {"kind": "repeat", "option": o, "order_day": DAY - 20, "planned_day": planned,
            "skus": np.array(skus), "units": np.array(units), "supplier": 0}


def test_sellable_open_order():
    """R28: an open order whose planned delivery is before the exit enters X0 with its full units and is
    split over the cells by horizon demand share like the DC; w sums to 1."""
    w = _world()
    dc = np.array([50, 70, 10, 10, 30, 30, 5])
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    g0 = _v(w, dc=dc)
    cell, d = t.base_demand(g0, 0, HORIZON)
    X_before, _p = t.sellable(g0, 0, cell, d)
    g = _v(w, dc=dc, open_orders=(_order(0, [0, 1], [30, 50], DAY + 10),
                                  _order(2, [4], [999], DAY + 10)))      # another option
    X0, share = t.sellable(g, 0, cell, d)
    assert X0 == pytest.approx(X_before + 80)
    assert share.sum() == pytest.approx(1.0)
    D = d.sum(axis=0)
    onl = w.cell_online[cell]
    shelf = np.where(onl, 0, 5)
    sku = w.cell_sku[cell]
    for s, extra in ((0, 30), (1, 50)):
        j = sku == s
        np.testing.assert_allclose(share[j] * X0, shelf[j] + (dc[s] + extra) * D[j] / D[j].sum(), rtol=1e-12)


def test_sellable_no_order_after_the_exit():
    """An order whose planned delivery is on the exit day or later does not enter the sellable stock."""
    w = _world()
    t = forecast.Forecaster(_learnt(), options=[0, 1, 2])
    g0 = _v(w)
    cell, d = t.base_demand(g0, 0, HORIZON)
    X_before, s_before = t.sellable(g0, 0, cell, d)
    g = _v(w, open_orders=(_order(0, [0, 1], [30, 50], EXIT), _order(0, [0], [7], EXIT + 30)))
    X0, share = t.sellable(g, 0, cell, d)
    assert X0 == X_before
    np.testing.assert_array_equal(share, s_before)
