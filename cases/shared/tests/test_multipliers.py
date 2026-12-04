"""multipliers: weekday, special day, promotion / markdown elasticity, life cycle, size share.

The worlds are synthetic (`synthetic.frame`, the `features.add` shape); each test
checks the multiplier learnt from Poisson sales whose true multiplier is known.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from synthetic import frame

from retail_analytics import multipliers

START = pd.Timestamp("2023-01-02")   # Monday


def _grid(ndays: int, stores: list[str], products: list[str]):
    """day × store × product grid: (day index, store, product) flat arrays."""
    t, m, u = np.meshgrid(np.arange(ndays), np.arange(len(stores)),
                          np.arange(len(products)), indexing="ij")
    t, m, u = t.ravel(), m.ravel(), u.ravel()
    return t, np.array(stores, dtype=object)[m], np.array(products, dtype=object)[u], m, u


# ---------------------------------------------------------------- weekday

def test_weekday_multiplier_synthetic():
    """Weekend ×1.5 (store), ×1.2 (online); a seasonal wave and holiday/promotion days
    confound. The learnt ratio is 1.5 ± 0.02 and 1.2 ± 0.02."""
    rng = np.random.default_rng(1)
    stores = [f"S{i:02d}" for i in range(10)] + ["ONL"]
    products = [f"OPT{i:02d}-OS" for i in range(10)]
    t, m, u, mi, _ = _grid(364, stores, products)
    dates = START + pd.to_timedelta(t, unit="D")
    wd = t % 7
    onl = m == "ONL"
    weekend = wd >= 5
    lam = np.where(onl, 80.0, 4.0) * (1 + 0.5 * np.sin(2 * np.pi * t / 364))
    lam = lam * np.where(weekend, np.where(onl, 1.2, 1.5), 1.0)
    holiday = np.isin(t, [50, 51, 52, 200])          # holiday demand ×3: must stay out
    promo = np.isin(t, np.arange(120, 130)) & (mi < 5)
    lam = lam * np.where(holiday, 3.0, 1.0) * np.where(promo, 2.0, 1.0)
    df = frame(dates, m, u, rng.poisson(lam), holiday=holiday,
               promotion_rate=np.where(promo, 0.3, 0.0),
               promotion_id=np.where(promo, "P1", None))
    c = multipliers.learn(df)
    for channel, ratio in (("store", 1.5), ("online", 1.2)):
        f = [c.weekday[(channel, g)] for g in range(7)]
        assert np.mean(f) == pytest.approx(1.0)
        weekdays = np.mean(f[:5])
        assert f[5] / weekdays == pytest.approx(ratio, abs=0.02)
        assert f[6] / weekdays == pytest.approx(ratio, abs=0.02)


# ----------------------------------------------------------------- elasticity

def _promotion_world(eps: float = 1.2, endogenous_markdown: bool = False, special: bool = False,
                     shock: float = 0.1, season: float = 0.3,
                     seed: int = 7) -> pd.DataFrame:
    """Two regions × 8 stores × 20 options, 182 days. Four exogenous promotions in
    region A (rates 0.3 / 0.2 / 0.3 / 0.4; 10 days). Demand rises with (1 − rate)^(−eps);
    a common daily shock (log deviation `shock`) and a season (91-day wave, amplitude
    `season`) are the same in both regions.

    endogenous_markdown: options 10–19 are 'weak'; after day 60 their demand fades 5%
    a day and Lumoda's rule marks them down 30% on day 84 (a Monday).
    special: days 40–41 and 100 are holidays (demand ×1.4); days 151–154 are Black
    Friday (Friday–Monday; a 30% promotion in every cell, traffic ×1.5 on the Friday
    only)."""
    rng = np.random.default_rng(seed)
    stores = [f"A{i}" for i in range(8)] + [f"B{i}" for i in range(8)]
    products = [f"OPT{i:02d}-OS" for i in range(20)]
    t, m, u, mi, ui = _grid(182, stores, products)
    base = rng.uniform(4, 8, size=(16, 20))[mi, ui]
    daily_shock = np.exp(rng.normal(0, shock, size=182))[t]
    lam = (base * daily_shock * (1 + season * np.sin(2 * np.pi * t / 91))
           * np.where(t % 7 >= 5, 1.3, 1.0))

    promo_rate = np.zeros(len(t))
    promo_id = np.full(len(t), None, dtype=object)
    for pid, first, rate in (("P1", 30, 0.3), ("P2", 75, 0.2), ("P3", 120, 0.3), ("P4", 160, 0.4)):
        k = (mi < 8) & (t >= first) & (t < first + 10)
        promo_rate[k], promo_id[k] = rate, pid
    holiday = np.zeros(len(t), dtype=bool)
    bf = np.zeros(len(t), dtype=bool)
    if special:
        holiday = np.isin(t, [40, 41, 100])
        bf = np.isin(t, [151, 152, 153, 154])
        promo_rate[bf], promo_id[bf] = 0.3, "BF"
        lam = lam * np.where(holiday, 1.4, 1.0) * np.where(t == 151, 1.5, 1.0)
    md = np.zeros(len(t))
    if endogenous_markdown:
        weak = ui >= 10
        lam = lam * np.where(weak & (t > 60), np.exp(-0.05 * (t - 60)), 1.0)
        md[weak & (t >= 84)] = 0.3
    rate = np.maximum(md, promo_rate)
    lam = lam * (1 - rate) ** (-eps)
    dates = START + pd.to_timedelta(t, unit="D")
    return frame(dates, m, u, rng.poisson(lam), markdown_rate=md, promotion_rate=promo_rate,
                 promotion_id=promo_id, holiday=holiday, black_friday=bf)


def test_elasticity_recovered_from_promotions():
    c = multipliers.learn(_promotion_world(eps=1.2))
    assert c.promotion_elasticity["Tops"] == pytest.approx(1.2, abs=0.1)
    assert c.promotion_elasticity["*"] == pytest.approx(1.2, abs=0.1)


def test_markdown_elasticity_biased_by_endogenous_selection():
    """Markdown goes to the cell whose demand fades: the ε̂ measured either side of the
    markdown step is far below the truth (1.2); the promotion DiD stays right."""
    c = multipliers.learn(_promotion_world(eps=1.2, endogenous_markdown=True))
    promo = c.promotion_elasticity["Tops"]
    md = c.markdown_elasticity["Tops"]
    assert promo == pytest.approx(1.2, abs=0.1)
    assert np.isfinite(md)
    assert md < promo - 0.5


def test_special_day_price_effect_removed():
    """Holiday ×1.4; Black Friday Friday traffic ×1.5, a 30% promotion for four days.
    With the price effect (ε̂ from promotions) removed the BF multiplier comes down to
    the traffic (it would be ~2.3 otherwise), the following days' to 1.
    No common daily shock: a single day's shock cannot be told from that day's special
    effect. A gentle seasonal wave (amplitude 0.1): the neighbour comparison assumes a
    local linear trend."""
    c = multipliers.learn(_promotion_world(eps=1.2, special=True, shock=0.0, season=0.1))
    assert c.special_day["holiday"] == pytest.approx(1.4, abs=0.05)
    assert (START + pd.Timedelta(days=151)).dayofweek == 4
    assert c.special_day["black_friday"] == pytest.approx(1.5, abs=0.1)
    assert c.special_day["black_friday_after"] == pytest.approx(1.0, abs=0.07)
    assert ("markdown_start_week" not in c.special_day
            or c.special_day["markdown_start_week"] == 1.0)


# -------------------------------------------------------------------- life cycle

def test_life_cycle_synthetic():
    """Collection options launch in different weeks; demand follows a known curve by
    age. The index is normalised to the mean of weeks 0–4, within 3%."""
    rng = np.random.default_rng(3)
    curve = np.array([1.0, 1.3, 1.6, 1.5, 1.2, 1.0, 0.8, 0.6, 0.5, 0.4])
    stores = [f"S{i}" for i in range(10)]
    products = [f"OPT{i:02d}-OS" for i in range(20)]
    t, m, u, _, ui = _grid(140, stores, products)
    launch = (ui % 4) * 7                          # day 0, 7, 14, 21
    age = t - launch
    ok = (age >= 0) & (age < 70)
    t, m, u, age = t[ok], m[ok], u[ok], age[ok]
    lam = 5.0 * curve[age // 7] * np.where(t % 7 >= 5, 1.5, 1.0)
    dates = START + pd.to_timedelta(t, unit="D")
    df = frame(dates, m, u, rng.poisson(lam), age_days=age, line="Collection")
    y = multipliers.learn(df).life_cycle
    y = y[(y["line"] == "Collection") & (y["subcategory"] == "Shirt")].set_index("age_week")
    expected = curve / curve[:5].mean()
    np.testing.assert_allclose(y["life_cycle_index"].reindex(range(10)).to_numpy(), expected,
                               rtol=0.03)


# --------------------------------------------------------------- size share

def test_size_share_falls_back_to_chain_when_sparse():
    """The share comes from the sales rate of in-stock days (independent of the number
    of in-stock days); if store × option has fewer than 30 in-stock SKU-days there is
    no store row and the chain row (`*`) is used."""
    rows = []
    # S1: S 3/day for 20 days, M 6/day for 10 days (M sparsely stocked but fast) -> 30 SKU-days
    for g in range(20):
        rows.append((g, "S1", "OPT-S", 3))
    for g in range(10):
        rows.append((g, "S1", "OPT-M", 6))
    # S2: only 10 SKU-days -> sparse
    for g in range(5):
        rows.append((g, "S2", "OPT-S", 1))
        rows.append((g, "S2", "OPT-M", 1))
    g, mm, uu, s = zip(*rows)
    df = frame(START + pd.to_timedelta(np.array(g), unit="D"), np.array(mm), np.array(uu),
               np.array(s))
    ss = multipliers.size_share(df).set_index(["store_id", "product_id"])["share"]
    assert ss[("S1", "OPT-S")] == pytest.approx(1 / 3)
    assert ss[("S1", "OPT-M")] == pytest.approx(2 / 3)
    assert ("S2", "OPT-S") not in ss.index
    # chain: S (60+5)/(20+5), M (60+5)/(10+5)
    rs, rm = 65 / 25, 65 / 15
    assert ss[("*", "OPT-S")] == pytest.approx(rs / (rs + rm))
    assert ss[("*", "OPT-M")] == pytest.approx(rm / (rs + rm))


# ------------------------------------------------------------------ day profile

def test_day_profile_product():
    c = multipliers.Multipliers(
        weekday={("store", 5): 1.4, ("store", 0): 0.9},
        special_day={"holiday": 1.3, "black_friday": 1.8, "black_friday_after": 1.2,
                     "markdown_start_week": 1.1},
        promotion_elasticity={"Tops": 1.5, "*": 1.0},
        life_cycle=pd.DataFrame({"line": ["Collection"] * 3, "subcategory": ["Shirt"] * 3,
                                 "age_week": [0, 1, 2], "life_cycle_index": [1.0, 1.2, 0.7]}),
    )
    dates = pd.to_datetime(["2023-01-07", "2023-01-02", "2023-01-02", "2023-01-02", "2023-01-06"])
    df = frame(dates, "S1", "OPT-S", 1, holiday=[True, False, False, False, True],
               black_friday=[False, True, False, False, True],
               discount_rate=[0.0, 0.3, 0.0, 0.2, 0.0],
               category=["Tops", "Tops", "Tops", "Accessories", "Tops"],
               line=["Collection", "Collection", "Basic", "Collection", "Basic"],
               age_days=[8, 30, -1, 3, -1])
    df.index = [10, 20, 30, 40, 50]
    k = multipliers.day_profile(df, c)
    assert list(k.index) == [10, 20, 30, 40, 50]
    np.testing.assert_allclose(k.to_numpy(), [
        1.4 * 1.3 * 1.2,                       # Saturday, holiday, age week 1
        0.9 * 1.2 * 0.7 ** -1.5 * 0.7,         # BF Monday (after), 30%, age week 4 -> 2
        0.9,                                   # continuity
        0.9 * 0.8 ** -1.0 * 1.0,               # no category estimate -> "*"
        1.8,                                   # BF Friday and holiday: one kind, BF first
    ])


# --------------------------------------------------------------- real data

@pytest.mark.data
def test_real_v4_multipliers_one_quarter(v4_con):
    from retail_analytics import features, stock
    start, end = date(2024, 7, 1), date(2024, 9, 30)
    g = pd.concat([stock.daily_store(v4_con, start, end), stock.daily_online(v4_con, start, end)],
                  ignore_index=True)
    g = features.add(v4_con, g[g["day_state"] == "in_stock"].reset_index(drop=True))
    c = multipliers.learn(g)
    for channel in ("store", "online"):
        f = np.array([c.weekday[(channel, h)] for h in range(7)])
        assert np.isfinite(f).all() and (f > 0).all()
        assert f.mean() == pytest.approx(1.0)
    assert all(np.isfinite(v) and v > 0 for v in c.special_day.values())
    assert 0.5 < c.promotion_elasticity["*"] < 4.0
    assert np.isfinite(c.life_cycle["life_cycle_index"]).all()
    assert (c.life_cycle["life_cycle_index"] > 0).all()
    assert (c.size_share.groupby(["store_id", "option_id"], observed=True)["share"].sum()
            .to_numpy() == pytest.approx(1.0))
