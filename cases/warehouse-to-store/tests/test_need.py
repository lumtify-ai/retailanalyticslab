"""`warehouse_to_store.need`: the rule forecast, safety stock, special-day factors, the size
share and the split to sizes (v4: a `[day, C]` matrix + `source.CellMap`).

Toy world (`_world`): two physical stores (S0, S1) and ONL. Four options: o0 Tops with 5
sizes, o1 Bottoms with 5 sizes, o2 Accessories one size (STD), o3 Tops with 5 sizes (the
same size set as o0). In S1 o0's 5th size is outside the assortment (it has no cell). Cells
in store, SKU order; the real (small-scale) v4 world is used in a few tests too.
"""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from warehouse_to_store import need, source
from warehouse_to_store.need import SafetyStock

CURVE = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
OPTION_SIZES = [5, 5, 1, 5]                       # o0..o3
CATEGORY = ["Tops", "Bottoms", "Accessories", "Tops"]
SIZE_SET = ["Women's Alpha", "Women's Numeric", "One Size", "Women's Alpha"]

START = pd.Timestamp("2025-01-06")                 # Monday = row 0
N = 400


def _world():
    sku_option = np.repeat(np.arange(4), OPTION_SIZES)
    sku_size = np.concatenate([np.arange(1, b + 1) for b in OPTION_SIZES])
    sku_share = np.concatenate([CURVE if b == 5 else np.ones(1) for b in OPTION_SIZES])
    cs, ck = [], []
    for m in (0, 1, 2):                            # 2 = ONL
        for s in range(len(sku_option)):
            if m == 1 and s == 4:                  # o0's 5th size is not in S1
                continue
            cs.append(m)
            ck.append(s)
    cs, ck = np.array(cs), np.array(ck)
    return SimpleNamespace(
        cell_store=cs, cell_sku=ck, cell_option=sku_option[ck], cell_online=cs == 2,
        sku_option=sku_option, sku_size_share=sku_share,
        options=pd.DataFrame({"line": ["Collection"] * 4, "category": CATEGORY, "size_set": SIZE_SET}),
        products=pd.DataFrame({"size_order": sku_size}),
    )


@pytest.fixture(scope="module")
def d():
    w = _world()
    return w, source.build_cell_map(w)


def calendar(holidays=(), n=N, start=START, bf=()):
    """`bf` days are `is_holiday` too (the v4 calendar: the BF Friday counts as a holiday)."""
    t = pd.DataFrame({"date": pd.date_range(start, periods=n, freq="D")})
    days = t["date"].dt.strftime("%Y-%m-%d")
    t["is_holiday"] = days.isin(list(holidays) + list(bf)).to_numpy()
    t["is_black_friday"] = days.isin(list(bf)).to_numpy()
    return t


def day(t, date):
    return int(np.flatnonzero(t["date"] == pd.Timestamp(date))[0])


def pair(h, store, option):
    return int(np.flatnonzero((h.pair_store == store) & (h.pair_option == option))[0])


def cells(h, store, option):
    return np.flatnonzero((h.cell_store == store) & (h.cell_option == option))


def zero(h):
    return np.zeros((N, len(h.pair)), dtype=np.int32)


# ------------------------------------------------------------ week factor


def test_week_factor_as_a_ratio():
    t = calendar(["2025-10-29"])                   # a Wednesday holiday
    k = day(t, "2025-10-27")                       # Monday
    assert need.week_factor(t, k, 1.35) == pytest.approx((6 + 1.35) / 7)


def test_week_factor_falls_when_last_week_had_a_holiday():
    t = calendar(["2025-10-29"])
    k = day(t, "2025-11-03")                       # the observed week (27 Oct–2 Nov) holds 29 October
    assert need.week_factor(t, k, 1.35) == pytest.approx(7 / (6 + 1.35))


def test_week_factor_decision_day_itself_not_in_the_observed_week():
    t = calendar(["2025-10-27"])                   # the holiday is the decision day itself
    k = day(t, "2025-10-27")
    assert need.week_factor(t, k, 1.35) == 1.0     # neither denominator nor numerator


def test_week_factor_black_friday_separate_factor():
    t = calendar(["2025-11-26"], bf=["2025-11-28"])  # Wednesday holiday, Friday BF
    k = day(t, "2025-11-24")
    assert need.week_factor(t, k, 0.6, 3.5) == pytest.approx((5 + 0.6 + 3.5) / 7)
    assert need.week_factor(t, k, 0.6) == pytest.approx((6 + 0.6) / 7)   # no BF factor: 1


def test_week_factor_fails_when_calendar_too_short():
    t = calendar(n=100)
    with pytest.raises(ValueError, match="calendar"):
        need.week_factor(t, 95, 1.0)


# ----------------------------------------------------------- weekly blocks


def test_weekly_sums_blocks_correctly(d):
    _, h = d
    sales = zero(h)
    k = day(calendar(), "2025-09-08")
    sales[k - 7 : k, cells(h, 0, 0)] = 1          # [k−7, k−1]: 5 sizes × 7 days
    out = need.weekly(sales, h, k, weeks=2)
    assert out.shape == (2, len(h.pair_store))
    assert out[1, pair(h, 0, 0)] == 35
    assert out[0, pair(h, 0, 0)] == 0
    assert out[1, pair(h, 1, 0)] == 0              # another pair


def test_weekly_decision_day_and_after_not_counted(d):
    _, h = d
    sales = zero(h)
    sales[100:, :] = 7
    assert (need.weekly(sales, h, 100, weeks=3) == 0).all()


def test_weekly_zero_before_the_start_of_the_data(d):
    _, h = d
    sales = zero(h)
    sales[360:, :] = 100                           # fake large sales at the end of the year
    out = need.weekly(sales, h, 12, weeks=3)
    assert (out[0] == 0).all()                     # the oldest block reaches before the start; nothing leaks from the end


# ------------------------------------------------------------ special-day factor


def _with_holiday(h_day=200):
    t = calendar()
    t["is_holiday"] = False
    t.loc[h_day, "is_holiday"] = True
    return t


def test_special_day_factor_computes_the_ratio(d):
    _, h = d
    t = _with_holiday()
    sales = zero(h)
    wd = t["date"].dt.weekday.to_numpy()
    candidates = np.flatnonzero((wd == wd[200]) & (np.abs(np.arange(N) - 200) <= 14) & ~t["is_holiday"].to_numpy())
    c = cells(h, 0, 0)[0]                          # one cell, Tops
    sales[candidates, c] = 10
    sales[200, c] = 40
    k = need.special_day_factors(sales, h, t, end_day=300)
    assert k["Tops"] == pytest.approx(4.0)
    assert set(k) == {"Tops"}                      # categories without sales (denominator 0) are absent


def test_special_day_factor_black_friday_does_not_mix_into_holiday(d):
    _, h = d
    t = calendar(bf=[])
    t.loc[[200, 270], "is_holiday"] = True         # 200 a public holiday, 270 BF
    t.loc[270, "is_black_friday"] = True
    wd = t["date"].dt.weekday.to_numpy()
    special = t["is_holiday"].to_numpy()
    c = cells(h, 0, 0)[0]
    sales = zero(h)
    for event, ratio in ((200, 0.6), (270, 3.5)):
        candidates = [g for g in range(event - 14, event + 15) if wd[g] == wd[event] and not special[g]]
        sales[candidates, c], sales[event, c] = 10, 10 * ratio
    k = need.special_day_factors(sales, h, t, 330)
    assert k["Tops"] == pytest.approx(0.6) and k["Tops" + need.BF_SUFFIX] == pytest.approx(3.5)
    assert all(type(a) is str for a in k)


def test_special_day_factor_physical_only(d):
    _, h = d
    t = _with_holiday()
    sales = zero(h)
    wd = t["date"].dt.weekday.to_numpy()
    candidates = np.flatnonzero((wd == wd[200]) & (np.abs(np.arange(N) - 200) <= 14) & ~t["is_holiday"].to_numpy())
    c, onl = cells(h, 0, 0)[0], cells(h, 2, 0)[0]
    sales[candidates, c], sales[200, c] = 10, 40
    sales[candidates, onl], sales[200, onl] = 10, 1000   # online booms on the holiday; it does not enter the factor
    assert need.special_day_factors(sales, h, t, 300)["Tops"] == pytest.approx(4.0)


def test_special_day_factor_ignores_a_future_holiday(d):
    _, h = d
    sales = zero(h)
    sales[200, cells(h, 0, 0)[0]] = 999
    assert need.special_day_factors(sales, h, _with_holiday(), end_day=200) == {}


def test_special_day_factor_window_does_not_pass_end_day(d):
    _, h = d
    t = _with_holiday()
    sales = zero(h)
    end = 205                                       # h's +14 window (up to 214) passes end_day
    wd = t["date"].dt.weekday.to_numpy()
    every = np.arange(186, 215)
    candidates = every[(wd[every] == wd[200]) & ~t["is_holiday"].to_numpy()[every]]
    past, future = candidates[candidates < end], candidates[candidates >= end]
    assert past.size > 0 and future.size > 0
    c = cells(h, 0, 0)[0]
    sales[past, c], sales[future, c], sales[200, c] = 10, 1000, 40
    assert need.special_day_factors(sales, h, t, end)["Tops"] == pytest.approx(4.0)


def test_special_day_factor_no_category_when_window_empty(d):
    _, h = d
    t = _with_holiday(5)
    sales = zero(h)
    sales[5, cells(h, 0, 0)[0]] = 999
    assert need.special_day_factors(sales, h, t, end_day=6) == {}


def test_special_day_factor_fails_when_end_day_passes_the_data(d):
    _, h = d
    with pytest.raises(ValueError, match="end_day"):
        need.special_day_factors(zero(h), h, calendar(), end_day=N + 1)


def test_special_day_factor_keys_in_canonical_category_order(d):
    """The factors' keys come in the Turkish edition's category order (Aksesuar, Alt Giyim,
    …, Üst Giyim: Accessories, Bottoms, …, Tops), not in English text order."""
    _, h = d
    t = _with_holiday()
    sales = zero(h)
    wd = t["date"].dt.weekday.to_numpy()
    candidates = np.flatnonzero((wd == wd[200]) & (np.abs(np.arange(N) - 200) <= 14) & ~t["is_holiday"].to_numpy())
    for o in (0, 1, 2):
        c = cells(h, 0, o)[0]
        sales[candidates, c], sales[200, c] = 10, 20
    assert list(need.special_day_factors(sales, h, t, 300)) == ["Accessories", "Bottoms", "Tops"]


# ----------------------------------------------------------- safety stock


def test_fixed_family_returns_the_value(d):
    _, h = d
    ss = need.safety_stock(zero(h), h, 250, SafetyStock("fixed", 3.0))
    assert (ss == 3.0).all() and ss.shape == (len(h.pair_store),)


def test_ros_family_last_28_days_mean_times_days(d):
    _, h = d
    sales = zero(h)
    k = 250
    sales[k - 28 : k, cells(h, 0, 0)] = 1         # 28 days × 5 sizes × 1
    ss = need.safety_stock(sales, h, k, SafetyStock("ros", 4.0))
    assert ss[pair(h, 0, 0)] == pytest.approx(20.0)  # (140/28) × 4
    assert ss[pair(h, 1, 0)] == 0


def test_ros_family_divided_by_in_stock_days(d):
    _, h = d
    k = 250
    sales = zero(h)
    sales[k - 1, cells(h, 0, 0)[2]] = 14
    in_stock = np.zeros(sales.shape, bool)
    in_stock[k - 7 : k] = True                     # 7 of the 28 days in stock
    setting = SafetyStock("ros", 2)
    i = pair(h, 0, 0)
    assert need.safety_stock(sales, h, k, setting)[i] == pytest.approx(14 / 28 * 2)
    assert need.safety_stock(sales, h, k, setting, in_stock)[i] == pytest.approx(14 / 7 * 2)


def test_statistical_family_zero_on_zero_history(d):
    _, h = d
    ss = need.safety_stock(zero(h), h, 243, SafetyStock("statistical"))
    assert (ss == 0).all() and not np.isnan(ss).any()


def test_statistical_family_std_of_weekly_totals(d):
    _, h = d
    sales = zero(h)
    k = 250
    weeks = [3, 5, 4, 8, 2, 6, 7, 1]               # oldest to newest, in one cell
    c = cells(h, 1, 1)[0]
    for i, v in enumerate(weeks):
        sales[k - 7 * (8 - i), c] = v
    ss = need.safety_stock(sales, h, k, SafetyStock("statistical"))
    assert ss[pair(h, 1, 1)] == pytest.approx(1.65 * np.std(weeks, ddof=1))


def test_unknown_family_fails(d):
    _, h = d
    with pytest.raises(ValueError, match="Unknown"):
        need.safety_stock(zero(h), h, 250, SafetyStock("x"))   # type: ignore[arg-type]


# ------------------------------------------------------------- rule forecast


def test_rule_forecast_last_week_times_factor(d):
    _, h = d
    t = calendar(["2025-10-29"])
    k = day(t, "2025-10-27")
    sales = zero(h)
    sales[k - 7 : k, cells(h, 0, 0)] = 2          # 5 sizes × 7 days × 2 = 70
    o = need.rule_forecast(sales, h, k, {"Tops": 1.2}, calendar=t)
    assert o[pair(h, 0, 0)] == pytest.approx(70 * need.week_factor(t, k, 1.2))
    assert o[pair(h, 1, 0)] == 0


def test_rule_forecast_black_friday_factor(d):
    _, h = d
    t = calendar(bf=["2025-11-28"])
    k = day(t, "2025-11-24")
    sales = zero(h)
    sales[k - 7 : k, cells(h, 0, 0)] = 2
    o = need.rule_forecast(sales, h, k, {"Tops|black_friday": 3.0}, calendar=t)
    assert o[pair(h, 0, 0)] == pytest.approx(70 * (6 + 3.0) / 7)


def test_rule_forecast_category_factor_applied_otherwise_one(d):
    _, h = d
    t = calendar(["2025-10-29"])
    k = day(t, "2025-10-27")
    sales = zero(h)
    for opt in (0, 1):                             # Tops and Bottoms, the same sales
        sales[k - 7 : k, cells(h, 0, opt)] = 2
    o = need.rule_forecast(sales, h, k, {"Tops": 1.2}, calendar=t)
    assert o[pair(h, 0, 0)] == pytest.approx(70 * (6 + 1.2) / 7)
    assert o[pair(h, 0, 1)] == pytest.approx(70.0)   # no factor: 1 (the week factor is 1 too)


def test_pair_week_factor_is_the_rule_forecast_multiplier(d):
    """The pair's week factor comes from its category; the rule forecast = last 7 days ×
    this multiplier (also used to carry the raw 7 days of the decision-time Simple to the
    same week)."""
    _, h = d
    t = calendar(["2025-10-29"], bf=["2025-11-28"])
    k = day(t, "2025-10-27")
    factors = {"Tops": 1.2, "Bottoms|black_friday": 3.0}
    c = need.pair_week_factor(h, t, k, factors)
    assert c.shape == (len(h.pair_store),)
    assert c[pair(h, 0, 0)] == pytest.approx(need.week_factor(t, k, 1.2))
    assert c[pair(h, 1, 3)] == pytest.approx(need.week_factor(t, k, 1.2))   # the same category
    assert c[pair(h, 0, 1)] == pytest.approx(1.0)                           # BF is not this week
    sales = zero(h)
    sales[k - 7 : k] = 1
    assert np.allclose(need.rule_forecast(sales, h, k, factors, calendar=t),
                       need.weekly(sales, h, k, 1)[0] * c)


def test_rule_forecast_decision_day_not_included(d):
    _, h = d
    sales = zero(h)
    sales[250, :] = 5                              # the decision day only
    assert (need.rule_forecast(sales, h, 250, {}, calendar=calendar()) == 0).all()


def test_censoring_correction_with_in_stock_days(d):
    _, h = d
    k = 250
    sales = zero(h)
    c = cells(h, 0, 0)[2]
    sales[[k - 3, k - 2, k - 1], c] = 2            # 6 units on 3 in-stock days
    in_stock = np.zeros(sales.shape, bool)
    in_stock[k - 3 : k] = True
    o = need.rule_forecast(sales, h, k, {}, in_stock, calendar=calendar())
    plain = need.rule_forecast(sales, h, k, {}, calendar=calendar())
    assert plain[pair(h, 0, 0)] == pytest.approx(6.0)  # calendar week
    assert o[pair(h, 0, 0)] == pytest.approx(14.0)   # 2 a day × 7
    assert o[pair(h, 0, 3)] == 0                     # a pair without sales is still 0


def test_in_stock_days_of_a_pair_are_days_with_at_least_one_size_in_stock(d):
    _, h = d
    k = 250
    in_stock = np.zeros((N, len(h.pair)), bool)
    c = cells(h, 0, 0)
    in_stock[k - 1, c[0]] = True                   # only the 1st size
    in_stock[k - 2, c[3]] = True                   # only the 4th size
    in_stock[k - 2, c[4]] = True                   # a second size on the same day: one day
    in_stock[k, c[1]] = True                       # the decision day: not counted
    g = need.in_stock_days(in_stock, zero(h), h, k, 7)
    assert g[pair(h, 0, 0)] == 2 and g[pair(h, 1, 0)] == 0


def test_a_sales_day_counts_as_in_stock_when_the_matrix_misses_it(d):
    _, h = d
    k = 250
    sales = zero(h)
    sales[k - 2, cells(h, 0, 0)[1]] = 4            # sales, but the matrix says "out of stock"
    in_stock = np.zeros(sales.shape, bool)
    o = need.rule_forecast(sales, h, k, {}, in_stock, calendar=calendar())
    assert o[pair(h, 0, 0)] == pytest.approx(4 / 1 * 7)


def test_zero_when_no_in_stock_day(d):
    _, h = d
    k = 250
    in_stock = np.zeros((N, len(h.pair)), bool)
    for f in (lambda: need.rule_forecast(zero(h), h, k, {}, in_stock, calendar=calendar()),
              lambda: need.safety_stock(zero(h), h, k, SafetyStock("ros", 2), in_stock)):
        with np.errstate(all="raise"):             # even a division-by-zero warning fails
            o = f()
        assert (o == 0).all() and not np.isnan(o).any()


# ------------------------------------------------------------- size shares


def test_store_size_shares_option_and_category_pooled(d):
    _, h = d
    sales = zero(h)
    sales[100, cells(h, 0, 0)[0]] = 10             # S0, o0, size 1
    sales[100, cells(h, 0, 3)[2]] = 30             # S0, o3 (the same category and set), size 3
    p = need.store_size_shares(sales, h, end_day=200)
    assert p.shape == (len(h.pair),)
    for opt in (0, 3):                             # both options take the same pool share
        assert p[cells(h, 0, opt)].tolist() == pytest.approx([0.25, 0, 0.75, 0, 0])
    # a store without sales falls back to the chain curve
    assert p[cells(h, 1, 0)] == pytest.approx(CURVE[:4] / CURVE[:4].sum())


def test_store_size_shares_sum_to_one_per_pair_variable_sizes(d):
    _, h = d
    rng = np.random.default_rng(1)
    sales = rng.poisson(0.3, (N, len(h.pair))).astype(np.int32)
    p = need.store_size_shares(sales, h, end_day=300)
    total = np.bincount(h.pair, weights=p)
    assert np.allclose(total, 1.0)
    assert p[cells(h, 0, 2)].tolist() == [1.0]     # a one-size (STD) option


def test_store_size_shares_category_separate_pool(d):
    _, h = d
    sales = zero(h)
    sales[100, cells(h, 0, 0)[0]] = 10             # Tops
    sales[100, cells(h, 0, 1)[4]] = 10             # Bottoms (another size set)
    p = need.store_size_shares(sales, h, end_day=200)
    assert p[cells(h, 0, 0)].tolist() == pytest.approx([1, 0, 0, 0, 0])
    assert p[cells(h, 0, 1)].tolist() == pytest.approx([0, 0, 0, 0, 1])


def test_store_size_shares_chain_share_without_sales(d):
    _, h = d
    p = need.store_size_shares(zero(h), h, end_day=200)
    assert p[cells(h, 0, 0)] == pytest.approx(CURVE)


def test_store_size_shares_chain_share_when_no_size_of_the_pair_sold(d):
    """The group sold but none of the pair's sizes did (o0's 5th size is outside S1's
    assortment; the group sold only o3's 5th size): the pool share would be 0 throughout
    o0@S1 and a pair with a target would never receive anything. It falls back to the
    chain curve; o3@S1 stays in the pool."""
    _, h = d
    sales = zero(h)
    sales[100, cells(h, 1, 3)[4]] = 10             # S1, o3, size 5 (not in o0@S1)
    p = need.store_size_shares(sales, h, end_day=200)
    assert p[cells(h, 1, 0)] == pytest.approx(CURVE[:4] / CURVE[:4].sum())
    assert p[cells(h, 1, 3)].tolist() == pytest.approx([0, 0, 0, 0, 1])
    assert np.allclose(np.bincount(h.pair, weights=p), 1.0)


def test_store_size_shares_equal_when_chain_share_is_zero_too(d):
    w, _ = d
    w0 = SimpleNamespace(**{**vars(w), "sku_size_share": np.where(np.asarray(w.sku_option) == 0, 0.0,
                                                                  w.sku_size_share)})
    h0 = source.build_cell_map(w0)
    sales = zero(h0)
    sales[100, cells(h0, 1, 3)[4]] = 10
    p = need.store_size_shares(sales, h0, end_day=200)
    assert p[cells(h0, 1, 0)] == pytest.approx([0.25] * 4)
    assert np.allclose(np.bincount(h0.pair, weights=p), 1.0)


# ------------------------------------------------------------- split to sizes


def _split(h, target, shares, stock=None, in_transit=None):
    z = np.zeros(len(h.pair), dtype=np.int64)
    return need.split_to_sizes(target, shares, z if stock is None else stock,
                               z if in_transit is None else in_transit, h)


def _shares(h):
    return need.store_size_shares(zero(h), h, 200)      # the chain curve (no sales)


def test_split_to_sizes_by_share(d):
    _, h = d
    target = np.zeros(len(h.pair_store))
    target[pair(h, 0, 0)] = 10
    n = _split(h, target, _shares(h))
    assert n[cells(h, 0, 0)].tolist() == [1, 2, 4, 2, 1]
    assert n.sum() == 10 and n.dtype == np.int64


def test_split_to_sizes_takes_stock_off_never_negative(d):
    _, h = d
    target = np.zeros(len(h.pair_store))
    target[pair(h, 0, 0)] = 10
    stock = np.zeros(len(h.pair), dtype=np.int64)
    stock[cells(h, 0, 0)] = [0, 5, 0, 0, 0]
    assert _split(h, target, _shares(h), stock)[cells(h, 0, 0)].tolist() == [1, 0, 4, 2, 1]


def test_in_transit_counts(d):
    _, h = d
    target = np.zeros(len(h.pair_store))
    target[pair(h, 0, 0)] = 10
    stock = np.zeros(len(h.pair), dtype=np.int64)
    in_transit = np.zeros(len(h.pair), dtype=np.int64)
    stock[cells(h, 0, 0)[2]] = 1
    in_transit[cells(h, 0, 0)[2]] = 2              # 3 of the size's 4 on the shelf + in transit
    in_transit[cells(h, 0, 0)[0]] = 5              # more in transit than needed: down to 0
    n = _split(h, target, _shares(h), stock, in_transit)[cells(h, 0, 0)]
    assert n.tolist() == [0, 2, 1, 2, 1]


def test_split_to_sizes_one_size_and_outside_assortment(d):
    _, h = d
    target = np.zeros(len(h.pair_store))
    target[pair(h, 0, 2)] = 3                      # STD, one cell
    target[pair(h, 1, 0)] = 10                     # 4 sizes in S1 (the 5th outside the assortment)
    n = _split(h, target, _shares(h))
    assert n[cells(h, 0, 2)].tolist() == [3]
    # a size outside the assortment carries no share: 10 × [1,2,4,2]/9 = [1.11, 2.22, 4.44, 2.22] rounded
    assert n[cells(h, 1, 0)].tolist() == [1, 2, 4, 2]


def test_split_to_sizes_zero_target_zero(d):
    _, h = d
    stock = np.full(len(h.pair), 3, dtype=np.int64)
    assert (_split(h, np.zeros(len(h.pair_store)), _shares(h), stock) == 0).all()


# --------------------------------------------------- not seeing the future (leak)


def _broken(a, start, value):
    b = a.copy()
    b[start:] = value
    return b


def test_forecast_does_not_see_the_future(d):
    """Break the sales / in-stock rows of `decision_day` and after → no decision output
    changes."""
    _, h = d
    rng = np.random.default_rng(7)
    t = calendar(["2025-10-29", "2025-11-11"])
    k = day(t, "2025-10-27")
    sales = rng.poisson(0.4, (N, len(h.pair))).astype(np.int32)
    in_stock = rng.random((N, len(h.pair))) < 0.7
    s2, st2 = _broken(sales, k, 9999), _broken(in_stock, k, True)
    factors = {"Tops": 1.3, "Bottoms": 0.8}
    for kw in ({}, {"in_stock": True}):
        a = need.rule_forecast(sales, h, k, factors, in_stock if kw else None, calendar=t)
        b = need.rule_forecast(s2, h, k, factors, st2 if kw else None, calendar=t)
        assert np.array_equal(a, b)
        for setting in (SafetyStock("ros", 3), SafetyStock("statistical"), SafetyStock("fixed", 2)):
            assert np.array_equal(
                need.safety_stock(sales, h, k, setting, in_stock if kw else None),
                need.safety_stock(s2, h, k, setting, st2 if kw else None))
    assert np.array_equal(need.weekly(sales, h, k, 8), need.weekly(s2, h, k, 8))
    assert np.array_equal(need.in_stock_days(in_stock, sales, h, k, 28), need.in_stock_days(st2, s2, h, k, 28))
    # the full-history functions are limited by `end_day`
    assert need.special_day_factors(sales, h, t, k) == need.special_day_factors(s2, h, t, k)
    assert np.array_equal(need.store_size_shares(sales, h, k), need.store_size_shares(s2, h, k))


# -------------------------------------------------- the real (small) v4 world


@pytest.fixture(scope="module")
def small():
    from warehouse_to_store import engine

    w = engine.world("small")
    return w, source.build_cell_map(w)


def test_real_world_pair_totals_and_shares(small):
    w, h = small
    C, P = len(h.pair), len(h.pair_store)
    rng = np.random.default_rng(3)
    sales = rng.poisson(0.2, (60, C)).astype(np.int16)
    k = 50
    # pair totals: one for one with pandas
    expected = pd.Series(sales[k - 7 : k].sum(axis=0, dtype=np.int64)).groupby(h.pair).sum().to_numpy()
    factors = {cat: 1.0 for cat in np.unique(h.option_category)}
    t = w.calendar
    o = need.rule_forecast(sales, h, k, factors, calendar=t)
    assert o.shape == (P,)
    assert np.allclose(o / np.array([need.week_factor(t, k, 1.0)] * P), expected)
    # shares: total 1 in every pair; a one-size option (STD) has share 1
    p = need.store_size_shares(sales, h, k)
    assert np.allclose(np.bincount(h.pair, weights=p, minlength=P), 1.0)
    single = np.bincount(h.pair, minlength=P) == 1
    assert single.any() and np.allclose(p[np.isin(h.pair, np.flatnonzero(single))], 1.0)
    # split to sizes: the total ≈ the target, stock + in transit taken off
    target = np.full(P, 12.0)
    z = np.zeros(C, dtype=np.int64)
    n = need.split_to_sizes(target, p, z, z, h)
    assert n.shape == (C,) and (n >= 0).all()
    assert abs(np.bincount(h.pair, weights=n, minlength=P) - 12).max() <= 3     # rounding per size
    assert (need.split_to_sizes(target, p, n, z, h) == 0).all()
    assert (need.split_to_sizes(target, p, z, n, h) == 0).all()


def test_real_calendar_special_day_factors(small):
    w, h = small
    sales = np.random.default_rng(5).poisson(0.3, (400, len(h.pair))).astype(np.int16)
    k = need.special_day_factors(sales, h, w.calendar, 380)
    assert k and all(v > 0 and np.isfinite(v) for v in k.values())
    assert {a.removesuffix(need.BF_SUFFIX) for a in k} <= set(np.unique(h.option_category))
    assert any(a.endswith(need.BF_SUFFIX) for a in k) and any(not a.endswith(need.BF_SUFFIX) for a in k)


# ------------------------------------------------------------------- scope


def test_need_does_not_import_hidden_truth():
    """The complement of the leak lock: the module does not import the engine, the v4
    generator or the referee."""
    import ast
    from pathlib import Path

    tree = ast.parse(Path(need.__file__).read_text(encoding="utf-8"))
    imported = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            imported += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            imported.append(("." * n.level) + (n.module or ""))
    assert not [i for i in imported if "perakende_veri" in i or "engine" in i or "referee" in i
                or "retail_lab_data" in i], imported


def test_safety_stock_frozen_dataclass():
    setting = SafetyStock("ros", 2.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setting.value = 3.0   # type: ignore[misc]
