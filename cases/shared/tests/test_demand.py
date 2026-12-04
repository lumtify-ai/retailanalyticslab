"""demand: the Naive and Simple estimators, neighbour rates, ML.

Sales are deterministic (no noise); the expected estimate is worked out by hand. The
multipliers are neutral (`Multipliers()`: all 1) or given explicitly in the test.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from synthetic import combine, frame

from retail_analytics import demand, multipliers

START = pd.Timestamp("2023-01-02")   # Monday


def _series(store: str, product: str, days, sales, day_state="in_stock", **feature) -> pd.DataFrame:
    days = np.asarray(list(days))
    return frame(START + pd.to_timedelta(days, unit="D"), store, product,
                 np.broadcast_to(np.asarray(sales), days.shape), day_state=day_state, **feature)


def _observations(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["day_state"] == "in_stock"].reset_index(drop=True)


def _target(df: pd.DataFrame, store: str, product: str, day: int) -> pd.DataFrame:
    t = START + pd.Timedelta(days=day)
    return df[(df["store_id"] == store) & (df["product_id"] == product) & (df["date"] == t)]


def _both(observations, target, c=None):
    naive = demand.Naive()
    naive.fit(observations)
    simple = demand.Simple(multipliers=c or multipliers.Multipliers())
    simple.fit(observations)
    return naive.predict(target), simple.predict(target)


# ------------------------------------------------------------------ Simple

def test_simple_looks_both_ways():
    """2/day before the stock-out, 6/day after: Simple (±14) sees both sides (4),
    Naive looks back only (2)."""
    df = combine(_series("S1", "OPT-OS", range(30), 2),
                 _series("S1", "OPT-OS", range(30, 33), 0, day_state="out_of_stock"),
                 _series("S1", "OPT-OS", range(33, 60), 6))
    n, b = _both(_observations(df), _target(df, "S1", "OPT-OS", 31))
    assert n.iloc[0] == pytest.approx(2.0)
    assert b.iloc[0] == pytest.approx(4.0)
    assert b.iloc[0] > n.iloc[0]


def test_partial_size_stock_out():
    """S 3, M 5, L 2 units/day; M empty on days 20–34. The option rate is built from
    the in-stock S and L (shares 0.3 + 0.2) as 10/day; M's estimate is 10 × 0.5 = 5."""
    df = combine(_series("S1", "OPT-S", range(60), 3), _series("S1", "OPT-L", range(60), 2),
                 _series("S1", "OPT-M", [*range(20), *range(35, 60)], 5),
                 _series("S1", "OPT-M", range(20, 35), 0, day_state="out_of_stock"))
    n, b = _both(_observations(df), _target(df, "S1", "OPT-M", 27))
    assert b.iloc[0] == pytest.approx(5.0)
    assert n.iloc[0] == pytest.approx(5.0)          # 20 in-stock days of M in the last 28


def test_naive_option_rate_when_few_in_stock_days():
    """M empty on days 5–40; in the 28 days before day 30 M has only 3 in-stock days
    (< 7): Naive falls back to the store × option rate (10/day) × M's share (0.5)."""
    df = combine(_series("S1", "OPT-S", range(60), 3), _series("S1", "OPT-L", range(60), 2),
                 _series("S1", "OPT-M", [*range(5), *range(41, 60)], 5),
                 _series("S1", "OPT-M", range(5, 41), 0, day_state="out_of_stock"))
    n, _ = _both(_observations(df), _target(df, "S1", "OPT-M", 30))
    assert n.iloc[0] == pytest.approx(5.0)


def test_simple_nearest_28_in_stock_days():
    """With no in-stock day in ±14, the nearest 28 in-stock days; if the product never
    came back (one end of the gap open) they lie behind only: days 22–49 (3/day)."""
    df = combine(_series("S1", "OPT-OS", range(22), 1), _series("S1", "OPT-OS", range(22, 50), 3),
                 _series("S1", "OPT-OS", range(50, 120), 0, day_state="out_of_stock"))
    _, b = _both(_observations(df), _target(df, "S1", "OPT-OS", 100))
    assert b.iloc[0] == pytest.approx(3.0)


def test_simple_uses_the_day_profile():
    """Sales = 10 × the weekday multiplier (weekend 1.5, weekdays 0.8). An empty
    Saturday's estimate is 10 × 1.5 = 15; the plain mean would be ~10."""
    wd = {("store", g): (1.5 if g >= 5 else 0.8) for g in range(7)}
    days = np.arange(60)
    df = frame(START + pd.to_timedelta(days, unit="D"), "S1", "OPT-OS",
               np.where(days % 7 >= 5, 15, 8),
               day_state=np.where(days == 33, "out_of_stock", "in_stock"))
    assert (START + pd.Timedelta(days=33)).dayofweek == 5
    _, b = _both(_observations(df), _target(df, "S1", "OPT-OS", 33),
                 multipliers.Multipliers(weekday=wd))
    assert b.iloc[0] == pytest.approx(15.0)


def test_cell_never_in_stock():
    """S2 × X was never in stock (every day empty): the chain fallback. Relative rates
    (sales per option-day ÷ the chain's): S1 (4+2)/2 = 3, S2 2/1 = 2, chain 8/3
    -> r_S1 = 9/8, r_S2 = 3/4. Chain rate 4 / (9/8), S2's estimate × 3/4 = 8/3.
    On the window's first day Naive has no history in the chain either: the last
    resort is finite and > 0."""
    df = combine(_series("S1", "X-OS", range(60), 4), _series("S1", "Y-OS", range(60), 2),
                 _series("S2", "Y-OS", range(60), 2),
                 _series("S2", "X-OS", range(60), 0, day_state="out_of_stock"))
    target = df[(df["store_id"] == "S2") & (df["product_id"] == "X-OS")]
    n, b = _both(_observations(df), target)
    for s in (n, b):
        assert np.isfinite(s.to_numpy()).all() and (s.to_numpy() > 0).all()
    assert b.to_numpy() == pytest.approx(np.full(60, 8 / 3))
    assert n.iloc[30] == pytest.approx(8 / 3)
    assert n.iloc[0] == pytest.approx(2.0)          # S2's SKU-day rate in the subcategory


def test_chain_fallback_by_option_rate():
    """Only two of 10 stores carry X (3/day); ONL carries 20 options (1/day each, the
    largest share of the subcategory's sales) but never stocks X. ONL's estimate for X
    comes from the rate per option-day (≤ 3), not from the share of sales (the share
    gave 7.5): r_S0 = (8/6)/(76/72), r_ONL = 1/(76/72); estimate 3 / r_S0 × r_ONL."""
    day = range(60)
    parts = [_series(f"S{i}", f"Y{j}-OS", day, 1) for i in range(10) for j in range(5)]
    parts += [_series(f"S{i}", "X-OS", day, 3) for i in range(2)]
    parts += [_series("ONL", f"Y{j}-OS", day, 1) for j in range(20)]
    parts += [_series("ONL", "X-OS", day, 0, day_state="out_of_stock")]
    df = combine(*parts)
    target = df[(df["store_id"] == "ONL") & (df["product_id"] == "X-OS")]
    n, b = _both(_observations(df), target)
    chain = 76 / 72
    expected = 3 / ((8 / 6) / chain) * (1 / chain)
    assert b.to_numpy() == pytest.approx(np.full(60, expected))
    assert n.iloc[30] == pytest.approx(expected)
    assert (b.to_numpy() <= 3).all()


def test_naive_looks_at_its_own_older_history():
    """The cell sells 3/day on days 0–29, then is empty. In the 28 days before day 80
    neither the cell nor the option is in stock; Naive does not jump to the chain
    (10/day in S2), it looks at its own last 28 in-stock option-days: 3."""
    df = combine(_series("S1", "X-OS", range(30), 3),
                 _series("S1", "X-OS", range(30, 100), 0, day_state="out_of_stock"),
                 _series("S2", "X-OS", range(100), 10))
    n, _ = _both(_observations(df), _target(df, "S1", "X-OS", 80))
    assert n.iloc[0] == pytest.approx(3.0)


def test_sold_out_day_stays_out_of_the_pool():
    """A `sold_out` (censored) row mixed into the observations changes nothing."""
    df = combine(_series("S1", "OPT-OS", range(30), 2),
                 _series("S1", "OPT-OS", range(30, 33), 0, day_state="out_of_stock"),
                 _series("S1", "OPT-OS", range(33, 60), 6))
    dirty = combine(df, _series("S1", "OPT-OS", [32], 100, day_state="sold_out"))
    target = _target(df, "S1", "OPT-OS", 31)
    clean = _both(_observations(df), target)
    mixed = _both(dirty, target)
    for a, b in zip(clean, mixed):
        pd.testing.assert_series_equal(a, b)


def test_non_finite_day_profile_raises():
    df = _series("S1", "OPT-OS", range(30), 2)
    df["discount_rate"] = df["discount_rate"].astype("float32")
    df.loc[5, "discount_rate"] = np.nan
    with pytest.raises(ValueError, match="day profile"):
        demand.Simple(multipliers=multipliers.Multipliers(promotion_elasticity={"*": 1.0})).fit(df)


def test_size_share_not_in_store_is_rescaled():
    """S1 carries only S and M (shares 1/3, 2/3); it never stocked L, which takes the
    chain share. S1's S, M, L shares sum to 1; S's estimate (λ × share) does not
    change."""
    df = combine(_series("S1", "OPT-S", range(40), 1), _series("S1", "OPT-M", range(40), 2),
                 _series("S2", "OPT-S", range(40), 1), _series("S2", "OPT-M", range(40), 1),
                 _series("S2", "OPT-L", range(40), 2),
                 _series("S1", "OPT-L", range(40), 0, day_state="out_of_stock"),
                 _series("S1", "OPT-S", [40], 0, day_state="out_of_stock"))
    b = demand.Simple(multipliers=multipliers.Multipliers())
    b.fit(_observations(df))
    h = b._pool
    rows = df[(df["store_id"] == "S1") & (df["date"] == START)]
    m, u, o, _, _ = h.k.target(rows)
    assert h.share(m, u, o).sum() == pytest.approx(1.0)
    assert b.predict(_target(df, "S1", "OPT-S", 40)).iloc[0] == pytest.approx(1.0)


def test_predict_reads_observable_columns_only():
    """Adding `lost_sales` (or any other column) to the target frame changes nothing;
    order and index are the input's."""
    df = combine(_series("S1", "OPT-S", range(60), 3), _series("S1", "OPT-L", range(60), 2),
                 _series("S1", "OPT-M", [*range(20), *range(35, 60)], 5),
                 _series("S1", "OPT-M", range(20, 35), 0, day_state="out_of_stock"),
                 _series("S2", "OPT-M", range(60), 0, day_state="out_of_stock"))
    observations = _observations(df)
    target = df[df["day_state"] != "in_stock"].sample(frac=1.0, random_state=0)
    target.index = np.arange(len(target))[::-1] * 3 + 7
    dirty = target.copy()
    dirty["lost_sales"] = np.random.default_rng(0).uniform(0, 100, len(dirty))
    for k in (demand.Naive(), demand.Simple(multipliers=multipliers.Multipliers())):
        k.fit(observations)
        a, b = k.predict(target), k.predict(dirty)
        assert list(a.index) == list(target.index)
        pd.testing.assert_series_equal(a, b)
        assert np.isfinite(a.to_numpy()).all() and (a.to_numpy() >= 0).all()


def test_empty_target():
    df = _series("S1", "OPT-OS", range(10), 2)
    for k in (demand.Naive(), demand.Simple(multipliers=multipliers.Multipliers())):
        k.fit(df)
        s = k.predict(df.iloc[:0])
        assert len(s) == 0 and s.dtype == np.float64


# ------------------------------------------------------------- neighbour rates

def test_neighbour_rates_two_sided_day_excluded():
    """Cell: g units on day g; day 5 empty. In the option a sibling size sells 1 unit a
    day."""
    df = combine(_series("S1", "OPT-S", [*range(5), *range(6, 11)], [*range(5), *range(6, 11)]),
                 _series("S1", "OPT-S", [5], 0, day_state="out_of_stock"),
                 _series("S1", "OPT-M", range(11), 1))
    k = demand.neighbour_rates(df, neighbour_days=2)
    assert list(k.index) == list(df.index)
    s = df["product_id"] == "OPT-S"
    day = (df["date"] - START).dt.days
    row5 = k[s & (day == 5)].iloc[0]          # 3 + 4 + 6 + 7
    assert (row5["neighbour_cell_sales"], row5["neighbour_cell_days"]) == (20, 4)
    assert (row5["neighbour_option_sales"], row5["neighbour_option_days"]) == (20 + 4, 8)
    row3 = k[s & (day == 3)].iloc[0]          # 1 + 2 + 4 (5 empty, 3 excluded)
    assert (row3["neighbour_cell_sales"], row3["neighbour_cell_days"]) == (7, 3)
    assert (row3["neighbour_option_sales"], row3["neighbour_option_days"]) == (7 + 4, 7)
    assert k["neighbour_cell_days"].dtype == np.int32

    # with a separate target the pool is the in-stock days of `daily`
    h = demand.neighbour_rates(df[df["day_state"] == "in_stock"], neighbour_days=2,
                               target=df[s & (day == 5)])
    assert h.iloc[0]["neighbour_cell_sales"] == 20


# --------------------------------------------------------------------- ML

def _ml_series(ndays: int = 280, weekend: float = 20.0, weekday: float = 10.0) -> pd.DataFrame:
    """Two stores × four SKUs, daily sales 10 on weekdays, 20 on Saturday and Sunday."""
    days = np.arange(ndays)
    sales = np.where(((START + pd.to_timedelta(days, unit="D")).dayofweek >= 5), weekend, weekday)
    return combine(*[_series(m, u, days, sales) for m in ("S1", "S2")
                     for u in ("A-S", "A-M", "B-S", "B-M")])


def test_ml_deterministic():
    df = _ml_series()
    target = df[df["date"] >= START + pd.Timedelta(days=250)]
    result = []
    for _ in range(2):
        k = demand.ML(sample=2000)
        k.fit(df)
        result.append(k.predict(target))
    pd.testing.assert_series_equal(result[0], result[1])
    assert list(result[0].index) == list(target.index)


def test_ml_learns_the_weekend():
    """In a series selling 20 on Saturday and 10 on Tuesday, the same cell's Saturday
    estimate is above Tuesday's."""
    df = _ml_series()
    k = demand.ML()
    k.fit(df)
    h = df[(df["store_id"] == "S1") & (df["product_id"] == "A-S")]
    saturday = h[h["weekday"] == 5].iloc[20:25]
    tuesday = h[h["weekday"] == 1].iloc[20:25]
    c, s = k.predict(saturday), k.predict(tuesday)
    assert (c.to_numpy() > s.to_numpy()).all()
    assert c.mean() == pytest.approx(20, rel=0.15)
    assert s.mean() == pytest.approx(10, rel=0.15)


def test_ml_all_zero_sales_zero_estimate():
    """If the training sales sum to 0 (no Poisson fit) there is no model; the estimate
    is 0."""
    df = _ml_series(ndays=200, weekend=0, weekday=0)
    k = demand.ML(sample=1000)
    k.fit(df)
    assert k._model is None
    t = k.predict(df.iloc[:50])
    assert (t.to_numpy() == 0).all() and list(t.index) == list(df.index[:50])


def test_ml_no_negative_estimate():
    """Rows of an unknown store / SKU / city / line and rows with NaN features get finite,
    >= 0 estimates from a trained model too."""
    df = _ml_series()
    k = demand.ML(sample=3000)
    k.fit(df)
    assert k._model is not None
    new = _series("S9", "Z-S", range(30), 0, day_state="out_of_stock", city="New", line="New")
    new.loc[3, "markdown_rate"] = np.nan
    new.loc[4, "discount_rate"] = np.nan
    t = k.predict(combine(df.iloc[:50], new))
    assert len(t) == 80
    assert np.isfinite(t.to_numpy()).all() and (t.to_numpy() >= 0).all()
    assert (t.to_numpy()[50:] > 0).all()           # the model really ran (not the zero branch)


def test_ml_neighbour_feature_does_not_see_its_own_day():
    """A training row does not see its own SKU-day (day 100's 1,000 sales are not in the
    feature), but it sees the sales of a sibling size in stock the same day (500): the
    option window holds 28 + 500 + 28 sales over 28 + 29 days; the cell window excludes
    the target day."""
    df = combine(_series("S1", "A-S", range(200), 1), _series("S1", "A-M", range(200), 1),
                 _series("S2", "A-S", range(200), 1))
    day100 = (df["date"] == START + pd.Timedelta(days=100)) & (df["product_id"] == "A-S")
    df.loc[day100 & (df["store_id"] == "S1"), "gross_sales"] = 1000
    df.loc[(df["date"] == START + pd.Timedelta(days=100)) & (df["product_id"] == "A-M"),
           "gross_sales"] = 500
    k = demand.ML(sample=10 ** 6)
    k.fit(df)
    row = df[day100 & (df["store_id"] == "S1")]
    x = k._matrix(row)
    assert x["neighbour_cell_sales"].iloc[0] == 28 and x["neighbour_cell_days"].iloc[0] == 28
    assert (x["neighbour_option_sales"].iloc[0] == 28 + 500 + 28
            and x["neighbour_option_days"].iloc[0] == 57)
    assert x["option_rate"].iloc[0] == pytest.approx(556 / 57)


def test_ml_sees_the_in_stock_sibling_at_prediction():
    """On an out-of-stock target day the sales that day of an in-stock sibling size (500)
    enter the option feature; the target itself is not in the pool, so nothing is
    subtracted. If the same row is given as `in_stock` (a back-test) its own SKU-day is
    subtracted."""
    df = combine(_series("S1", "A-S", [*range(100), *range(101, 200)], 1),
                 _series("S1", "A-S", [100], 0, day_state="out_of_stock"),
                 _series("S1", "A-M", range(200), 1))
    df.loc[(df["date"] == START + pd.Timedelta(days=100)) & (df["product_id"] == "A-M"),
           "gross_sales"] = 500
    k = demand.ML(sample=10 ** 6)
    k.fit(_observations(df))
    target = df[(df["product_id"] == "A-S") & (df["date"] == START + pd.Timedelta(days=100))]
    x = k._matrix(target)
    assert (x["neighbour_option_sales"].iloc[0] == 28 + 500 + 28
            and x["neighbour_option_days"].iloc[0] == 57)
    assert x["neighbour_cell_sales"].iloc[0] == 28 and x["neighbour_cell_days"].iloc[0] == 28
    # an in-stock row (A-S, day 101) is in the pool: its own SKU-day is subtracted
    # A-S has 28 of 29 days in stock, 27 once it is out; A-M 29 days (28 + 500 sales)
    in_stock = df[(df["product_id"] == "A-S") & (df["date"] == START + pd.Timedelta(days=101))]
    y = k._matrix(in_stock)
    assert y["neighbour_option_days"].iloc[0] == 27 + 29
    assert y["neighbour_option_sales"].iloc[0] == 27 + 28 + 500


def test_ml_learns_2023_2024_only_and_keeps_sold_out_out_of_the_pool():
    """The model trains on 2023–2024 rows only (2025 sales never become model input)
    and a `sold_out` row does not enter the pool."""
    df = combine(_series("S1", "A-S", range(30), 2),
                 _series("S1", "A-S", [40], 99, day_state="sold_out"))
    k = demand.ML()
    k.fit(df)
    assert k._model.n_features_in_ == len(k._columns)
    assert k._training_rows == 30
    later = df.iloc[:5].copy()
    later["date"] = pd.Timestamp("2025-03-01") + pd.to_timedelta(np.arange(5), unit="D")
    k2 = demand.ML()
    k2.fit(combine(df, later))
    assert k2._training_rows == 30
    with pytest.raises(ValueError, match="2023"):
        demand.ML().fit(later)


# --------------------------------------------------------------- real data

@pytest.mark.data
def test_real_v4_naive_simple_one_month(v4_con):
    from retail_analytics import features, stock
    start, end = date(2024, 8, 15), date(2024, 10, 15)
    g = pd.concat([stock.daily_store(v4_con, start, end), stock.daily_online(v4_con, start, end)],
                  ignore_index=True)
    g = features.add(v4_con, g)
    observations = g[g["day_state"] == "in_stock"].reset_index(drop=True)
    september = (g["date"] >= "2024-09-01") & (g["date"] <= "2024-09-30")
    target = g[september & (g["day_state"] != "in_stock")]
    c = multipliers.learn(observations)
    for k in (demand.Naive(), demand.Simple(multipliers=c), demand.ML(sample=300_000)):
        k.fit(observations)
        t = k.predict(target)
        assert t.index.equals(target.index)
        assert np.isfinite(t.to_numpy()).all() and (t.to_numpy() >= 0).all()
        # the mean estimate of a stock-out day is of the same order as an in-stock day's
        assert 0.1 < t.mean() / observations["gross_sales"].mean() < 10
