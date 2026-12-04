"""Simple at a decision date (`Simple(decision_date=t)`) and the multipliers of closed seasons.

Given a decision date `t` (the decision Monday), no row on or after `t` (sales, day
state, whether the row exists) may change the estimate of the cell-days before `t`:
the pool, the neighbour windows, the size share, the relative rate, the chain and the
last resort, the multipliers. `decision_date=None` is today's Simple.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import fill, toy_connect, toy_tables
from synthetic import combine, frame

from retail_analytics import demand, features, multipliers, prepare

START = pd.Timestamp("2023-01-02")   # Monday
T = START + pd.Timedelta(days=42)    # decision Monday (2023-02-13)
LAST = 84                            # number of days (6 weeks after t)
WD = {(k, g): (1.4 if g >= 5 else 0.84) * (1.1 if k == "online" else 1.0)
      for k in ("store", "online") for g in range(7)}


def _c() -> multipliers.Multipliers:
    return multipliers.Multipliers(weekday=WD, promotion_elasticity={"*": 1.0})


def _world(seed: int = 7) -> pd.DataFrame:
    """Four stores (one online) × the SKUs of four options, 84 days; random day states.

    Special cases (each fallback of the estimate is tested on both sides of t):
        S3 × X   never in stock before t, in stock after (chain fallback)
        V        in stock nowhere before t, in S2 after (last resort)
        S2 × Y-S empty t − 5 .. t + 9: the ±14 window crosses t
        S1 × W   in stock on days 0–10 only, again after t (nearest 28)
    """
    rng = np.random.default_rng(seed)
    day = np.arange(LAST)
    tg = (T - START).days
    parts = []
    cells = [(m, u) for m in ("S1", "S2", "S3", "ONL")
             for u in ("X-S", "X-M", "X-L", "Y-S", "Y-M", "W-OS")]
    cells += [("S1", "V-OS"), ("S2", "V-OS")]
    for m, u in cells:
        state = rng.choice(np.array(["in_stock", "out_of_stock", "sold_out"], dtype=object),
                           size=LAST, p=[0.8, 0.1, 0.1])
        if (m, u[0]) == ("S3", "X"):
            state = np.where(day < tg, "out_of_stock", "in_stock").astype(object)
        if u == "V-OS":
            state = np.where((day >= tg) & (m == "S2"), "in_stock", "out_of_stock").astype(object)
        if (m, u) == ("S2", "Y-S"):
            state[(day >= tg - 5) & (day < tg + 10)] = "out_of_stock"
        if (m, u) == ("S1", "W-OS"):
            state = np.where((day <= 10) | (day >= tg + 3), "in_stock",
                             "out_of_stock").astype(object)
        lam = (2.0 + 3.0 * (u[0] == "X") + (m == "ONL") * 4.0) * np.where(day % 7 >= 5, 1.4, 0.84)
        lam = lam * np.where(day >= tg, 1.8, 1.0)          # demand rises after t
        sales = np.where(state == "out_of_stock", 0, rng.poisson(lam))
        parts.append(frame(START + pd.to_timedelta(day, unit="D"), m, u, sales, day_state=state))
    return combine(*parts)


def _spoilt(df: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """Spoils every row on and after t in every way; rows before t stay the same (with
    their indexes). Sales and states change, some rows drop, rows of a new store and new
    options arrive after t (the category universe changes too)."""
    rng = np.random.default_rng(seed)
    b = df.copy()
    for k in ("store_id", "product_id", "option_id", "day_state"):
        b[k] = b[k].astype(object)
    after = (b["date"] >= T).to_numpy()
    n = int(after.sum())
    new_sales = (b.loc[after, "gross_sales"].to_numpy() * 3 + rng.integers(0, 9, n)).astype("int32")
    b.loc[after, "gross_sales"] = new_sales
    b.loc[after, "net_sales"] = new_sales
    b.loc[after, "stock_before_sales"] = new_sales + 2
    b.loc[after, "day_state"] = rng.choice(
        np.array(["in_stock", "out_of_stock", "sold_out"], dtype=object), n, p=[0.5, 0.3, 0.2])
    b = b[~(after & (rng.random(len(b)) < 0.2))]          # some disappear
    day = np.arange((T - START).days, LAST)
    extra = [frame(START + pd.to_timedelta(day, unit="D"), m, u, rng.poisson(40, len(day)))
             for m, u in (("S9", "X-M"), ("S1", "Q-OS"), ("ONL", "Q-OS"), ("S3", "Y-S"))]
    return combine(b, *extra).set_axis([*b.index, *range(10**6, 10**6 + sum(map(len, extra)))])


def _estimate(df: pd.DataFrame, decision_date=None, target: pd.DataFrame | None = None
              ) -> pd.Series:
    k = demand.Simple(multipliers=_c(), decision_date=decision_date)
    k.fit(df[df["day_state"] == "in_stock"])
    return k.predict(df[df["date"] < T] if target is None else target)


# ------------------------------------------------------------------ Simple

def test_decision_date_does_not_see_the_future():
    df = _world()
    spoilt = _spoilt(df)
    before = df[df["date"] < T]
    pd.testing.assert_frame_equal(spoilt.loc[before.index].astype(object), before.astype(object))

    a, b = _estimate(df, T.date()), _estimate(spoilt, T.date())
    assert len(a) == len(before) and np.isfinite(a.to_numpy()).all()
    pd.testing.assert_series_equal(a, b, check_exact=True)

    # the same spoiling changes the estimate before t without a decision date (the test bites)
    a0, b0 = _estimate(df), _estimate(spoilt)
    assert (np.abs(a0.to_numpy() - b0.to_numpy()) > 1e-9).sum() > 100
    assert (np.abs(a0.to_numpy() - a.to_numpy()) > 1e-9).sum() > 100


def test_decision_date_blind_to_the_future_in_every_fallback():
    """Chain fallback, last resort, a ±14 window crossing t and the nearest 28: four
    cells one by one."""
    df = _world()
    spoilt = _spoilt(df)
    for m, u in (("S3", "X-M"), ("S1", "V-OS"), ("S2", "Y-S"), ("S1", "W-OS")):
        pick = (df["store_id"] == m) & (df["product_id"] == u) & (df["date"] < T)
        h = df[pick]
        a = _estimate(df, T.date(), h)
        b = _estimate(spoilt, T.date(), spoilt.loc[h.index])
        pd.testing.assert_series_equal(a, b, check_exact=True)
        assert not np.allclose(_estimate(df, None, h), _estimate(spoilt, None, spoilt.loc[h.index]))


def test_decision_date_cuts_the_neighbourhood_before_t():
    """2/day before t, 6/day after; t − 2 and t − 1 empty. At the decision date it looks
    back only (2); without one both sides (4, like `test_simple_looks_both_ways`)."""
    tg = (T - START).days
    df = combine(frame(START + pd.to_timedelta(np.arange(tg - 2), unit="D"), "S1", "O-OS", 2),
                 frame(START + pd.to_timedelta([tg - 2, tg - 1], unit="D"), "S1", "O-OS", 0,
                       day_state="out_of_stock"),
                 frame(START + pd.to_timedelta(np.arange(tg, tg + 30), unit="D"), "S1",
                       "O-OS", 6))
    target = df[df["date"] == T - pd.Timedelta(days=1)]
    k = demand.Simple(multipliers=multipliers.Multipliers(), decision_date=T.date())
    k.fit(df[df["day_state"] == "in_stock"])
    assert k.predict(target).iloc[0] == pytest.approx(2.0)
    k0 = demand.Simple(multipliers=multipliers.Multipliers())
    k0.fit(df[df["day_state"] == "in_stock"])
    # ±14: 13 days × 2 before (t − 15 .. t − 3), 14 days × 6 after (t .. t + 13)
    assert k0.predict(target).iloc[0] == pytest.approx((13 * 2 + 14 * 6) / 27)


def test_without_decision_date_the_old_behaviour():
    """A decision date after the end of the data is exactly `decision_date=None` (the
    filtering, category pruning and window cut change nothing). The `None` branch does
    not change the code path, so this comparison holds by itself; the real guarantee of
    exact equality with today's Simple is the one-off full equality check against the
    lost-sales case's published `lost_simple` table (task report) and the hand-worked
    Simple tests of `test_demand`."""
    df = _world()
    target = df[df["day_state"] != "in_stock"]
    old = demand.Simple(multipliers=_c())
    old.fit(df[df["day_state"] == "in_stock"])
    expected = old.predict(target)
    for t in (None, (START + pd.Timedelta(days=LAST)).date()):
        pd.testing.assert_series_equal(_estimate(df, t, target), expected, check_exact=True)


def test_decision_date_target_on_or_after_t_raises():
    df = _world()
    k = demand.Simple(multipliers=_c(), decision_date=T.date())
    k.fit(df[df["day_state"] == "in_stock"])
    with pytest.raises(ValueError, match="decision_date"):
        k.predict(df[df["date"] <= T])
    k.predict(df[df["date"] < T])              # up to t − 1 is fine


def test_decision_date_accepts_a_timestamp():
    df = _world()
    pd.testing.assert_series_equal(_estimate(df, T), _estimate(df, T.date()), check_exact=True)


# ------------------------------------------------------------- multipliers

W0 = pd.Timestamp("2024-01-01")    # the daily table's first day (a Monday)
WEND = pd.Timestamp("2024-06-30")
TK = date(2024, 5, 6)              # decision date: S1 closed, S2 open
# season -> (launch, exit); S0 is cut in half at the window's start (launched before W0)
SEASONS = {"S0": ("2023-11-06", "2024-02-05"), "S1": ("2024-01-08", "2024-04-01"),
           "S2": ("2024-03-04", "2024-06-03")}
PRODUCTS = {"S0": "A", "S1": "B", "S2": "C", "CONTINUITY": "D"}


def _multiplier_tables():
    t = toy_tables()
    product = []
    for season, letter in PRODUCTS.items():
        launch, exit_ = SEASONS.get(season, ("2022-01-03", None))
        for size, size_order in (("S", 2), ("M", 3)):
            product.append((f"{letter}01-BLK-{size}", f"{letter}01-BLK", f"{letter}01", "Shirt",
                            f"{letter} {size}", "Lumoda", "Men", "Tops", "Shirt",
                            "Basic" if season == "CONTINUITY" else "Collection", season,
                            0 if season == "CONTINUITY" else 1, "Black", "BLK", "Men's Alpha",
                            size, size_order, "cotton", "regular", "plain", "classic collar",
                            "neckline", "mid", 100.0, 250.0, launch, exit_, "SUP01"))
    t["product"] = fill("product", product)
    t["season"] = fill("season", [(s, 1, l, c, c) for s, (l, c) in SEASONS.items()])
    return t


def _daily(t, path, spoil=None, seed: int = 5) -> pd.DataFrame:
    """Eligible days (launch <= d < exit, inside the window), S001 and ONL; sales high
    at the weekend, changing with age. S1's rows run after its exit up to the decision
    date (in the real v4 in-stock store rows run ~11 weeks after a season's exit).
    `spoil(df)` changes the rows before they are written."""
    rng = np.random.default_rng(seed)
    parts = []
    for r in t["product"].itertuples():
        first = max(r.launch_date, W0)
        last = WEND if pd.isna(r.exit_date) else min(r.exit_date - pd.Timedelta(days=1), WEND)
        if r.season_code == "S1":
            last = pd.Timestamp(TK) - pd.Timedelta(days=1)
        days = pd.date_range(first, last, freq="D")
        for m in ("S001", "ONL"):
            weekend = np.where(days.dayofweek >= 5, 1.5, 1.0)
            age = (days - r.launch_date).days.to_numpy()
            lam = (6.0 if m == "ONL" else 3.0) * weekend * (1.0 + 0.5 * np.exp(-age / 30.0))
            state = rng.choice(np.array(["in_stock", "out_of_stock", "sold_out"], dtype=object),
                               len(days), p=[0.85, 0.1, 0.05])
            sales = np.where(state == "out_of_stock", 0, rng.poisson(lam)).astype("int32")
            parts.append(pd.DataFrame({
                "date": days.astype("datetime64[ns]"), "store_id": m, "product_id": r.product_id,
                "option_id": r.option_id, "stock_before_sales": sales + 1, "gross_sales": sales,
                "net_sales": sales, "day_state": state}))
    df = pd.concat(parts, ignore_index=True).sort_values(
        ["date", "store_id", "product_id"], kind="stable", ignore_index=True)
    if spoil is not None:
        df = spoil(df)
    for k in ("store_id", "product_id", "option_id", "day_state"):
        df[k] = df[k].astype("category")
    df[prepare.DAILY_COLUMNS].to_parquet(path, index=False)
    return df


def _same(a: multipliers.Multipliers, b: multipliers.Multipliers) -> bool:
    for name in ("weekday", "special_day", "promotion_elasticity", "markdown_elasticity"):
        if getattr(a, name) != getattr(b, name):
            return False
    for name in ("life_cycle", "size_share"):
        x, y = getattr(a, name), getattr(b, name)
        if not (x.shape == y.shape and x.reset_index(drop=True).equals(y.reset_index(drop=True))):
            return False
    return True


def _season(df: pd.DataFrame) -> pd.Series:
    letter = {v: k for k, v in PRODUCTS.items()}
    return df["product_id"].astype(str).str[0].map(letter)


@pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
def test_multipliers_from_closed_seasons(tmp_path):
    """The in-stock days of the seasons closed (exit < t) and wholly inside the window,
    continuity products included, only within those seasons' span. Changing the open
    season, the half season, the days outside the span (a closed season's rows after
    its exit and the continuity ones) and every row after t leaves the multipliers
    unchanged; changing a closed season's rows inside the span changes them."""
    t = _multiplier_tables()
    con = toy_connect(t)
    tk = pd.Timestamp(TK)
    s1_launch, s1_exit = (pd.Timestamp(x) for x in SEASONS["S1"])
    df = _daily(t, tmp_path / "g.parquet")
    c = prepare.multipliers_closed(con, tmp_path / "g.parquet", TK)

    # expected: `learn` on rows picked by hand from the definition itself
    sz = _season(df)
    pick = ((df["day_state"] == "in_stock") & (df["date"] < tk)
            & (df["date"] < s1_exit)
            & ((sz == "S1") | ((sz == "CONTINUITY") & (df["date"] >= s1_launch)
                               & (df["date"] < s1_exit))))
    g = pd.read_parquet(tmp_path / "g.parquet")
    expected = multipliers.learn(features.add(
        con, g[pick.to_numpy()][["date", "store_id", "product_id", "option_id", "gross_sales",
                                 "day_state"]], prepare.MULTIPLIER_FEATURES))
    assert _same(c, expected)
    assert c.weekday and not c.life_cycle.empty

    def outside(d):
        d = d.copy()
        s = _season(d)
        play = ((s.isin(["S0", "S2"]))
                | ((s == "S1") & (d["date"] >= s1_exit))
                | ((s == "CONTINUITY") & ((d["date"] < s1_launch) | (d["date"] >= s1_exit)))
                | (d["date"] >= tk))
        d.loc[play, "gross_sales"] = d.loc[play, "gross_sales"] * 5 + 3
        d.loc[play & (d["day_state"] == "out_of_stock"), "day_state"] = "in_stock"
        return d

    _daily(t, tmp_path / "d.parquet", outside)
    assert _same(prepare.multipliers_closed(con, tmp_path / "d.parquet", TK), c)

    def inside(d):
        d = d.copy()
        s = (_season(d) == "S1") & (d["date"].dt.dayofweek == 2)
        d.loc[s, "gross_sales"] = d.loc[s, "gross_sales"] * 3 + 4
        return d

    _daily(t, tmp_path / "i.parquet", inside)
    assert not _same(prepare.multipliers_closed(con, tmp_path / "i.parquet", TK), c)
    con.close()


def test_multipliers_closed_without_closed_season_raises(tmp_path):
    t = _multiplier_tables()
    con = toy_connect(t)
    _daily(t, tmp_path / "g.parquet")
    with pytest.raises(ValueError, match="no season closed"):
        prepare.multipliers_closed(con, tmp_path / "g.parquet", date(2024, 3, 1))
    con.close()
