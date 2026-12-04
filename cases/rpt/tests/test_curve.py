import numpy as np
import pandas as pd
import pytest
from conftest import synthetic_daily
from retail_analytics.multipliers import Multipliers

from repeat_order import curve, prepare, source

NEUTRAL = Multipliers()
PAST = pd.Timestamp("2024-02-12")     # SS24
GAME = pd.Timestamp("2024-05-13")     # synthetic "AW24": after SS24's markdown, before its exit


@pytest.fixture(scope="module")
def synthetic():
    """An SS24 option (past, 14 weeks: markdown in week 12) + an AW24 option (game)."""
    g, opt, b = synthetic_daily([("P1", "SS24", PAST, 14, 1), ("G1", "AW24", GAME, 8, 1)],
                                n_stores=60)
    return g, opt, b


def test_simple_adjustment_corrects_censoring(synthetic):
    """The curve of censored sales piles up early; the curve adjusted with Simple's loss
    is close to the truth."""
    g, opt, b = synthetic
    curves = curve.game_curves(g, opt, "AW24", NEUTRAL)
    raw, adj = curves[("raw", "markdown")], curves[("adjusted", "markdown")]
    H = 12
    k_true = np.cumsum(b[:H] / b[:H].sum())
    k_raw, k_adj = raw.cumulative((1,))[1:], adj.cumulative((1,))[1:]
    assert len(k_adj) == H
    assert k_raw[3] > k_true[3] + 0.03
    assert np.abs(k_adj - k_true).max() < 0.03
    assert np.abs(k_adj - k_true).max() < np.abs(k_raw - k_true).max() / 2
    # past seasons only
    assert adj.seasons == ("SS23", "AW23", "SS24")


def test_game_curve_does_not_see_the_future(synthetic):
    """Rows after the game's first launch morning (the game season included) do not
    change the curve."""
    g, opt, _ = synthetic
    a = curve.game_curves(g, opt, "AW24", NEUTRAL)
    broken = g.copy()
    after = broken["date"] >= GAME
    broken.loc[after, "gross_sales"] = broken.loc[after, "gross_sales"] * 5 + 1
    broken.loc[after, "day_state"] = "out_of_stock"
    b = curve.game_curves(broken, opt, "AW24", NEUTRAL)
    for key in a:
        assert a[key].shares.keys() == b[key].shares.keys()
        for k in a[key].shares:
            np.testing.assert_allclose(a[key].shares[k], b[key].shares[k])
    # the exit curve is cut at the game start: SS24's last week (the 13th) is not seen
    assert len(a[("adjusted", "exit")].shares[(1,)]) == 13


def test_true_method_only_with_an_argument(synthetic):
    g, opt, b = synthetic
    with pytest.raises(ValueError):
        curve.learn_curve(g, opt, ["SS24"], "true")
    with pytest.raises(ValueError):
        curve.game_curve(g, opt, "AW24", NEUTRAL, "true")
    truth = g[["date", "option_id"]].assign(demand=g["true_demand"])
    e = curve.learn_curve(None, opt, ["SS24"], "true", truth=truth)
    H = 12
    np.testing.assert_allclose(e.cumulative((1,))[1:], np.cumsum(b[:H] / b[:H].sum()), atol=0.02)


def test_past_seasons_curve():
    assert curve.past_seasons("AW24") == ("SS23", "AW23", "SS24")
    assert curve.past_seasons("SS25") == ("SS23", "AW23", "SS24", "AW24")


def test_curve_k_interpolates_and_remaining():
    e = curve.Curve(shares={(1,): np.array([0.1, 0.2, 0.3, 0.4])}, group=("wave",), method="x",
                    target="markdown", seasons=("SS24",))
    assert e.k((1,), 0) == 0.0
    assert e.k(1, 2) == pytest.approx(0.3)
    assert e.k((1,), 2.5) == pytest.approx(0.45)
    assert e.k((1,), 10) == pytest.approx(1.0)
    assert e.remaining((1,), 3) == pytest.approx(0.4)
    with_fallback = curve.Curve(shares={("Tops", 1): np.array([0.5, 0.5])}, group=("category", "wave"),
                                method="x", target="markdown", seasons=(), fallback=e)
    assert with_fallback.k(("Bottoms", 1), 2) == pytest.approx(0.3)   # no group → the wave curve


@pytest.mark.data
def test_real_curves_monotone_and_reach_one(data):
    """The AW24 game curves on the real v4 (SS23, AW23, SS24; t0 = 2024-08-19)."""
    con = source.connect()
    try:
        try:
            path = prepare.daily_path(con=con)
        except RuntimeError as e:
            pytest.skip(str(e))
        opt = data["opt"]
        t0 = curve.game_start(opt, "AW24")
        pool = curve.past_pool(opt, curve.past_seasons("AW24"))
        daily = prepare.pool_daily(path, con, pool, t0)
        curves = curve.game_curves(daily, opt, "AW24", prepare.multipliers(con, path, t0))
    finally:
        con.close()
    for (method, target), e in curves.items():
        assert e.seasons == ("SS23", "AW23", "SS24")
        assert set(e.shares) == {(1,), (2,), (3,)}
        for key in e.shares:
            k = e.cumulative(key)
            assert (np.diff(k) >= -1e-12).all()
            assert k[-1] == pytest.approx(1.0)
    # the adjusted curve ends later than the raw curve (censoring swells the early weeks)
    raw, adj = curves[("raw", "markdown")], curves[("adjusted", "markdown")]
    assert adj.k((1,), 4) < raw.k((1,), 4)
