"""The promotion effect, growth, the store calendar: known values are found again."""

import numpy as np
import pandas as pd

from demand_forecast import constants as c
from demand_forecast import data, monthly


def stores(n=3):
    m = pd.DataFrame({"store": [f"S{i}" for i in range(n)] + ["ONL"], "region": ["Aegean"] * n + ["Online"], "opening": pd.Timestamp("2018-01-01")})
    for col in ("closing", "refit_start", "refit_end"):
        m[col] = pd.NaT
    return m


def test_the_promotion_effect_finds_a_known_elasticity():
    N = len(monthly.DAYS)
    r = np.zeros((N, 4, 1, 2))
    for i in range(30, N - 60, 60):
        r[i:i + 7] = 0.2 + 0.1 * (i // 60 % 3)
    bf = np.zeros(N, bool)
    bf[328] = True
    x = 100.0 * (1 - r) ** -1.8
    x[bf] = 250.0
    e, k = monthly.promotion_effect(x, r, bf)
    assert abs(e - 1.8) < 1e-6 and abs(k - 2.5) < 1e-6


def test_growth_is_measured_or_the_target_is_used():
    m, N = stores(), len(monthly.DAYS)
    x = np.full((N, 4, 1, 2), 100.0)
    x[monthly.DAYS.year == 2024] = 108.0
    mult = np.ones_like(x)
    x[monthly.DAYS >= "2024-07-08"] = np.nan
    b, measured = monthly.growth(monthly.growth_detail(x, mult, m, "2024-07-08"))
    assert measured and abs(b - 1.08) < 0.002
    assert monthly.growth(monthly.growth_detail(x, mult, m, "2024-01-15")) == (c.TARGET_GROWTH, False)


def test_a_store_that_closes_stays_out_of_growth():
    m = stores()
    m.loc[0, "closing"] = pd.Timestamp("2024-04-01")
    assert monthly.same_stores(m, "2024-07-08").tolist() == [False, True, True, True]


def test_is_open():
    m = stores(2)
    m.loc[0, "closing"] = pd.Timestamp("2024-04-01")
    m.loc[1, ["refit_start", "refit_end"]] = [pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-01")]
    g = pd.DatetimeIndex(["2024-01-15", "2024-02-15", "2024-03-01", "2024-04-01"])
    assert data.is_open(m, g)[:, :2].tolist() == [[True, True], [True, False], [True, True], [False, True]]
