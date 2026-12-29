"""The monthly sales budget: the same week of last year, cleaned step by step.

    last year → promotions (last year's taken out, this year's put in) → stores (closed ones dropped, new ones added) → growth

The forecast is by month × channel × category; the decision day is the day of the season's initial order. This year's promotion
calendar counts as planned.
"""

import numpy as np
import pandas as pd
from retail_analytics import order

from demand_forecast import constants as c
from demand_forecast import data

START, END = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-31")
DAYS = pd.date_range(START, END)
STEPS = ("last_year", "promotion", "stores", "growth")
EVERYTHING = "2026-01-01"                    # a decision day after the end of the data: everything is seen (the measure only)


def cube(con, T: str, m: pd.DataFrame, categories: list[str], gross: bool = False) -> np.ndarray:
    """[day, store, category, continuity or not] net sales; `T` and after are NaN."""
    g = data.daily_sales(con, T, gross)
    x = np.zeros((len(DAYS), len(m), len(categories), 2))
    i = pd.Index(m["store"]).get_indexer(g["store"])
    np.add.at(x, ((pd.to_datetime(g["date"]) - START).dt.days.to_numpy()[i >= 0], i[i >= 0], pd.Index(categories).get_indexer(g["category"])[i >= 0],
                  g["continuity"].to_numpy(int)[i >= 0]), g["units"].to_numpy()[i >= 0])
    x[DAYS >= pd.Timestamp(T)] = np.nan
    return x


def rates(k: pd.DataFrame, m: pd.DataFrame, categories: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """[day, store, category, continuity or not] the promotion rate (the larger one where two overlap) and [day] is it Black Friday."""
    empty = lambda v: v is None or v == "" or pd.isna(v)
    r = np.zeros((len(DAYS), len(m), len(categories), 2))
    bf = np.zeros(len(DAYS), bool)
    for x in k.itertuples():
        day = (DAYS >= x.start) & (DAYS <= x.end)
        if x.type == "black_friday":
            bf |= day
        st = np.ones(len(m), bool) if empty(x.scope_region) else m["region"].isin(x.scope_region.split(",")).to_numpy()
        ca = np.ones(len(categories), bool) if empty(x.scope_category) else np.isin(categories, x.scope_category.split(","))
        co = np.array([empty(x.scope_line), True])      # a line scope covers continuity products only
        ix = np.ix_(day, st, ca, co)
        r[ix] = np.maximum(r[ix], x.rate)
    return r, bf


def promotion_effect(x: np.ndarray, r: np.ndarray, bf: np.ndarray) -> tuple[float, float]:
    """(elasticity, Black Friday multiplier). For continuity products a promotion day is compared with the same weekdays without a
    promotion within ±14 days.

    sales = the neighbours' average × (1 − rate)^(−elasticity). Black Friday lifts footfall too, so it is one multiplier of its own."""
    s, o = x[..., 1], r[..., 1]
    N = len(s)
    clean = np.where((o == 0) & ~bf[:, None, None], s, np.nan)
    near = np.stack([np.concatenate([np.full((k,) + s.shape[1:], np.nan), clean[:N - k]]) if k > 0 else
                     np.concatenate([clean[-k:], np.full((-k,) + s.shape[1:], np.nan)]) for k in (-14, -7, 7, 14)])
    found = np.isfinite(near).sum(axis=0)
    b = np.nansum(near, axis=0) / np.maximum(found, 1)
    i = (o > 0) & ~bf[:, None, None] & (found > 0) & np.isfinite(s) & (b > 0)
    S, B, L = np.maximum(s[i], 0), b[i], -np.log(1 - o[i])
    e = 0.0
    for _ in range(50):                                # the Newton step of the Poisson likelihood
        mu = B * np.exp(e * L)
        step = ((S - mu) * L).sum() / (mu * L * L).sum() if len(S) else 0.0
        e += step
        if abs(step) < 1e-9:
            break
    j = bf[:, None, None] & (found > 0) & np.isfinite(s)
    return float(e), float(s[j].sum() / b[j].sum()) if b[j].sum() > 0 else 1.0


def promotion_multiplier(r: np.ndarray, bf: np.ndarray, elasticity: float, bf_multiplier: float) -> np.ndarray:
    m = (1 - r) ** -elasticity
    m[bf] = bf_multiplier
    return m


def same_stores(m: pd.DataFrame, T: str) -> np.ndarray:
    """The places open through both years and never refurbished (online included)."""
    return ((m["opening"] < START - pd.Timedelta(days=180)) & m["closing"].isna() & m["refit_start"].isna()).to_numpy()


def growth_detail(x: np.ndarray, mult: np.ndarray, m: pd.DataFrame, T: str) -> pd.DataFrame:
    """The days whose counterpart a year earlier is known: the same stores' sales with the promotions taken out, and 364 days before."""
    a = same_stores(m, T)
    y = (x / mult)[:, a].sum(axis=(1, 2, 3))
    g = np.arange(len(DAYS))
    i = g[(g >= c.LAG) & (DAYS < pd.Timestamp(T))]
    return pd.DataFrame({"date": DAYS[i], "this": y[i], "last": y[i - c.LAG]})


def growth(d: pd.DataFrame) -> tuple[float, bool]:
    """(growth multiplier, was it measured). With too few days to compare, Lumoda's target."""
    return (float(d["this"].sum() / d["last"].sum()), True) if len(d) >= c.MIN_DAYS else (c.TARGET_GROWTH, False)


def months(season: str) -> list[pd.Period]:
    b, n = c.MONTHS[season]
    return [pd.Period(b, "M") + i for i in range(n)]


def aggregate(x: np.ndarray, m: pd.DataFrame, month: list[pd.Period]) -> np.ndarray:
    """[month, channel, category]; channel 0 the stores, 1 online."""
    onl = (m["store"] == c.ONLINE).to_numpy()
    p = DAYS.to_period("M")
    return np.stack([np.stack([x[p == a][:, ~onl].sum(axis=(0, 1, 3)), x[p == a][:, onl].sum(axis=(0, 1, 3))]) for a in month])


class Budget:
    """A season's monthly forecasts on its decision day. `steps[name] -> [month, channel, category]`."""

    def __init__(self, con, season: str, T: str | None = None):
        T = T or c.DECISION[season]
        self.season, self.months = season, months(season)
        m = self.stores = data.stores(con, T)
        ca = self.categories = [r[0] for r in con.execute(
            f"SELECT category FROM (SELECT DISTINCT category::VARCHAR category FROM product) ORDER BY {order.sql('category', 'category')}").fetchall()]
        x = cube(con, T, m, ca)
        r, bf = rates(data.promotions(con), m, ca)
        # The effect is measured before returns: a promotion's returns land on a day without a promotion a week later and make the
        # effect look larger in net sales
        self.elasticity, self.black_friday = promotion_effect(cube(con, T, m, ca, gross=True), r, bf)
        mult = promotion_multiplier(r, bf, self.elasticity, self.black_friday)
        self.growth_daily = growth_detail(x, mult, m, T)
        self.growth, self.measured = growth(self.growth_daily)

        G = c.LAG
        target = np.flatnonzero(np.isin(DAYS.to_period("M"), self.months))
        def spread(v):
            o = np.zeros_like(x)
            o[target] = v
            return o
        last = x[target - G]
        promo = last / mult[target - G] * mult[target]
        op = data.is_open(m, DAYS)
        now, then = op[target], op[target - G]
        physical = (m["store"] != c.ONLINE).to_numpy()
        both = now & then & physical
        mean = np.nansum(np.where(both[..., None, None], promo, 0), axis=1) / both.sum(axis=1)[:, None, None]
        # A closed day is zero; a store closed last year sells that day's average of the stores open in both years
        st = np.where((now & then)[..., None, None], promo, 0) + np.where((now & ~then)[..., None, None], mean[:, None], 0)
        self.steps = {a: aggregate(spread(v), m, self.months) for a, v in zip(STEPS, (last, promo, st, st * self.growth))}
        self.stores_by_kind = st.sum(axis=(0, 1, 2))           # the total before growth: [seasonal, continuity]
        self._inputs = (x, r, mult, bf, op)

    def tree(self) -> np.ndarray:
        """A tree model from the same history: it learns the sales of day × store × category from the calendar, the promotions, the
        store and the category; its level is carried with the growth."""
        from sklearn.ensemble import HistGradientBoostingRegressor
        x, r, mult, bf, op = self._inputs
        m, ca = self.stores, self.categories
        n, M, U = x.shape[:3]
        gi, mi, ui = np.meshgrid(np.arange(n), np.arange(M), np.arange(U), indexing="ij")
        F = np.stack([gi * 0 + DAYS.dayofyear.to_numpy()[:, None, None], gi * 0 + DAYS.dayofweek.to_numpy()[:, None, None], ui, mi,
                      np.broadcast_to(m["sqm"].fillna(0).to_numpy()[None, :, None], gi.shape), np.broadcast_to((m["store"] == c.ONLINE).to_numpy()[None, :, None], gi.shape),
                      r[..., 0], r[..., 1], np.broadcast_to(bf[:, None, None], gi.shape)], axis=-1).astype(float)
        y = x.sum(axis=-1)
        train = np.isfinite(y) & op[:, :, None]
        age = (DAYS - DAYS[np.flatnonzero(np.isfinite(y).any(axis=(1, 2)))[-1]]).days.to_numpy()       # against the last known day
        carry = self.growth ** (age / 365.0)
        target = np.isin(DAYS.to_period("M"), self.months)[:, None, None] & op[:, :, None]
        target = np.broadcast_to(target, y.shape)
        model = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100,
                                              categorical_features=[1, 2, 3], random_state=0)
        model.fit(F[train], np.maximum(y, 0)[train] / np.broadcast_to(carry[:, None, None], y.shape)[train])
        t = np.zeros(x.shape)
        t[..., 0][target] = model.predict(F[target]) * np.broadcast_to(carry[:, None, None], y.shape)[target]
        return aggregate(t, m, self.months)


def actual(con, b: Budget) -> np.ndarray:
    """The measure: the net sales that happened [month, channel, category]. Read by the analysis only."""
    m = data.stores(con, EVERYTHING)
    return aggregate(np.nan_to_num(cube(con, EVERYTHING, m, b.categories)), m, b.months)


def needed_growth_by_kind(con, b: Budget) -> list[float]:
    """The growth that was needed, for seasonal and for continuity products separately."""
    m = data.stores(con, EVERYTHING)
    x = np.nan_to_num(cube(con, EVERYTHING, m, b.categories))[np.isin(DAYS.to_period("M"), b.months)].sum(axis=(0, 1, 2))
    return [float(v) for v in x / b.stores_by_kind]


def plan(con, b: Budget) -> np.ndarray:
    p = data.mfp(con).set_index(["month", "channel", "category"])["units"]
    return np.array([[[p.get((str(a), k, u), 0.0) for u in b.categories] for k in (0, 1)] for a in b.months])
