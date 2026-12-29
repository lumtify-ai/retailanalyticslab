"""The ranking methods. Each sees in the morning only its own record, the published sales and the product master; it does not see
the hidden interest."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import Record

WINDOW = 28             # how many days of record the interest is read from
NEW_DAYS = 14           # the days a product counts as "new" for the reserved places
PLACES = (5, 10, 15, 20, 25, 30)
FEATURES = ["subcategory", "category", "gender", "line", "segment", "fit", "pattern", "fabric", "detail", "colour"]


class Method:
    name = ""

    def score(self, d: int, g, k: Record) -> np.ndarray:
        raise NotImplementedError

    def arrange(self, g, list_name: str, lumoda: np.ndarray, score: np.ndarray) -> np.ndarray:
        """Puts the list in the order of the score; where two are equal, Lumoda's order is kept."""
        return lumoda[np.argsort(-score[lumoda], kind="stable")]


class Random(Method):
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def score(self, d, g, k):
        return self.rng.random(len(g.sales7))


class Clicks(Method):
    """The number of clicks of the last 7 days: Lumoda's rule, with clicks in place of sales."""

    name = "clicks"

    def score(self, d, g, k):
        return k.clicks[max(d - 7, 0):d].sum(0)


class Rate(Method):
    """Clicks ÷ impressions of the last 28 days; a product never shown goes last."""

    name = "rate"

    def score(self, d, g, k):
        t, v = k.clicks[max(d - WINDOW, 0):d].sum(0), k.impressions[max(d - WINDOW, 0):d].sum(0)
        return np.where(v > 0, t / np.maximum(v, 1), -1.0)


def group_mean(clicks, effective, group) -> np.ndarray:
    """Per option, the mean interest of its group (clicks ÷ effective impressions); the overall mean in a group with no record."""
    n = group.max() + 1
    t, e = np.bincount(group, clicks, n), np.bincount(group, effective, n)
    overall = clicks.sum() / max(effective.sum(), 1e-9)
    return np.where(e > 0, t / np.maximum(e, 1e-9), overall)[group]


def spread(clicks, effective, mean) -> float:
    """The relative spread of the interest around the group mean (variance; the Poisson part is taken out)."""
    m = effective * mean > 20
    if m.sum() < 10:
        return 1.0
    r = clicks[m] / (effective[m] * mean[m])
    return max(float(np.var(r) - np.mean(1 / (effective[m] * mean[m]))), 0.05)


class Corrected(Method):
    """The interest with the position's share taken out: clicks ÷ (impressions × the position's share); a product seen little leans on
    the mean of its category."""

    name = "corrected"

    def __init__(self, u: pd.DataFrame, prior=None):
        self.group = pd.factorize(u.subcategory + u.gender)[0]
        self.prior = prior

    def mean(self, d, t, e, g, k):
        if self.prior is not None:
            return self.prior.give(d, g, k)
        return group_mean(t, e, self.group)

    def score(self, d, g, k):
        a = max(d - WINDOW, 0)
        t, e = k.clicks[a:d].sum(0), k.effective[a:d].sum(0)
        mean = self.mean(d, t, e, g, k)
        strength = 1 / spread(t, e, mean)
        self.last = (t + strength, e + strength / np.maximum(mean, 1e-12))
        return self.last[0] / self.last[1]


class Exploration(Corrected):
    """The same interest, but a draw from inside the uncertainty in place of the mean (Thompson sampling): a product seen little comes
    forward now and then."""

    name = "exploration"

    def __init__(self, u, prior=None, seed: int = 0):
        super().__init__(u, prior)
        self.rng = np.random.default_rng(seed)

    def score(self, d, g, k):
        super().score(d, g, k)
        return self.rng.gamma(self.last[0], 1 / self.last[1])


class Reserved(Method):
    """The cheap fix: Lumoda's ranking, but the products launched in the last 14 days go to positions 5, 10, 15…; the newest first."""

    name = "reserved"

    def score(self, d, g, k):
        return np.where((g.launch_day > d - NEW_DAYS) & (g.launch_day <= d), g.launch_day, -1).astype(float)

    def arrange(self, g, list_name, lumoda, score):
        return place(lumoda, lumoda[score[lumoda] >= 0][np.argsort(-score[lumoda[score[lumoda] >= 0]], kind="stable")])


def place(lumoda: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Puts the `new` products into `PLACES` in turn; one already standing higher does not come down from its place."""
    position = {o: i + 1 for i, o in enumerate(lumoda)}
    put = {}
    for spot in PLACES:
        while len(new) and position[new[0]] <= spot:
            new = new[1:]
        if not len(new) or spot > len(lumoda):
            break
        put[spot] = new[0]
        new = new[1:]
    rest = iter([x for x in lumoda if x not in set(put.values())])
    return np.array([put[i] if i in put else next(rest) for i in range(1, len(lumoda) + 1)], dtype=np.int64)


class Tree:
    """A new product's estimate on its first day: a tree model from its master data. Once a month it learns again from the record up
    to that day; the target is the product's interest ÷ the mean of its group."""

    def __init__(self, u: pd.DataFrame):
        self.group = pd.factorize(u.subcategory + u.gender)[0]
        x = pd.DataFrame({c: pd.factorize(u[c])[0] for c in FEATURES})
        x["relative_price"] = u.price / u.groupby("subcategory").price.transform("median")
        self.features = x.to_numpy(float)
        self.categorical = list(range(len(FEATURES)))
        self.model, self.month = None, None

    def give(self, d, g, k):
        from sklearn.ensemble import HistGradientBoostingRegressor
        a = max(d - WINDOW, 0)
        mean = group_mean(k.clicks[a:d].sum(0), k.effective[a:d].sum(0), self.group)
        if self.month != d // 28:
            self.month = d // 28
            t, e = k.clicks[:d].sum(0), k.effective[:d].sum(0)
            b = e * group_mean(t, e, self.group)
            m = b > 20
            self.model = HistGradientBoostingRegressor(loss="poisson", max_iter=150, learning_rate=0.06, min_samples_leaf=20,
                                                       categorical_features=self.categorical, random_state=0)
            self.model.fit(self.features[m], t[m] / b[m], sample_weight=np.minimum(b[m], 2000))
            self.multiplier = np.clip(self.model.predict(self.features), 0.2, 5)
        return mean * self.multiplier


def zip_up(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One from each ranking in turn: 1st the first of a, 2nd the first of b, 3rd the next of a… A product already taken is skipped."""
    taken, out = set(), []
    i, j = iter(a.tolist()), iter(b.tolist())
    while len(out) < len(a):
        for source in (i, j):
            x = next((x for x in source if x not in taken), None)
            if x is not None:
                taken.add(x)
                out.append(x)
    return np.array(out, dtype=np.int64)


class Zip(Corrected):
    """One place to a best seller (Lumoda's ranking), the next to a product of high interest (the corrected interest)."""

    name = "zip"

    def arrange(self, g, list_name, lumoda, score):
        return zip_up(lumoda, lumoda[np.argsort(-score[lumoda], kind="stable")])


class ZipClicks(Clicks):
    """The zip with no correction (a control): one place to a best seller, the next to a product much clicked in the last 7 days."""

    name = "zip_clicks"
    arrange = Zip.arrange


class ZipSized(Zip):
    """The zip, but the interest ranking is by the interest multiplied by the share of sizes in the warehouse."""

    name = "zip_sized"

    def __init__(self, u, in_stock: np.ndarray):
        super().__init__(u)
        self.in_stock = in_stock

    def score(self, d, g, k):
        return super().score(d, g, k) * self.in_stock[d]


class Multiplied(Corrected):
    """Interest × the sales of the last 7 days: a product good at both goes up."""

    name = "multiplied"

    def score(self, d, g, k):
        return super().score(d, g, k) * (np.asarray(g.sales7) + 1.0)


class Sized(Method):
    """A method's score × the share of sizes in the warehouse in the morning."""

    def __init__(self, inner: Method, in_stock: np.ndarray):
        self.inner, self.in_stock, self.name = inner, in_stock, inner.name + "_sized"

    def score(self, d, g, k):
        return self.inner.score(d, g, k) * self.in_stock[d]


class LumodaSized(Method):
    """The second cheap fix: Lumoda's ranking, but a product with fewer than half of its sizes left goes to the end of the list."""

    name = "lumoda_sized"

    def __init__(self, in_stock):
        self.in_stock = in_stock

    def score(self, d, g, k):
        return (self.in_stock[d] >= 0.5).astype(float)
