"""The scorecard: delay and defective goods per supplier; the like-for-like price; the 100-point summary."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from supplier_performance import constants as c
from supplier_performance import ordering

PRODUCT_COLUMNS = ("subcategory", "fabric", "price_segment")


def scorecard(d: pd.DataFrame, sup: pd.DataFrame) -> pd.DataFrame:
    """`d`: `data.deliveries`. Rows in the order of `sup`; a supplier with no delivery is NaN."""
    g = d.assign(late=(d["deviation"] > 0), late7=(d["deviation"] > c.DELIVERY_LEAD), overrun=np.maximum(d["deviation"] - c.DELIVERY_LEAD, 0),
                 wrong=d["defective"] / d["sample_size"]).groupby("supplier_id")
    k = pd.DataFrame({
        "deliveries": g.size(), "units": g["units"].sum(), "defect_rate": g["defective"].sum() / g["units"].sum(),
        "deviation": g["deviation"].mean(), "max_deviation": g["deviation"].max(), "late_share": g["late"].mean(),
        "past_launch": g["late7"].mean(), "overrun_days": g["overrun"].mean(), "wrong_rate": g["wrong"].mean(),
    })
    return k.reindex(sup["supplier_id"])


def specialist(sup: pd.DataFrame, subcategories) -> np.ndarray:
    """[len(subcategories), S]: is the subcategory inside the supplier's published specialism."""
    return np.array([[c.FIELD[a] == u for u in sup["specialism"]] for a in subcategories])


class LikeForLikePrice:
    """log(cost price) = subcategory + fabric + price segment + specialist discount + supplier + noise.

    The supplier effect is random: for a supplier with few models, or with no subcategory in common with the others, it is pulled
    towards zero (the chain's average). The amount of pulling is chosen from the data, by maximum likelihood."""

    def __init__(self, m: pd.DataFrame, sup: pd.DataFrame):
        self.suppliers = sup
        # One column per label seen, in the Turkish edition's order (`ordering`): the order of columns decides the last digits.
        self.columns = [(column, label) for column in PRODUCT_COLUMNS for label in ordering.sort(column, m[column])]
        X = self._X(m, specialist(sup, m["subcategory"])[np.arange(len(m)), sup["supplier_id"].searchsorted(m["supplier_id"])])
        Z = (m["supplier_id"].to_numpy()[:, None] == sup["supplier_id"].to_numpy()[None, :]).astype(float)
        y = np.log(m["cost"].to_numpy())
        q, r_ = np.linalg.qr(X)
        q = q[:, np.abs(np.diag(r_)) > 1e-9] if np.linalg.matrix_rank(X) == X.shape[1] else np.linalg.svd(X, full_matrices=False)[0][:, : np.linalg.matrix_rank(X)]
        residual = lambda a: a - q @ (q.T @ a)
        Zr, yr, n = residual(Z), residual(y), len(y) - q.shape[1]
        eigen, U = np.linalg.eigh(Zr @ Zr.T)
        eigen, uy = np.maximum(eigen, 0), U.T @ yr

        def minus_ll(lg):       # REML; lg = log(supplier variance ÷ noise variance)
            v = 1 + np.exp(lg) * eigen
            return 0.5 * (n * np.log((uy**2 / v).sum() / n) + np.log(v).sum())

        lg = minimize_scalar(minus_ll, bounds=(-12, 8), method="bounded").x
        self.ratio = float(np.exp(lg))
        A = np.eye(Z.shape[1]) / self.ratio + Zr.T @ Zr
        self.effect = np.linalg.solve(A, Zr.T @ yr)
        self.noise = float(np.sqrt((uy**2 / (1 + self.ratio * eigen)).sum() / n))
        self.error = self.noise * np.sqrt(np.diag(np.linalg.inv(A)))
        self.b = np.linalg.lstsq(X, y - Z @ self.effect, rcond=None)[0]
        self.specialist_discount = float(np.exp(self.b[-1]))
        self.model_count = Z.sum(axis=0).astype(int)

    def _X(self, m, spec):
        """The design matrix, one 0/1 column per label and the specialist column last. It is laid out column by column in memory, as
        the Turkish edition's is (there it comes out of pandas): `X @ b` adds up in the order of the layout, and a row-by-row
        matrix gives product levels that differ in the last digit, enough to move the assignment between two near-equal answers."""
        labels = {column: m[column].to_numpy(dtype=object) for column in PRODUCT_COLUMNS}
        X = np.zeros((len(m), len(self.columns) + 1), order="F")
        for j, (column, label) in enumerate(self.columns):
            X[:, j] = labels[column] == label
        X[:, -1] = np.asarray(spec, dtype=float)
        return X

    @property
    def index(self) -> np.ndarray:
        """[S] the price level with the specialist discount taken out (1 = the chain's average)."""
        return np.exp(self.effect)

    def multiplier(self, subcategories) -> np.ndarray:
        """[n, S]: what each supplier charges for the same product (1 = an average supplier that is not a specialist)."""
        return self.index[None, :] * np.where(specialist(self.suppliers, subcategories), self.specialist_discount, 1.0)

    def product_level(self, m: pd.DataFrame) -> np.ndarray:
        """[n]: the product's expected cost price whoever makes it (used as a weight only)."""
        return np.exp(self._X(m, np.zeros(len(m))) @ self.b)


def bridges(m: pd.DataFrame) -> list[tuple[str, ...]]:
    """The sets of suppliers linked by a shared subcategory: prices cannot be compared between two sets."""
    linked = {t: {t} for t in sorted(m["supplier_id"].unique())}
    for _, g in m.groupby("subcategory"):
        joined = set().union(*(linked[t] for t in g["supplier_id"].unique()))
        for t in joined:
            linked[t] = joined
    return sorted({tuple(sorted(k)) for k in linked.values()}, key=lambda k: (-len(k), k))


def raw_price(m: pd.DataFrame, sup: pd.DataFrame) -> np.ndarray:
    """[S] the unit-weighted average cost price of what was bought from the supplier (not adjusted for the product mix)."""
    g = m.assign(t=m["cost"] * m["units"]).groupby("supplier_id")
    return (g["t"].sum() / g["units"].sum()).reindex(sup["supplier_id"]).to_numpy()


def score(k: pd.DataFrame, m: pd.DataFrame, sup: pd.DataFrame) -> np.ndarray:
    """[S] the 0–100 scorecard score: price (against the subcategory average), defect rate and average delay; each scaled 1–0 from
    best to worst and added up with `SCORE_WEIGHTS`."""
    average = m.groupby("subcategory")["cost"].transform("mean")
    f = (m["cost"] / average).groupby(m["supplier_id"]).mean().reindex(sup["supplier_id"]).to_numpy()
    measure = {"price": f, "quality": k["defect_rate"].to_numpy(), "delay": k["deviation"].to_numpy()}
    return 100 * sum(a * (np.nanmax(measure[name]) - measure[name]) / (np.nanmax(measure[name]) - np.nanmin(measure[name])) for name, a in c.SCORE_WEIGHTS.items())
