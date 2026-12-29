"""The methods that rank the newcomers. They do not see the referee; each looks at the learning table and at the FEATURES of the
measurement table."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import ordering
from .constants import SEED, SHARE
from .data import BASKET, BEHAVIOUR

CELL = ["segment", "discounted"]


def cell_value(learning: pd.DataFrame, d: pd.DataFrame, cell: list[str] = CELL) -> np.ndarray:
    """The cell's mean remaining value in the learning period; the overall mean for a cell not seen there."""
    mean = learning.groupby(cell, observed=True).remaining.mean().rename("value").reset_index()
    return d[cell].merge(mean, how="left", on=cell).value.fillna(learning.remaining.mean()).to_numpy(float)


def _numeric(learning: pd.DataFrame, d: pd.DataFrame, columns: list[str]):
    """Both tables as numbers. A text column becomes the place of its label among the learning table's labels, in the Turkish
    edition's order (`ordering`); a label not seen in learning is missing."""
    x, y = learning[columns].copy(), d[columns].copy()
    for k in columns:
        if not pd.api.types.is_numeric_dtype(x[k]):
            kind = pd.CategoricalDtype(ordering.labels(k, x[k].astype(str).unique()))
            x[k], y[k] = (v[k].astype(str).astype(kind).cat.codes.astype(float).replace(-1, np.nan) for v in (x, y))
    return x.to_numpy(float), y.to_numpy(float)


def tree(learning: pd.DataFrame, d: pd.DataFrame, columns: list[str]) -> np.ndarray:
    x, y = _numeric(learning, d, columns)
    m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, random_state=SEED)
    return m.fit(x, learning.remaining.to_numpy(float)).predict(y)


def scores(learning: pd.DataFrame, d: pd.DataFrame, n: int = 0, with_tree: bool = True) -> dict[str, np.ndarray]:
    """Method name → score (larger = earlier). n = 0: the evening of the first day."""
    r = np.random.default_rng(SEED)
    p = {"dice": r.random(len(d))}
    if n == 0:
        p |= {"basket": d.amount.to_numpy(), "basket_contribution": d.contribution.to_numpy(), "pieces": d.pieces + d.amount.to_numpy() * 1e-7,
              "dearest": d.dearest.round(2) + d.amount.to_numpy() * 1e-7,
              "premium": (d.segment == "premium") + d.amount.to_numpy() * 1e-7,       # one question; added after the first run
              "table": cell_value(learning, d) + d.amount.to_numpy() * 1e-7}
        columns = list(BASKET)
    else:
        o, e = (v.assign(came=v.visits_n > 0) for v in (learning, d))
        p |= {"basket": d.amount.to_numpy(), "spend": d.sales_n.to_numpy(), "table": cell_value(learning, d) + d.amount.to_numpy() * 1e-7,
              "table_came": cell_value(o, e, [*CELL, "came"]) + d.sales_n.to_numpy() * 1e-7}
        columns = [*BASKET, *BEHAVIOUR]
    if with_tree:
        p["tree"] = tree(learning, d, columns)
    return {k: np.asarray(v, float) for k, v in p.items()}


def pick(score: np.ndarray, week: pd.Series, share: float = SHARE) -> np.ndarray:
    """The highest-scoring `share` of each week's newcomers (rounded down); on a tie, the order of the rows."""
    s = pd.DataFrame({"h": week.to_numpy(), "p": -np.asarray(score, float)}).sort_values(["h", "p"], kind="stable")
    place = s.groupby("h").cumcount()
    size = s.groupby("h").p.transform("size")
    return (place < np.floor(size * share)).sort_index().to_numpy()
