"""Five methods: each gives the customer a score for "having gone" on the decision day. They do not read the referee."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import pareto
from .data import FEATURES

SIMPLE = ("visits", "silence", "sales", "online", "return_count", "first_last", "tenure")
METHODS = ("silence", "rhythm", "classic", "logistic", "tree")


def rhythm(d: pd.DataFrame, median: float) -> np.ndarray:
    """Silence ÷ the customer's own mean gap; for a single visit the chain's median gap. A gap is at least 7 days."""
    n = d.visits.to_numpy(float)
    gap = np.where(n > 1, d.first_last.to_numpy(float) / np.maximum(n - 1, 1), median)
    return d.silence.to_numpy(float) / np.maximum(gap, 7.0)


def triple(d: pd.DataFrame):
    return (d.visits.to_numpy(float) - 1, d.first_last.to_numpy(float) / pareto.MONTH, d.since_first.to_numpy(float) / pareto.MONTH)


def _log(d: pd.DataFrame, columns) -> pd.DataFrame:
    x = d[list(columns)].astype(float)
    for s in columns:
        if s != "online":
            x[s] = np.log1p(x[s].clip(lower=0))
    return x


def score(learning: pd.DataFrame, measured: pd.DataFrame, median: float, horizon: int, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Learns from the outcome of `learning`, scores `measured`. `classic`, `logistic` and `tree` are probabilities, the others ranks."""
    p = pd.DataFrame({"silence": measured.silence.to_numpy(float), "rhythm": rhythm(measured, median)}, index=measured.index)
    par = pareto.learn(*triple(learning), seed=seed)
    p["classic"], p["alive"] = pareto.absence(par, *triple(measured), horizon / pareto.MONTH)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(_log(learning, SIMPLE), learning.absent)
    p["logistic"] = lr.predict_proba(_log(measured, SIMPLE))[:, 1]
    tree = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=seed, early_stopping=False)
    tree.fit(_log(learning, FEATURES), learning.absent)
    p["tree"] = tree.predict_proba(_log(measured, FEATURES))[:, 1]
    return p, {"pareto": np.exp(par).tolist()}
