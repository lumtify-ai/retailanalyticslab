"""The effect of the position: the same product stands in two lists on the same day, at different positions; the difference is the
position's, not the product's."""

from __future__ import annotations

import numpy as np
import pandas as pd

LENGTH = 48


def raw_curve(k: pd.DataFrame) -> np.ndarray:
    """Clicks ÷ impressions per position, position 1 = 1 (the difference between products is in it too)."""
    g = k.groupby("position")[["clicks", "impressions"]].sum().reindex(range(1, LENGTH + 1))
    e = (g.clicks / g.impressions).to_numpy()
    return e / e[0]


def curve(k: pd.DataFrame, rounds: int = 200) -> np.ndarray:
    """clicks = impressions × the product's interest that day × the position's share; the two are fitted in turn."""
    k = k[k.listed]
    product = pd.factorize(k.day.to_numpy() * 100_000 + pd.factorize(k.option_id)[0])[0]
    s = k.position.to_numpy() - 1
    t, g = k.clicks.to_numpy(float), k.impressions.to_numpy(float)
    b = np.ones(LENGTH)
    for _ in range(rounds):
        interest = np.bincount(product, t) / np.maximum(np.bincount(product, g * b[s]), 1e-12)
        b = np.bincount(s, t, LENGTH) / np.maximum(np.bincount(s, g * interest[product], LENGTH), 1e-12)
        b = b / b[0]
    return b
