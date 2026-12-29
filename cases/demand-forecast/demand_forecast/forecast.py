"""The arms: a season's initial buy per category. Only the published records before the decision day (except the oracle arms).

    buy(arm, info) -> units per subcategory;  multiplier = buy ÷ Lumoda's initial buy
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from demand_forecast import constants as c
from demand_forecast import data, demand, monthly, ordering

# x150 and oracle_x120 were added after the results of the first path were seen: where is the top of the curve, and does a good
# forecast still help as the allowance grows?
FLAT = {"x090": 0.90, "x110": 1.10, "x120": 1.20, "x130": 1.30, "x150": 1.50}
METHODS = ("last_sales", "last_growth", "rebuilt", "tree", "bias", "bias_category")
ORACLES = ("oracle_total", "oracle", "oracle_x120")
ARMS = ("lumoda", *METHODS, *FLAT, *ORACLES)


@dataclass
class Info:
    """What is on the table on the decision day."""
    season: str
    T: str
    history: pd.DataFrame     # the options of the closed seasons: sales, returns, demand, initial
    initial: pd.Series        # the initial buy Lumoda proposes for this season, per subcategory
    options: pd.DataFrame     # the features of the options of the past seasons and of this one
    growth: float
    measured: bool


def rebuilt(con, T: str) -> pd.DataFrame:
    """Per option of the seasons closed before the decision day: sales, returns, rebuilt demand and Lumoda's initial buy."""
    seasons = data.closed_seasons(con, T)
    m = data.stores(con, T).set_index("store")
    opening, closing = m["opening"], m["closing"].fillna(pd.Timestamp("2100-01-01"))
    r = demand.rebuild(data.window_cells(con, seasons, T),
                       lambda store, week: (week >= opening.reindex(store).to_numpy()) & (week < closing.reindex(store).to_numpy()))
    return r.merge(data.initial_buy(con, seasons)[["option_id", "initial"]], on="option_id")


def learn(con, season: str, T: str | None = None) -> Info:
    T = T or c.DECISION[season]
    g = rebuilt(con, T)
    b = monthly.Budget(con, season, T)
    return Info(season, T, g, ordering.total(data.initial_buy(con, [season]), "subcategory", "initial"),
                data.option_info(con, [*g["season"].unique(), season]), b.growth, b.measured)


def _bias(g: pd.DataFrame) -> float:
    """In the closed seasons: rebuilt demand ÷ the demand the plan implies (initial buy ÷ 0.93)."""
    return float(g["demand"].sum() / (g["initial"].sum() / c.BUY_RATIO))


def _tree(b: Info) -> pd.Series:
    """Log demand per option, from the option's features; past seasons are carried to today with the growth."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    o = b.options.copy()
    o["summer"] = o["season"].str.startswith("SS").astype(int)
    labels = ["subcategory", "line", "segment", "colour", "fabric", "fit", "pattern", "gender"]
    for k in labels:
        o[k] = ordering.codes(k, o[k])
    X = [*labels, "wave", "summer", "price", "window"]
    e = o.merge(b.history[["option_id", "demand"]], on="option_id")
    years = int(b.season[2:]) - e["season"].str[2:].astype(int)
    y = np.log(np.maximum(e["demand"], 1.0) * b.growth ** years)
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=10, l2_regularization=1.0,
                                          categorical_features=[X.index(k) for k in labels], random_state=0)
    model.fit(e[X].to_numpy(float), y)
    spread = np.exp(y).sum() / np.exp(model.predict(e[X].to_numpy(float))).sum()      # the total is kept on the way back from logs to units
    h = b.options[b.options["season"] == b.season]
    t = np.exp(model.predict(o.loc[h.index, X].to_numpy(float))) * spread
    return pd.Series(t, index=h["subcategory"].to_numpy()).groupby(level=0, sort=False).sum()


def forecast(arm: str, b: Info) -> pd.Series:
    """The expected demand per category (in the `last_*` arms, the sales themselves)."""
    previous = b.history[b.history["season"] == c.PREVIOUS[b.season]].groupby("subcategory", sort=False)[["sales", "returns", "demand", "initial"]].sum()
    plan = b.initial / c.BUY_RATIO
    if arm == "lumoda":
        t = plan
    elif arm in ("last_sales", "last_growth"):
        t = (previous["sales"] - previous["returns"]) * (b.growth if arm == "last_growth" else 1.0)
    elif arm == "rebuilt":
        t = previous["demand"] * b.growth
    elif arm == "tree":
        t = _tree(b)
    elif arm == "bias":
        t = plan * _bias(b.history)
    elif arm == "bias_category":
        t = plan * b.history.groupby("subcategory", sort=False)[["demand", "initial"]].apply(_bias)
    elif arm in FLAT:
        t = plan * FLAT[arm]
    else:
        raise ValueError(arm)
    return t.reindex(b.initial.index).astype(float)


def buy(arm: str, b: Info, true_demand: pd.Series | None = None) -> pd.Series:
    """The initial buy per category. `true_demand`: the referee's hidden demand, in the oracle arms only."""
    if arm in ("oracle", "oracle_x120"):
        return c.BUY_RATIO * (1.2 if arm == "oracle_x120" else 1.0) * true_demand.reindex(b.initial.index)
    if arm == "oracle_total":
        return b.initial * (c.BUY_RATIO * true_demand.sum() / b.initial.sum())
    t = forecast(arm, b)
    return t if arm.startswith("last_") else c.BUY_RATIO * t
