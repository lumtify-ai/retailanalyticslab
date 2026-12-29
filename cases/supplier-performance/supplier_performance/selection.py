"""The choice: one supplier for every decision option. A cost table [option, supplier] + capacity → an integer programme.

Total cost (per 1 TRY of the product's value):

    like-for-like price ÷ (1 − defect rate)  +  delay × loss per day  −  what the repeat order returned in the past (origin × wave)

A rule sees only the published records before the decision day and what the planner knows (capacity, the plan, the calendar).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from supplier_performance import constants as c
from supplier_performance import data
from supplier_performance.scorecard import LikeForLikePrice, raw_price, score, scorecard, specialist

ARMS = ("raw", "score", "narrow", "wide", "total", "total_narrow", "domestic")      # with the published information
HEADLINE = "total"


@dataclass
class Info:
    """What is known on the decision day."""

    suppliers: pd.DataFrame
    scorecard: pd.DataFrame
    price: LikeForLikePrice
    models: pd.DataFrame
    repeat: pd.DataFrame
    speed: pd.DataFrame      # [origin × wave] the repeat order's net gain ÷ the value of the initial buy
    late: float              # the loss per day late, on the same scale (an upper limit)


def value_of_speed(r: pd.DataFrame) -> pd.DataFrame:
    """[origin × wave] Σ(what the repeat order returned − what it cost) ÷ Σ value of the initial buy. An option with no repeat order
    is in the denominator."""
    d = r.assign(gain=r["extra_units"] * r["extra_price"] - r["repeat"] * r["cost"], initial_value=r["initial"] * r["cost"])
    g = d.groupby(["origin", "wave"])[["gain", "initial_value"]].sum()
    return (g["gain"] / g["initial_value"]).unstack("wave")


def learn(con, T: str = c.DECISION_DATE) -> Info:
    sup, d, m = data.suppliers(con), data.deliveries(con, T), data.models(con, T)
    r = data.repeat_history(con, T)
    return Info(sup, scorecard(d, sup), LikeForLikePrice(m, sup), m, r, value_of_speed(r), data.cost_of_markdown(con, T)["per_day"])


def speed_table(b: "Info", opt: pd.DataFrame) -> np.ndarray:
    """[n, S] the expected return of the repeat order, per 1 TRY of the initial buy. The Outlet line gets no repeat order."""
    d = b.speed.reindex(b.suppliers["origin"]).fillna(0.0)
    return np.where((opt["line"] == "Collection").to_numpy()[:, None], d[opt["wave"]].to_numpy().T, 0.0)


def proven(b: Info, opt: pd.DataFrame) -> np.ndarray:
    """[n, S] has the supplier made at least `MIN_MODELS` models in this subcategory."""
    n = b.models.groupby(["subcategory", "supplier_id"]).size()
    return np.array([[n.get((a, t), 0) >= c.MIN_MODELS for t in b.suppliers["supplier_id"]] for a in opt["subcategory"]])


def cost(b: Info, opt: pd.DataFrame, with_speed: bool, multiplier=None, defect=None, overrun=None) -> np.ndarray:
    """[n, S] the total cost. `multiplier`, `defect`, `overrun`, when given (the oracle arms), take the place of what was learnt."""
    multiplier = b.price.multiplier(opt["subcategory"]) if multiplier is None else multiplier
    defect = b.scorecard["defect_rate"].to_numpy() if defect is None else defect
    overrun = initial_overrun(b) if overrun is None else overrun
    x = multiplier / (1 - defect) + b.late * overrun
    return x - speed_table(b, opt) if with_speed else x


def initial_overrun(b: Info) -> np.ndarray:
    return b.scorecard["overrun_days"].to_numpy()


def arm_cost(name: str, b: Info, opt: pd.DataFrame, truth: dict | None = None) -> np.ndarray:
    """[n, S]; a supplier that is not a candidate is +infinity."""
    narrow = proven(b, opt)
    wide = narrow | specialist(b.suppliers, opt["subcategory"])
    S = len(b.suppliers)
    if name == "raw":
        return np.broadcast_to(raw_price(b.models, b.suppliers), (len(opt), S)).copy()
    if name == "score":
        return np.where(narrow, -score(b.scorecard, b.models, b.suppliers), np.inf)
    if name in ("narrow", "wide"):
        return np.where(narrow if name == "narrow" else wide, cost(b, opt, False), np.inf)
    if name in ("total", "total_narrow"):
        return np.where(wide if name == "total" else narrow, cost(b, opt, True), np.inf)
    if name == "domestic":
        return np.where((b.suppliers["origin"] == "Domestic").to_numpy(), cost(b, opt, False), 1 + cost(b, opt, False))
    if name in ("oracle_price", "oracle_total"):
        return cost(b, opt, name == "oracle_total", **truth)
    raise ValueError(name)


def assign(x: np.ndarray, value: np.ndarray, demand: np.ndarray, season: np.ndarray, capacity: np.ndarray, lumoda: np.ndarray) -> np.ndarray:
    """[n] supplier: Σ value × cost at its smallest, inside each season's capacity. Lumoda's choice is always a candidate; where it
    already goes over a capacity, that capacity stays open by as much (so Lumoda's own assignment is always a feasible answer)."""
    x = np.where(np.isnan(x), np.inf, x)
    chosen = lumoda.copy()
    for z in np.unique(season):
        i = np.flatnonzero(season == z)
        S = x.shape[1]
        own = x[i, lumoda[i]]
        limited = x[i].copy()
        # A current supplier whose cost cannot be worked out stays as the last resort.
        fallback = np.where(np.isfinite(own), own, 1e3)
        limited[np.arange(len(i)), lumoda[i]] = fallback
        a, s = np.nonzero(np.isfinite(limited))
        w = (value[i][a] / value[i].mean()) * limited[a, s]
        k = np.arange(len(a))
        cap = np.maximum(capacity, np.bincount(lumoda[i], weights=demand[i], minlength=S))
        scale = demand[i].mean()
        r = milp(w, integrality=np.ones(len(a)), bounds=Bounds(0, 1), constraints=[
            LinearConstraint(coo_array((np.ones(len(a)), (a, k)), shape=(len(i), len(a))), 1, 1),
            LinearConstraint(coo_array((demand[i][a] / scale, (s, k)), shape=(S, len(a))), -np.inf, cap / scale)],
            options={"mip_rel_gap": 1e-3, "node_limit": 2000})
        if r.x is None:
            raise RuntimeError(f"{z}: the assignment could not be solved ({r.message})")
        pick = r.x > 0.5
        chosen[i[a[pick]]] = s[pick]
    return chosen
