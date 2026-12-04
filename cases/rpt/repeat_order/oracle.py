"""The oracle arm: the RPT decision that knows the run's demand ("had the information
been complete").

`Oracle(true_demand, base, learnt)` is a `policy.ArmRPT` (its own decision for the game
options, Lumoda for the others). The true demand is an argument: the hidden truth of an
engine run (`repeat_order.engine.Run.truth`: date, product_id, demand; cell-day). On the
first decision Monday (h = 2) it evaluates every option h' ∈ 2…6 with that demand and
the true delivery delay (the world's hidden RPT deviation), and plans the most
profitable one; the same lead time and MOQ. The stock flow is chain-level; it does not
know the stock stuck between stores — not an upper bound, the "had the information
been complete" arm. In v4 the demand depends on the price (markdown is endogenous),
so what the oracle knows is the given run's demand.

LEAK. This module sees the hidden truth; that is why it is outside `policy` (`policy`
does not import it; the leak scan is transitive, `tests/test_leak.py`).
"""

import hashlib

import numpy as np
import pandas as pd

from . import quantity, snapshot
from .policy import GAME_SEASONS, WEEKS, ArmRPT, Learnt


def demand_digest(true_demand: pd.DataFrame) -> str:
    """A digest of the true demand table (for the run cache key)."""
    d = true_demand[["date", "product_id", "demand"]]
    h = pd.util.hash_pandas_object(d, index=False).to_numpy()
    return hashlib.sha256(h.tobytes()).hexdigest()[:20]


class Oracle(ArmRPT):
    """The arm that knows the true demand and the true delivery delay."""

    name = "oracle"

    def __init__(self, true_demand: pd.DataFrame, base, learnt: Learnt, weeks=WEEKS,
                 game_seasons=GAME_SEASONS, demand_identity: str | None = None):
        super().__init__(base, game_seasons)
        self.true_demand = true_demand
        self.learnt = learnt
        self.weeks = tuple(int(h) for h in weeks)
        self.demand_identity = demand_identity or demand_digest(true_demand)
        self.plan: dict = {}          # option → (day, units)
        self.cum = None

    def _reset(self) -> None:
        super()._reset()
        self.plan = {}
        self.cum = None

    def parameters(self) -> dict:
        return {**super().parameters(), "weeks": list(self.weeks), "demand": self.demand_identity,
                "p_md": self.learnt.parameters()["p_md"]}

    def _build(self, g) -> None:
        """Option × day true demand, cumulative ([day + 1, O]; game options only)."""
        w = g.world
        self.idx = snapshot.CellIndex.build(w)
        day0 = pd.Timestamp(g.date).normalize() - pd.Timedelta(days=int(g.day))
        product_opt = pd.Series(np.asarray(w.sku_option), index=w.products["product_id"].astype(str))
        d = self.true_demand
        o = product_opt.reindex(d["product_id"].astype(str)).to_numpy()
        day = (pd.to_datetime(d["date"]) - day0).dt.days.to_numpy()
        keep = self.in_game[o] & (day >= 0)
        O = len(w.options)
        D = int(day[keep].max()) + 1 if keep.any() else 1
        T = np.zeros((D, O))
        np.add.at(T, (day[keep], o[keep]), d["demand"].to_numpy(float)[keep])
        self.cum = np.vstack([np.zeros((1, O)), np.cumsum(T, axis=0)])

    def _window(self, o, start, end) -> float:
        D = self.cum.shape[0] - 1
        start, end = min(max(start, 0), D), min(max(end, 0), D)
        return float(self.cum[end, o] - self.cum[start, o]) if end > start else 0.0

    def _plan(self, g, o: int) -> None:
        w = g.world
        opt = w.options
        lan, md, ex = int(self.launch[o]), int(self.markdown[o]), int(opt.at[o, "exit_day"])
        L = int(self.L[o])
        p, c = float(opt.at[o, "list_price"]), float(opt.at[o, "cost_price"])
        pm = float(self.learnt.p_md[self.option_id[o]])
        moq = int(self.moq[o])
        hc = self.idx.cells[o]
        ip = (np.asarray(g.dc_stock)[self.idx.skus[o]].sum() + np.asarray(g.store_stock)[hc].sum()
              + np.asarray(g.in_transit)[hc].sum()
              + sum(int(np.sum(s["units"])) for s in g.open_orders if s["option"] == o))
        best = (0.0, None, 0)
        for hh in self.weeks:
            day = lan + 7 * hh
            if day < g.day:
                continue
            arrival = day + 7 * L + int(w.rpt_deviation[o, 0])
            B = self._window(o, g.day, arrival)
            Xfp = self._window(o, arrival, md)
            Xmd = self._window(o, max(arrival, md), ex)
            C0 = max(ip - B, 0.0)
            F = max(Xfp - C0, 0.0)
            M = max(Xmd - max(C0 - Xfp, 0.0), 0.0)
            Q = F + (M if pm > c else 0.0)
            if Q <= 0:
                continue
            Q = quantity.round_to_moq(Q, moq)
            fp = min(Q, F)
            profit = p * fp + pm * min(Q - fp, M) - c * Q
            if profit > best[0]:
                best = (profit, day, Q)
        if best[1] is not None:
            self.plan[o] = (best[1], best[2])

    def decide(self, g, candidates):
        if self.cum is None:
            self._build(g)
        result = {}
        for o in candidates:
            o = int(o)
            h = (g.day - self.launch[o]) // 7
            if o not in self.plan and h == self.weeks[0]:
                self._plan(g, o)
            if o in self.plan and self.plan[o][0] == g.day:
                result[o] = int(self.plan[o][1])
                self._record(g, o, int(self.plan[o][1]))
        return result
