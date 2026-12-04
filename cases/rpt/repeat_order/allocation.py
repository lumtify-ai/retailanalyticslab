"""Allocation rules from the DC to the stores when an RPT arrives (the v4 replenishment
hook).

Four rules (`RULES`), each the v4 engine's `replenishment(g) -> [C] request` hook; a
new object is built for every run (`RULES[k](base, curves_exit)`):

    a   current      Lumoda's current replenishment (`base`, v4
                     `lumoda_replenishment`): a 28-day plan target + a dead-stock gate.
                     A cell left without stock cannot sell, when it cannot sell its
                     28-day rate looks zero, a cell with a zero rate gets no goods.
    b   in-stock-day rate: the sales of the cell's last (at most) 28 IN-STOCK days,
                     carried to today with the life-cycle curve (level a_c = sales ÷ Σ
                     curve weight, target = a_c × the curve weight of the next 28 days);
                     request = target − store stock − in transit. A cell with no
                     in-stock day falls back to the current rule; a cell that did not
                     sell while in stock (truly dead) gets nothing.
    c   relaunch:    on the first Monday the RPT is seen to have arrived, the arriving
                     units are allocated like an initial allocation — the SKU's store
                     shares from the in-stock-day adjusted rate of the option's first
                     three weeks (an out-of-stock cell by the plan's share). "Fill up to
                     the share": store stock + in transit + arriving are split by the
                     shares, request = share − stock − in transit. Later Mondays (b).
    d   (c) + hold-back: 30% of the arriving units stay in the DC and go out with (b)
                     the next Monday.

ATTRIBUTABILITY. The rules apply only to the game seasons' Collection options whose RPT
HAS ARRIVED; every other cell is allocated with the current rule. In an arm without
RPT, (b), (c), (d) give exactly the current rule's result
(`test_rules_without_rpt_have_no_effect`). The difference comes only from the RPT's
allocation.

THE RPT'S ARRIVAL. The v4 view does not carry the actual delivery day. Every Monday the
rule follows the open RPT orders (`open_orders`, kind `repeat`): an order that drops
from the list has been delivered (the goods entered the DC that day). The arriving
units per SKU are `arriving_units` = min(order units, DC stock) × (1 − hold-back). The
view does not carry the quality rejection: if the DC holds less than the order
(rejection, online sales after delivery) the DC is the limit; if the DC holds a spare
of the option the rejection is not deducted and the whole order counts as arrived (the
relaunch asks for the rejected units more; the engine does not send what the DC does
not hold, `orantili_kes`).

RUNS. The object resets its state at the start of every run (when the world changes
or the day goes back): the same object can be used in two runs, the log is the last
run's.

LEAK. Only the view and the world's public fields (assortment structure, plan, option
fields) are read; the generator is not imported: Lumoda's rule is an argument
(`repeat_order.engine.lumoda("replenishment")`).
"""

import functools

import numpy as np
import pandas as pd

from . import snapshot
from .policy import content_hash

GAME_SEASONS = ("AW24", "SS25")
WINDOW_IN_STOCK_DAYS = 28
TARGET_DAYS = 28
LAUNCH_WEEKS = 3
HOLD_BACK_SHARE = 0.30
REPEAT = "repeat"


def daily_weight(curve_exit, wave: int, n_days: int) -> np.ndarray:
    """The relative demand weight per day from launch (the exit curve: the demand lift
    of the markdown included). 0 where the curve ends."""
    share = curve_exit._row((wave,))
    b = np.zeros(n_days)
    n = min(n_days, 7 * len(share))
    b[:n] = np.repeat(share / 7.0, 7)[:n]
    return b


def rate_target(S: np.ndarray, F: np.ndarray, beta_past: np.ndarray, beta_ahead: float,
                window: int = WINDOW_IN_STOCK_DAYS):
    """The core of rule (b), a pure function.

    S, F        [day, cell] sales and in-stock flag (launch to today)
    beta_past   [day] curve weight; beta_ahead the total weight of the target horizon
                ahead
    Returns: (target units [cell], has information [cell]).
    """
    if S.shape[0] == 0:
        return np.zeros(S.shape[1]), np.zeros(S.shape[1], dtype=bool)
    Fi = F.astype(np.int64)
    back = np.cumsum(Fi[::-1], axis=0)[::-1]
    mask = (Fi == 1) & (back <= window)
    s = (S * mask).sum(axis=0)
    weight = (mask * beta_past[:, None]).sum(axis=0)
    has = mask.any(axis=0) & (weight > 0)
    level = np.divide(s, weight, out=np.zeros(S.shape[1]), where=has)
    return level * beta_ahead, has


def arriving_units(order: int, dc: int, hold_back: float = 0.0) -> int:
    """The units to allocate on arrival: min(order, DC) × (1 − hold-back), rounded
    (module note: with a spare in the DC the quality rejection is not deducted)."""
    return int(round(min(int(order), max(int(dc), 0)) * (1 - hold_back)))


def largest_remainder(total: int, shares: np.ndarray) -> np.ndarray:
    """Splits `total` units into integers by the shares (largest remainder; on a tie the
    earlier index; a copy of v4 `plan.en_buyuk_kalan`, locked by a test)."""
    shares = np.asarray(shares, dtype=float)
    if total <= 0 or shares.sum() <= 0:
        return np.zeros(len(shares), dtype=np.int64)
    target = total * shares / shares.sum()
    whole = np.floor(target).astype(np.int64)
    left = int(total - whole.sum())
    if left > 0:
        idx = np.lexsort((np.arange(len(shares)), -(target - whole)))
        whole[idx[:left]] += 1
    return whole


class RPTAllocation:
    """The v4 `replenishment` hook: `base` (Lumoda) + the rule itself for the game
    options whose RPT has arrived. `curves_exit`: season → the exit curve (`Curve`,
    target "exit")."""

    def __init__(self, base, curves_exit: dict, rule: str = "b", game_seasons=GAME_SEASONS,
                 hold_back: float | None = None):
        if rule not in RULE_NAMES:
            raise ValueError(f"the rule must be one of {RULE_NAMES}: {rule!r}")
        self.base = base
        self.curves_exit = dict(curves_exit)
        self.rule = rule
        self.game_seasons = tuple(game_seasons)
        self.hold_back = (HOLD_BACK_SHARE if rule == "d" else 0.0) if hold_back is None else float(hold_back)
        self._world = None
        self._last_day = None
        self._reset()

    def _reset(self) -> None:
        self.pending: dict = {}       # (option, order day) → a copy of the open RPT order
        self.arrived: set = set()     # options whose RPT has arrived
        self.events: list = []        # (day, option, event, units)

    def _run_start(self, g) -> None:
        """A new run (the world changed or the day went back): reset the state; set the
        world up again if it changed."""
        if self._world is not g.world or self._last_day is None or g.day <= self._last_day:
            if self._world is not g.world:
                self._prepare(g.world)
            self._reset()
        self._last_day = int(g.day)

    def parameters(self) -> dict:
        """The definition that enters the run cache key (`engine.run` adds it itself:
        `engine.policy_identity`)."""
        return {"rule": self.rule, "hold_back": self.hold_back, "game_seasons": list(self.game_seasons),
                "curves_exit": content_hash(self.curves_exit)}

    def _prepare(self, w) -> None:
        self._world = w
        opt = w.options
        self.idx = snapshot.CellIndex.build(w)
        in_game = ((opt["line"] == "Collection").to_numpy()
                   & opt["season_code"].isin(self.game_seasons).to_numpy())
        self.in_game = set(int(o) for o in np.flatnonzero(in_game))
        self.launch = opt["launch_day"].to_numpy()
        self.exit = opt["exit_day"].to_numpy()
        allocated = ~np.asarray(w.cell_online) & ~np.asarray(w.cell_outlet_transfer)
        self.cells = {o: self.idx.cells[o][allocated[self.idx.cells[o]]] for o in self.in_game}
        self.beta = {}
        for o in (self.in_game if self.rule != "a" else ()):
            e = self.curves_exit[opt.at[o, "season_code"]]
            self.beta[o] = daily_weight(e, int(opt.at[o, "wave"]),
                                        int(self.exit[o] - self.launch[o]) + TARGET_DAYS)

    def _rate_rule(self, g, o: int, request: np.ndarray) -> None:
        c = self.cells[o]
        lan = int(self.launch[o])
        if g.day <= lan or not len(c):
            return
        S = np.asarray(g.sales_history)[lan:g.day, c].astype(float)
        F = np.asarray(g.in_stock_history)[lan:g.day, c]
        b = self.beta[o]
        n = g.day - lan
        target, has = rate_target(S, F, b[:n], b[n:n + TARGET_DAYS].sum())
        at_hand = np.asarray(g.store_stock)[c] + np.asarray(g.in_transit)[c]
        new = np.maximum(np.rint(target).astype(np.int64) - at_hand, 0)
        request[c] = np.where(has, new, request[c])

    def _relaunch(self, g, o: int, order: dict, request: np.ndarray) -> int:
        """Splits the arriving units like an initial allocation; returns the total
        request allocated."""
        w = g.world
        c = self.cells[o]
        lan = int(self.launch[o])
        plan = np.asarray(w.forward_plan(lan, 7 * LAUNCH_WEEKS))[c] + 1e-9
        _, _, rate = snapshot.adjusted(g, c, plan, lan, min(lan + 7 * LAUNCH_WEEKS, g.day))
        share = np.where(rate > 0, rate, 0.0)
        sku_c = np.asarray(w.cell_sku)[c]
        stock = np.asarray(g.store_stock)[c] + np.asarray(g.in_transit)[c]
        dc = np.asarray(g.dc_stock)
        total = 0
        for s, units in zip(np.asarray(order["skus"]), np.asarray(order["units"])):
            arriving = arriving_units(int(units), int(dc[s]), self.hold_back)
            m = sku_c == s
            if not m.any() or arriving <= 0:
                continue
            p = share[m] if share[m].sum() > 0 else plan[m]
            target = largest_remainder(int(stock[m].sum()) + arriving, p)
            new = np.maximum(target - stock[m], 0)
            request[c[m]] = new
            total += int(new.sum())
        return total

    def __call__(self, g) -> np.ndarray:
        self._run_start(g)
        request = np.asarray(self.base(g), dtype=np.int64).copy()
        if self.rule == "a":
            return request
        open_ = {(int(s["option"]), int(s["order_day"])): s for s in g.open_orders
                 if s["kind"] == REPEAT and int(s["option"]) in self.in_game}
        newly = [s for k, s in self.pending.items() if k not in open_]
        self.pending = open_
        for s in newly:
            self.arrived.add(int(s["option"]))
            self.events.append((g.day, int(s["option"]), "arrival", int(np.sum(s["units"]))))
        for o in sorted(self.arrived):
            if g.day < self.exit[o]:
                self._rate_rule(g, o, request)
        if self.rule in ("c", "d"):
            for s in newly:
                o = int(s["option"])
                if g.day < self.exit[o]:
                    n = self._relaunch(g, o, s, request)
                    self.events.append((g.day, o, "relaunch", n))
        return request

    def log_table(self) -> pd.DataFrame:
        """The events (the engine stores them with the run): day, option, event
        (arrival / relaunch), units."""
        return pd.DataFrame(self.events, columns=["day", "option", "event", "units"])


RULE_NAMES = ("a", "b", "c", "d")
RULES = {k: functools.partial(RPTAllocation, rule=k) for k in RULE_NAMES}
