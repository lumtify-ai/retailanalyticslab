"""The arms (spec §3.4–3.5): every arm is the engine's `markdown(view) -> [O, 3]` hook (mainline /
outlet / online).

A decision module: it imports neither `perakende_veri`, the referee, the simulation nor the metrics; it
does not read the world's hidden fields (AST lock, `tests/test_leak.py`). The oracle's true inputs
(`OracleInput`) come as a constructor argument, as arrays; the `referee` measures them from the hidden
truth.

**Wrapper** (`Wrapper`, the base of every arm). On every call `base(view)` (Lumoda's markdown) is called
first: every column of the non-test options and the outlet column of the test options are its. The test
options' mainline and online columns are the arm's own internal state from the start (`rate`; 0 at
first): Lumoda's rate never lands there, so the arm knows its own rate history in full (`rate_history`,
Ruling R12). A rate is never taken back (new rate = max(old, decision)) and is fitted to the ladder from
above (`to_ladder`). Order:

1. **Floor** (if `floor` > 0; on every call, even when not a Monday): an option with
   `markdown_day ≤ day < exit_day` has a rate of at least `floor`. The engine treats the season
   markdown as a calendar event and calls the policy on a markdown day that is not a Monday too; on that
   call only this floor is applied.
2. **Decision** (Mondays only): for the test options in the window (`window day ≤ day < exit_day`)
   `decision(view, oo, rate) -> (new_rate [n], extra | None)`; `extra` carries the log columns
   (`forecast_sales`, `sellable`, `expected_left`; [n] arrays). The window is `source.decision_window`:
   free = the Monday of `max(markdown − 56, launch + 42)` (R9), calendar = `markdown_day` (no rounding).

Log (`log_table`): one row per (Monday, test option in the window); `option` the world option index,
`rate` that week's decision (floor and no-shallowing applied). An arm object is for one run only: if the
day goes back, `ValueError`.

**Arms.**

- `Uniform(base, test_idx, rate)`: the calendar window, floor = `rate`; the decision does not change the
  rate.
- `Rule(base, test_idx, alpha)`: the free window. Coverage = sellable stock (physical shelf + in transit +
  the DC stock of the option's SKUs + the units of its open orders) ÷ the in-stock-day rate of the last
  `RATE_DAYS` days (realised at today's price: per cell the sales of the in-stock days ÷ the number of
  in-stock days, summed over the option's cells; ONL included, outlet transfer excluded). If coverage ÷
  the days left (`exit − day`) > α the rate goes one step deeper (the first markdown starts this way too;
  at most one a week), otherwise it stays (Ruling R6: a single threshold). With a zero rate and stock the
  coverage is infinite; with zero stock it does not go deeper. Log: forecast sales =
  `min(X, rate × days left)` (the rule's own view: at today's rate).
- `Optimisation(base, test_idx, learnt, mode, eps)`: every Monday, for every option in the window, the
  horizon = from the decision day to `exit_day` (excluded), 7-day weeks (the last week may be short; its
  demand is the sum of its days). The `Forecaster` (ε̂ table `eps_promotion` or `eps_markdown` by `eps`;
  with the arm's rate history) gives the base demand, the sellable stock (shelf + in transit + DC + the
  open orders whose planned delivery is before the exit, R28; the same information as the rule's stock,
  but the rule also counts the ones planned after the exit, and its behaviour was not changed), the
  multiplier and the effective rate (at k = 0 the expected transaction discount, R11) and the returns
  share; the salvage is `Learnt.salvage`; the step of `model.solve`'s first week is applied. Mode (spec
  §3.4): `free` the free window, no floor; `calendar` the window is the markdown day, floor 30%;
  `no_early` the window is the markdown day, no floor; `floor` the free window, 30% from the markdown day.
  In a mode with a floor, in the weeks whose first day is not before the markdown day only the steps ≥
  the floor are allowed (`allowed`); the week containing the markdown day gets its floor on the markdown
  day's call itself.
- `Oracle(base, test_idx, learnt, oracle_input)`: `Optimisation(mode="free", eps="promotion")` with true inputs
  (spec §0/12). The base demand from the input's `base[day, cell]` (the expected daily demand before the
  price multiplier), the elasticity the input's cell ε: the DP's week × step price multiplier is the
  true-base-demand-weighted mean of the cell-day multipliers `(1 − max(r, promotion))^(−ε_cell)`
  (`Forecaster.multiplier` with [N] ε; like the promotion rates). The ε are not averaged first: the
  multiplier is convex in ε, so the multiplier of the mean ε would understate the demand lift at a deep
  step. Sellable stock, promotion, returns, salvage and transaction discount as in `Optimisation` (open
  information and what was learnt; the true demand only sets the DC share).

`parameters()` is the JSON-canonical dict that enters the run cache key: everything that changes the
behaviour (arm, window, floor, mode, ε source, α, uniform rate, `Learnt.identity()`, the oracle input's
identity, test options, stock buckets).
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from markdown_calendar import constants, model, source
from markdown_calendar.constants import CALENDAR_FLOOR, RATE_DAYS, STEPS, STOCK_BUCKETS
from markdown_calendar.forecast import Forecaster
from markdown_calendar.learning import Learnt

LOG_COLUMNS = ("day", "option", "rate", "forecast_sales", "sellable", "expected_left")
_EXTRA_COLUMNS = LOG_COLUMNS[3:]
MODES = ("free", "calendar", "no_early", "floor")
_MODE_WINDOW = {"free": "free", "calendar": "calendar", "no_early": "calendar", "floor": "free"}
_MODE_FLOOR = {"free": 0.0, "calendar": CALENDAR_FLOOR, "no_early": 0.0, "floor": CALENDAR_FLOOR}
EPS_SOURCES = ("promotion", "markdown")
_K = np.asarray(STEPS, dtype=float)
_WEEKDAY_0 = pd.Timestamp(constants.DAY_ZERO).weekday()
_MARGIN = 1e-9

Decision = Callable[[object, np.ndarray, np.ndarray], tuple[np.ndarray, dict | None]]


def to_ladder(rate) -> np.ndarray:
    """Fits every rate to the nearest ladder step at or above it (above 70%: 70%)."""
    rate = np.asarray(rate, dtype=float)
    return _K[np.minimum(np.searchsorted(_K, rate - _MARGIN, side="left"), len(_K) - 1)]


def is_monday(day: int) -> bool:
    return (int(day) + _WEEKDAY_0) % 7 == 0


def allowed(horizon: np.ndarray, markdown_day: int, floor: float) -> np.ndarray:
    """[T, K] the DP's permission mask: in the weeks whose first day is not before `markdown_day` only
    the steps ≥ `floor` (all if the floor is 0)."""
    start = np.asarray(horizon, dtype=np.int64)[::7]
    mask = np.ones((len(start), len(_K)), dtype=bool)
    if floor > 0:
        mask[start >= markdown_day] = _K >= floor - _MARGIN
    return mask


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------


class Wrapper:
    """The base of every arm (the module docstring). Without `decision` the subclass's `_decide`."""

    name = "wrapper"

    def __init__(self, base, test_idx, decision: Decision | None = None, *,
                 window: Literal["free", "calendar"] = "free", floor: float = 0.0):
        if window not in source.ARM_KINDS:
            raise ValueError(f"the window must be one of {source.ARM_KINDS}: {window!r}")
        self.base = base
        self.test_idx = np.unique(np.asarray(test_idx, dtype=np.int64))
        self.decision = decision if decision is not None else self._decide
        self.window = window
        self.floor = float(floor)
        self.rate = np.zeros(len(self.test_idx))
        self._position = {int(o): i for i, o in enumerate(self.test_idx)}
        self._history: list[list[tuple[int, float]]] = [[] for _ in self.test_idx]
        self._log: list[pd.DataFrame] = []
        self._last_day: int | None = None
        self._world_id = None
        self._cell_world = None

    def _decide(self, view, oo: np.ndarray, rate: np.ndarray) -> tuple[np.ndarray, dict | None]:
        return rate, None

    # ------------------------------------------------------------- call

    def _prepare(self, w) -> None:
        if self._world_id == id(w):
            return
        opt = w.options
        self._window = source.decision_window(opt, self.test_idx, self.window)
        self._markdown = opt["markdown_day"].to_numpy(dtype=np.int64)[self.test_idx]
        self._exit = opt["exit_day"].to_numpy(dtype=np.int64)[self.test_idx]
        self._list = opt["list_price"].to_numpy(dtype=float)[self.test_idx]
        self._world_id = id(w)

    def __call__(self, view) -> np.ndarray:
        d = int(view.day)
        if self._last_day is not None and d < self._last_day:
            raise ValueError(f"the day went back ({self._last_day} -> {d}): build a new arm for every run")
        self._last_day = d
        new = np.array(self.base(view), dtype=float, copy=True)
        self._prepare(view.world)
        rate = self.rate.copy()
        if self.floor > 0:
            fl = (d >= self._markdown) & (d < self._exit)
            rate = np.where(fl, np.maximum(rate, to_ladder(self.floor)), rate)
        if is_monday(d):
            i = np.flatnonzero((d >= self._window) & (d < self._exit))
            if len(i):
                decision, extra = self.decision(view, self.test_idx[i], rate[i].copy())
                rate[i] = np.maximum(rate[i], to_ladder(decision))
                self._record(d, i, rate[i], extra)
        for j in np.flatnonzero(rate != self.rate):
            self._history[j].append((d, float(rate[j])))
        self.rate = rate
        new[self.test_idx, 0] = rate
        new[self.test_idx, 2] = rate
        return new

    def _record(self, d: int, i: np.ndarray, rate: np.ndarray, extra: dict | None) -> None:
        row = {"day": np.full(len(i), d, dtype=np.int64), "option": self.test_idx[i].copy(),
               "rate": rate.astype(float)}
        for s in _EXTRA_COLUMNS:
            row[s] = np.full(len(i), np.nan) if extra is None else np.asarray(extra[s], dtype=float)
        self._log.append(pd.DataFrame(row))

    # ------------------------------------------------------------- outputs

    def rate_history(self, o: int) -> tuple[np.ndarray, np.ndarray]:
        """The mainline/online rate changes of test option `o` (world index): (days, rates); a rate holds
        from that day on, 0 before the first change (Ruling R12; `Forecaster(rate_history=)`)."""
        k = self._history[self._position[int(o)]]
        return (np.array([a for a, _ in k], dtype=np.int64), np.array([b for _, b in k], dtype=float))

    def log_table(self) -> pd.DataFrame:
        if not self._log:
            empty = {s: pd.Series(dtype=np.int64 if s in ("day", "option") else float) for s in LOG_COLUMNS}
            return pd.DataFrame(empty)
        return pd.concat(self._log, ignore_index=True)[list(LOG_COLUMNS)]

    def parameters(self) -> dict:
        return {"arm": self.name, "window": self.window, "floor": float(self.floor),
                "test_options": [int(o) for o in self.test_idx]}

    # ------------------------------------------------------------- helpers

    def _cell_structure(self, w):
        """The test options' cells (outlet transfer excluded; ONL included): (cell [n], option position
        [n], online [n]) and their SKUs (sku [m], option position [m]); once per world."""
        if self._cell_world == id(w):
            return self._cell_cache
        co = np.asarray(w.cell_option, dtype=np.int64)
        c = np.flatnonzero(np.isin(co, self.test_idx) & ~np.asarray(w.cell_outlet_transfer, dtype=bool))
        position = np.searchsorted(self.test_idx, co[c])
        so = np.asarray(w.sku_option, dtype=np.int64)
        s = np.flatnonzero(np.isin(so, self.test_idx))
        self._cell_cache = (c, position, np.asarray(w.cell_online, dtype=bool)[c], s,
                            np.searchsorted(self.test_idx, so[s]))
        self._cell_world = id(w)
        return self._cell_cache


# ---------------------------------------------------------------------------
# Uniform and rule
# ---------------------------------------------------------------------------


class Uniform(Wrapper):
    """The same rate for all, from the markdown day to the exit (the flat markdown baseline)."""

    name = "uniform"

    def __init__(self, base, test_idx, rate: float):
        if not np.isclose(_K, rate).any() or rate <= 0:
            raise ValueError(f"the uniform rate must be a ladder step above zero: {rate}")
        super().__init__(base, test_idx, window="calendar", floor=float(rate))

    def _decide(self, view, oo, rate):
        n = len(oo)
        return rate, {"forecast_sales": np.full(n, np.nan), "sellable": _sellable(self, view)[
            np.searchsorted(self.test_idx, oo)], "expected_left": np.full(n, np.nan)}

    def parameters(self) -> dict:
        return {**super().parameters(), "rate": float(self.floor)}


def _sellable(arm: Wrapper, view) -> np.ndarray:
    """[len(test_idx)] physical shelf + in transit + SKU DC stock + open-order units."""
    c, position, online, s, s_position = arm._cell_structure(view.world)
    n = len(arm.test_idx)
    shelf = np.where(online, 0.0, np.maximum(np.asarray(view.store_stock, float)[c], 0)
                     + np.maximum(np.asarray(view.in_transit, float)[c], 0))
    X = np.bincount(position, shelf, minlength=n)
    X += np.bincount(s_position, np.maximum(np.asarray(view.dc_stock, float)[s], 0), minlength=n)
    for order in view.open_orders:
        j = arm._position.get(int(order["option"]))
        if j is not None:
            X[j] += float(np.sum(order["units"]))
    return X


class Rule(Wrapper):
    """The coverage rule (the module docstring; spec §3.4, article 3)."""

    name = "rule"

    def __init__(self, base, test_idx, alpha: float):
        if not alpha > 0:
            raise ValueError(f"alpha must be positive: {alpha}")
        super().__init__(base, test_idx, window="free")
        self.alpha = float(alpha)

    def sales_rate(self, view) -> np.ndarray:
        """[len(test_idx)] the daily in-stock-day rate (the last `RATE_DAYS` days, at today's price)."""
        c, position, _on, _s, _sp = self._cell_structure(view.world)
        d = int(view.day)
        start = max(0, d - RATE_DAYS)
        st = np.asarray(view.in_stock_history[start:d, c], dtype=bool)
        sales = np.where(st, np.asarray(view.sales_history[start:d, c], dtype=float), 0.0).sum(0)
        days = st.sum(0)
        r = np.divide(sales, days, out=np.zeros(len(c)), where=days > 0)
        return np.bincount(position, r, minlength=len(self.test_idx))

    def _decide(self, view, oo, rate):
        j = np.searchsorted(self.test_idx, oo)
        X = _sellable(self, view)[j]
        v = self.sales_rate(view)[j]
        left = (self._exit[j] - int(view.day)).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            coverage = np.where(v > 0, X / v, np.where(X > 0, np.inf, 0.0))
        deeper = coverage > self.alpha * left
        next_step = _K[np.minimum(np.searchsorted(_K, rate + _MARGIN, side="left"), len(_K) - 1)]
        forecast = np.minimum(X, v * left)
        return np.where(deeper, next_step, rate), {"forecast_sales": forecast, "sellable": X,
                                                   "expected_left": X - forecast}

    def parameters(self) -> dict:
        return {**super().parameters(), "alpha": self.alpha, "rate_days": RATE_DAYS}


# ---------------------------------------------------------------------------
# Optimisation and the oracle
# ---------------------------------------------------------------------------


class Optimisation(Wrapper):
    """Forecast + weekly DP + rolling horizon (the module docstring; spec §3.2–3.4)."""

    name = "optimisation"

    def __init__(self, base, test_idx, learnt: Learnt,
                 mode: Literal["free", "calendar", "no_early", "floor"],
                 eps: Literal["promotion", "markdown"]):
        if mode not in MODES:
            raise ValueError(f"the mode must be one of {MODES}: {mode!r}")
        if eps not in EPS_SOURCES:
            raise ValueError(f"eps must be one of {EPS_SOURCES}: {eps!r}")
        super().__init__(base, test_idx, window=_MODE_WINDOW[mode], floor=_MODE_FLOOR[mode])
        self.learnt = learnt
        self.mode = mode
        self.eps = eps
        table = learnt.eps_promotion if eps == "promotion" else learnt.eps_markdown
        self.forecaster = Forecaster(learnt, self.test_idx, eps=table, rate_history=self.rate_history)

    def _demand(self, view, o: int, horizon: np.ndarray):
        """(cells [N], d [T, N], ε (a number or [N]), cell-day weight [U, N] or None)."""
        cell, d = self.forecaster.base_demand(view, o, horizon)
        return cell, d, self.forecaster.option_eps(view, o), None

    def _decide(self, view, oo, rate):
        t = self.forecaster
        n = len(oo)
        new = rate.copy()
        extra = {s: np.zeros(n) for s in _EXTRA_COLUMNS}
        day = int(view.day)
        for i, o in enumerate(oo):
            j = self._position[int(o)]
            horizon = np.arange(day, self._exit[j])
            cell, d, eps, weight = self._demand(view, int(o), horizon)
            X0, share = t.sellable(view, int(o), cell, d)
            extra["sellable"][i] = X0
            if X0 <= 0:
                continue
            multiplier, effective = t.multiplier(view, int(o), horizon, eps, weight=weight)
            z = model.solve(d, share, X0, float(self._list[j]), multiplier, effective,
                            model.ladder_index(float(rate[i])),
                            allowed(horizon, int(self._markdown[j]), self.floor),
                            t.return_share(view, int(o), cell, d), float(self.learnt.salvage))
            new[i] = _K[z.steps[0]]
            extra["forecast_sales"][i] = float(z.expected_sales.sum())
            extra["expected_left"][i] = z.expected_left
        return new, extra

    def parameters(self) -> dict:
        return {**super().parameters(), "mode": self.mode, "eps": self.eps,
                "learnt": self.learnt.identity(), "buckets": STOCK_BUCKETS}


@dataclass(frozen=True, eq=False)
class OracleInput:
    """The oracle's true inputs (the `referee` measures them from the hidden truth; the policy sees only
    these arrays).

    cell [C] int64: world cell indexes (the test options' cells); days [U] int64: increasing day indexes
    (the horizon days); base [U, C]: the expected cell-day base demand (before the price multiplier);
    eps [C]: the cell elasticity. The arrays are copied and made read-only."""

    cell: np.ndarray
    days: np.ndarray
    base: np.ndarray
    eps: np.ndarray

    def __post_init__(self):
        arrays = {"cell": np.asarray(self.cell, dtype=np.int64),
                  "days": np.asarray(self.days, dtype=np.int64),
                  "base": np.asarray(self.base, dtype=float), "eps": np.asarray(self.eps, dtype=float)}
        C, U = len(arrays["cell"]), len(arrays["days"])
        if arrays["cell"].ndim != 1 or arrays["days"].ndim != 1 or arrays["base"].shape != (U, C) \
                or arrays["eps"].shape != (C,):
            raise ValueError(f"OracleInput shapes inconsistent: cell {arrays['cell'].shape}, days "
                             f"{arrays['days'].shape}, base {arrays['base'].shape}, eps "
                             f"{arrays['eps'].shape}")
        if len(np.unique(arrays["cell"])) != C or (np.diff(arrays["days"]) <= 0).any():
            raise ValueError("OracleInput: the cells must be unique, the days increasing")
        for name, x in arrays.items():
            x = x.copy()
            x.flags.writeable = False
            object.__setattr__(self, name, x)
        order = np.argsort(arrays["cell"], kind="stable")
        object.__setattr__(self, "_order", order)
        object.__setattr__(self, "_ordered", arrays["cell"][order])

    def identity(self) -> str:
        """A content digest (sha256, the first 16 hex digits): the arrays' type, shape and bytes."""
        h = hashlib.sha256()
        for name in ("cell", "days", "base", "eps"):
            x = np.ascontiguousarray(getattr(self, name))
            h.update(f"{name}:{x.dtype.str}:{x.shape}\0".encode())
            h.update(x.tobytes())
        return h.hexdigest()[:16]

    def columns(self, cell: np.ndarray) -> np.ndarray:
        """The `base`/`eps` column indexes of world cells; a missing cell `ValueError`."""
        i = np.minimum(np.searchsorted(self._ordered, cell), len(self._ordered) - 1)
        if len(self._ordered) == 0 or (self._ordered[i] != cell).any():
            raise ValueError("some of the option's cells are not in the oracle input")
        return self._order[i]

    def rows(self, days: np.ndarray) -> np.ndarray:
        """The `base` row indexes of the days; a missing day `ValueError`."""
        i = np.minimum(np.searchsorted(self.days, days), max(len(self.days) - 1, 0))
        if len(self.days) == 0 or (self.days[i] != days).any():
            raise ValueError("some days of the horizon are not in the oracle input")
        return i


class Oracle(Optimisation):
    """`Optimisation(mode="free", eps="promotion")` with the true demand and elasticity (the module
    docstring; spec §0/12)."""

    name = "oracle"

    def __init__(self, base, test_idx, learnt: Learnt, oracle_input: OracleInput):
        super().__init__(base, test_idx, learnt, mode="free", eps="promotion")
        self.oracle_input = oracle_input

    def _demand(self, view, o: int, horizon: np.ndarray):
        cell = self.forecaster.cells(view, o)
        daily = self.oracle_input.base[np.ix_(self.oracle_input.rows(horizon), self.oracle_input.columns(cell))]
        eps = self.oracle_input.eps[self.oracle_input.columns(cell)]          # [N] cell ε (not averaged)
        d = np.add.reduceat(daily, np.arange(0, len(horizon), 7), axis=0) if len(horizon) else daily[:0]
        return cell, d, eps, daily

    def parameters(self) -> dict:
        return {**super().parameters(), "oracle_input": self.oracle_input.identity()}
