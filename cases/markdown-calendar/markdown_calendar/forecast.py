"""Forecast: on a decision Monday, a test option's full-price base demand per cell × remaining week,
its sellable stock and its price multipliers (spec §3.2). The inputs of `model.solve` (`d`, `w`, `X0`,
`multiplier`, `effective_rate`, `returns`) come from here.

A decision module: it imports neither `perakende_veri` nor the measurement side; it reads the fields of
the English `View` and only the world's public fields (`initial_allocation.engine.World`, the engine's
`VIEW_FIELDS`): `options`, `products`, `stores`, `promotions`, `calendar`, `cell_store`, `cell_sku`,
`cell_option`, `cell_online`, `cell_outlet_transfer`, `sku_size_share`. The promotion rate is
recomputed from the open `promotion` table with the engine's rule (`promotion_rates`; a test makes it
equal to the engine's); the world's precomputed promotion calendar is not in the public list and is not
read.

**Cells.** Every cell of the option except the outlet-transfer cells (`cell_outlet_transfer`; they sell
in the outlet lane after the exit); ONL is like a store (its stock is the DC). Size share per cell: the
store row of the learnt `size_share`, failing that the chain row (`"*"`), failing that the world's
`sku_size_share`; normalised to 1 within store × option (equal if all are 0).

**Base demand** (`base_demand`). The history is only the rows before `view.day`
(`sales_history[:day]`; today's and later rows are not looked at). An in-stock day: if
`before_sales_history` is recorded, stock before sales > 0 and not sold out during the day (sales <
stock before sales; the shared daily table's `in_stock`), else `in_stock_history`. Observed sales are
divided by the day's multiplier:

    f(day, cell) = weekday(channel, weekday) × special_day(kind) × I(week from launch)
                   × (1 − max(md, promotion))^(−ε̂)

md is the markdown rate that day of the cell's lane (physical: mainline, ONL: online). The order of
precedence: (1) if the constructor's `rate_history` is given, the arm's own rate record (Ruling R12: the
wrapper writes the test options' mainline and online columns itself from the start and knows its rate
history; both lanes the same rate); (2) if `view.price_history` is recorded, from the change record
(the last value up to that day); (3) if neither, today's `view.price_rate` for every past day (if the
rate changed in the last 28 days the conversion is approximate on those days). Whatever the source, only
the rates of days before `view.day` are read. ε̂ from the conversion table (the constructor's `eps`;
default `eps_promotion`), the category, failing that `"*"`. The rate per store (or ONL)

    V_m = Σ_cell Σ_in-stock day sales ÷ f   ÷   Σ_cell size share × in-stock days

over the last `RATE_DAYS` days; if the denominator (option-day equivalent exposure) is below
`RATE_THRESHOLD`, over the last `RATE_DAYS_LONG` days; if still below, **chain rate × store share**:
V_m = Σ_{m' with data} V_m' × P_m ÷ Σ_{m' with data} P_m'; P_m the store's share of the sales of every
option served over the last 28 days. If no store has data the demand is 0. Forward
`d[t, cell] = Σ_{days of week t} V_m × share × weekday × special_day × I(week)` (full price; I the learnt
life cycle, beyond the last week the last value). `horizon` is an array of days; week t is
`horizon[7t:7t+7]` (the last week may be short).

**Sellable stock** (`sellable`). `X0 = Σ physical cell shelf + in transit + the DC stock of the option's
SKUs + its open orders` (Ruling R28: the option's SKU units from the open copies of `view.open_orders`
whose planned delivery `planned_day` < `exit_day`; the actual delivery and the quality check are hidden
and not read; an open order is added to dc_s like goods that will enter the DC). The cell share
`w = (own shelf + in transit + dc_s × D_cell ÷ Σ_{cells of s} D) ÷ X0`, D the horizon demand (the sum of
`d`); ONL has no shelf, its share comes from the DC only. If the demand on the SKU's cells is 0 the DC is
split by shelf share, if the shelf is 0 too equally; if X0 = 0, w is equal (no NaN). Replenishment's
approach: the DC goes to the cells by demand (optimistic, knowingly; spec §3.2).

**Price multiplier** (`multiplier`). Week t, step k: `multiplier[t, k]` = Σ base demand × (1 − max(r_k,
promotion))^(−ε) ÷ Σ base demand (over cell-days; equal weights in a week without demand).
`effective[t, k]` = the effective discount weighted by units sold: rate = max(r_k, promotion), if the rate
is 0 the learnt expected transaction discount (`Learnt.transaction_discount`).

**Speed.** The world's cell arrays are built once on the first call (for the options served); the store
share and the markdown history per day on that day's first call; `multiplier` reuses `base_demand`'s
daily demand for the same (day, option, horizon).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from markdown_calendar import constants
from markdown_calendar.constants import RATE_DAYS, RATE_DAYS_LONG, STEPS
from markdown_calendar.learning import Learnt, life_cycle_rate

RATE_THRESHOLD = 7.0     # the minimum size share × in-stock days in a rate window (option-day equivalent)
SHARE_DAYS = 28          # the store share's window (days)
_MAINLINE, _ONLINE = 0, 2  # price lane columns
_CHANNELS = ("store", "online")
_SPECIAL = ("black_friday", "black_friday_after", "holiday", "markdown_start_week")   # order of precedence
_WEEKDAY_0 = pd.Timestamp(constants.DAY_ZERO).weekday()      # day 0's weekday


def price_multiplier(rate: np.ndarray, eps: float) -> np.ndarray:
    """(1 − rate)^(−ε) (the rate clipped at 0.99)."""
    return np.exp(-float(eps) * np.log1p(-np.clip(rate, 0.0, 0.99)))


def _day(date) -> int:
    return int((pd.Timestamp(date) - pd.Timestamp(constants.DAY_ZERO)).days)


def _given(scope) -> bool:
    """Is the scope string given (empty, None or NaN: all)."""
    return not (scope is None or (isinstance(scope, float) and np.isnan(scope)) or not str(scope).strip())


def _scope(values: np.ndarray, scope) -> np.ndarray:
    """An empty scope = all; otherwise membership in the comma list (the engine's `_kapsam_maskesi`)."""
    if not _given(scope):
        return np.ones(len(values), dtype=bool)
    return np.isin(values, [k.strip() for k in str(scope).split(",")])


def _promotion_rules(promotions: pd.DataFrame, stores: pd.DataFrame, option) -> list:
    """The promotions covering the option: [(first day, last day (included), rate, [M] store mask)]."""
    region = stores["region"].astype(str).to_numpy()
    online = (stores["type"].astype(str) == "Online").to_numpy()
    category, line = np.array([str(option["category"])]), np.array([str(option["line"])])
    rules = []
    for k in promotions.itertuples(index=False):
        if not (_scope(category, k.scope_category)[0] and _scope(line, k.scope_line)[0]):
            continue
        m = (_scope(region, k.scope_region) & ~online) if _given(k.scope_region) \
            else np.ones(len(region), dtype=bool)
        if m.any():
            rules.append((_day(k.start_date), _day(k.end_date), float(k.discount_rate), m))
    return rules


def _apply_promotions(rules: list, days: np.ndarray, M: int) -> np.ndarray:
    rate = np.zeros((len(days), M))
    for d0, d1, r, m in rules:
        active = (days >= d0) & (days <= d1)
        if active.any():
            rate[np.ix_(active, m)] = np.maximum(rate[np.ix_(active, m)], r)
    return rate


def promotion_rates(promotions: pd.DataFrame, stores: pd.DataFrame, option,
                    days: np.ndarray) -> np.ndarray:
    """[U, M] an option's day × store promotion rate (the highest valid rate; a regional promotion
    does not cover ONL). `option` is a row of the world's `options` (`category`, `line`)."""
    days = np.asarray(days, dtype=np.int64)
    return _apply_promotions(_promotion_rules(promotions, stores, option), days, len(stores))


@dataclass
class _Option:
    cell: np.ndarray         # [N] world cell index
    sku: np.ndarray          # [N] world SKU index
    sku_local: np.ndarray    # [N] SKU position inside the option
    skus: np.ndarray         # [S_o] world SKU index
    local: np.ndarray        # [N] store position inside the option
    stores: np.ndarray       # [M_o] world store index
    online: np.ndarray       # [N] bool
    share: np.ndarray        # [N] size share (1 within a store)
    launch: int
    markdown: int
    exit: int
    curve: np.ndarray        # life-cycle multiplier (week)
    rules: list              # promotion rules (store mask over the world's stores)
    eps: float               # the conversion ε̂


class Forecaster:
    """Base demand, sellable stock and price multiplier for the options served (`options`: world
    option indexes) (the module docstring). `eps`: the ε̂ table used to convert to full price
    (category -> ε̂, `"*"` pool); default `learnt.eps_promotion`. `rate_history`: if given,
    `rate_history(o) -> (days [n], rates [n])` is the change record of the option's mainline and online
    lane (in day order; a rate holds from that day on, 0 before the first change); the past days'
    markdown is read from here instead of `view.price_history` (Ruling R12)."""

    def __init__(self, learnt: Learnt, options, eps: dict | None = None,
                 rate_history: Callable[[int], tuple[np.ndarray, np.ndarray]] | None = None):
        self.learnt = learnt
        self.options = np.unique(np.asarray(options, dtype=np.int64))
        self.eps_table = dict(learnt.eps_promotion if eps is None else eps)
        self.rate_history = rate_history
        self._wd = np.array([[float(learnt.weekday.get((k, g), 1.0)) for g in range(7)]
                             for k in _CHANNELS])
        self._sp = np.array([float(learnt.special_day.get(t, 1.0)) for t in _SPECIAL])
        self._world_id = None
        self._day_key = None
        self._last = None

    # ------------------------------------------------------------- preparation

    def _world(self, w) -> None:
        if self._world_id == id(w):
            return
        co = np.asarray(w.cell_option, dtype=np.int64)
        cs = np.asarray(w.cell_store, dtype=np.int64)
        ck = np.asarray(w.cell_sku, dtype=np.int64)
        on = np.asarray(w.cell_online, dtype=bool)
        outlet = np.asarray(w.cell_outlet_transfer, dtype=bool)
        opt = w.options
        store_id = w.stores["store_id"].astype(str).to_numpy()
        product_id = w.products["product_id"].astype(str).to_numpy()
        chain_share = np.asarray(w.sku_size_share, dtype=float)

        ss = self.learnt.size_share
        b_store, b_product = ss["store_id"].astype(str).to_numpy(), ss["product_id"].astype(str).to_numpy()
        b_share, chain = ss["share"].to_numpy(dtype=float), b_store == "*"
        ss_store = pd.Series(b_share[~chain], index=pd.MultiIndex.from_arrays([b_store[~chain], b_product[~chain]]))
        ss_chain = pd.Series(b_share[chain], index=pd.Index(b_product[chain]))

        order = np.argsort(co, kind="stable")
        ordered = co[order]
        self._opt = {}
        for o in self.options:
            c = order[np.searchsorted(ordered, o, "left"):np.searchsorted(ordered, o, "right")]
            c = np.sort(c[~outlet[c]])
            stores, local = np.unique(cs[c], return_inverse=True)
            skus, sku_local = np.unique(ck[c], return_inverse=True)
            key = pd.MultiIndex.from_arrays([store_id[cs[c]], product_id[ck[c]]])
            share = ss_store.reindex(key).to_numpy(dtype=float)
            z = ss_chain.reindex(product_id[ck[c]]).to_numpy(dtype=float)
            share = np.where(np.isfinite(share), share, np.where(np.isfinite(z), z, chain_share[ck[c]]))
            share = np.where(np.isfinite(share) & (share > 0), share, 0.0)
            total = np.bincount(local, share, minlength=len(stores))
            count = np.bincount(local, minlength=len(stores))
            share = np.where(total[local] > 0, share / np.where(total[local] > 0, total[local], 1.0),
                             1.0 / count[local])
            row = opt.iloc[int(o)]
            self._opt[int(o)] = _Option(
                cell=c, sku=ck[c], sku_local=sku_local, skus=skus, local=local, stores=stores,
                online=on[c], share=share, launch=int(row["launch_day"]), markdown=int(row["markdown_day"]),
                exit=int(row["exit_day"]),
                curve=self.learnt.life_cycle_curve(row["subcategory"], row["category"], int(row["wave"])),
                rules=_promotion_rules(w.promotions, w.stores, row),
                eps=float(self.eps_table.get(str(row["category"]), self.eps_table.get("*", 0.0))))
        self._served_cells = np.concatenate([v.cell for v in self._opt.values()]) if self._opt \
            else np.zeros(0, np.int64)
        self._cs = cs
        self._M = len(store_id)
        n = len(w.calendar)
        self._holiday = np.asarray(w.calendar["is_holiday"], dtype=bool)
        self._bf = np.zeros(n, dtype=bool)
        k = w.promotions
        for r in k[k["type"].astype(str) == "black_friday"].itertuples(index=False):
            self._bf[max(_day(r.start_date), 0):max(min(_day(r.end_date) + 1, n), 0)] = True
        self._world_id = id(w)
        self._day_key = None
        self._last = None

    def _daily_preparation(self, view) -> None:
        """Per day: the store share (served sales of the last 28 days) and the markdown history (events)."""
        key = (id(view.world), int(view.day), id(view))
        if self._day_key == key:
            return
        day = int(view.day)
        s = np.asarray(view.sales_history[max(0, day - SHARE_DAYS):day, self._served_cells], dtype=float).sum(0)
        p = np.bincount(self._cs[self._served_cells], s, minlength=self._M)
        self._store_share = p / p.sum() if p.sum() > 0 else np.full(self._M, 1.0 / self._M)
        self._md_events = None
        if view.price_history is not None:
            events: dict = {}
            for part in view.price_history:
                d = int(part[0])
                if d >= day:
                    continue
                oo, hh, rr = (np.asarray(x) for x in part[1:4])
                pick = np.isin(oo, self.options) & ((hh == _MAINLINE) | (hh == _ONLINE))
                for o, h, r in zip(oo[pick], hh[pick], rr[pick]):
                    events.setdefault((int(o), int(h)), []).append((d, float(r)))
            self._md_events = {}
            for k, v in events.items():
                days, rates = np.array([a for a, _ in v]), np.array([b for _, b in v])
                order = np.argsort(days, kind="stable")      # the same day: the last value in record order
                self._md_events[k] = (days[order], rates[order])
        self._day_key = key
        self._last = None

    def _ready(self, view, o: int) -> _Option:
        self._world(view.world)
        self._daily_preparation(view)
        return self._opt[int(o)]

    # ------------------------------------------------------------- multipliers

    def _day_multiplier(self, b: _Option, days: np.ndarray) -> np.ndarray:
        """[U, N] weekday × special day × life cycle (price excluded)."""
        wday = (days + _WEEKDAY_0) % 7                                    # Monday 0
        wd = self._wd[b.online.astype(np.int64)[None, :], wday[:, None]]
        n = len(self._holiday)
        i = np.clip(days, 0, n - 1)
        inside = (days >= 0) & (days < n)
        bf = self._bf[i] & inside
        friday = wday == 4
        holiday = self._holiday[i] & inside
        ms = (days >= b.markdown) & (days < b.markdown + 7)
        sp = np.ones(len(days))
        taken = np.zeros(len(days), dtype=bool)
        for f, t in zip(self._sp, (bf & friday, bf & ~friday, holiday, ms)):
            t = t & ~taken
            sp[t] *= f
            taken |= t
        life = life_cycle_rate(b.curve, (days - b.launch) // 7)
        return wd * (sp * life)[:, None]

    def _md(self, view, o: int, b: _Option, days: np.ndarray) -> np.ndarray:
        """[U, N] the cell lane's markdown rate on past days."""
        if self.rate_history is not None:
            day, rate = (np.asarray(x) for x in self.rate_history(int(o)))
            past = day < int(view.day)
            day, rate = day[past].astype(np.int64), rate[past].astype(float)
            i = np.searchsorted(day, days, side="right") - 1
            md = np.where(i >= 0, rate[np.maximum(i, 0)] if len(rate) else 0.0, 0.0)
            return np.repeat(md[:, None], len(b.cell), axis=1)
        result = np.empty((len(days), 2))
        for j, h in enumerate((_MAINLINE, _ONLINE)):
            if self._md_events is None:
                result[:, j] = float(view.price_rate[o, h])
                continue
            day, rate = self._md_events.get((o, h), (np.zeros(0, np.int64), np.zeros(0)))
            i = np.searchsorted(day, days, side="right") - 1
            result[:, j] = np.where(i >= 0, rate[np.maximum(i, 0)] if len(rate) else 0.0, 0.0)
        return result[:, b.online.astype(np.int64)]

    def _promotion(self, b: _Option, days: np.ndarray) -> np.ndarray:
        """[U, N] the cells' promotion rate."""
        return _apply_promotions(b.rules, days, self._M)[:, self._cs[b.cell]]

    # ------------------------------------------------------------- interface

    def option_eps(self, view, o: int) -> float:
        """The option's ε̂ in the conversion table (the category, failing that the pool)."""
        return self._ready(view, o).eps

    def cells(self, view, o: int) -> np.ndarray:
        """The option's cells (in the order `base_demand` returns; outlet transfer excluded)."""
        return self._ready(view, o).cell.copy()

    def _daily_demand(self, view, o: int, horizon: np.ndarray) -> np.ndarray:
        key = (id(view), int(view.day), int(o), horizon.tobytes())
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        self.base_demand(view, o, horizon)
        return self._last[1]

    def base_demand(self, view, o: int, horizon) -> tuple[np.ndarray, np.ndarray]:
        """(cells [N], d [T, N]): the full-price base demand per cell in the horizon's weeks."""
        b = self._ready(view, o)
        horizon = np.asarray(horizon, dtype=np.int64)
        day = int(view.day)
        start = max(0, day - RATE_DAYS_LONG)
        days = np.arange(start, day)
        c = b.cell
        s = np.asarray(view.sales_history[start:day, c], dtype=float)
        if view.before_sales_history is not None:
            so = np.asarray(view.before_sales_history[start:day, c], dtype=float)
            st = (so > 0) & (s < so)
        else:
            st = np.asarray(view.in_stock_history[start:day, c], dtype=bool)
        f = self._day_multiplier(b, days) * price_multiplier(
            np.maximum(self._md(view, int(o), b, days), self._promotion(b, days)), b.eps)
        flat = np.where(st, s / f, 0.0)

        nm = len(b.stores)
        V = np.full(nm, np.nan)
        for W in (RATE_DAYS, RATE_DAYS_LONG):
            last = slice(max(0, len(days) - W), None)
            S = np.bincount(b.local, flat[last].sum(0), minlength=nm)
            E = np.bincount(b.local, b.share * st[last].sum(0), minlength=nm)
            new = np.isnan(V) & (E >= RATE_THRESHOLD)
            V[new] = S[new] / E[new]
        known = np.isfinite(V)
        pm = self._store_share[b.stores]
        if known.any() and pm[known].sum() > 0:
            V[~known] = V[known].sum() * pm[~known] / pm[known].sum()
        V = np.where(np.isfinite(V), V, 0.0)

        daily = (V[b.local] * b.share)[None, :] * self._day_multiplier(b, horizon)
        self._last = ((id(view), day, int(o), horizon.tobytes()), daily)
        return c.copy(), _weekly(daily)

    def sellable(self, view, o: int, cells: np.ndarray, d: np.ndarray) -> tuple[float, np.ndarray]:
        """(X0, w [N]): the sellable stock and the cell shares (the module docstring)."""
        b = self._ready(view, o)
        if not np.array_equal(cells, b.cell):
            raise ValueError("cells must be this option's `base_demand` cells")
        D = np.asarray(d, dtype=float).sum(axis=0)
        shelf = np.where(b.online, 0.0, np.maximum(np.asarray(view.store_stock[b.cell], float), 0.0)
                         + np.maximum(np.asarray(view.in_transit[b.cell], float), 0.0))
        dc = np.maximum(np.asarray(view.dc_stock[b.skus], dtype=float), 0.0) + self._open_orders(view, int(o), b)
        ns = len(b.skus)
        tD = np.bincount(b.sku_local, D, minlength=ns)
        tR = np.bincount(b.sku_local, shelf, minlength=ns)
        count = np.bincount(b.sku_local, minlength=ns)
        j = b.sku_local
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(tD[j] > 0, D / tD[j], np.where(tR[j] > 0, shelf / tR[j], 1.0 / count[j]))
        spread = shelf + dc[j] * share
        X0 = float(shelf.sum() + dc.sum())
        total = spread.sum()
        w = spread / total if total > 0 else np.full(len(b.cell), 1.0 / len(b.cell))
        return X0, w

    def _open_orders(self, view, o: int, b: _Option) -> np.ndarray:
        """[S_o] the SKU units of the option's open orders (planned delivery before the exit; R28)."""
        result = np.zeros(len(b.skus))
        for order in view.open_orders:
            if int(order["option"]) != o or int(order["planned_day"]) >= b.exit:
                continue
            sk = np.asarray(order["skus"], dtype=np.int64)
            j = np.searchsorted(b.skus, sk)
            inside = (j < len(b.skus)) & (b.skus[np.minimum(j, len(b.skus) - 1)] == sk)
            np.add.at(result, j[inside], np.maximum(np.asarray(order["units"], dtype=float)[inside], 0.0))
        return result

    def multiplier(self, view, o: int, horizon, eps,
                   weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(multiplier [T, K], effective [T, K]): the week × step price multiplier and effective discount.

        `eps` is a number (the option's ε̂) or [N] per-cell ε (e.g. the oracle's true cell elasticity, in
        `base_demand`'s cell order); the cell-day multiplier is `(1 − max(r, promotion))^(−ε_cell)`, its
        weighted mean is taken per week (the ε are not averaged first: the multiplier is convex in ε).
        With `weight` [U, N] that is the cell-day weight (e.g. the oracle's true base demand); without it
        this forecaster's `base_demand` daily demand."""
        b = self._ready(view, o)
        horizon = np.asarray(horizon, dtype=np.int64)
        if len(horizon) == 0:
            return np.zeros((0, len(STEPS))), np.zeros((0, len(STEPS)))
        if weight is None:
            weight = self._daily_demand(view, o, horizon)
        else:
            weight = np.asarray(weight, dtype=float)
            if weight.shape != (len(horizon), len(b.cell)):
                raise ValueError(f"weight must be [U, N] = {(len(horizon), len(b.cell))}: {weight.shape}")
        eps = np.asarray(eps, dtype=float)
        if eps.ndim == 0:
            eps_values, eps_inverse = eps[None], np.zeros(len(b.cell), dtype=np.int64)
        elif eps.shape == (len(b.cell),):
            eps_values, eps_inverse = np.unique(eps, return_inverse=True)
        else:
            raise ValueError(f"eps must be a number or [N] = {len(b.cell)}: {eps.shape}")
        start = np.arange(0, len(horizon), 7)
        week = np.repeat(np.arange(len(start)), np.diff(np.append(start, len(horizon))))
        empty = np.add.reduceat(weight.sum(1), start) <= 0
        weight = np.where(empty[week][:, None], 1.0, weight)
        # The promotion rate and ε take few distinct values: the weight is summed per (week, promotion
        # value, ε value), the multiplier comes from the (value, ε) × step table ([V·E, K]); no [U, N, K] cube.
        promo_ds = _apply_promotions(b.rules, horizon, self._M)               # [U, M]
        values, inverse = np.unique(promo_ds, return_inverse=True)
        V, E, T = len(values), len(eps_values), len(start)
        group = inverse.reshape(promo_ds.shape)[:, self._cs[b.cell]] * E + eps_inverse[None, :]   # [U, N]
        A = np.bincount((week[:, None] * (V * E) + group).ravel(), weights=weight.ravel(),
                        minlength=T * V * E).reshape(T, V * E)
        K = np.asarray(STEPS, dtype=float)
        r = np.maximum(K[None, :], values[:, None])                          # [V, K]
        m = np.stack([price_multiplier(r, e) for e in eps_values], axis=1).reshape(V * E, K.size)
        effective = np.repeat(np.where(r > 0, r, self.learnt.transaction_discount), E, axis=0)   # [V·E, K]
        share = A @ m                                                        # [T, K]
        return share / A.sum(1)[:, None], (A @ (m * effective)) / share

    def return_share(self, view, o: int, cells: np.ndarray, d: np.ndarray) -> float:
        """The returns share weighted by horizon demand (physical / online); without demand by cell count."""
        b = self._ready(view, o)
        D = np.asarray(d, dtype=float).sum(axis=0)
        a = D if D.sum() > 0 else np.ones(len(b.cell))
        rate = np.where(b.online, self.learnt.returns.get("online", 0.0),
                        self.learnt.returns.get("store", 0.0))
        return float((a * rate).sum() / a.sum())


def _weekly(x: np.ndarray) -> np.ndarray:
    """[U, ...] day -> [T, ...] week (consecutive blocks of 7 days)."""
    if len(x) == 0:
        return x[:0]
    return np.add.reduceat(x, np.arange(0, len(x), 7), axis=0)
