"""The demand-transfer share estimate (spec §2, §4): while an option is off the shelf, how much of its demand
moves to the other options of its group.

    events = source.group_states(con, t)        # every line: option × store × day state, before t
    sales  = source.daily_sales(con, t)         # every option × store × day gross sales, before t
    share  = transfer_share(events, sales)      # subcategory, share, event_count, source

**What is measured.** When an option (A) sells out in a store, the `share` of its unmet demand moves to the
options in stock in the same (store, subcategory, price segment) group, in proportion to their demand (one
round); the rest is lost. A cut option's demand moves the same way (spec §2), so this is the input of the
cut decision.

**The peer set** (Ruling R8). *Every* option of the group other than A (the Collection of every season, the
Basic, NOS and Outlet lines) with its own day state (`source.group_states`). While only the Collection's
state was known, Basic's and NOS's own selling out and restocking changed the peers' sales together with A's
event and were written into the share (the first version: Jumper and Sweatshirt 0 at both decision
moments, T-shirt 0.72–0.82; in the toy, a Basic restocked the day after the event pushed the share from 0.30
to 0.6, and share 0 to 0.4; `tests/test_demand_transfer.py`).

**The event.** The day `d0` on which the option is `sold_out` in the store and was `in_stock` the day
before (the day its stock ran out by selling). `d0` is a half day and enters neither window. An event can
come from any line (the mechanism is the same; in the real data ~28% of the events are Basic, ~14% NOS,
~2–3% Outlet).

- *Before*: the days in `d0 − BEFORE_DAYS .. d0 − 1` on which A was `in_stock` (at least `BEFORE_MIN`).
- *After*: the uninterrupted days from `d0 + 1` on which A stays `out_of_stock`, at most `AFTER_DAYS`
  (at least `AFTER_MIN`).
- *Stable peers* (B): the peers `in_stock` on every measured day of both windows (`STABLE_TOLERANCE` = 0;
  in the real data 74–76% of the events with long enough windows have at least one stable peer, 5.6–5.9 on
  average; a 10% day tolerance added 3–4% events and moved the chain share by less than 0.01). In the
  balanced control a peer with no stable copy in another store drops too; an event left with no stable
  peer drops. The change in sales is read only from B.

**Change and dose.** Every option of B sells by the engine's rule `λ_j × (1 + share × x)`; `x = U ÷
Λ_in_stock`, the ratio of the group's unmet demand to its in-stock demand. The in-stock sales, `λ̂` (an
out-of-stock option's demand: the in-stock day rate of the last 28 days, at least `LAMBDA_MIN` days, else
the last 90 days', else 0) and `r` (A's in-stock day rate in its before window) are measured inflated by
the same `(1 + share × x)`. In the before window these inflations cancel: `x_before = U_before ÷
S_before` (S the group's sales). In the after window `λ̂` and `r` were measured before, so they are
cleaned by `÷ (1 + share × x_before)`, A's demand is added to `U` (`r × g`), the in-stock demand is
`S − share × U`:

    infl    = 1 + share × x_before;   g = the λ trend (Control)
    x_after = Ũ ÷ (S_after − share × Ũ),   Ũ = (U_after + r × g) ÷ infl
    lift    = n_after × (B_after − B_before × g)
    b       = n_after × B_before × g × (x_after − x_before) ÷ infl              # B_before ÷ infl = Λ_B

and `Σ lift(share) = share × Σ b(share)` (Ruling R10) is solved in [0, 1]. The other peers emptying and
filling change `U` and the in-stock demand; both are in the dose (the first version's `q` correction is a
special case of this).

**The control** (`control=True`, "balanced"; fix round 1). For every stable peer j the sales ratio
`r_j = C_after ÷ C_before` of j's copies in the *other* stores that are `in_stock` on every measured day of
the event's two windows (the same option, the same days: nothing enters or leaves); `ratio = Σ_j
B_before,j × r_j ÷ Σ_j B_before,j × store multiplier`. The weighting must be peer by peer: summing the
copies lets the options with many stable copies (young, rising) dominate. The store multiplier = the
store's sales ratio outside this group ÷ the other stores' sales ratio *outside the segment* (like with
like). With a small denominator a count ratio drifts up; it is corrected by
`E[X1 ÷ X0] ≈ (μ1 ÷ μ0)(1 + 1 ÷ μ0)` (Poisson, second order). `g(share) = ratio × (1 + share ×
x_copy,before) ÷ (1 + share × x_copy,after)`: the copies' sales carry the transfer in their own stores too;
when A sells out chain-wide at once (in the real data the in-stock share of A's copies in the other stores
falls from 0.70 to 0.54 over the event) the control also takes A's demand, and this factor cleans it out.
An event whose `ratio` is outside [1/`RATIO_LIMIT`, `RATIO_LIMIT`] drops (a denominator near zero; in SS25
the one event with `ratio` 61 pulled the chain share from 0.23 to 0.04). "total" is the first version's
segment-total control (it includes new options entering and options leaving; its placebo in the real data
−0.15–−0.16; diagnosis only); `control=False` is the uncontrolled before/after difference (tests only).
`ratio_total` is a diagnosis column.

**The placebo** (`placebo_table`, `placebo_rate`, `placebo_residual`). Windows in which A is `in_stock` on
every day of `d0 − BEFORE_DAYS .. d0 + AFTER_DAYS` (`d0` every `PLACEBO_STEP` days, a seeded sample of at
most `PLACEBO_MAX`), through the same `measures` path as the events. `placebo_rate = Σ lift ÷ Σ expected`:
the stable basket's drift against the control, in units of A's demand; its true value is 0.
`placebo_residual(e, share)`: the model residual that also takes out the expected effect of the other
options emptying and filling.

**The pool.** A subcategory's share comes from the sum over its events (a ratio of ratios; the events are
weighted by B's base and the change in the dose). A subcategory with `event_count < min_events` (none
included) takes the share pooled the same way from all the chain's events (`source="chain"`). The share is
in [0, 1].

**Known biases** (the error against the true share in Task 6). In the toy (share 0.30): the pooled estimate
without a life cycle 0.28–0.32; with options entering the chain and peaking with age 0.23–0.32 (`λ̂` is the
last 28 days' rate and trails demand on the curve); in chain-wide sell-out waves 0.26–0.29. A's before
window passes while its sizes break (`in_stock` = any size in stock), so `r` is below A's full demand (the
share up).

**Order.** Ids and labels are indexed in canonical order (`ordering`): the panel's stores, groups, segments
and (store, option) pairs, and the option codes, follow the Turkish edition's sorted order, so the float
sums, the placebo sample and the row orders are the Turkish edition's.

A decision module: it imports neither `perakende_veri` nor the measurement modules and does not touch the
hidden truth.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sku_rationalisation import ordering
from sku_rationalisation.constants import TRANSFER_MIN_EVENTS

BEFORE_DAYS = 14
AFTER_DAYS = 14
BEFORE_MIN = 7
AFTER_MIN = 3
LAMBDA_DAYS = (28, 90)      # an out-of-stock option's demand: the last 28 days' in-stock rate, else the last 90 days'
LAMBDA_MIN = 3
STABLE_TOLERANCE = 0.0      # the share of days a stable peer may be out of stock (of the measured days; 0: none)
RATIO_LIMIT = 3.0           # an event whose control ratio is outside this factor drops (module note, "The control")
BALANCED_BLOCK = 2_000_000  # (event, peer, copy) triples handled at once in the balanced control (memory)
PLACEBO_STEP = 7            # the `d0` step of the placebo windows (days)
PLACEBO_MAX = 20_000        # the cap on placebo windows (a seeded sample; the balanced control is expensive)
FLOOR_SHARE = 0.05          # S − share × U is at least this much of S (so q does not explode in a gappy group)

COLUMNS = ["subcategory", "share", "event_count", "source"]
_CODE = {"in_stock": 0, "sold_out": 1, "out_of_stock": 2}
_NONE = -1


def transfer_share(events: pd.DataFrame, sales: pd.DataFrame, min_events: int = TRANSFER_MIN_EVENTS,
                   *, control: bool | str = True) -> pd.DataFrame:
    """The transfer share per subcategory: `subcategory, share, event_count, source` (`source`
    "subcategory" or "chain"; ordered by `subcategory`). A row for every subcategory seen in `events` and
    `sales`. `ValueError` if there is no measurable event at all."""
    e = event_table(events, sales, control=control)
    subcategories = set(events["subcategory"].astype(str)) | set(sales["subcategory"].astype(str))
    return pool_shares(e, subcategories, min_events)


# ---------------------------------------------------------------------------
# The pool
# ---------------------------------------------------------------------------


def _inputs(e: pd.DataFrame) -> dict[str, np.ndarray]:
    a = {k: e[k].to_numpy(float) for k in ("n_after", "stable_before", "stable_after", "ratio", "lost_before",
                                         "group_before", "lost_after", "rate", "peers_after", "group_after")}
    for k in ("x_control_before", "x_control_after"):
        a[k] = e[k].to_numpy(float) if k in e else np.zeros(len(e))
    a["x0"] = np.divide(a["lost_before"], a["group_before"], out=np.zeros(len(e)), where=a["group_before"] > 0)
    return a


def _ratio(u: np.ndarray, s: np.ndarray, p: float) -> np.ndarray:
    denominator = np.maximum(s - p * u, FLOOR_SHARE * s)
    return np.divide(u, denominator, out=np.zeros_like(u), where=denominator > 0)


def _trend(a: dict[str, np.ndarray], q: float) -> np.ndarray:
    """The λ trend `g(share)`: the control ratio, cleaned of the transfer the copies take in their own
    groups."""
    return a["ratio"] * (1 + q * a["x_control_before"]) / (1 + q * a["x_control_after"])


def estimate(e: pd.DataFrame, *, correct: bool = True) -> float:
    """The share from a set of events (module note, "Change and dose"), in [0, 1]; NaN without a measurable
    event. The first root in [0, 1] of `Σ lift(share) = share × Σ b(share)` (a grid + bisection; a
    fixed-point iteration oscillates in a gappy group); 0 if `lift(0) ≤ 0`, 1 if there is no root.
    `correct=False`: every `1 + share × x` factor is 1 (the share the moved demand adds to the in-stock
    sales, to `λ̂`, to `r` and to the control is ignored; diagnosis only)."""
    if len(e) == 0:
        return float("nan")
    a = _inputs(e)
    n, b0, b1, x0 = a["n_after"], a["stable_before"], a["stable_after"], a["x0"]

    def f(p):
        q = p if correct else 0.0
        infl = 1 + q * x0                                   # the inflation of in-stock sales in the before window
        g = _trend(a, q)
        u1 = (a["lost_after"] + a["rate"] * g) / infl       # λ̂ and r were measured before: true demand = measured ÷ infl
        x1 = _ratio(u1, a["peers_after"], q)
        lift = float((n * (b1 - b0 * g)).sum())
        return lift, float((n * b0 * g * (x1 - x0) / infl).sum())

    a0, b_0 = f(0.0)
    if b_0 <= 0:
        return float("nan")
    if a0 <= 0:
        return 0.0

    def h(p):
        lift, b = f(p)
        return lift - p * b

    grid = np.linspace(0.0, 1.0, 101)
    k = np.flatnonzero(np.array([h(p) for p in grid]) <= 0)
    if len(k) == 0:
        return 1.0
    lo, hi = grid[k[0] - 1], grid[k[0]]
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if h(m) > 0 else (lo, m)
    return (lo + hi) / 2


def pool_shares(e: pd.DataFrame, subcategories, min_events: int = TRANSFER_MIN_EVENTS, *,
         correct: bool = True) -> pd.DataFrame:
    """The subcategory share from `event_table` (module note, "The pool")."""
    chain = estimate(e, correct=correct)
    if not np.isfinite(chain):
        raise ValueError("no measurable stock-out event for the transfer estimate")
    rows = []
    for sc in ordering.sort_values(subcategories, "subcategory"):
        es = e[e["subcategory"] == sc]
        own = estimate(es, correct=correct) if len(es) >= min_events and len(es) > 0 else float("nan")
        share = own if np.isfinite(own) else chain
        rows.append((sc, share, len(es), "subcategory" if np.isfinite(own) else "chain"))
    return pd.DataFrame(rows, columns=COLUMNS).astype({"event_count": "int64"})


# ---------------------------------------------------------------------------
# The panel and the events
# ---------------------------------------------------------------------------


@dataclass
class Panel:
    """Dense day arrays (the day axis `D` days from `day0`). `pairs`: option × store pairs (every line)
    (`st, o, sc, ps, g, p`); `groups`: (store, subcategory, segment) groups (`st, sc, ps, g`)."""
    day0: pd.Timestamp
    D: int
    pairs: pd.DataFrame
    groups: pd.DataFrame
    state: np.ndarray          # (pair, day) int8: 0 in stock, 1 sold out, 2 out of stock, -1 no row
    sales_p: np.ndarray        # (pair, day) the pair's sales
    sales_g: np.ndarray        # (group, day) the sales of all the group's options
    lost_p: np.ndarray         # (pair, day) the pair's estimated unmet demand (λ̂ while out of stock)
    lost_g: np.ndarray         # (group, day) the estimated unmet demand of the group's out-of-stock options (U)
    control_g: np.ndarray      # (group, day) the segment's sales per open store in the other stores
    store_g: np.ndarray        # (group, day) the store's sales outside this group
    chain_g: np.ndarray        # (group, day) the other stores' sales outside the segment per open store


def _index(values: np.ndarray, universe: np.ndarray) -> np.ndarray:
    """The position of each value in `universe` (the Turkish `np.searchsorted` on its sorted universe; the
    universe here is in canonical order, not in text order)."""
    position = {v: i for i, v in enumerate(universe)}
    return np.fromiter((position[v] for v in values), dtype=np.int64, count=len(values))


def panel(events: pd.DataFrame, sales: pd.DataFrame) -> Panel:
    """Dense day arrays from `events` and `sales` (independent of the input order: the universes are
    sorted)."""
    if len(events) == 0:
        raise ValueError("no stock-out event for the transfer estimate (events empty)")
    o = pd.DataFrame({"st": events["store_id"].astype(str).to_numpy(),
                      "o": events["option_id"].astype(str).to_numpy(),
                      "sc": events["subcategory"].astype(str).to_numpy(),
                      "ps": events["price_segment"].astype(str).to_numpy(),
                      "day": pd.to_datetime(events["day"]).to_numpy(),
                      "k": events["day_state"].astype(str).map(_CODE).to_numpy()})
    if o["k"].isna().any():
        raise ValueError(f"unknown state: {sorted(set(events['day_state'].astype(str)) - set(_CODE))}")
    s = pd.DataFrame({"st": sales["store_id"].astype(str).to_numpy(),
                      "o": sales["option_id"].astype(str).to_numpy(),
                      "sc": sales["subcategory"].astype(str).to_numpy(),
                      "ps": sales["price_segment"].astype(str).to_numpy(),
                      "day": pd.to_datetime(sales["day"]).to_numpy(),
                      "units": sales["units"].to_numpy(dtype=float)})
    s = s[s["units"] > 0]

    day0 = min(o["day"].min(), s["day"].min()) if len(s) else o["day"].min()
    day1 = max(o["day"].max(), s["day"].max()) if len(s) else o["day"].max()
    D = int((day1 - day0).days) + 1
    o["d"] = (o["day"] - day0).dt.days.astype(np.int64)
    s["d"] = (s["day"] - day0).dt.days.astype(np.int64)
    stores = np.array(ordering.sort_values(set(o["st"]) | set(s["st"]), "store_id"), dtype=object)
    groups = ordering.sort_frame(pd.concat([o[["st", "sc", "ps"]], s[["st", "sc", "ps"]]]).drop_duplicates(),
                                 [("st", "store_id"), ("sc", "subcategory"), ("ps", "price_segment")]
                                 ).reset_index(drop=True)
    groups["g"] = np.arange(len(groups))
    segments = ordering.sort_frame(groups[["sc", "ps"]].drop_duplicates(),
                                   [("sc", "subcategory"), ("ps", "price_segment")]).reset_index(drop=True)
    segments["sg"] = np.arange(len(segments))
    groups = groups.merge(segments, on=["sc", "ps"]).sort_values("g").reset_index(drop=True)
    groups["mk"] = _index(groups["st"].to_numpy(), stores)
    o = o.merge(groups[["st", "sc", "ps", "g"]], on=["st", "sc", "ps"])
    s = s.merge(groups[["st", "sc", "ps", "g"]], on=["st", "sc", "ps"])
    G, M = len(groups), len(stores)
    sg, mk = groups["sg"].to_numpy(), groups["mk"].to_numpy()

    sales_g = np.zeros((G, D))
    np.add.at(sales_g, (s["g"].to_numpy(), s["d"].to_numpy()), s["units"].to_numpy())

    # Controls: per open store (a store seen in `events` or `sales` that day is open)
    open_ = np.zeros((M, D), dtype=bool)
    open_[_index(o["st"].to_numpy(), stores), o["d"].to_numpy()] = True
    open_[_index(s["st"].to_numpy(), stores), s["d"].to_numpy()] = True
    others = open_.sum(axis=0)[None, :] - open_[mk].astype(int)                      # (G, D)
    segment = np.zeros((len(segments), D))
    np.add.at(segment, sg, sales_g)
    store = np.zeros((M, D))
    np.add.at(store, mk, sales_g)
    chain = store.sum(axis=0)

    def per_store(a):
        return np.divide(a, others, out=np.zeros((G, D)), where=others > 0)

    control_g = per_store(segment[sg] - sales_g)
    store_g = store[mk] - sales_g
    chain_g = per_store(chain[None, :] - segment[sg] - (store[mk] - sales_g))     # the other stores, outside the segment

    # Pairs: state, sales, estimated unmet demand
    pairs = ordering.sort_frame(o[["st", "o", "sc", "ps", "g"]].drop_duplicates(["st", "o"]),
                                [("st", "store_id"), ("o", "option_id")]).reset_index(drop=True)
    pairs["p"] = np.arange(len(pairs))
    o = o.merge(pairs[["st", "o", "p"]], on=["st", "o"])
    state = np.full((len(pairs), D), _NONE, dtype=np.int8)
    state[o["p"].to_numpy(), o["d"].to_numpy()] = o["k"].to_numpy(dtype=np.int8)
    sp = s.merge(pairs[["st", "o", "p"]], on=["st", "o"])
    sales_p = np.zeros((len(pairs), D))
    np.add.at(sales_p, (sp["p"].to_numpy(), sp["d"].to_numpy()), sp["units"].to_numpy())

    in_stock = state == _CODE["in_stock"]
    cs = np.concatenate([np.zeros((len(pairs), 1)), np.cumsum(sales_p * in_stock, axis=1)], axis=1)
    cn = np.concatenate([np.zeros((len(pairs), 1)), np.cumsum(in_stock, axis=1)], axis=1)
    lam_hat = np.zeros((len(pairs), D))
    for w in sorted(LAMBDA_DAYS, reverse=True):                    # the short window is written if it is enough
        end, start = np.arange(D), np.maximum(np.arange(D) - w, 0)                 # [d − w, d − 1]
        n_l = cn[:, end] - cn[:, start]
        lam_w = np.divide(cs[:, end] - cs[:, start], n_l, out=np.zeros_like(n_l), where=n_l >= LAMBDA_MIN)
        lam_hat = np.where(n_l >= LAMBDA_MIN, lam_w, lam_hat)
    lost_p = np.where(state == _CODE["out_of_stock"], lam_hat,
                      np.where(state == _CODE["sold_out"], np.maximum(lam_hat - sales_p, 0.0), 0.0))
    lost_g = np.zeros((G, D))
    np.add.at(lost_g, pairs["g"].to_numpy(), lost_p)

    return Panel(day0, D, pairs, groups, state, sales_p, sales_g, lost_p, lost_g, control_g, store_g, chain_g)


def event_table(events: pd.DataFrame, sales: pd.DataFrame, *, control: bool | str = True) -> pd.DataFrame:
    """Measures per event (for diagnosis too): `store_id, option_id, subcategory, price_segment, day` (d0),
    `n_before, n_after, rate` (r), `peers_before, peers_after` (all peers), `stable_count, stable_before,
    stable_after` (stable peers), `group_before` (S), `lost_before, lost_after` (U outside A), `ratio`
    (control), `ratio_total` (control by the segment total; diagnosis), `lift, expected`.
    Only measurable events (module note, "The event"); order `day, store_id, option_id`."""
    pn = panel(events, sales)
    p_, d0 = np.nonzero((pn.state[:, 1:] == _CODE["sold_out"]) & (pn.state[:, :-1] == _CODE["in_stock"]))
    d0 = d0 + 1
    before_day, before_in = _window(d0, np.arange(-BEFORE_DAYS, 0), pn.D)
    before = before_in & (pn.state[p_[:, None], before_day] == _CODE["in_stock"])
    after_day, after_in = _window(d0, np.arange(1, AFTER_DAYS + 1), pn.D)
    after = after_in & (pn.state[p_[:, None], after_day] == _CODE["out_of_stock"])
    after = np.cumprod(after, axis=1).astype(bool)                 # uninterrupted from d0+1
    return measures(pn, p_, d0, before, before_day, after, after_day, control=control)


def _stable_peers(pn: Panel, p_: np.ndarray, g_: np.ndarray, before: np.ndarray, before_day: np.ndarray,
                  after: np.ndarray, after_day: np.ndarray) -> tuple[np.ndarray, ...]:
    """The list of stable (event, peer pair)s: the group's options other than A `in_stock` on every measured
    day of both windows (`STABLE_TOLERANCE` days missing are tolerated); the peer's before and after sales
    totals."""
    order_ = np.argsort(pn.pairs["g"].to_numpy(), kind="stable")
    gs = pn.pairs["g"].to_numpy()[order_]
    first = np.searchsorted(gs, g_, side="left")
    count = np.searchsorted(gs, g_, side="right") - first
    event = np.repeat(np.arange(len(p_)), count)
    peer = order_[np.repeat(first, count) + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)]
    k = peer != p_[event]
    event, peer = event[k], peer[k]
    missing_before = ((pn.state[peer[:, None], before_day[event]] != _CODE["in_stock"]) & before[event]).sum(axis=1)
    missing_after = ((pn.state[peer[:, None], after_day[event]] != _CODE["in_stock"]) & after[event]).sum(axis=1)
    measured = before[event].sum(axis=1) + after[event].sum(axis=1)
    stable = (missing_before + missing_after) <= np.floor(STABLE_TOLERANCE * measured)
    event, peer = event[stable], peer[stable]
    s_before = (pn.sales_p[peer[:, None], before_day[event]] * before[event]).sum(axis=1)
    s_after = (pn.sales_p[peer[:, None], after_day[event]] * after[event]).sum(axis=1)
    return event, peer, s_before, s_after


def _balanced_control(pn: Panel, event: np.ndarray, peer: np.ndarray, before: np.ndarray, before_day: np.ndarray,
                      after: np.ndarray, after_day: np.ndarray) -> tuple[np.ndarray, ...]:
    """For every stable (event, peer) the before and after sales totals of the peer's (option's) copies in
    the *other* stores that are `in_stock` on every measured day of the event's two windows (the same
    option, the same days; nothing enters or leaves), and the copy-sales-weighted mean of the dose in the
    copies' own groups (`U ÷ S`, from the window totals), before and after."""
    code = ordering.rank("option_id", pn.pairs["o"])          # the Turkish `factorize(sort=True)` codes
    order_ = np.argsort(code, kind="stable")
    cs_ = code[order_]
    first = np.searchsorted(cs_, code, side="left")
    count = np.searchsorted(cs_, code, side="right") - first
    group = pn.pairs["g"].to_numpy()
    n = len(peer)
    c0, c1, xc0, xc1 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    cumulative = np.cumsum(count[peer])
    bounds = np.searchsorted(cumulative, np.arange(BALANCED_BLOCK, cumulative[-1] if n else 0, BALANCED_BLOCK))
    for i, j in zip(np.r_[0, bounds], np.r_[bounds, n]):
        s_b = count[peer[i:j]]
        if s_b.sum() == 0:
            continue
        t_i = np.repeat(np.arange(i, j), s_b)                     # (event, peer) order
        q = order_[np.repeat(first[peer[i:j]], s_b) + np.arange(s_b.sum()) - np.repeat(np.cumsum(s_b) - s_b, s_b)]
        k = q != peer[t_i]
        t_i, q = t_i[k], q[k]
        t_e = event[t_i]
        m_before, m_after = before[t_e], after[t_e]
        g_before, g_after = before_day[t_e], after_day[t_e]
        ok = (((pn.state[q[:, None], g_before] == _CODE["in_stock"]) | ~m_before).all(axis=1)
              & ((pn.state[q[:, None], g_after] == _CODE["in_stock"]) | ~m_after).all(axis=1))
        t_i, q, m_before, m_after, g_before, g_after = (
            a[ok] for a in (t_i, q, m_before, m_after, g_before, g_after))
        gq = group[q]
        for c, xc, m_, g_ in ((c0, xc0, m_before, g_before), (c1, xc1, m_after, g_after)):
            sq = (pn.sales_p[q[:, None], g_] * m_).sum(axis=1)
            u_ = (pn.lost_g[gq[:, None], g_] * m_).sum(axis=1)
            s_ = (pn.sales_g[gq[:, None], g_] * m_).sum(axis=1)
            xq = np.divide(u_, s_, out=np.zeros_like(u_), where=s_ > 0)
            c += np.bincount(t_i, weights=sq, minlength=n)
            xc += np.bincount(t_i, weights=sq * xq, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c0, c1, np.where(c0 > 0, xc0 / c0, 0.0), np.where(c1 > 0, xc1 / c1, 0.0)


def _window(d0: np.ndarray, offset: np.ndarray, D: int) -> tuple[np.ndarray, np.ndarray]:
    day = d0[:, None] + offset[None, :]
    return np.clip(day, 0, D - 1), (day >= 0) & (day < D)


def measures(pn: Panel, p_: np.ndarray, d0: np.ndarray, before: np.ndarray, before_day: np.ndarray,
             after: np.ndarray, after_day: np.ndarray, *, control: bool | str = True) -> pd.DataFrame:
    """The event measures for the chosen events and window masks (`event_table` and `placebo_table` call
    it). On the `after` days A's sales and unmet demand are taken out of the peers' (placebo: A stays in
    stock). `control`: True / "balanced" (every stable peer's copies in the other stores, peer by peer),
    "total" (the first version's segment total; diagnosis only) or False (no control). `ratio_total` is a
    diagnosis column in every case."""
    if control is True:
        control = "balanced"
    if control not in ("balanced", "total", False):
        raise ValueError(f"unknown control: {control!r}")
    N = len(p_)
    g_ = pn.pairs["g"].to_numpy()[p_]
    n_before, n_after = before.sum(axis=1), after.sum(axis=1)

    def mean(a, row, day, m, n):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (a[row[:, None], day] * m).sum(axis=1) / n

    def in_before(a, row):
        return mean(a, row, before_day, before, n_before)

    def in_after(a, row):
        return mean(a, row, after_day, after, n_after)

    def total(event, w):
        return np.bincount(event, weights=w, minlength=N)

    rate = in_before(pn.sales_p, p_)
    group_before = in_before(pn.sales_g, g_)
    peers_before = group_before - rate
    group_after = in_after(pn.sales_g, g_)
    peers_after = group_after - in_after(pn.sales_p, p_)
    lost_before = in_before(pn.lost_g, g_) - in_before(pn.lost_p, p_)
    lost_after = in_after(pn.lost_g, g_) - in_after(pn.lost_p, p_)
    k_event, k_peer, k_s0, k_s1 = _stable_peers(pn, p_, g_, before, before_day, after, after_day)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_before, m_after = in_before(pn.store_g, g_), in_after(pn.store_g, g_)
        z_before, z_after = in_before(pn.chain_g, g_), in_after(pn.chain_g, g_)
        # The expectation of a count ratio X1 ÷ X0 ≈ (μ1 ÷ μ0)(1 + 1 ÷ μ0) (Poisson, second order): with a
        # small denominator the ratio drifts up; the store and copy ratios are corrected by dividing it out
        # (module note, "The control").
        store_factor = (m_after / m_before) / (1 + 1 / (m_before * n_before)) / (z_after / z_before)
        t_before, t_after = in_before(pn.control_g, g_), in_after(pn.control_g, g_)
        ratio_total = (t_after / t_before) * store_factor
        x_k0, x_k1 = np.zeros(N), np.zeros(N)
        if control == "balanced":
            c0, c1, xc0, xc1 = _balanced_control(pn, k_event, k_peer, before, before_day, after, after_day)
            has = c0 > 0                                            # a peer with a stable copy in another store
            k_event, k_s0, k_s1, c0, c1, xc0, xc1 = (a[has] for a in (k_event, k_s0, k_s1, c0, c1, xc0, xc1))
            r = (c1 / n_after[k_event]) / (c0 / n_before[k_event]) / (1 + 1 / c0)     # the peer's own trend
            w = total(k_event, k_s0)
            ratio = total(k_event, k_s0 * r) / w * store_factor
            x_k0, x_k1 = total(k_event, k_s0 * xc0) / w, total(k_event, k_s0 * xc1) / w
        elif control == "total":
            ratio = ratio_total
        else:
            ratio = np.ones(N)
        k_count = np.bincount(k_event, minlength=N).astype(np.int64)
        k_before, k_after = total(k_event, k_s0) / n_before, total(k_event, k_s1) / n_after
        keep = ((n_before >= BEFORE_MIN) & (n_after >= AFTER_MIN) & (k_count > 0) & (k_before > 0)
                & (peers_after > 0))
        if control:
            keep &= ((m_before > 0) & (m_after > 0) & (z_before > 0) & (z_after > 0) & np.isfinite(ratio)
                     & (ratio > 0))
            keep &= (ratio >= 1 / RATIO_LIMIT) & (ratio <= RATIO_LIMIT)
    c = pn.pairs.iloc[p_[keep]]
    e = pd.DataFrame({
        "store_id": c["st"].to_numpy(), "option_id": c["o"].to_numpy(),
        "subcategory": c["sc"].to_numpy(), "price_segment": c["ps"].to_numpy(),
        "day": pn.day0 + pd.to_timedelta(d0[keep], unit="D"),
        "n_before": n_before[keep].astype(np.int64), "n_after": n_after[keep].astype(np.int64),
        "rate": rate[keep], "peers_before": peers_before[keep], "peers_after": peers_after[keep],
        "stable_count": k_count[keep], "stable_before": k_before[keep], "stable_after": k_after[keep],
        "group_before": group_before[keep], "lost_before": lost_before[keep], "lost_after": lost_after[keep],
        "group_after": group_after[keep], "ratio": ratio[keep], "ratio_total": ratio_total[keep],
        "x_control_before": x_k0[keep], "x_control_after": x_k1[keep]})
    n = e["n_after"]
    e["lift"] = n * (e["stable_after"] - e["stable_before"] * e["ratio"])     # the lift at share = 0 (diagnosis)
    e["expected"] = n * e["rate"] * e["ratio"]                     # A's demand on those days (diagnosis)
    return ordering.sort_frame(e, ["day", ("store_id", "store_id"), ("option_id", "option_id")]
                               ).reset_index(drop=True)


def placebo_table(events: pd.DataFrame, sales: pd.DataFrame, *, step: int = PLACEBO_STEP,
                  max_windows: int | None = PLACEBO_MAX, seed: int = 0, control: bool | str = True) -> pd.DataFrame:
    """Windows with a true effect of zero (module note, "The placebo"): (pair, d0) where A is `in_stock` on
    every day of `d0 − BEFORE_DAYS .. d0 + AFTER_DAYS`; `d0` from `BEFORE_DAYS` every `step` days. If the
    windows exceed `max_windows`, a seeded sample. The measures through the same path as `event_table`
    (`measures`): the before window the `BEFORE_DAYS` days before `d0`, the after window `d0 + 1 .. d0 +
    AFTER_DAYS` (A stays in stock)."""
    pn = panel(events, sales)
    W, V = BEFORE_DAYS, AFTER_DAYS
    st = pn.state == _CODE["in_stock"]
    cs = np.concatenate([np.zeros((st.shape[0], 1)), np.cumsum(st, axis=1)], axis=1)
    d = np.arange(W, pn.D - V, step)
    p_, i = np.nonzero((cs[:, d + V + 1] - cs[:, d - W]) == W + V + 1)
    d0 = d[i]
    if max_windows is not None and len(p_) > max_windows:
        chosen = np.sort(np.random.default_rng(seed).choice(len(p_), max_windows, replace=False))
        p_, d0 = p_[chosen], d0[chosen]
    before_day, before = _window(d0, np.arange(-W, 0), pn.D)
    after_day, after = _window(d0, np.arange(1, V + 1), pn.D)
    return measures(pn, p_, d0, before, before_day, after, after_day, control=control)


def placebo_rate(e: pd.DataFrame) -> float:
    """The stable peer basket's drift against the control, in units of A's demand: `Σ lift ÷ Σ expected`
    (signed; its true value in a placebo window is 0)."""
    return float(e["lift"].sum() / e["expected"].sum())


def placebo_residual(e: pd.DataFrame, share: float) -> float:
    """The model's residual in the placebo windows, in units of A's demand: `Σ n (B_after − B_before × g ×
    (1 + share × x_after) ÷ (1 + share × x_before)) ÷ Σ n r g` (A in stock: A's demand is not added to `U`,
    `S` includes A's sales). ~0 at the given `share` if the model and the control are right; it differs from
    `placebo_rate` by also taking out the expected effect of the other options emptying and filling."""
    a = _inputs(e)
    infl = 1 + share * a["x0"]
    g = _trend(a, share)
    x1 = _ratio(a["lost_after"] / infl, a["group_after"], share)
    n = a["n_after"]
    expected = a["stable_before"] * g * (1 + share * x1) / infl
    return float((n * (a["stable_after"] - expected)).sum() / (n * a["rate"] * g).sum())
