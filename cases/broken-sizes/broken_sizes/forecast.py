"""The horizon demand forecast (spec §0, R9; Rulings R8, R33). A decision module: open information only, it
does not look past the decision day.

    learnt(con, season, cache=None, source_identity=None) -> Learnt
    horizon_demand(g: DecisionInput, lt: Learnt) -> DataFrame [store_id, product_id, mu_full, mu_markdown,
                                                              price_full, price_markdown]
    promotion_rates(promotions, region, type, category, line, days) -> [P, D] (store, option) pair × day rate

**Multipliers** come from `markdown_calendar.learning.learn` (the Markdown calendar case's tested decision
module; `end` = the decision day, so no row after the decision enters learning): ε̂ promotion, weekday,
special day, size share, life cycle, transaction discount, returns. Learning takes minutes on the real
data; with `cache` the daily table and the shared multipliers are kept there.

**Cells (R10).** For every option with an eligible broken candidate pair (`eligibility.candidates(g).eligible`),
every SKU row in the `eligible` stores that hold stock of that option on the decision day (`g.cells` option ×
store total > 0): the cell exists even if the broken size's own sales and stock are zero. A store that
never stocked the option can be neither receiver nor donor and is left out. The rate and the chain share
are still built from the evidence of every eligible store (a store that sold out gives evidence); the
filter comes last.

**Promotion rate (R33).** `g.promotions` is every row of the published `promotion` table (Black Friday,
category, second item; open plan information, not cut after the decision). The (store, option, day) rate
follows the v4 engine's rule (`perakende_veri.v4.kampanya.kampanya_orani`; not imported, the rule is
written again in `promotion_rates`, and `test_promotion_mapping_equals_v4` matches it day by day with the
engine's on the SMALL world): a promotion is active if `start_date ≤ day ≤ end_date`; an empty scope is
all, a filled scope is membership of the comma-separated list (`scope_category` the option's category;
`scope_line` its line, and the decision's options are always `constants.LINE`, so `Basic,NOS` promotions
do not touch them; `scope_region` the store's region, a region scope leaves Online out); overlapping
promotions take the highest rate. Black Friday is one of them (no scope, 30%).

**Day multiplier (R12, R33).** The daily character of an (option, store) pair

    c(day) = weekday("store", day of week) × special day × life(weeks since launch) × (1 − rate)^(−ε̂_promotion[category])

the rate in the window and in phase 1 the day's promotion rate, in phase 2 `max(MARKDOWN_RATE, promotion)`
(the engine's `oran_talep = max(md, promotion)`; md is Lumoda's open policy, at least 30% from the markdown
day). One special-day kind, in the priority of `retail_analytics.multipliers` (Black Friday's Friday, the
Black Friday days after, holiday, markdown start week); the holidays from `g.calendar`, the Black Friday
periods from the `type = 'black_friday'` rows of `g.promotions`. Per pair `F` = the mean character of the
28-day window, `S1`, `S2` = the character sums of phase 1 and phase 2. `ValueError` if `calendar` does not
cover the window and the horizon.

**Base rate.** At option × store level, corrected for days in stock, over the last 28 days before the decision

    r = Σ_s (sales_s ÷ F) ÷ Σ_s (in_stock_days_s × share_s)          (s: the option's SKUs in the store)

Sales are divided by the pair's `F` first: the window's promotions (on the pairs they cover), Black Friday,
the weekday and the life cycle do not inflate the base (the averaged-character version of the day-by-day
division of `markdown_calendar.forecast`); a regional promotion cleans only the evidence of the stores it
covers, and the chain rate is built from the cleaned sales too. `share_s` is the size share (the
store-specific row if there is one, else the chain `"*"`; normalised to 1 within store × option);
`in_stock_days` is the sum of the Monday snapshots of `g.in_stock` (days on the shelf in the previous 7)
falling in the window, so censored days leave the denominator. The cell rate is `r × share_s`: a broken
size has demand in proportion to its size share even without sales. If the denominator is below
`RATE_THRESHOLD` (7 option-days) the evidence is too thin; the store falls back to the option's **chain
rate**. The chain rate is the same formula over the eligible stores (Σ sales ÷ Σ denominator) and is the
rate of the denominator-weighted average store; a store is larger by the ratio of its share of the
option's season-to-date sales to that average store's share (equal shares give the chain rate; with no
sales in the season the shares are equal). The ratio's denominator is the average store's share, not the
number of stores (1/n): if only a few stores sell the option, the 1/n scale would inflate the fallback
rate by the number of stores.

**Horizon.** Phase 1 [decision + ARRIVAL_DAYS, markdown), phase 2 [markdown, exit): `mu_full = r × share ×
S1`, `mu_markdown = r × share × S2` (expected demand). The prices are net prices after the returns share,
the phase's daily character (its expected demand) weighting the average:

    price_full     = list × Σ_phase1 c × (1 − promotion; on a day without promotion 1 − transaction) ÷ Σ_phase1 c × (1 − returns["store"])
    price_markdown = list × Σ_phase2 c × (1 − max(0.30, promotion)) ÷ Σ_phase2 c × (1 − returns["store"])

A promoted day sells at the promotion price (the engine has the transaction discount only on a day whose
rate is 0); in a phase without promotions `price_full = list × (1 − transaction) × (1 − returns)`,
`price_markdown = list × 0.70 × (1 − returns)`. If the phase's character is 0, the unweighted day mean; if
the phase is empty, the price without promotion (the same contract as `referee.oracle_input`).

**Model limits (deliberately not corrected; R33).** Against the oracle, the main sources of bias besides
promotions: (1) **Substitution.** The engine passes part of the unmet demand to options in stock in the same
(store, subcategory, price segment) group; the published `sales` carry it as the receiver cell's ordinary
sales and cannot separate it. So the base rate measures the in-stock cell's sales potential, while the
oracle counts the cell's own demand: the substitution flowing in during the window inflates the base by
~10% (in the diagnosis sales ÷ own sales 1.117 in AW24, 1.103 in SS25). A transfer that completes a broken
size reduces the sell-outs and so the substitution too; the forecast overstates the transfer's value by
that share. (2) **Life cycle.** `markdown_calendar.learning`'s chain of matched in-stock cells carries, at
every link, the substitution flowing to the options left in stock as the season advances and the sibling
options sell out; the bias multiplies from link to link. Jumper and Coat (Trench coat less) curves fall
much more slowly than they should: in AW24 a trend bias of ×1.24 in phase 1 and ×1.61 in phase 2
(diagnosis §4). The correction is the shared learning module's job (a read-only sibling case).

**Other simplifications.** (1) In phase 2 the markdown is a flat 30% (the floor of Lumoda's open policy);
the real path is a little deeper and spread across options (price multiplier ×0.93–0.95); in phase 1
Lumoda's markdowns before the markdown day are not known (×0.97–0.98). The price path is not open
information; these two pull the forecast down a little. (2) Demand scales with one ε̂ (the option's
category). (3) The horizon is a Poisson mean; the distribution is the optimisation's job. (4) Demand does
not depend on stock (a cell without stock carries demand too): Σ mu is larger than the published sales,
which stock constrains; compare with `min(mu, stock)`.

**Known deviation.** On the real data, over the stocked cells, Σ min(mu_full, stock) ÷ published sales is
1.00 in AW24 and 0.96 in SS25; the data test checks it within [0.75, 1.35]. This check cannot see the bias,
because the sales include the substitution too. Against the oracle the bias (path 0, every cell; R27) of
mu_full / mu_markdown is +33% / +66% in AW24 (the two model limits above), +14% / +18% in SS25 (+62% / +67%
before the promotions were cleaned out; the rest is substitution).

The decision-moment lock is in two places: `source.decision_input` has cut everything after the decision;
this module also narrows the window itself to `[decision − 28, decision)` (sales) and `(decision − 28,
decision]` (snapshots), and raises `ValueError` if `lt.end > decision` (a learning that has seen past the
decision is not used).

**Order.** The cells arrive in canonical (store, option, size) order (`source.decision_input`); the pair
grouping (`sort=False`, `pd.factorize`) follows that order, so the sums run in the Turkish order.
"""

from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from markdown_calendar import learning
from markdown_calendar.learning import Learnt, life_cycle_rate

from broken_sizes import constants, eligibility
from broken_sizes.source import DecisionInput

RATE_WINDOW_DAYS = 28       # the base rate window (days)
RATE_THRESHOLD = 7.0        # the least Σ in-stock days × share for an (option, store) rate (option-day equivalent)
MARKDOWN_RATE = 0.30        # the rate after the markdown day (Lumoda's open policy: at least 30%)
_FRIDAY = 4
CHANNEL = "store"           # the physical store channel (the key of the weekday and returns tables)
COLUMNS = ["store_id", "product_id", "mu_full", "mu_markdown", "price_full", "price_markdown"]
# The special-day kinds in priority order (`markdown_calendar.learning`'s `special_day` keys)
SPECIAL_DAYS = ("black_friday", "black_friday_after", "holiday", "markdown_start_week")
BLACK_FRIDAY = "black_friday"   # the promotion type (glossary values.tsv, `promotion_type`)
ONLINE = "Online"               # the store type a region scope leaves out


def learnt(con: duckdb.DuckDBPyConnection, season: str, cache: Path | None = None,
           source_identity: str | None = None) -> Learnt:
    """What is learnt from the rows before `season`'s decision day (`markdown_calendar.learning.learn`; end =
    the decision day). A season outside the test seasons `ValueError`. `cache`/`source_identity`: the
    learning's cache (the identity is required for an in-memory connection)."""
    if season not in constants.DECISION:
        raise ValueError(f"not a test season: {season!r} (valid: {constants.TEST_SEASONS})")
    return learning.learn(con, season, constants.DECISION[season], cache=cache, source_identity=source_identity)


def _empty() -> pd.DataFrame:
    return pd.DataFrame({"store_id": pd.Series(dtype=object), "product_id": pd.Series(dtype=object),
                         "mu_full": pd.Series(dtype=float), "mu_markdown": pd.Series(dtype=float),
                         "price_full": pd.Series(dtype=float), "price_markdown": pd.Series(dtype=float)})


def _days(first: date, last: date) -> np.ndarray:
    """The days [first, last) (datetime64[D])."""
    return np.arange(np.datetime64(first, "D"), np.datetime64(last, "D"))


def _weekday(days: np.ndarray) -> np.ndarray:
    """Monday 0 ... Sunday 6 (1970-01-01 is a Thursday)."""
    return (days.astype("datetime64[D]").astype(np.int64) + 3) % 7


def _size_share(cells: pd.DataFrame, ss: pd.DataFrame) -> np.ndarray:
    """The size share per cell: the store-specific row, else the chain (`"*"`); normalised to 1 within
    store × option (equal if all are 0 or unknown). In `cells` order."""
    store = ss["store_id"].astype(str)
    product = ss["product_id"].astype(str)
    chain = pd.Series(ss["share"].to_numpy(float)[(store == "*").to_numpy()],
                      index=product[store == "*"].to_numpy()).groupby(level=0).first()
    own_ = ss[store != "*"]
    own = pd.Series(own_["share"].to_numpy(float),
                    index=pd.MultiIndex.from_arrays([store[store != "*"].to_numpy(), product[store != "*"].to_numpy()]))
    own = own.groupby(level=[0, 1]).first()
    m, u = cells["store_id"].astype(str), cells["product_id"].astype(str)
    a = own.reindex(pd.MultiIndex.from_arrays([m.to_numpy(), u.to_numpy()])).to_numpy(float) \
        if len(own) else np.full(len(cells), np.nan)
    z = chain.reindex(u.to_numpy()).to_numpy(float)
    share = np.where(np.isfinite(a), a, z)
    share = np.where(np.isfinite(share) & (share > 0), share, 0.0)
    key = pd.MultiIndex.from_arrays([m.to_numpy(), cells["option_id"].astype(str).to_numpy()])
    series = pd.Series(share, index=key)
    total = series.groupby(level=[0, 1]).transform("sum").to_numpy()
    count = series.groupby(level=[0, 1]).transform("size").to_numpy()
    return np.where(total > 0, share / np.where(total > 0, total, 1.0), 1.0 / count)


def _evidence(g: DecisionInput, cells: pd.DataFrame) -> pd.DataFrame:
    """Per cell the gross sales of the last `RATE_WINDOW_DAYS` days (`sold`), the days in stock (`days`) and
    the season-to-date gross sales (`season`); only `date < decision` (sales), `date <= decision`
    (snapshots)."""
    decision = pd.Timestamp(g.decision)
    first = decision - timedelta(days=RATE_WINDOW_DAYS)
    s = g.sales[(g.sales["date"] < decision) & (g.sales["units"] > 0)]
    sold = s[s["date"] >= first].groupby(["store_id", "product_id"], observed=True)["units"].sum()
    season = s.groupby(["store_id", "product_id"], observed=True)["units"].sum()
    f = g.in_stock[(g.in_stock["date"] > first) & (g.in_stock["date"] <= decision)]
    days = f.groupby(["store_id", "product_id"], observed=True)["in_stock_days"].sum()
    key = pd.MultiIndex.from_frame(cells[["store_id", "product_id"]])
    return pd.DataFrame({"sold": sold.reindex(key, fill_value=0).to_numpy(float),
                         "days": days.reindex(key, fill_value=0).to_numpy(float),
                         "season": season.reindex(key, fill_value=0).to_numpy(float)}, index=cells.index)


def _rates(h: pd.DataFrame) -> pd.Series:
    """The base rate `r` per (option, store); `h` columns: option_id, store_id, sold (divided by the pair's
    window character), days, season, share. Returned in cell order (each cell gets its pair's rate)."""
    h = h.assign(share_days=h["days"] * h["share"])
    pair = h.groupby(["option_id", "store_id"], sort=False)[["sold", "share_days", "season"]].sum()
    o = pair.index.get_level_values("option_id")
    total = {k: pair[k].groupby(o).transform("sum") for k in ("sold", "share_days", "season")}
    n = pair["sold"].groupby(o).transform("size")
    share_m = (pair["season"] / total["season"].where(total["season"] > 0, 1.0)).where(total["season"] > 0, 1.0 / n)
    # The fallback rate: the chain rate (Σ sales ÷ Σ denominator) is the rate of the denominator-weighted
    # average store; a store is larger by the ratio of its own season share to that average store's share
    # (equal shares = the chain rate).
    denominator = total["share_days"].where(total["share_days"] > 0, 1.0)
    mean_share = (pair["share_days"] * share_m).groupby(o).transform("sum") / denominator
    fallback = (total["sold"] / denominator * share_m / mean_share.where(mean_share > 0, 1.0)).where(
        (total["share_days"] > 0) & (mean_share > 0), 0.0)
    own = (pair["sold"] / pair["share_days"].where(pair["share_days"] > 0, 1.0)).where(pair["share_days"] > 0, 0.0)
    r = own.where(pair["share_days"] >= RATE_THRESHOLD, fallback)
    return r.reindex(pd.MultiIndex.from_frame(h[["option_id", "store_id"]])).set_axis(h.index)


def _day_tables(g: DecisionInput, lt: Learnt) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(days, weekday × special-day multiplier) for the window, phase 1 and phase 2.

    One special-day kind, by priority (as `retail_analytics.multipliers`' special kinds): a Friday in a
    Black Friday period `black_friday`, the period's other days `black_friday_after`, other holidays
    `holiday`, the 7 days from the markdown day `markdown_start_week`. The Black Friday periods are the
    `type = 'black_friday'` rows of `g.promotions`; their price effects are not here but in
    `promotion_rates`, with the other promotions."""
    decision, markdown = g.decision, g.markdown
    days = {"window": _days(decision - timedelta(days=RATE_WINDOW_DAYS), decision),
            "phase1": _days(decision + timedelta(days=constants.ARRIVAL_DAYS), markdown),
            "phase2": _days(markdown, g.exit)}
    calendar = g.calendar["date"].to_numpy().astype("datetime64[D]")
    first, last = min(d[0] for d in days.values() if len(d)), max(d[-1] for d in days.values() if len(d))
    if len(calendar) == 0 or calendar.min() > first or calendar.max() < last:
        raise ValueError(f"the calendar does not cover the days [{first}, {last}] (the decision input must be "
                         "built with the `calendar` table)")
    holidays = calendar[g.calendar["is_holiday"].to_numpy(bool)]
    weekday_table = np.array([float(lt.weekday.get((CHANNEL, w), 1.0)) for w in range(7)])
    special = {t: float(lt.special_day.get(t, 1.0)) for t in SPECIAL_DAYS}
    bf_periods = g.promotions[g.promotions["type"] == BLACK_FRIDAY]
    out = {}
    for name, d in days.items():
        weekday = _weekday(d)
        bf = np.zeros(len(d), dtype=bool)
        for b in bf_periods.itertuples(index=False):
            bf |= (d >= np.datetime64(pd.Timestamp(b.start_date).date(), "D")) \
                & (d <= np.datetime64(pd.Timestamp(b.end_date).date(), "D"))
        mw = (d >= np.datetime64(markdown, "D")) & (d < np.datetime64(markdown, "D") + np.timedelta64(7, "D"))
        kinds = (("black_friday", bf & (weekday == _FRIDAY)), ("black_friday_after", bf),
                 ("holiday", np.isin(d, holidays)), ("markdown_start_week", mw))
        f, taken = np.ones(len(d)), np.zeros(len(d), dtype=bool)
        for kind, mask in kinds:
            mask = mask & ~taken
            f[mask] *= special[kind]
            taken |= mask
        out[name] = (d, weekday_table[weekday] * f)
    return out


def _filled(scope) -> bool:
    """Is the scope text filled (empty, None or NaN: all)?"""
    return not (scope is None or (isinstance(scope, float) and np.isnan(scope)) or not str(scope))


def _scope(values: np.ndarray, scope) -> np.ndarray:
    """An empty scope = all; otherwise membership of the comma-separated set (the v4 engine's
    `_kapsam_maskesi`)."""
    if not _filled(scope):
        return np.ones(len(values), dtype=bool)
    return np.isin(values, str(scope).split(","))


def promotion_rates(promotions: pd.DataFrame, region, type, category, line, days: np.ndarray) -> np.ndarray:
    """[P, D] (store, option) pair × day promotion rate (module note "Promotion rate"). `region`, `type` are
    the pair's store's, `category`, `line` its option's [P] values; `days` calendar days (datetime64). A
    promotion is active on a day if `start_date ≤ day ≤ end_date`; an empty scope is all; a region scope
    leaves Online out; overlapping promotions take the highest rate (the v4 `kampanya.kampanya_orani` rule,
    from the published table)."""
    region, type_, cat, line_ = (np.asarray(x).astype(str) for x in (region, type, category, line))
    day = np.asarray(days).astype("datetime64[D]").astype("datetime64[ns]")
    online = type_ == ONLINE
    rate = np.zeros((len(region), len(day)))
    for k in promotions.itertuples(index=False):
        active = (day >= pd.Timestamp(k.start_date).to_datetime64()) & (day <= pd.Timestamp(k.end_date).to_datetime64())
        if not active.any():
            continue
        pair = _scope(cat, k.scope_category) & _scope(line_, k.scope_line)
        if _filled(k.scope_region):
            pair &= _scope(region, k.scope_region) & ~online
        if pair.any():
            ix = np.ix_(pair, active)
            rate[ix] = np.maximum(rate[ix], float(k.discount_rate))
    return rate


def _weighted(c: np.ndarray, price: np.ndarray, empty: float) -> np.ndarray:
    """[P] per pair the `c`-weighted (daily character, in proportion to expected demand) mean price rate;
    the unweighted day mean if the pair's phase character is 0, `empty` if the phase is empty."""
    if c.shape[1] == 0:
        return np.full(len(c), empty)
    total = c.sum(axis=1)
    return np.where(total > 0, (c * price).sum(axis=1) / np.where(total > 0, total, 1.0), price.mean(axis=1))


def _pair_multipliers(g: DecisionInput, lt: Learnt, pair: pd.DataFrame, day: dict) -> dict[str, np.ndarray]:
    """[P] per (option, store) pair: `F` the window's mean daily character, `S1`, `S2` the character sums of
    phase 1 and phase 2, `p1`, `p2` the phases' demand-weighted price rate (to the list price, before
    returns). Daily character = weekday × special day × life × (1 − rate)^(−ε̂_promotion[category]); the rate
    in the window and phase 1 the day's promotion rate, in phase 2 max(`MARKDOWN_RATE`, promotion). The
    price rate in phase 1 is 1 − promotion on a promoted day, 1 − transaction on a day without; in phase 2
    1 − max(`MARKDOWN_RATE`, promotion)."""
    o_code, o_name = pd.factorize(pair["option_id"])
    opt = g.options.set_index("option_id").loc[o_name]
    st = g.stores.set_index("store_id").loc[pair["store_id"]]
    eps = np.array([lt.eps(u, "promotion") for u in opt["category"]], dtype=float)[o_code][:, None]
    curves = [lt.life_cycle_curve(o["subcategory"], o["category"], o["wave"]) for _, o in opt.iterrows()]
    launch = [None if pd.isna(t) else np.datetime64(pd.Timestamp(t).date(), "D") for t in opt["launch_date"]]
    scope = dict(region=st["region"].to_numpy(), type=st["type"].to_numpy(),
                 category=opt["category"].to_numpy()[o_code], line=np.full(len(pair), constants.LINE))

    def life(j: int, d: np.ndarray) -> np.ndarray:
        if launch[j] is None:
            return np.ones(len(d))
        return life_cycle_rate(curves[j], (d - launch[j]).astype("timedelta64[D]").astype(np.int64) // 7)

    c, price = {}, {}
    for name, (d, f) in day.items():
        base = np.stack([f * life(j, d) for j in range(len(o_name))])[o_code]                  # [P, D]
        rate = promotion_rates(g.promotions, days=d, **scope)
        if name == "phase2":
            rate = np.maximum(rate, MARKDOWN_RATE)
        c[name] = base * (1.0 - rate) ** (-eps)
        price[name] = np.where(rate > 0, 1.0 - rate, 1.0 - lt.transaction_discount) if name == "phase1" else 1.0 - rate
    return {"F": c["window"].mean(axis=1), "S1": c["phase1"].sum(axis=1), "S2": c["phase2"].sum(axis=1),
            "p1": _weighted(c["phase1"], price["phase1"], 1.0 - lt.transaction_discount),
            "p2": _weighted(c["phase2"], price["phase2"], 1.0 - MARKDOWN_RATE)}


def horizon_demand(g: DecisionInput, lt: Learnt) -> pd.DataFrame:
    """Horizon demand and net prices per cell (store × SKU): [store_id, product_id, mu_full, mu_markdown,
    price_full, price_markdown] (module docstring); rows in `g.cells` order. Only the cells of the options
    with an eligible candidate, in the eligible stores holding stock of that option on the decision day."""
    if lt.test_season != g.season:
        raise ValueError(f"the learnt season is {lt.test_season!r}, the decision input's {g.season!r}")
    if pd.Timestamp(lt.end) > pd.Timestamp(g.decision):
        raise ValueError(f"the learning has seen past the decision day: end {lt.end} > decision {g.decision}")
    cand = eligibility.candidates(g)
    opt_ok = set(cand.loc[cand["eligible"].astype(bool), "option_id"])
    store_ok = set(g.stores.loc[g.stores["eligible"].astype(bool), "store_id"])
    cells = g.cells[g.cells["option_id"].isin(opt_ok) & g.cells["store_id"].isin(store_ok)]
    if cells.empty:
        return _empty()
    cells = cells.reset_index(drop=True)

    # The character per pair (promotions included); every cell takes its pair's value.
    key = cells[["option_id", "store_id"]]
    pair = key.drop_duplicates().reset_index(drop=True)
    cc = _pair_multipliers(g, lt, pair, _day_tables(g, lt))
    ci = pd.MultiIndex.from_frame(pair).get_indexer(pd.MultiIndex.from_frame(key))

    # The rate, the chain rate and the share use the evidence of the stores without stock (sold out) too;
    # the output is filtered afterwards. Sales are divided by the pair's window character first (promotion,
    # Black Friday, weekday, life cleaned out).
    h = pd.concat([key, _evidence(g, cells)], axis=1)
    F = cc["F"][ci]
    h["sold"] = np.divide(h["sold"].to_numpy(float), F, out=np.zeros(len(cells)), where=F > 0)
    h["share"] = _size_share(cells, lt.size_share)
    base = _rates(h).to_numpy(float) * h["share"].to_numpy()
    net = 1.0 - float(lt.returns.get(CHANNEL, 0.0))
    list_price = cells["list_price"].to_numpy(float)
    t = pd.DataFrame({
        "store_id": cells["store_id"].to_numpy(), "product_id": cells["product_id"].to_numpy(),
        "mu_full": base * cc["S1"][ci], "mu_markdown": base * cc["S2"][ci],
        "price_full": list_price * cc["p1"][ci] * net, "price_markdown": list_price * cc["p2"][ci] * net})[COLUMNS]
    stocked_pair = cells.groupby(["option_id", "store_id"])["stock"].transform("sum").to_numpy() > 0
    return t[stocked_pair].reset_index(drop=True)
