"""The Simple estimator's day profile: multiplicative multipliers (spec §4.4).

    day_profile = weekday(channel, day) × special day × (1 − rate)^(−ε̂_promotion(category))
                  × life_cycle(line, subcategory, age week)

Every multiplier is learnt from in-stock cell-days (`day_state = in_stock`; the
target is `gross_sales`, returns are not demand; `sold_out` days are censored).
`learn` is given 2023–2024 only. The input has the `features.add` shape.

Learning order and rules (each step divides the previous step's multiplier out of
sales):

    weekday      per channel; holidays, Black Friday, markdown-start weeks and
                 promotion days left out. A week × day-of-week multiplicative
                 Poisson model (iterative proportional fitting): every calendar week
                 gets its own level, so seasonality and the in-week spread of
                 non-promotion days do not bias the ratio. The seven days average 1.
    promotion_elasticity
                 difference in differences. For each promotion, the in-stock daily
                 sales of the covered cells on promotion days ÷ their in-stock daily
                 sales over the previous 14 days; the same ratio in uncovered cells
                 (stores the promotion never touched, in the same channel × category
                 × line stratum) — the ratio of ratios. Sales are first divided by
                 the weekday multiplier. Rows without markdown only; a covered cell's
                 promotion day is that promotion's day, the pre-period and control
                 rows have no promotion. Cells with in-stock days in both periods
                 count. ε̂ = ln(ratio) / (−ln(1 − promotion rate)); per category a
                 covered-cell-day weighted mean. The `"*"` key is the mean over all
                 strata; a category without an estimate uses it in the profile. A
                 promotion without a control (empty scope: second item, Black
                 Friday) contributes nothing.
    special_day  black_friday (the Friday of the BF period), black_friday_after (the
                 other BF days), holiday, markdown_start_week; a day has one kind,
                 in this priority (in the v4 calendar the BF Friday is a holiday but
                 its traffic is the opposite of a holiday's; the BF jump is on the
                 Friday only). Sales are divided by the price multiplier (the price
                 effect comes out) and summed to option × channel × day; every day of
                 a kind is compared with the same option's neighbours on the same
                 weekday: symmetric pairs (−7, +7) and (−14, +14), when neither end is
                 a special or promotion day (a linear trend cancels); Σ sales ÷ Σ
                 (in-stock SKU-days × the neighbours' rate per SKU-day). A kind never
                 observed is not in the dictionary (multiplier 1).
    markdown_elasticity
                 reported only, not in the profile. In cells where the markdown rate
                 rises on a Monday, the 14 days on either side (the two weeks before
                 steady at p0, the two weeks after steady at p1), no control group.
                 Sales are divided by the weekday and special-day multipliers,
                 promotion days left out. A pooled ratio per (category, channel,
                 Monday, p0, p1); ε̂ = ln(ratio) / (−ln((1 − p1)/(1 − p0))); per
                 category a cell-day weighted mean. Markdown is endogenous (what does
                 not sell gets marked down), so it is biased; the article's elasticity
                 trap.
    life_cycle   per line × subcategory × age week (age_days // 7):
                 Σ adjusted sales ÷ Σ in-stock cell-days; the adjustment is weekday ×
                 special day × price. A week with fewer than 100 cell-days is filled
                 from its neighbouring weeks. Normalised to the mean of weeks 0–4. 1
                 for continuity products (age_days −1); after the last learnt week,
                 the last week's value.
    size_share   within store × option, each SKU's share of the in-stock-day sales
                 rate (rate = Σ sales ÷ in-stock days; a size left with little stock
                 does not lose share). If store × option has fewer than 30 in-stock
                 SKU-days no row is written; the chain share (`store_id = "*"`) is
                 used.

The estimators (`demand`) rebuild the size share from their own observation pool
with `size_share`: the share is product-specific and 2025's new options are not in
2023–2024.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Special-day kinds, in priority order (a day has one kind). The Black Friday
# promotion starts on a Friday and runs a few days; the traffic jump is on the Friday
# only (v4: Friday ×1.8, the following days ×1.0, once the price effect is out), hence
# two kinds: `black_friday` (the Friday of the BF period) and `black_friday_after`. In
# the v4 calendar the BF Friday is `is_holiday` but its traffic is the opposite of a
# holiday's: BF comes before holiday. The holiday effect is stronger than the
# markdown start's.
SPECIAL_DAYS = ("black_friday", "black_friday_after", "holiday", "markdown_start_week")
_FRIDAY = 4
PRE_DAYS = 14         # promotion pre-period and markdown window (days)
SIZE_THRESHOLD = 30   # minimum in-stock SKU-days for a store × option share
LIFE_THRESHOLD = 100  # minimum in-stock cell-days in an age week
_NEIGHBOURS = (7, 14)  # neighbours of a special day on the same weekday (± days)
_DEFAULT_ELASTICITY = 0.0


def _empty_life_cycle() -> pd.DataFrame:
    return pd.DataFrame({"line": pd.Series(dtype=object), "subcategory": pd.Series(dtype=object),
                         "age_week": pd.Series(dtype=np.int32),
                         "life_cycle_index": pd.Series(dtype=np.float64)})


def _empty_size_share() -> pd.DataFrame:
    return pd.DataFrame({k: pd.Series(dtype=object) for k in ("store_id", "option_id", "product_id")}
                        | {"share": pd.Series(dtype=np.float64)})


@dataclass
class Multipliers:
    """Learnt multipliers. A missing key is neutral: weekday and special day 1,
    elasticity `"*"` (0 if that is missing too), a life-cycle group not in the table
    1."""
    weekday: dict = field(default_factory=dict)               # (channel, 0..6) -> multiplier
    special_day: dict = field(default_factory=dict)           # kind -> multiplier
    promotion_elasticity: dict = field(default_factory=dict)  # category -> ε̂ ("*" all)
    markdown_elasticity: dict = field(default_factory=dict)   # category -> ε̂ ("*" all)
    life_cycle: pd.DataFrame = field(default_factory=_empty_life_cycle)
    size_share: pd.DataFrame = field(default_factory=_empty_size_share)


# ------------------------------------------------------------------ helpers

def day_numbers(dates: pd.Series) -> np.ndarray:
    """Date column -> days since 1970-01-01 (int32)."""
    return dates.to_numpy().astype("datetime64[D]").astype(np.int64).astype(np.int32)


def codes(series: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """(row -> category code (int32, empty -1), categories).

    When building keys from codes, convert to int64 first (overflow)."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return series.cat.codes.to_numpy().astype(np.int32), series.cat.categories
    code, categories = pd.factorize(series, use_na_sentinel=True)
    return code.astype(np.int32), pd.Index(categories)


def in_stock_only(df: pd.DataFrame) -> pd.DataFrame:
    """Only in-stock rows if there is a `day_state` column (no copy if all are)."""
    if "day_state" not in df.columns:
        return df
    in_stock = (df["day_state"] == "in_stock").to_numpy()
    return df if in_stock.all() else df[in_stock]


def special_day_kinds(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """One special kind per row (`SPECIAL_DAYS` priority): kind -> bool array.

    Columns read: black_friday, weekday, holiday, markdown_start_week."""
    bf = df["black_friday"].to_numpy(bool)
    friday = df["weekday"].to_numpy() == _FRIDAY
    raw = {"black_friday": bf & friday, "black_friday_after": bf & ~friday,
           "holiday": df["holiday"].to_numpy(bool),
           "markdown_start_week": df["markdown_start_week"].to_numpy(bool)}
    result, taken = {}, np.zeros(len(df), dtype=bool)
    for name in SPECIAL_DAYS:
        result[name] = raw[name] & ~taken
        taken |= result[name]
    return result


def _from_dict(code: np.ndarray, categories: pd.Index, mapping: dict, default: float) -> np.ndarray:
    """Category codes to dictionary values (the loop runs over the categories)."""
    table = np.array([float(mapping.get(str(k), default)) for k in categories] + [default])
    return table[np.where(code >= 0, code, len(categories))]


def _price_multiplier(rate: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """(1 − rate)^(−ε)."""
    return np.exp(-eps * np.log1p(-np.clip(rate, 0.0, 0.99)))


def _grouped_sum(key: np.ndarray, *values: np.ndarray):
    """Sums per key (>= 0): (sorted unique keys, sum arrays...).

    If the key range is small, a dense `bincount` (no sort, little extra memory)."""
    if len(key) == 0:
        return (key.astype(np.int64), *[np.zeros(0) for _ in values])
    top = int(key.max()) + 1
    if top <= 4 * len(key) + 10_000_000:
        count = np.bincount(key, minlength=top)
        present = np.flatnonzero(count)
        return (present.astype(np.int64),
                *[np.bincount(key, weights=v, minlength=top)[present] for v in values])
    unique, inverse = np.unique(key, return_inverse=True)
    return (unique, *[np.bincount(inverse, weights=v, minlength=len(unique)) for v in values])


# --------------------------------------------------------------- weekday

def _weekday(channel: np.ndarray, monday: np.ndarray, wd: np.ndarray, s: np.ndarray,
             nchannel: int) -> np.ndarray:
    """[channel, 0..6] multiplier table: sales ~ week level × day multiplier (IPF)."""
    table = np.ones((nchannel, 7))
    if len(s) == 0:
        return table
    p0 = int(monday.min())
    nw = int((monday.max() - p0) // 7) + 1
    i = (channel * nw + (monday - p0) // 7) * 7 + wd
    S = np.bincount(i, weights=s, minlength=nchannel * nw * 7).reshape(nchannel, nw, 7)
    N = np.bincount(i, minlength=nchannel * nw * 7).reshape(nchannel, nw, 7).astype(np.float64)
    f = np.ones((nchannel, 7))
    with np.errstate(divide="ignore", invalid="ignore"):
        for _ in range(200):
            denom = (N * f[:, None, :]).sum(2)
            w = np.where(denom > 0, S.sum(2) / denom, 0.0)
            denom = (N * w[:, :, None]).sum(1)
            new = np.where(denom > 0, S.sum(1) / denom, np.nan)
            new = new / np.nanmean(new, axis=1, keepdims=True)
            close = np.allclose(np.nan_to_num(new, nan=1.0), np.nan_to_num(f, nan=1.0),
                                rtol=0, atol=1e-10)
            f = new
            if close:
                break
    f = np.where(np.isfinite(f) & (f > 0), f, 1.0)
    return f / f.mean(axis=1, keepdims=True)


# ------------------------------------------------------ promotion elasticity

def _weighted(records: list[tuple[str, float, float]]) -> dict[str, float]:
    """[(category, ε̂, weight)] -> weighted mean per category and "*"."""
    if not records:
        return {}
    d = pd.DataFrame(records, columns=["cat", "eps", "w"])
    d["we"] = d["eps"] * d["w"]
    g = d.groupby("cat")[["we", "w"]].sum()
    result = {str(k): float(v) for k, v in (g["we"] / g["w"]).items()}
    result["*"] = float(d["we"].sum() / d["w"].sum())
    return result


def _period_totals(cell: np.ndarray, group: np.ndarray, stratum: np.ndarray,
                   after: np.ndarray, s: np.ndarray) -> pd.DataFrame:
    """Sales and day counts of the two periods (before/after) per cell; only cells with
    in-stock days in both periods; totals per (group, stratum)."""
    d = pd.DataFrame({"h": cell, "g": group, "k": stratum, "after": after,
                      "s": s.astype(np.float64), "n": 1.0})
    c = d.groupby(["h", "g", "k", "after"], sort=False)[["s", "n"]].sum().unstack("after")
    c = c.dropna()
    c.columns = [f"{a}_{'after' if b else 'before'}" for a, b in c.columns]
    for k in ("s_before", "n_before", "s_after", "n_after"):
        if k not in c.columns:
            c[k] = 0.0
    return c.groupby(level=["g", "k"]).sum()


def _promotion_elasticity(day, cell, store, stratum, stratum_cat, s_w, promo, pid, md,
                          cats: pd.Index) -> dict[str, float]:
    order_ = np.argsort(day, kind="stable")
    ds = day[order_]
    records = []
    for c in np.unique(pid[pid >= 0]):
        inside = np.flatnonzero(pid == c)
        days = np.unique(day[inside])
        first, last = int(days[0]), int(days[-1])
        rate = float(promo[inside].max())
        if not 0 < rate < 1:
            continue
        p = order_[np.searchsorted(ds, first - PRE_DAYS, "left"):np.searchsorted(ds, last, "right")]
        g = day[p]
        before = g < first
        promo_day = ~before & np.isin(g, days)
        clean = md[p] <= 0
        no_promo = promo[p] <= 0
        treated = np.isin(cell[p], np.unique(cell[inside]))
        control = ~treated & ~np.isin(store[p], np.unique(store[inside]))
        pick = clean & ((treated & ((before & no_promo) | (promo_day & (pid[p] == c))))
                        | (control & no_promo & (before | promo_day)))
        p, before = p[pick], before[pick]
        if len(p) == 0:
            continue
        t = _period_totals(cell[p], np.where(treated[pick], 0, 1), stratum[p], ~before, s_w[p])
        if 0 not in t.index.get_level_values("g") or 1 not in t.index.get_level_values("g"):
            continue
        tr, ct = t.xs(0, level="g"), t.xs(1, level="g")
        common = tr.index.intersection(ct.index)
        tr, ct = tr.loc[common], ct.loc[common]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = ((tr["s_after"] / tr["n_after"]) / (tr["s_before"] / tr["n_before"])
                 / ((ct["s_after"] / ct["n_after"]) / (ct["s_before"] / ct["n_before"])))
        x = -np.log(1.0 - rate)
        for k, rr in r.items():
            if np.isfinite(rr) and rr > 0 and stratum_cat[k] >= 0:
                records.append((str(cats[stratum_cat[k]]), float(np.log(rr) / x),
                                float(tr.at[k, "n_after"])))
    return _weighted(records)


# ------------------------------------------------------ markdown elasticity

def _markdown_elasticity(cell, monday, s_adj, md, promo, channel, cat,
                         cats: pd.Index) -> dict[str, float]:
    if len(cell) == 0:
        return {}
    p0 = int(monday.min())
    nw = int((monday.max() - p0) // 7) + 1
    # cell-week table: smallest / largest markdown, sales and days without promotion
    key = cell.astype(np.int64) * nw + (monday - p0) // 7
    order_ = np.argsort(key, kind="stable")
    a = key[order_]
    del key
    starts = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
    a = a[starts]
    mds = md[order_]
    md_min, md_max = np.minimum.reduceat(mds, starts), np.maximum.reduceat(mds, starts)
    del mds
    no_promo = promo[order_] <= 0
    S = np.add.reduceat(np.where(no_promo, s_adj[order_], 0.0), starts)
    N = np.add.reduceat(no_promo.astype(np.float64), starts)
    del no_promo, order_
    h, w = a // nw, a % nw
    hc = np.zeros(int(cell.max()) + 1, dtype=np.int32)   # the cell's channel / category
    hu = np.zeros(int(cell.max()) + 1, dtype=np.int32)
    hc[cell], hu[cell] = channel, cat
    steady = md_min == md_max
    n = len(a)
    i = np.arange(2, n - 1)
    if len(i) == 0:
        return {}

    def same(j, diff):
        return (h[j] == h[i]) & (w[i] - w[j] == diff)

    step = (same(i - 1, 1) & same(i - 2, 2) & same(i + 1, -1)
            & steady[i] & steady[i - 1] & steady[i - 2] & steady[i + 1]
            & (md_min[i] > md_min[i - 1]) & (md_min[i - 1] == md_min[i - 2])
            & (md_min[i + 1] == md_min[i]))
    i = i[step]
    pre_s, pre_n = S[i - 2] + S[i - 1], N[i - 2] + N[i - 1]
    post_s, post_n = S[i] + S[i + 1], N[i] + N[i + 1]
    ok = (pre_n > 0) & (post_n > 0)
    i, pre_s, pre_n, post_s, post_n = i[ok], pre_s[ok], pre_n[ok], post_s[ok], post_n[ok]
    g = pd.DataFrame({"cat": hu[h[i]], "channel": hc[h[i]], "w": w[i],
                      "p0": np.round(md_min[i - 1].astype(np.float64), 4),
                      "p1": np.round(md_min[i].astype(np.float64), 4),
                      "pre_s": pre_s, "pre_n": pre_n, "post_s": post_s, "post_n": post_n})
    g = g.groupby(["cat", "channel", "w", "p0", "p1"])[["pre_s", "pre_n", "post_s", "post_n"]].sum()
    records = []
    for (u, _, _, q0, q1), r in g.iterrows():
        if u < 0 or r["pre_s"] <= 0 or r["post_s"] <= 0:
            continue
        ratio = (r["post_s"] / r["post_n"]) / (r["pre_s"] / r["pre_n"])
        x = -np.log((1 - q1) / (1 - q0))
        records.append((str(cats[int(u)]), float(np.log(ratio) / x), float(r["post_n"])))
    return _weighted(records)


# ------------------------------------------------------------------ special day

def _special_day(opt, channel, nchannel, day, a, flags: dict, promoted) -> dict[str, float]:
    if len(day) == 0:
        return {}
    g0 = int(day.min()) - 20
    ng = int(day.max()) - g0 + 21
    key = (opt.astype(np.int64) * nchannel + channel) * ng + (day - g0)
    K, A, N, promo, *kind = _grouped_sum(key, a, np.ones(len(a)), promoted, *flags.values())
    del key
    kind = dict(zip(flags, [t > 0 for t in kind]))
    special = np.zeros(len(K), dtype=bool)
    for t in kind.values():
        special |= t
    valid = ~special & (promo <= 0)

    def neighbour(o):
        j = np.minimum(np.searchsorted(K, K + o), len(K) - 1)
        return j, (K[j] == K + o) & valid[j]

    # symmetric pairs (−7, +7), (−14, +14): counted when both ends are valid, a linear
    # trend (season, life cycle) cancels
    kA, kN = np.zeros(len(K)), np.zeros(len(K))
    for o in _NEIGHBOURS:
        (j1, b1), (j2, b2) = neighbour(-o), neighbour(o)
        pair = b1 & b2
        kA += np.where(pair, A[j1] + A[j2], 0.0)
        kN += np.where(pair, N[j1] + N[j2], 0.0)
    result = {}
    for name, t in kind.items():
        alone = t & (kN > 0)
        for other, td in kind.items():
            if other != name:
                alone &= ~td
        expected = (N[alone] * kA[alone] / kN[alone]).sum()
        if expected > 0:
            result[name] = float(A[alone].sum() / expected)
    return result


# --------------------------------------------------------------------- life cycle

def _life_cycle(line, lines: pd.Index, sub, subs: pd.Index, age, a) -> pd.DataFrame:
    m = (age >= 0) & (line >= 0) & (sub >= 0)
    if not m.any():
        return _empty_life_cycle()
    aw = (age[m] // 7).astype(np.int64)
    nw = int(aw.max()) + 1
    ns = len(subs)
    i = (line[m] * ns + sub[m]) * nw + aw
    size = len(lines) * ns * nw
    S = np.bincount(i, weights=a[m], minlength=size).reshape(len(lines), ns, nw)
    N = np.bincount(i, minlength=size).reshape(len(lines), ns, nw)
    parts = []
    for li, si in zip(*np.nonzero(N.sum(2))):
        n = N[li, si]
        last = int(np.flatnonzero(n)[-1]) + 1
        n, s = n[:last], S[li, si, :last]
        threshold = LIFE_THRESHOLD if (n >= LIFE_THRESHOLD).any() else 1
        with np.errstate(divide="ignore", invalid="ignore"):
            idx = pd.Series(np.where(n >= threshold, s / n, np.nan))
        idx = idx.interpolate(limit_area="inside").ffill().bfill()
        base = idx.iloc[:5].mean()
        if not np.isfinite(base) or base <= 0:
            continue
        idx = (idx / base).clip(lower=1e-3)
        parts.append(pd.DataFrame({"line": str(lines[li]), "subcategory": str(subs[si]),
                                   "age_week": np.arange(last, dtype=np.int32),
                                   "life_cycle_index": idx.to_numpy()}))
    return pd.concat(parts, ignore_index=True) if parts else _empty_life_cycle()


def _life_cycle_multiplier(df: pd.DataFrame, life_cycle: pd.DataFrame) -> np.ndarray:
    n = len(df)
    if life_cycle.empty or n == 0:
        return np.ones(n)
    age = df["age_days"].to_numpy().astype(np.int64)
    line, lines = codes(df["line"])
    sub, subs = codes(df["subcategory"])
    groups = life_cycle[["line", "subcategory"]].drop_duplicates().reset_index(drop=True)
    lookup = np.full((len(lines) + 1, len(subs) + 1), -1, dtype=np.int64)
    li = pd.Index(lines.astype(str)).get_indexer(groups["line"].astype(str))
    si = pd.Index(subs.astype(str)).get_indexer(groups["subcategory"].astype(str))
    present = (li >= 0) & (si >= 0)
    lookup[li[present], si[present]] = np.flatnonzero(present)
    group = lookup[np.where(line >= 0, line, len(lines)), np.where(sub >= 0, sub, len(subs))]

    # dense table: [group, age week]; the last row is "no group" (1)
    gk = pd.MultiIndex.from_frame(groups).get_indexer(
        pd.MultiIndex.from_frame(life_cycle[["line", "subcategory"]]))
    aw = life_cycle["age_week"].to_numpy().astype(np.int64)
    nw = int(aw.max()) + 1
    M = np.full((len(groups) + 1, nw), np.nan)
    M[gk, aw] = life_cycle["life_cycle_index"].to_numpy()
    last = np.zeros(len(groups) + 1, dtype=np.int64)     # the group's last learnt week
    np.maximum.at(last, gk, aw)
    M = pd.DataFrame(M).ffill(axis=1).bfill(axis=1).to_numpy()
    M[-1] = 1.0
    week = np.clip(age // 7, 0, last[group])
    return np.where((age >= 0) & (group >= 0), M[group, week], 1.0)


# ---------------------------------------------------------------- size share

def size_share_codes(m, u, o, s, nu: int, threshold: int = SIZE_THRESHOLD):
    """Size share at code level.

    Returns: (store keys `m*nu+u` sorted, store shares, chain share of length `nu`
    (NaN: SKU not in the pool), SKU count per option (length o.max()+1))."""
    key, S, N = _grouped_sum(m.astype(np.int64) * nu + u, s, np.ones(len(s)))
    mm, uu = key // nu, key % nu
    opt_u = np.full(nu, -1, dtype=np.int64)
    opt_u[u] = o
    oo = opt_u[uu]
    rate = S / N
    _, inverse = np.unique(mm * (int(oo.max()) + 1 if len(oo) else 1) + oo, return_inverse=True)
    total_n = np.bincount(inverse, weights=N)[inverse]
    total_rate = np.bincount(inverse, weights=rate)[inverse]
    keep = (total_n >= threshold) & (total_rate > 0)
    m_key, m_share = key[keep], rate[keep] / total_rate[keep]

    zS = np.bincount(u, weights=s, minlength=nu)
    zN = np.bincount(u, minlength=nu).astype(np.float64)
    present = zN > 0
    zrate = np.where(present, zS / np.where(present, zN, 1.0), 0.0)
    no = int(o.max()) + 1 if len(o) else 0
    o_u = np.where(opt_u >= 0, opt_u, no)
    orate = np.bincount(o_u[present], weights=zrate[present], minlength=no + 1)
    ocount = np.bincount(o_u[present], minlength=no + 1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_share = np.where(orate[o_u] > 0, zrate / orate[o_u], 1.0 / ocount[o_u])
    z_share = np.where(present, z_share, np.nan)
    return m_key, m_share, z_share, ocount[:no]


def _size_share_table(m, u, o, s, stores, products, options, threshold) -> pd.DataFrame:
    nu = len(products)
    m_key, m_share, z_share, _ = size_share_codes(m, u, o, s, nu, threshold)
    opt_u = np.full(nu, -1, dtype=np.int64)
    opt_u[u] = o
    zu = np.flatnonzero(np.isfinite(z_share))
    store = np.concatenate([np.asarray(stores.astype(str), dtype=object)[m_key // nu],
                            np.full(len(zu), "*", dtype=object)])
    product = np.concatenate([m_key % nu, zu])
    return pd.DataFrame({
        "store_id": store,
        "option_id": np.asarray(options.astype(str), dtype=object)[opt_u[product]],
        "product_id": np.asarray(products.astype(str), dtype=object)[product],
        "share": np.concatenate([m_share, z_share[zu]]),
    })


def size_share(in_stock: pd.DataFrame, threshold: int = SIZE_THRESHOLD) -> pd.DataFrame:
    """`store_id, option_id, product_id, share`; chain share `store_id = "*"`."""
    df = in_stock_only(in_stock)
    if len(df) == 0:
        return _empty_size_share()
    m, stores = codes(df["store_id"])
    u, products = codes(df["product_id"])
    o, options = codes(df["option_id"])
    return _size_share_table(m, u, o, df["gross_sales"].to_numpy(np.float64), stores, products,
                             options, threshold)


# ----------------------------------------------------------------- interface

def learn(in_stock: pd.DataFrame) -> Multipliers:
    """Every multiplier from in-stock cell-days (`features.add` shape).

    If there is a `day_state` column only `in_stock` rows are used. Dates are not
    filtered: the caller passes 2023–2024 only. Memory: narrow types per row (int8–32,
    float32, copy-free views of the input columns); intermediate arrays are released
    when done."""
    df = in_stock_only(in_stock)
    day = day_numbers(df["date"])
    wd = df["weekday"].to_numpy().astype(np.int8)
    monday = day - wd
    s = df["gross_sales"].to_numpy().astype(np.float32)
    channel, channels = codes(df["channel"])
    nchannel = len(channels)
    flags = special_day_kinds(df)
    promo = df["promotion_rate"].to_numpy()
    md = df["markdown_rate"].to_numpy()

    # 1. weekday
    normal = (promo <= 0) & (channel >= 0)
    for b in flags.values():
        normal &= ~b
    wd_table = _weekday(channel[normal], monday[normal], wd[normal], s[normal], nchannel)
    del normal
    weekday = {(str(channels[i]), g): float(wd_table[i, g])
               for i in range(nchannel) for g in range(7)}
    hf = np.vstack([wd_table, np.ones((1, 7))]).astype(np.float32)[
        np.where(channel >= 0, channel, nchannel), wd]

    # 2. promotion elasticity (difference in differences)
    m, stores = codes(df["store_id"])
    u, products = codes(df["product_id"])
    cell = m.astype(np.int64) * len(products) + u
    if len(cell) and cell.max() < 2**31:
        cell = cell.astype(np.int32)
    cat, cats = codes(df["category"])
    line, lines = codes(df["line"])
    # stratum = channel × category × line (codes +1: empty value 0)
    nc1, nl1 = len(cats) + 1, len(lines) + 1
    stratum_code, stratum = np.unique(((channel.astype(np.int64) + 1) * nc1 + cat + 1) * nl1
                                      + line + 1, return_inverse=True)
    stratum = stratum.astype(np.int32)
    stratum_cat = (stratum_code // nl1) % nc1 - 1
    pid, _ = codes(df["promotion_id"])
    eps_p = _promotion_elasticity(day, cell, m, stratum, stratum_cat, s / hf, promo, pid, md,
                                  cats)
    del stratum, pid
    eps = _from_dict(cat, cats, eps_p, eps_p.get("*", _DEFAULT_ELASTICITY)).astype(np.float32)
    price = _price_multiplier(df["discount_rate"].to_numpy(), eps).astype(np.float32)
    del eps

    # 3. special day
    o, options = codes(df["option_id"])
    ok = (o >= 0) & (channel >= 0)
    special_day = _special_day(o[ok], channel[ok], nchannel, day[ok], (s / price)[ok],
                               {name: v[ok] for name, v in flags.items()}, (promo > 0)[ok])
    del ok
    sp = np.ones(len(df), dtype=np.float32)
    for name, f in special_day.items():
        sp[flags[name]] *= np.float32(f)
    del flags
    hf *= sp          # now weekday × special day
    del sp

    # 4. markdown elasticity (report only)
    eps_m = _markdown_elasticity(cell, monday, s / hf, md, promo, channel, cat, cats)
    del cell, monday

    # 5. life cycle
    sub, subs = codes(df["subcategory"])
    hf *= price       # now the whole profile (life cycle aside)
    del price
    life_cycle = _life_cycle(line, lines, sub, subs, df["age_days"].to_numpy(), s / hf)
    del hf, sub, line

    # 6. size share
    ss = _size_share_table(m, u, o, s, stores, products, options, SIZE_THRESHOLD)
    return Multipliers(weekday=weekday, special_day=special_day, promotion_elasticity=eps_p,
                       markdown_elasticity=eps_m, life_cycle=life_cycle, size_share=ss)


def day_profile(df: pd.DataFrame, c: Multipliers) -> pd.Series:
    """Weekday × special day × (1 − rate)^(−ε̂_promotion) × life cycle (1 for continuity).

    Columns read: channel, weekday, holiday, black_friday, markdown_start_week,
    discount_rate, category, line, subcategory, age_days. float64, with `df`'s index."""
    n = len(df)
    if n == 0:
        return pd.Series(np.ones(0), index=df.index, name="day_profile")
    channel, channels = codes(df["channel"])
    table = np.array([[float(c.weekday.get((str(k), g), 1.0)) for g in range(7)]
                      for k in channels] + [[1.0] * 7])
    wd = df["weekday"].to_numpy().astype(np.int64)
    k = table[np.where(channel >= 0, channel, len(channels)), wd]
    for name, flag in special_day_kinds(df).items():
        f = float(c.special_day.get(name, 1.0))
        if f != 1.0:
            k = np.where(flag, k * f, k)
    cat, cats = codes(df["category"])
    eps = _from_dict(cat, cats, c.promotion_elasticity,
                     c.promotion_elasticity.get("*", _DEFAULT_ELASTICITY))
    k = k * _price_multiplier(df["discount_rate"].to_numpy(np.float64), eps)
    k = k * _life_cycle_multiplier(df, c.life_cycle)
    return pd.Series(k, index=df.index, name="day_profile")
