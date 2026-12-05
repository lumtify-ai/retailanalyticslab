"""Store size curve: raw share, censoring correction, shrinkage, profile, chain, unreadable store.

Rule: this is a decision module; it reads only the published sales and stock (and the product
and store tables). It touches neither the hidden truth (`perakende_veri`, the hidden store
table, the size shift) nor the measurement modules (referee, metrics); nor does it read the
published shipment table (spec §0/13: the size mix of the replenishment shipments carries
Lumoda's plan, which knows the hidden truth). AST lock `tests/test_leak.py`; a run-time check in
`tests/test_curve.py`.

**Windows** (`option_windows`). The history window is the last `HISTORY_WINDOW_WEEKS` (104)
completed Monday–Sunday weeks before the decision day, `[start0, end0)`, with `end0` the Monday
of the decision day's week (the same as Store clustering's `features.window`). The window of
every five-size (`source.five_size`) option of the `LINES` lies inside it:

    Collection   `CURVE_WINDOW_WEEKS` (8) weeks from the option's launch week (the first weeks
                 the initial allocation serves)
    Basic, NOS   the whole history window (continuity products have no "first weeks after
                 launch": these options launched before the history window)

A sales week is the Monday of the sales day; the stock snapshot of Monday `d` describes the
seven days before it (`in_stock_days`, v4 README), so it belongs to the week `d − 7`. Gross
sales (`units > 0`) are read. A cell (store × option × size) counts only the weeks in its
option's window. Rows after the decision day in the tables are not read (a date < decision day
filter; the leak test).

**Raw share** (`raw`). The store's gross sales in the window by size order (1..5), all options
together (Collection and Basic/NOS as one pool; `lines` can split them, and the report prints
the split). The sample `n` (`sample`): the units of the same sales.

**Censoring correction** (`corrected`; the in-stock-day rate of Initial allocation's
`learning`, the logic of Ruling R3). Per cell, the sales in the window `s`, the in-stock days `f`
and the option's observed length in that store `L` (= 7 × the number of window weeks with a stock
snapshot in any size of the option; the same for every size). The cell's demand (`cell_demand`):

    f >= 3       demand = s / f × L
    f = 1, 2     demand = s                  (a rate from too few days: as it is)
    f = 0        filled at the chain rate: demand_b = T × z_b / Σ_{observed b'} z_b'
                 (T: the demand of the observed sizes of the same store × option; z: the chain curve)

If no size of a store × option was observed (no stock snapshot, or always zero) that option
drops out. The corrected share is the share of the store's total demand by size. A store none of
whose sizes was ever stocked in an option takes the chain share in that size.

Two known costs (measured: `censoring_diagnosis`; the report prints them):

- the sales of a cell with f = 0 but s > 0 (the stock snapshot shows no stock yet there are
  sales: dirty records or flows between snapshots) **drop out** of the corrected demand and the
  chain fill takes their place (they count in the raw share). At the SS25 decision, 5 cells,
  34 units (out of 11.7 million).
- the threshold f ≥ 3 was set for Initial allocation's short early window; here it is an
  absolute 3 days in the 104-week Basic/NOS window too: 1 sale in 3 in-stock days grows to 243
  units over L = 728 days. The threshold was deliberately not made relative (to stay exactly the
  allocation rule; so the rule does not change after the results are seen). It is safe because
  these cells are a negligible part of demand: at SS25 the 143 cells with 3 ≤ f < L/10 are 0.09% of
  the corrected demand (`censoring_diagnosis` measures it again in every run).

**Chain** (`chain`). The pooled raw sales share of all physical, non-outlet stores (the
published `store` table; independent of the scope) in the same windows. Raw, so that it is not
circular (the correction's fill curve is the chain).

**Profile** (`profiles`). The k-means clusters of the store curves (`store_clustering.learn.
cluster`, kmeans, seed `constants.SEED`; the input is the size shares as they are: the five
columns are on the same scale and standardising would distort the differences between shares).
The clusters are ordered by the mean size order of their curves (Σ b·p_b); at k = 3 the names
are `small`, `medium`, `large` (`PROFILE_NAMES`), at another k `P1`..`Pk`. The profile curve
(`profile_curves`) is the mean of the members' corrected curves. Profiles are built only from the
stores whose curve is **readable** (below).

**Readable curve** (Ruling R7). A store's curve is readable if its published five-size gross
sales in the window are n ≥ `constants.CURVE_MIN_UNITS` (500 units; a constant set before the
results were seen) and its corrected curve is defined. The threshold is in units, not weeks:
Store clustering's 26 weeks were for the sales mix; the precision of a size share depends on the
units (at 500 units the error of a size share is ~0.02). A newly opened store that has sold
enough (S041 at SS25) is readable.

**Shrinkage** (`shrink`). A readable store's corrected curve is pulled towards its profile's
curve: weight w = n / (n + κ), curve = w × own + (1 − w) × profile (the row is rescaled to one).
`Curve.weight` carries w per store; w = 0 for an unreadable store.

**Choosing κ** (`choose_kappa`; no referee, the rule written before the results were seen). The
grid is `KAPPA_GRID` (units). On the calibration season's decision day
(`CALIBRATION_DECISION_DAY`) the whole method is built with the data up to that day (scope,
windows, chain, readability, profiles as of that day); for each κ the mean L1 distance of the
readable stores' shrunk curves from the corrected share of the realised first
`CURVE_WINDOW_WEEKS` weeks of that season's Collection options (`realised_share`; published data,
not the referee; an out-of-stock size is filled with the target's own pool share) is taken (an
unreadable store's curve does not depend on κ and does not change the ranking, so the fallback
rule does not run in the calibration). The smallest mean is chosen; on a tie the smaller κ. Every
target window must end inside the game decision day's history window (otherwise an error): κ is
chosen with the data known at the game decision.

**Unreadable store** (spec §0/10, Ruling R7; the rule written before the results were seen). A
store whose curve is unreadable (S027 at SS25: no history) takes the fallback curve **as it is**;
its own sales are not mixed in. The fallback is one of two candidates: the curve of the profile
assigned by static features (`store_clustering.new_store.assign`, 5 neighbours, Store clustering's
R10 pattern) or the chain curve. The choice is by leave-one-out, without the referee: each
readable store is treated "as if unreadable", the profiles are rebuilt without it, the store is
assigned to one of those profiles by its statics alone; the L1 distances of the assigned
profile's curve and of the chain from the store's own corrected curve are averaged. If the
profile's mean is smaller than the chain's, `profile`, otherwise `chain` (`Curve.new_choice`;
the assignment hit rate is printed too: the share of leave-one-out profiles that match, by name,
the store's full profile). `Curve.source`: a readable store `store`, an unreadable one
`profile` or `chain`. An unreadable store's `Curve.profile` is the profile curve nearest to its
curve in L1; its static assignment is in `Curve.new_assignment`.

**Order.** The Turkish edition sorts option and store ids and the profile labels as text; the
float sums of the shares run cell by cell in (store, option, size) order. Here every such order
goes through `size_and_pack.ordering` (canonical option, store and product keys; the `profile`
tuple), so the sums run in the same order and every number is the Turkish one.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from retail_analytics import order
from store_clustering import features as clustering_features
from store_clustering import learn
from store_clustering import new_store
from store_clustering import source as clustering_source

from size_and_pack import constants, ordering, source

COLUMNS = [f"s{i}" for i in range(1, constants.SIZE_COUNT + 1)]
_ORDER = np.arange(1, constants.SIZE_COUNT + 1, dtype="float64")
LINES = ("Collection", "Basic", "NOS")
SEASONAL = "Collection"
NON_PHYSICAL = ("Online", "Outlet")
MIN_IN_STOCK_DAYS = 3
KAPPA_GRID = (0, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800)
PROFILE_NAMES = ("small", "medium", "large")
NEIGHBOURS = new_store.NEIGHBOURS
_WEEK = pd.Timedelta(weeks=1)


@dataclass(frozen=True)
class Curve:
    """The size curves at the decision (rows `store_id`, in scope order; columns `COLUMNS`)."""
    store: pd.DataFrame             # the final (shrunk) curve; rows sum to one
    profile: pd.Series              # store → profile name
    chain: np.ndarray               # [5] chain curve
    source: dict                    # store → "store" (readable) | "profile" | "chain" (fallback)
    kappa: float = 0.0
    n: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))       # sample (units)
    weight: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))  # w; 0 when unreadable
    corrected: pd.DataFrame | None = None          # before shrinkage (NaN possible for an unreadable store)
    profile_curve: pd.DataFrame | None = None      # profile → curve
    new_assignment: dict = field(default_factory=dict)        # unreadable store → static profile
    new_choice: dict = field(default_factory=dict)            # the measurement of the fallback rule
    kappa_table: pd.DataFrame | None = None
    censoring: dict = field(default_factory=dict)             # `censoring_diagnosis` (scope stores)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _canonical_categories(s: pd.Series, kind: str) -> pd.Series:
    """`s.astype("category")` of the Turkish code, with the categories in canonical order."""
    c = s.astype("category")
    return c.cat.reorder_categories(ordering.sort_values(c.cat.categories, kind))


def curve_tables(con, decision_day) -> dict[str, pd.DataFrame]:
    """The tables the curve reads: `store`, `store_event`, `product` and, before the decision day,
    the weekly gross sales of the five-size SKUs (`date` = the week's Monday; the 18-million-row
    daily sales are not held in memory) and their stock snapshots. The weekly sales can feed
    `source.scope` too (the definition of a completed week with sales is the same)."""
    decision = pd.Timestamp(decision_day).normalize()
    t = source.published_tables(con, ("store", "store_event", "product"))
    sku = pd.DataFrame({"product_id": source.five_size(t["product"])["product_id"].astype(str).unique()})
    con.register("_five_size", sku)
    # the Turkish `order by 1, 2, 3` (ids as text): the date, then the canonical store and product order
    by = f"date, {order.sql('store_id', 'store_id')}, {order.sql('product_id', 'product_id')}"
    try:
        t["sales"] = con.execute(
            "select * from (select date_trunc('week', s.date)::timestamp as date, "
            "s.store_id::varchar as store_id, s.product_id::varchar as product_id, "
            "sum(s.units)::bigint as units from sales s "
            "join _five_size b on s.product_id::varchar = b.product_id "
            f"where s.units > 0 and s.date < ? group by all) order by {by}", [decision]).df()
        t["stock"] = con.execute(
            "select * from (select s.date::timestamp as date, s.store_id::varchar as store_id, "
            "s.product_id::varchar as product_id, s.units, s.in_stock_days from stock s "
            "join _five_size b on s.product_id::varchar = b.product_id "
            f"where s.date < ?) order by {by}", [decision]).df()
    finally:
        con.unregister("_five_size")
    for name in ("sales", "stock"):
        for c in ("store_id", "product_id"):
            t[name][c] = _canonical_categories(t[name][c], c)
    return t


# ---------------------------------------------------------------------------
# Windows and cells
# ---------------------------------------------------------------------------


def _monday(t: pd.Series) -> pd.Series:
    g = pd.to_datetime(t).dt.normalize()
    return g - pd.to_timedelta(g.dt.weekday, unit="D")


def option_windows(products: pd.DataFrame, decision_day, lines=LINES) -> pd.DataFrame:
    """Option → `[start, end)` (module note). Columns `option_id, line, start, end`; in canonical
    option order. An option whose window is empty (launched in the decision week or later) drops
    out."""
    start0, end0 = clustering_features.window(decision_day, constants.HISTORY_WINDOW_WEEKS)
    u = source.five_size(products)
    u = u[u["line"].astype(str).isin(lines)]
    o = (u.assign(option_id=u["option_id"].astype(str), line=u["line"].astype(str))
         .groupby("option_id", sort=True).agg(line=("line", "first"), launch=("launch_date", "min"))
         .reset_index())
    # the Turkish groupby sorts the option ids as text: the canonical option order
    o = ordering.sort_frame(o, [("option_id", "option_id")]).reset_index(drop=True)
    lw = _monday(o["launch"])
    seasonal = (o["line"] == SEASONAL).to_numpy()
    o["start"] = lw.where(lw > start0, start0)
    last = (lw + constants.CURVE_WINDOW_WEEKS * _WEEK).where(seasonal, end0)
    o["end"] = last.where(last < end0, end0)
    o = o[o["start"] < o["end"]]
    return o[["option_id", "line", "start", "end"]].reset_index(drop=True)


def _encode(column: pd.Series, index: pd.Index) -> np.ndarray:
    """The position of the column's values in `index` (−1 if absent); a categorical column at
    category level."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        code = index.get_indexer(column.cat.categories.astype(str))
        c = column.cat.codes.to_numpy()
        return np.where(c >= 0, code[c], -1)
    return index.get_indexer(column.astype(str))


def _monday_day(date) -> np.ndarray:
    """The Monday of the dates' week, as a day number (1970-01-01 = 0; a Thursday)."""
    g = pd.to_datetime(date).to_numpy().astype("datetime64[D]").astype("int64")
    return g - (g + 3) % 7


def _window_cells(tables, stores, windows: pd.DataFrame, decision_day) -> pd.DataFrame:
    """(store_id, option_id, size_order) → s, f, L (module note). Every store × option with an
    observation (a stock snapshot or sales) has all five sizes as rows; rows in store (`stores`
    order), option (`windows` order), size order."""
    decision = pd.Timestamp(decision_day).normalize()
    if (windows["end"] > decision).any():
        raise ValueError("a window ends after the decision day")
    B = constants.SIZE_COUNT
    opt = pd.Index(windows["option_id"].astype(str))
    o_start = _monday_day(windows["start"])
    o_end = _monday_day(windows["end"])
    u = source.five_size(tables["product"])
    u_opt = opt.get_indexer(u["option_id"].astype(str))
    u = u[u_opt >= 0]
    sku = pd.Index(u["product_id"].astype(str))
    sku_opt = opt.get_indexer(u["option_id"].astype(str))
    sku_b = u["size_order"].to_numpy(dtype="int64") - 1
    mag = pd.Index([str(m) for m in stores])
    M, O = len(mag), len(opt)
    decision_num = np.datetime64(decision.date(), "D").astype("int64")

    def _read(table: pd.DataFrame, value: str, shift: int):
        date = pd.to_datetime(table["date"]).to_numpy().astype("datetime64[D]").astype("int64")
        mi = _encode(table["store_id"], mag)
        si = _encode(table["product_id"], sku)
        v = table[value].to_numpy(dtype="float64")
        keep = (date < decision_num) & (mi >= 0) & (si >= 0)
        mi, si, v, date = mi[keep], si[keep], v[keep], date[keep]
        week = date - (date + 3) % 7 - shift
        oi = sku_opt[si]
        keep = (week >= o_start[oi]) & (week < o_end[oi])
        return mi[keep], oi[keep], sku_b[si[keep]], week[keep], v[keep]

    sm, so, sb, _, sv = _read(tables["sales"], "units", 0)
    pos = sv > 0
    sm, so, sb, sv = sm[pos], so[pos], sb[pos], sv[pos]
    fm, fo, fb, fh, fv = _read(tables["stock"], "in_stock_days", 7)
    n = M * O * B
    S = np.bincount((sm * O + so) * B + sb, weights=sv, minlength=n)
    F = np.bincount((fm * O + fo) * B + fb, weights=fv, minlength=n)
    W = int(fh.max() - fh.min() + 1) if len(fh) else 1
    pair_week = np.unique((fm * O + fo) * W + (fh - (fh.min() if len(fh) else 0))) // W
    L = np.bincount(pair_week, minlength=M * O) * 7.0
    seen = np.zeros(M * O, dtype=bool)
    seen[sm * O + so] = True
    seen[fm * O + fo] = True
    pair = np.flatnonzero(seen)
    cell = (pair[:, None] * B + np.arange(B)).ravel()
    return pd.DataFrame({"store_id": mag.to_numpy()[cell // (O * B)],
                         "option_id": opt.to_numpy()[(cell // B) % O],
                         "size_order": cell % B + 1,
                         "s": S[cell], "f": F[cell], "L": np.repeat(L[pair], B)})


def cell_demand(cell: pd.DataFrame, chain_curve) -> np.ndarray:
    """Censoring-corrected demand per cell (module note); in `cell` row order. The cells of a
    store × option none of whose sizes was observed are NaN."""
    z = np.asarray(chain_curve, dtype="float64")
    s = cell["s"].to_numpy(dtype="float64")
    f = cell["f"].to_numpy(dtype="float64")
    L = cell["L"].to_numpy(dtype="float64")
    observed = f > 0
    demand = np.where(f >= MIN_IN_STOCK_DAYS, np.divide(s * L, f, out=np.zeros_like(s), where=f > 0), s)
    demand = np.where(observed, demand, 0.0)
    zb = z[cell["size_order"].to_numpy(dtype=int) - 1]
    group = pd.MultiIndex.from_arrays([cell["store_id"].to_numpy(), cell["option_id"].to_numpy()])
    code, _ = pd.factorize(group)          # order of appearance: independent of the id text
    T = np.bincount(code, weights=demand)
    Z = np.bincount(code, weights=np.where(observed, zb, 0.0))
    has = Z[code] > 0
    filled = np.divide(T[code] * zb, Z[code], out=np.zeros_like(s), where=has)
    return np.where(~has, np.nan, np.where(observed, demand, filled))


def _shares(cell: pd.DataFrame, value: np.ndarray, ids: list[str]) -> pd.DataFrame:
    # the group sums run in the row order of `cell` (store, option in canonical order, size): the
    # Turkish order; the sorted store index is then put back in `ids` order
    d = pd.DataFrame({"store_id": cell["store_id"].to_numpy(), "size_order": cell["size_order"].to_numpy(),
                      "v": value})
    d = d[~np.isnan(d["v"].to_numpy())]
    P = (d.pivot_table(index="store_id", columns="size_order", values="v", aggfunc="sum")
         .reindex(index=ids, columns=range(1, constants.SIZE_COUNT + 1)).fillna(0.0))
    total = P.sum(axis=1)
    P = P.div(total.where(total > 0), axis=0)
    P.columns = COLUMNS
    P.index = pd.Index(ids, name="store_id")
    return P.astype("float64")


def _ids(scope) -> list[str]:
    if isinstance(scope, pd.DataFrame):
        return scope["store_id"].astype(str).tolist()
    return [str(m) for m in scope]


def _physical(stores: pd.DataFrame) -> list[str]:
    return stores.loc[~stores["type"].astype(str).isin(NON_PHYSICAL), "store_id"].astype(str).tolist()


# ---------------------------------------------------------------------------
# Raw, corrected, chain, sample
# ---------------------------------------------------------------------------


def chain(tables, decision_day, lines=LINES) -> np.ndarray:
    """The chain curve [5]: the pooled raw sales share of the physical, non-outlet stores."""
    w = option_windows(tables["product"], decision_day, lines)
    return _pool(_window_cells(tables, _physical(tables["store"]), w, decision_day))


def _pool(h: pd.DataFrame) -> np.ndarray:
    v = h.groupby("size_order")["s"].sum().reindex(range(1, constants.SIZE_COUNT + 1), fill_value=0.0)
    if v.sum() <= 0:
        raise ValueError("no sales in the window for the pooled curve")
    return (v / v.sum()).to_numpy(dtype="float64")


def raw(tables, scope, decision_day, lines=LINES) -> pd.DataFrame:
    """Store × size raw sales share (scope order; NaN for a store without sales)."""
    ids = _ids(scope)
    h = _window_cells(tables, ids, option_windows(tables["product"], decision_day, lines), decision_day)
    return _shares(h, h["s"].to_numpy(dtype="float64"), ids)


def sample(tables, scope, decision_day, lines=LINES) -> pd.Series:
    """Store → gross sales units in the window (the shrinkage's n), scope order."""
    ids = _ids(scope)
    h = _window_cells(tables, ids, option_windows(tables["product"], decision_day, lines), decision_day)
    return h.groupby("store_id")["s"].sum().reindex(ids, fill_value=0.0).rename("n").astype("float64")


def corrected(tables, scope, decision_day, lines=LINES, chain_curve=None) -> pd.DataFrame:
    """Store × size censoring-corrected share (module note; scope order; NaN without observations)."""
    ids = _ids(scope)
    z = chain(tables, decision_day, lines) if chain_curve is None else np.asarray(chain_curve)
    h = _window_cells(tables, ids, option_windows(tables["product"], decision_day, lines), decision_day)
    return _shares(h, cell_demand(h, z), ids)


# ---------------------------------------------------------------------------
# Shrinkage, profile
# ---------------------------------------------------------------------------


def shrink(curve: pd.DataFrame, n: pd.Series, prior, *, kappa: float) -> pd.DataFrame:
    """The mix of `curve` and `prior` with weight w = n / (n + κ) (module note); the prior if n = 0
    or the curve is NaN. `prior`: a [5] array (the same for every store) or a table covering the
    rows of `curve`."""
    if kappa < 0:
        raise ValueError(f"negative κ: {kappa}")
    E = curve[COLUMNS].astype("float64")
    nn = n.reindex(E.index).astype("float64")
    if nn.isna().any():
        raise KeyError(f"a store without n: {list(nn.index[nn.isna()])}")
    if isinstance(prior, pd.DataFrame):
        O = prior[COLUMNS].reindex(E.index).astype("float64").to_numpy()
    else:
        O = np.broadcast_to(np.asarray(prior, dtype="float64"), E.shape)
    if np.isnan(O).any():
        raise ValueError("the prior has NaN")
    empty = E.isna().any(axis=1).to_numpy() | (nn.to_numpy() <= 0)
    denominator = nn.to_numpy() + kappa
    w = np.divide(nn.to_numpy(), denominator, out=np.zeros(len(nn)), where=denominator > 0)
    w = np.where(empty, 0.0, w)[:, None]
    X = w * np.nan_to_num(E.to_numpy()) + (1 - w) * O
    X = X / X.sum(axis=1, keepdims=True)
    return pd.DataFrame(X, index=E.index, columns=COLUMNS)


def mean_size(curve: pd.DataFrame) -> pd.Series:
    """Store → mean size order Σ b·p_b."""
    return pd.Series(curve[COLUMNS].to_numpy(dtype="float64") @ _ORDER, index=curve.index)


def profile_names(k: int) -> tuple[str, ...]:
    return PROFILE_NAMES if k == len(PROFILE_NAMES) else tuple(f"P{i}" for i in range(1, k + 1))


def profiles(curve: pd.DataFrame, k: int = 3, seed: int = constants.SEED) -> pd.Series:
    """Store → profile name (module note), in `curve` row order. Labelled by the mean size order of
    the cluster's mean curve (small to large)."""
    E = curve[COLUMNS].astype("float64")
    e = learn.cluster(E, "kmeans", k, seed=seed)
    # cluster numbers (0..k−1, canonical by the smallest store id): the same in both editions
    mean = mean_size(E.groupby(e.to_numpy()).mean())
    rank = list(mean.sort_values(kind="stable").index)
    names = profile_names(k)
    labels = {g: names[i] for i, g in enumerate(rank)}
    return pd.Series([labels[g] for g in e.to_numpy()], index=pd.Index(E.index.astype(str), name="store_id"),
                     name="profile")


def profile_curves(curve: pd.DataFrame, profile: pd.Series) -> pd.DataFrame:
    """Profile → the mean of its members' curves (rows rescaled to one), by mean size order."""
    E = curve[COLUMNS].loc[profile.index].astype("float64")
    P = E.groupby(profile.to_numpy()).mean()
    # the Turkish groupby sorts the profile names as text; a tie in the stable sort below keeps
    # that order: the canonical profile order
    P = ordering.sort_index(P, {0: "profile"})
    P = P.div(P.sum(axis=1), axis=0)
    P = P.loc[mean_size(P).sort_values(kind="stable").index]
    P.index.name = "profile"
    return P


def _nearest_profile(curve: pd.DataFrame, P: pd.DataFrame) -> pd.Series:
    d = np.abs(curve[COLUMNS].to_numpy()[:, None, :] - P[COLUMNS].to_numpy()[None, :, :]).sum(axis=2)
    return pd.Series(P.index.to_numpy()[np.argmin(np.round(d, 12), axis=1)], index=curve.index)


# ---------------------------------------------------------------------------
# Readability, fallback curve
# ---------------------------------------------------------------------------


def _static(scope: pd.DataFrame) -> pd.DataFrame:
    k = scope.copy()
    k["metro"] = k["city"].astype(str).isin(clustering_source.METRO)
    return k


def readable(corrected_: pd.DataFrame, n: pd.Series, min_units: float = constants.CURVE_MIN_UNITS) -> pd.Series:
    """Store → is the curve readable (module note): n ≥ `min_units` and the corrected curve defined."""
    nn = n.reindex(corrected_.index).fillna(0.0)
    return ((nn >= min_units) & ~corrected_.isna().any(axis=1)).rename("readable")


def new_choice(scope: pd.DataFrame, corrected_: pd.DataFrame, readable_ids: list[str], chain_curve,
               k: int = 3, seed: int = constants.SEED) -> dict:
    """The fallback-curve rule for an unreadable store (module note): in leave-one-out, the mean L1
    of the static profile and of the chain from the readable stores' own corrected curves. Returns
    `choice`, `l1_profile`, `l1_chain`, `hit_rate`, `stores` (leave-one-out stores)."""
    st = _static(scope).set_index("store_id", drop=False)
    full = profiles(corrected_.loc[readable_ids], k, seed)
    z = np.asarray(chain_curve, dtype="float64")
    l1_p, l1_z, hit = [], [], []
    for m in readable_ids:
        others = [i for i in readable_ids if i != m]
        p = profiles(corrected_.loc[others], k, seed)
        P = profile_curves(corrected_.loc[others], p)
        a = new_store.assign(st.loc[[m]], st.loc[others], p, neighbours=NEIGHBOURS).iloc[0]
        own = corrected_.loc[m, COLUMNS].to_numpy(dtype="float64")
        l1_p.append(np.abs(P.loc[a].to_numpy() - own).sum())
        l1_z.append(np.abs(z - own).sum())
        hit.append(a == full[m])
    lp, lz = float(np.mean(l1_p)), float(np.mean(l1_z))
    return {"choice": "profile" if lp < lz else "chain", "l1_profile": lp, "l1_chain": lz,
            "hit_rate": float(np.mean(hit)), "stores": len(readable_ids)}


# ---------------------------------------------------------------------------
# Censoring diagnosis
# ---------------------------------------------------------------------------


def _diagnosis(h: pd.DataFrame, demand: np.ndarray) -> dict:
    s, f, L = (h[c].to_numpy(dtype="float64") for c in ("s", "f", "L"))
    t = np.nan_to_num(demand)
    zero = (f == 0) & (s > 0)
    sparse = (f >= MIN_IN_STOCK_DAYS) & (f < L / 10)
    return {"cells": int(len(h)), "units": float(s.sum()),
            "stockless_sold_cells": int(zero.sum()), "stockless_sold_units": float(s[zero].sum()),
            "few_day_cells": int(((f >= 1) & (f < MIN_IN_STOCK_DAYS)).sum()),
            "sparse_cells": int(sparse.sum()),
            "sparse_demand_share": float(t[sparse].sum() / t.sum()) if t.sum() > 0 else 0.0,
            "largest_multiplier": float(np.max(np.divide(L, f, out=np.zeros_like(f), where=f >= MIN_IN_STOCK_DAYS),
                                               initial=0.0))}


def censoring_diagnosis(tables, scope, decision_day, lines=LINES, chain_curve=None) -> dict:
    """The size of the correction's two known costs (module note): cells with zero in-stock days but
    sales (whose sales drop out; cells and units), cells with 1–2 in-stock days, sparse cells with
    3 ≤ f < L/10 and their share of the corrected demand, the largest L/f multiplier."""
    ids = _ids(scope)
    z = chain(tables, decision_day, lines) if chain_curve is None else np.asarray(chain_curve)
    h = _window_cells(tables, ids, option_windows(tables["product"], decision_day, lines), decision_day)
    return _diagnosis(h, cell_demand(h, z))


# ---------------------------------------------------------------------------
# Set-up, choosing κ, store curve
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CurveSetup:
    corrected: pd.DataFrame
    n: pd.Series
    chain: np.ndarray
    readable: list                  # stores whose curve is readable (scope order)
    profile: pd.Series              # the readable ones
    P: pd.DataFrame
    prior: pd.DataFrame             # readable: the profile curve; unreadable: the fallback curve
    source: dict
    new_assignment: dict
    new_choice: dict
    diagnosis: dict


def _assemble(tables, scope: pd.DataFrame, decision_day, lines, k: int, seed: int, min_units: float,
              fallback: bool = True) -> _CurveSetup:
    """Everything except κ: corrected curve, n, chain, readability, profiles, priors and the
    fallback curve (module note). The cells are built once. With `fallback` False (the κ
    calibration) the leave-one-out fallback rule does not run; the unreadable stores' prior is the
    chain and is not used."""
    ids = _ids(scope)
    phys = _physical(tables["store"])
    every = list(dict.fromkeys(phys + ids))
    h = _window_cells(tables, every, option_windows(tables["product"], decision_day, lines), decision_day)
    z = _pool(h[h["store_id"].isin(phys)])
    h = h[h["store_id"].isin(ids)]
    demand = cell_demand(h, z)
    corr = _shares(h, demand, ids)
    n = h.groupby("store_id")["s"].sum().reindex(ids, fill_value=0.0).rename("n").astype("float64")
    ok = readable(corr, n, min_units)
    readable_ids = [m for m in ids if ok[m]]
    unreadable = [m for m in ids if not ok[m]]
    if len(readable_ids) <= k:
        raise ValueError(f"too few stores with a readable curve for the profiles: {len(readable_ids)} (k = {k})")
    profile = profiles(corr.loc[readable_ids], k, seed)
    P = profile_curves(corr.loc[readable_ids], profile)
    choice = new_choice(scope, corr, readable_ids, z, k, seed) if fallback else {}
    st = _static(scope).set_index("store_id", drop=False)
    assignment = (new_store.assign(st.loc[unreadable], st.loc[readable_ids], profile, neighbours=NEIGHBOURS).to_dict()
                  if unreadable else {})
    O = pd.DataFrame(index=pd.Index(ids, name="store_id"), columns=COLUMNS, dtype="float64")
    src = {}
    for m in ids:
        if ok[m]:
            O.loc[m] = P.loc[profile[m]].to_numpy()
            src[m] = "store"
        elif choice.get("choice") == "profile":
            O.loc[m] = P.loc[assignment[m]].to_numpy()
            src[m] = "profile"
        else:
            O.loc[m] = z
            src[m] = "chain"
    return _CurveSetup(corr, n, z, readable_ids, profile, P, O, src, assignment, choice, _diagnosis(h, demand))


def _final_curve(setup: _CurveSetup, kappa: float) -> tuple[pd.DataFrame, pd.Series]:
    """Readable: its own curve, shrunk; unreadable: the fallback curve as it is. Returns (curve, w)."""
    E = setup.prior.copy()
    if setup.readable:
        E.loc[setup.readable] = shrink(setup.corrected.loc[setup.readable], setup.n,
                                       setup.prior.loc[setup.readable], kappa=kappa).to_numpy()
    w = pd.Series(0.0, index=E.index, name="weight")
    nn = setup.n.loc[setup.readable].to_numpy()
    w.loc[setup.readable] = np.divide(nn, nn + kappa, out=np.ones_like(nn), where=(nn + kappa) > 0)
    return E, w


def realised_share(tables, calibration_day, decision_day, scope) -> pd.DataFrame:
    """The calibration target: the corrected share of the first `CURVE_WINDOW_WEEKS` weeks of the
    Collection options of the season of the first launch after `calibration_day` (published data).
    The target windows must end inside `decision_day`'s history window."""
    cal = pd.Timestamp(calibration_day).normalize()
    end0 = clustering_features.window(decision_day, constants.HISTORY_WINDOW_WEEKS)[1]
    u = source.five_size(tables["product"])
    u = u[u["line"].astype(str) == SEASONAL]
    o = (u.assign(option_id=u["option_id"].astype(str), season=u["season_code"].astype(str))
         .groupby("option_id", sort=True).agg(season=("season", "first"), launch=("launch_date", "min"))
         .reset_index())
    # the Turkish groupby sorts the option ids as text: the canonical option order (the cells and
    # the float sums of `_shares` follow it)
    o = ordering.sort_frame(o, [("option_id", "option_id")]).reset_index(drop=True)
    o["start"] = _monday(o["launch"])
    later = o.loc[o["start"] > cal, "start"]
    if later.empty:
        raise ValueError("no launch after the calibration decision day")
    season = set(o.loc[o["start"] == later.min(), "season"])
    o = o[o["season"].isin(season)].copy()
    o["end"] = o["start"] + constants.CURVE_WINDOW_WEEKS * _WEEK
    if (o["end"] > end0).any():
        raise ValueError("the calibration target does not end inside the decision day's history window")
    ids = _ids(scope)
    h = _window_cells(tables, ids, o[["option_id", "start", "end"]], decision_day)
    return _shares(h, cell_demand(h, _pool(h)), ids)     # fill: the target's own pool share


def choose_kappa(tables, decision_day, *, calibration_day=constants.CALIBRATION_DECISION_DAY,
                 grid=KAPPA_GRID, lines=LINES, k: int = 3, seed: int = constants.SEED,
                 min_units: float = constants.CURVE_MIN_UNITS) -> tuple[float, pd.DataFrame]:
    """κ without the referee (module note). Returns (κ, table `kappa, l1, stores`)."""
    cal = pd.Timestamp(calibration_day).normalize()
    if cal >= pd.Timestamp(decision_day).normalize():
        raise ValueError("the calibration decision day must come before the game decision day")
    scope_cal = source.scope(tables, cal)
    target = realised_share(tables, cal, decision_day, scope_cal).dropna()
    setup = _assemble(tables, scope_cal, cal, lines, k, seed, min_units, fallback=False)
    ids = [m for m in setup.readable if m in target.index]
    H = target.loc[ids].to_numpy()
    rows = []
    for kp in grid:
        E = shrink(setup.corrected.loc[ids], setup.n, setup.prior.loc[ids], kappa=kp)
        rows.append({"kappa": kp, "l1": float(np.abs(E.to_numpy() - H).sum(axis=1).mean()), "stores": len(ids)})
    table = pd.DataFrame(rows)
    best = table["l1"].round(12).min()
    chosen = table.loc[table["l1"].round(12) == best, "kappa"].min()
    return chosen, table


def store_curve(tables, scope: pd.DataFrame, decision_day, *, kappa: float | None = None,
                lines=LINES, k: int = 3, seed: int = constants.SEED,
                min_units: float = constants.CURVE_MIN_UNITS) -> Curve:
    """The size curve of every scope store at the decision (module note). Without `kappa` it is
    chosen with `choose_kappa`."""
    table = None
    if kappa is None:
        kappa, table = choose_kappa(tables, decision_day, lines=lines, k=k, seed=seed, min_units=min_units)
    setup = _assemble(tables, scope, decision_day, lines, k, seed, min_units)
    E, w = _final_curve(setup, kappa)
    profile = pd.Series({m: setup.profile[m] if src == "store" else None for m, src in setup.source.items()},
                        dtype=object)
    unreadable = [m for m, src in setup.source.items() if src != "store"]
    if unreadable:
        profile.loc[unreadable] = _nearest_profile(E.loc[unreadable], setup.P).to_numpy()
    profile = profile.reindex(E.index).rename("profile")
    profile.index.name = "store_id"
    return Curve(store=E, profile=profile, chain=setup.chain, source=setup.source, kappa=float(kappa), n=setup.n,
                 weight=w, corrected=setup.corrected, profile_curve=setup.P, new_assignment=setup.new_assignment,
                 new_choice=setup.new_choice, kappa_table=table, censoring=setup.diagnosis)
