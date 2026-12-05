"""Metrics: with the referee (ARI, AMI, crosstab, purity, new-store accuracy) and stability without it.

This is a **measurement** module (spec §4.3): the hidden segment comes here as an argument
(`referee.hidden_segment`), the decision modules do not import this module (AST lock,
`tests/test_leak.py`). The metrics with the referee measure the clusters afterwards and enter no
choice.

**With the referee.** `ari_ami`: sklearn `adjusted_rand_score` and `adjusted_mutual_info_score`
(arithmetic mean), on the label's stores (a store not in the hidden table is an error). `crosstab`:
cluster × segment store counts. `purity`: per segment, the cluster where the segment falls most
(`cluster`), the segment's share there (`share`) and that cluster's share from this segment
(`share_in_cluster`); on a tie the smaller cluster. `total_purity`: the total share of each cluster's
stores in its majority segment (classic purity). If one of the measured stores is in an
`OUT_OF_SCOPE_SEGMENTS` (outlet, online) segment every metric with the referee is an error (the outlet
is a group of its own, online is out of scope; spec §4.3 "outlet excluded").

**Stability** (`stability`, without the referee). Two parts:

    between years   the partitions found with the same clustering function (`cluster_fn`) from features
                    built only from each period's (`PERIODS`) own window; ARI between period pairs.
                    Period = (window end day, weeks): the window by the `features.window` rule, the last
                    `weeks` completed weeks ending on the Monday of the day's week. Default: "2023" =
                    the 52 weeks ending on 2024-01-01 (2023-01-02 … 2023-12-31; the data starts on
                    Sunday 2023-01-01, that single day is out); "2024" = the 52 weeks ending on the SS25
                    decision day (2024-02-05 … 2025-02-02). The two windows do not overlap. The
                    comparison is made with the clustered stores that have at least `min_weeks` (26)
                    selling weeks in **each** period's window (the others are `excluded`; the features of
                    every period are built with this common store set). If a period's window ends after
                    the decision day's window (`features.window(decision_day)`): an error; on the
                    calibration decision day (`CALIBRATION_DECISION_DAY`) the default "2024" period would
                    read the future; for that day the periods are given explicitly.
    bootstrap       the decision day's feature table (clustered stores, `FEATURE_WEEKS`) is built and
                    standardised once (Ruling R6); `samples` (50) times the stores are drawn with
                    replacement (a repeated store is a copy of the same row), the draw is clustered with
                    `cluster_fn`, the draw partition's clusters are matched to the full partition's by the
                    one-to-one matching maximising the shared store count (the Hungarian method). A drawn
                    store counts as **changed** if its matched cluster is not its cluster in the full
                    partition; `change` = draws changed / draws entered. `bootstrap_ari`: the mean ARI of
                    the two partitions on the (distinct) drawn stores. Draws with `default_rng(seed)`.

The label names enter no metric: a relabelled version of the same partition has ARI 1, change 0.

**New-store accuracy** (`leave_one_out_accuracy`). `hidden` is added to the `new_store.leave_one_out`
table. Cluster accuracy: `assigned == true_cluster`. Segment accuracy: correct if the majority segment
of the assigned cluster's members in the full partition, the store itself excluded, is the store's
hidden segment (`assigned_segment`). A tie in the majority (two or more most frequent segments) counts
as a **miss** (`assigned_segment` empty): breaking the tie by an order rule would write a hit for the
segment the rule favours (in impure rule partitions, e.g. K2, it would inflate the number); a miss is
pessimistic and independent of the rule. The members come from the full partition (not from the
leave-one-out partition; the leave-one-out assignment was translated into the full partition's label
space). The same tie rule holds for `cluster_segment` and the baselines. For comparison, the same rule
with the store's own sales cluster (`cluster_segment`: how well the clustering would know the segment if
it saw the store's sales) and two baselines: the largest cluster for everyone (`baseline_cluster`), the
most frequent segment for everyone (`baseline_segment`; both counted with the store itself excluded).
Summary: all, metro, non-metro.

**Order.** The labels go to sklearn as codes in their canonical order (`ordering.codes`: the AMI
sums over the contingency table in the Turkish order of the labels); the crosstab's rows and columns
are in canonical order (`ordering.crosstab`), so the purity's tie (the first cluster with the most
stores) is the Turkish one.
"""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from store_clustering import constants, features, ordering

PERIODS: dict[str, tuple[pd.Timestamp, int]] = {
    "2023": (pd.Timestamp("2024-01-01"), 52),
    "2024": (constants.DECISION_DAY, 52),
}
BOOTSTRAP_SAMPLES = 50
OUT_OF_SCOPE_SEGMENTS = ("outlet", "online")   # the metrics with the referee do not measure outlet and online (spec §4.3)


def _common(label: pd.Series, truth: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    e = label.copy()
    e.index = e.index.astype(str)
    g = truth.copy()
    g.index = g.index.astype(str)
    if e.index.has_duplicates or g.index.has_duplicates:
        raise ValueError("a duplicated store id")
    missing = ordering.sort_values(set(e.index) - set(g.index), "store_id")
    if missing:
        raise KeyError(f"a store not in the true label: {missing}")
    g = g.loc[e.index]
    outside = ordering.sort_values(g.index[g.astype(str).isin(OUT_OF_SCOPE_SEGMENTS)], "store_id")
    if outside:
        raise ValueError(f"a store with an out-of-scope segment cannot be measured (outlet/online): {outside}")
    return e.to_numpy(), g.to_numpy()


def ari_ami(label: pd.Series, truth: pd.Series) -> tuple[float, float]:
    """(ARI, AMI): on `label`'s stores, against `truth` (the hidden segment)."""
    e, g = _common(label, truth)
    e, g = ordering.codes(e), ordering.codes(g)
    return float(adjusted_rand_score(g, e)), float(adjusted_mutual_info_score(g, e))


def crosstab(label: pd.Series, truth: pd.Series) -> pd.DataFrame:
    """Cluster (rows) × true segment (columns) store counts."""
    e, g = _common(label, truth)
    return ordering.crosstab(e, g, "cluster", "segment")


def purity(label: pd.Series, truth: pd.Series) -> pd.DataFrame:
    """Per segment: `n`, the `cluster` it falls in most, its `share` there, the cluster's share of the
    segment (`share_in_cluster`)."""
    t = crosstab(label, truth)
    rows = []
    for s in t.columns:
        c = t[s]
        g = c.index[int(np.argmax(c.to_numpy()))]
        rows.append({"segment": s, "n": int(c.sum()), "cluster": g, "share": c[g] / c.sum(),
                     "share_in_cluster": c[g] / t.loc[g].sum()})
    return pd.DataFrame(rows).set_index("segment")


def total_purity(label: pd.Series, truth: pd.Series) -> float:
    """Classic purity: Σ_cluster (the majority segment's store count) / n."""
    t = crosstab(label, truth)
    return float(t.max(axis=1).sum() / t.to_numpy().sum())


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------


def _selling_weeks(tables, ids: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Store → the number of Monday–Sunday weeks in `[start, end)` with gross (positive-unit) sales."""
    if isinstance(tables, Mapping):
        s = tables["sales"]
        s = s.loc[(s["units"] > 0) & (s["date"] >= start) & (s["date"] < end), ["date", "store_id"]]
        day = pd.to_datetime(s["date"]).dt.normalize()
        h = pd.DataFrame({"m": s["store_id"].astype(str).to_numpy(),
                          "w": (day - pd.to_timedelta(day.dt.weekday, unit="D")).to_numpy()})
        count = h.drop_duplicates().groupby("m").size()
    else:
        df = tables.execute(
            "select store_id::varchar as m, count(distinct date_trunc('week', date)) as n from sales "
            "where units > 0 and date >= ? and date < ? group by 1",
            [start.to_pydatetime(), end.to_pydatetime()]).df()
        count = df.set_index("m")["n"]
    return count.reindex(ids).fillna(0).astype("int64")


def _matched_changed(draw: np.ndarray, full: np.ndarray) -> np.ndarray:
    """The draw's clusters are matched one-to-one to the full clusters (maximising the shared member
    count); a store whose matched cluster differs from its full cluster (or is in an unmatched cluster)
    is True."""
    d_names, d = np.unique(draw, return_inverse=True)
    f_names, f = np.unique(full, return_inverse=True)
    shared = np.zeros((len(d_names), len(f_names)), dtype=np.int64)
    np.add.at(shared, (d, f), 1)
    row, col = linear_sum_assignment(-shared)
    target = np.full(len(d_names), -1)
    target[row] = col
    return target[d] != f


def stability(cluster_fn: Callable[[pd.DataFrame], pd.Series], tables, scope: pd.DataFrame,
              products: pd.DataFrame | None, periods: Mapping[str, tuple] = PERIODS, *, family: str,
              decision_day=constants.DECISION_DAY, feature_table: pd.DataFrame | None = None,
              min_weeks: int = constants.HISTORY_WEEKS_THRESHOLD, samples: int = BOOTSTRAP_SAMPLES,
              seed: int = constants.SEED) -> dict:
    """ARI between years and each store's frequency of changing cluster in the bootstrap (module note).

    cluster_fn     standardised feature table → cluster label (e.g. `partial(learn.cluster,
                   method="ward", k=5)`)
    tables         the input of `features.feature_table` (a connection or `sales`, `stock`, `store`)
    scope          `source.scope` (the clustered stores are used)
    periods        period name → (window end day, weeks)
    family         feature family (`features.FAMILIES`)
    feature_table  if given, the decision day's raw feature table (clustered stores; for the bootstrap,
                   not rebuilt)

    Returns: `period` (period × start, end, weeks, stores), `selling_weeks` (store × period),
    `excluded` (stores not in the comparison between years), `labels` (period → partition), `ari`
    ((period, period) → ARI), `change` (store → frequency), `seen` (store → number of draws),
    `change_mean`, `bootstrap_ari`."""
    ids = ordering.sort_values(scope.loc[scope["clusterable"].astype(bool), "store_id"].astype(str), "store_id")

    # between years
    windows = {d: features.window(day, weeks) for d, (day, weeks) in periods.items()}
    last = features.window(decision_day)[1]
    ahead = sorted(d for d, (_, end) in windows.items() if end > last)
    if ahead:
        raise ValueError(f"a period's window ends after the decision day's window ({last.date()}): {ahead}")
    weeks = pd.DataFrame({d: _selling_weeks(tables, ids, *w) for d, w in windows.items()})
    weeks.index.name = "store_id"
    enough = (weeks >= min_weeks).all(axis=1)
    common = list(weeks.index[enough])
    labels = {}
    for d, (day, h) in periods.items():
        X = features.feature_table(tables, common, products, day, family, weeks=h)
        labels[d] = cluster_fn(features.standardise(X, family)).reindex(common)
    names = list(periods)
    ari = {(a, b): float(adjusted_rand_score(labels[a].to_numpy(), labels[b].to_numpy()))
           for i, a in enumerate(names) for b in names[i + 1:]}
    period = pd.DataFrame([{"period": d, "start": w[0], "end": w[1], "weeks": periods[d][1],
                            "stores": len(common)} for d, w in windows.items()]).set_index("period")

    # bootstrap
    X = feature_table if feature_table is not None else features.feature_table(tables, ids, products,
                                                                               decision_day, family)
    if ordering.sort_values(X.index.astype(str), "store_id") != ids:
        raise ValueError("the feature table's stores are not the scope's clustered ones")
    Z = features.standardise(X, family)
    Z.index = Z.index.astype(str)
    Z = Z.loc[ids]
    full = cluster_fn(Z).reindex(ids).to_numpy()
    rng = np.random.default_rng(seed)
    changed = np.zeros(len(ids), dtype=np.int64)
    seen = np.zeros(len(ids), dtype=np.int64)
    aris = []
    for _ in range(samples):
        draw = np.sort(rng.integers(0, len(ids), size=len(ids)))
        names_, copy = [], {}
        for j in draw:
            copy[j] = copy.get(j, -1) + 1
            names_.append(ids[j] if copy[j] == 0 else f"{ids[j]}#{copy[j]}")
        B = pd.DataFrame(Z.to_numpy()[draw], index=pd.Index(names_, name="store_id"), columns=Z.columns)
        e = cluster_fn(B)
        distinct = np.unique(draw)
        de = e.loc[[ids[j] for j in distinct]].to_numpy()
        changed[distinct] += _matched_changed(de, full[distinct])
        seen[distinct] += 1
        aris.append(adjusted_rand_score(full[distinct], de))
    freq = pd.Series(np.where(seen > 0, changed / np.maximum(seen, 1), np.nan), index=pd.Index(ids, name="store_id"),
                     name="change")
    return {"period": period, "selling_weeks": weeks, "excluded": list(weeks.index[~enough]),
            "labels": labels, "ari": ari, "change": freq,
            "seen": pd.Series(seen, index=freq.index, name="seen"),
            "change_mean": float(freq.mean()), "bootstrap_ari": float(np.mean(aris))}


# ---------------------------------------------------------------------------
# New-store accuracy
# ---------------------------------------------------------------------------


def majority(values: pd.Series):
    """The majority value; None if empty or the most frequent value is not unique (a tie): counted as a
    miss."""
    if values.empty:
        return None
    count = values.value_counts()
    top = count.index[count == count.max()]
    return top[0] if len(top) == 1 else None


def leave_one_out_accuracy(table: pd.DataFrame, hidden: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The `new_store.leave_one_out` table + the hidden segment → (store table, summary) (module note)."""
    t = table.copy()
    t["store_id"] = t["store_id"].astype(str)
    _, g = _common(t.set_index("store_id")["true_cluster"], hidden)
    t["hidden"] = g
    clusters = t.set_index("store_id")["true_cluster"]
    seg = t.set_index("store_id")["hidden"]

    def cluster_majority(m, c):
        members = clusters.index[(clusters == c) & (clusters.index != m)]
        return majority(seg.loc[members])

    t["assigned_segment"] = [cluster_majority(m, c) for m, c in zip(t["store_id"], t["assigned"])]
    t["cluster_segment"] = [cluster_majority(m, c) for m, c in zip(t["store_id"], t["true_cluster"])]
    t["correct_cluster"] = t["assigned"] == t["true_cluster"]
    t["correct_segment"] = t["assigned_segment"] == t["hidden"]
    t["cluster_correct_segment"] = t["cluster_segment"] == t["hidden"]
    t["baseline_cluster"] = [t["true_cluster"].iloc[i] == majority(t["true_cluster"].drop(t.index[i]))
                             for i in range(len(t))]
    t["baseline_segment"] = [t["hidden"].iloc[i] == majority(t["hidden"].drop(t.index[i]))
                             for i in range(len(t))]

    measures = ["correct_cluster", "correct_segment", "cluster_correct_segment", "baseline_cluster",
                "baseline_segment"]
    groups = {"all": t, "metro": t[t["metro"]], "non_metro": t[~t["metro"]]}
    summary = pd.DataFrame([{"group": name, "n": len(d), **{o: float(d[o].mean()) if len(d) else np.nan
                                                             for o in measures}}
                            for name, d in groups.items()]).set_index("group")
    return t, summary
