"""Machine-learning clusters: k-means and Ward, choosing k without the referee, stability, profile,
recommendation.

Rule: this is a decision module; it reads only the store features `features` builds from the
published data. It does not touch the hidden truth (`perakende_veri`, the hidden store table) or the
measurement modules (referee, metrics) (AST lock, `tests/test_leak.py`). k, the method, the family
and the recommended clustering are chosen without the referee (spec §0/5, §4.2): the hidden
segment is an input at no step; the referee only measures afterwards.

**Clusters** (`cluster`). The input is the standardised feature table (`features.standardise`; rows
`store_id`). The clustering runs on the table with its rows and columns sorted by name: the result
does not depend on the input's row and column order.

    kmeans  `KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=seed)` (k-means++, Lloyd),
            single-threaded (`threadpool_limits(1)`: ~3 times faster on 67 stores, the same labels)
    ward    `AgglomerativeClustering(n_clusters=k, linkage="ward")` (Euclidean; no seed)

**Canonical labels** (`canonical`). Cluster numbers 0..k−1 in the order of the clusters' smallest
`store_id`: cluster 0 holds the store with the smallest id. Two labellings giving the same partition
are canonically identical. **Partition identity** (`partition_identity`): the SHA-256 digest of the
sorted list of the clusters' sorted store lists; independent of the label names, numbers and row
order.

**Silhouette** (`silhouette`): sklearn `silhouette_score`, Euclidean, on the standardised table.
**Elbow**: the `w` column of the k table (within-cluster sum of squares); printed in the report, not
in the rule (below).

**Choosing k** (`choose_k`, rule `k_rule`). A clustering is built for each k in `K_RANGE` (no k
above n − 1 is tried: the silhouette is undefined). The rule:

    1. a k whose smallest cluster has fewer than `SMALLEST_CLUSTER` (3) stores is dropped (a business
       constraint: no plan group smaller than three stores is set up);
    2. among the rest, the highest silhouette s*;
    3. among the k's with a silhouette of s* − `SILHOUETTE_TIE` (0.01) or above, **the smallest**
       (a 0.01 difference in silhouette is not counted as telling; fewer groups are handier in
       planning).

    With no eligible k the choice is `None`. The elbow (within-cluster squares) is not in the rule:
    in k-means / Ward it falls monotonically with k and where the elbow lies depends on a threshold
    (a second free parameter); the report prints it beside the silhouette.

**Stability** (`stability`). A second measure without the referee: with the same method and k the
clustering of all the stores is built once; then `STABILITY_SAMPLES` (50) times `STABILITY_FRACTION`
(80%, half up) of the stores are drawn without replacement and clustered again on their own; in each
draw the ARI (`adjusted_rand_score`) of the two partitions on the drawn stores is computed, their mean
is the stability (1: the partition is unaffected by subsampling). The features are not rebuilt or
re-standardised (Ruling R6): a draw leaves stores out only at the clustering step. Draws with
`default_rng(seed)`.

**Recommendation** (`recommend`). The articles' main "ML cluster": from the families {S1, S2} × the
methods {kmeans, ward} × `K_RANGE`, in three steps and without the referee (Ruling R9). Silhouette is
primary in two stages; stability only separates, in the second stage, the candidates the silhouette
cannot tell apart:

    1. for each (family, method) k by the `choose_k` rule (within that family's and method's k rows):
       at most four **candidates** (`chosen` in the table); each candidate's stability is computed and
       printed (`stability`);
    2. among these at most four candidates the highest silhouette s*; those with a silhouette of
       s* − `SILHOUETTE_TIE` or above count as **tied in silhouette** (`tied` in the table);
    3. among the tied, the one with the highest **partition stability**; if the difference is
       ≤ `STABILITY_TIE` (0.02) the smaller k, if that is tied too the family order (S1, S2), then the
       method order (kmeans, ward). Partition stability (`partition_stability`) is the mean stability of
       the candidates giving the same partition (the same `identity`): the subsample stability of two
       methods may differ for the same partition (the methods part ways when the subsamples are
       clustered again), but as the partition is the same, "one is more stable" cannot be said; such
       candidates are tied in step 3 and the method order decides.

    The margins add up: the k chosen in step 1 may be up to 0.01 below its own (family, method) rows'
    best silhouette, step 2 allows another 0.01; the recommended row's silhouette may be up to ~0.02
    below the best silhouette of the whole eligible grid.

    The silhouette is compared across families too. Reason: the two families are built with the same
    standardising (each block total variance 1) and the silhouette speaks of the partition's separation,
    not of the dimension; at SS25 on null data with independently shuffled columns (`null_silhouette`:
    no structure, the same marginals) the silhouette is at the same level in S1 and S2 (around 0.05 for
    the candidates; printed in the report). Stability is not made the primary measure: it favours a
    small k and a split in two on a single strong axis (the partition does not break under subsampling
    but may not be the structure's main axis); the volatility of a 50-draw mean is ~0.01 (hence a tie
    margin of 0.02).

The features are built once, with the scope's clustered (`clusterable`) stores; new stores are not
clustered (`new_store` assigns them later). `recommend` returns the whole candidate table in
`Recommendation.table`.

**Profile** (`profile`). Each cluster's `n` most distinctive features: the given table's columns become
z-scores over the labelled stores (population deviation; a constant column drops), the cluster's mean z
sorted by |z| from largest to smallest (on a tie by column name). As the z-score is taken again, it
gives the same result on the raw or the standardised (weighted) table.

**Order.** Rows sort by `store_id`, columns by the feature key (`ordering.feature_key`, the Turkish
order of the column names): the k-means initialisation and every distance sum see the table as the
Turkish edition does; ties among features break by the same key.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from retail_analytics import order
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

from store_clustering import constants, features, ordering

METHODS = ("kmeans", "ward")
RECOMMENDED_FAMILIES = ("S1", "S2")
SILHOUETTE_TIE = 0.01
STABILITY_SAMPLES = 50
STABILITY_FRACTION = 0.80
STABILITY_TIE = 0.02
NULL_SAMPLES = 10
_EPS = 1e-12

Method = Literal["kmeans", "ward"]


# ---------------------------------------------------------------------------
# Clusters, canonical labels, identity
# ---------------------------------------------------------------------------


def _sorted(X: pd.DataFrame) -> pd.DataFrame:
    if X.index.has_duplicates or X.columns.has_duplicates:
        raise ValueError("a duplicated row or column name")
    if X.isna().to_numpy().any():
        raise ValueError("the feature table has NaN")
    Y = X.copy()
    Y.index = Y.index.astype(str)
    Y = ordering.sort_columns(ordering.sort_index(Y, "store_id")).astype("float64")
    Y.index.name = "store_id"
    return Y


def canonical(label: pd.Series) -> pd.Series:
    """Turns the labels into 0..k−1: the clusters in the order of their smallest `store_id`."""
    if label.index.has_duplicates:
        raise ValueError("a duplicated store id")
    if label.isna().any():
        raise ValueError("the label has NaN")
    ids = label.index.astype(str)
    rank = pd.Series(ordering.rank("store_id", ids), index=ids)
    first = rank.groupby(label.to_numpy()).min().sort_values()
    position = {lab: i for i, lab in enumerate(first.index)}
    return pd.Series([position[v] for v in label.to_numpy()], index=pd.Index(ids, name="store_id"),
                     dtype="int64", name="cluster")


def cluster(X_std: pd.DataFrame, method: Method, k: int, seed: int = constants.SEED) -> pd.Series:
    """Store → canonical cluster number (0..k−1), in `X_std` row order."""
    X = _sorted(X_std)
    if not 1 <= k <= len(X):
        raise ValueError(f"k = {k}, number of stores {len(X)}")
    if method == "kmeans":
        model = KMeans(n_clusters=k, n_init=constants.KMEANS_N_INIT, random_state=seed)
    elif method == "ward":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    else:
        raise ValueError(f"unknown method: {method!r} {METHODS}")
    with threadpool_limits(limits=1):     # fast on a small table; independent of the thread count
        label = canonical(pd.Series(model.fit(X.to_numpy()).labels_, index=X.index))
    return label.reindex(pd.Index(X_std.index.astype(str), name="store_id"))


def partition_identity(label: pd.Series) -> str:
    """The partition's SHA-256 digest (hex): independent of the label names and the row order."""
    if label.index.has_duplicates:
        raise ValueError("a duplicated store id")
    if label.isna().any():
        raise ValueError("the label has NaN")
    ids = pd.Series(label.index.astype(str), index=label.index)
    groups = [ordering.sort_values(g, "store_id") for _, g in ids.groupby(label.to_numpy())]
    groups = sorted(groups, key=lambda g: [order.key("store_id", m) for m in g])
    return hashlib.sha256(json.dumps(groups, ensure_ascii=False).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Silhouette, choosing k, stability
# ---------------------------------------------------------------------------


def _align(X: pd.DataFrame, label: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    ids = label.index.astype(str)
    Y = X.copy()
    Y.index = Y.index.astype(str)
    return Y.loc[ids].to_numpy(dtype="float64"), label.to_numpy()


def silhouette(X: pd.DataFrame, label: pd.Series) -> float:
    """Mean silhouette (Euclidean); the rows of `X` are aligned to the label's stores."""
    A, e = _align(X, label)
    return float(silhouette_score(A, e, metric="euclidean"))


def _within_squares(X: pd.DataFrame, label: pd.Series) -> float:
    A, e = _align(X, label)
    return float(sum(((A[e == g] - A[e == g].mean(axis=0)) ** 2).sum() for g in np.unique(e)))


def k_rule(table: pd.DataFrame, smallest: int = constants.SMALLEST_CLUSTER) -> int | None:
    """The k choice rule (module note): the k chosen from a table with `k`, `silhouette`, `smallest`
    columns, or None."""
    u = table.loc[table["smallest"] >= smallest]
    if u.empty:
        return None
    threshold = u["silhouette"].max() - SILHOUETTE_TIE - _EPS
    return int(u.loc[u["silhouette"] >= threshold, "k"].min())


_K_COLUMNS = ["k", "silhouette", "w", "smallest", "sizes", "eligible", "chosen", "identity"]


def choose_k(X_std: pd.DataFrame, method: Method, *, k_range=constants.K_RANGE,
             smallest: int = constants.SMALLEST_CLUSTER, seed: int = constants.SEED
             ) -> tuple[int | None, pd.DataFrame]:
    """k without the referee (module note, `k_rule`) and the k table.

    Table columns: `k`, `silhouette`, `w` (within-cluster squares; elbow), `smallest` (the smallest
    cluster's store count), `sizes` (cluster sizes, largest first), `eligible` (smallest ≥
    `smallest`), `chosen`, `identity` (`partition_identity`). With no eligible k the choice is None."""
    n = len(X_std)
    rows = []
    for k in k_range:
        if not 2 <= k <= n - 1:
            continue
        e = cluster(X_std, method, k, seed=seed)
        size = e.value_counts()
        rows.append({"k": int(k), "silhouette": silhouette(X_std, e), "w": _within_squares(X_std, e),
                     "smallest": int(size.min()), "sizes": tuple(sorted(size.tolist(), reverse=True)),
                     "identity": partition_identity(e)})
    table = pd.DataFrame(rows, columns=[c for c in _K_COLUMNS if c not in ("eligible", "chosen")])
    table["eligible"] = table["smallest"] >= smallest
    chosen = k_rule(table, smallest) if len(table) else None
    table["chosen"] = table["k"] == chosen
    return chosen, table[_K_COLUMNS]


def stability(X_std: pd.DataFrame, method: Method, k: int, *, samples: int = STABILITY_SAMPLES,
              fraction: float = STABILITY_FRACTION, seed: int = constants.SEED) -> float:
    """Stability under subsampling: the mean ARI of the full partition and a `fraction` subsample's."""
    X = _sorted(X_std)
    n = len(X)
    m = int(np.floor(fraction * n + 0.5))
    if not k < m <= n:
        raise ValueError(f"subsample {m} stores, k = {k}, n = {n}")
    full = cluster(X, method, k, seed=seed).to_numpy()
    rng = np.random.default_rng(seed)
    ari = []
    for _ in range(samples):
        pick = np.sort(rng.choice(n, size=m, replace=False))
        sub = cluster(X.iloc[pick], method, k, seed=seed).to_numpy()
        ari.append(adjusted_rand_score(full[pick], sub))
    return float(np.mean(ari))


def null_silhouette(X: pd.DataFrame, family: str, method: Method, k: int, *, samples: int = NULL_SAMPLES,
                    seed: int = constants.SEED) -> float:
    """A comparison without structure: each column of the raw feature table is shuffled independently
    over the stores (the same marginals, no joint structure), standardised with `standardise(…,
    family)` and clustered with the same method and k; `samples` shuffles' mean silhouette. A check
    without the referee that the silhouette is comparable across families (module note,
    Recommendation)."""
    rng = np.random.default_rng(seed)
    X = ordering.sort_columns(ordering.sort_index(X, "store_id"))
    s = []
    for _ in range(samples):
        N = pd.DataFrame({c: rng.permutation(X[c].to_numpy()) for c in X.columns}, index=X.index)
        Z = features.standardise(N, family)
        s.append(silhouette(Z, cluster(Z, method, k, seed=seed)))
    return float(np.mean(s))


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------


def _plain(v):
    return v.item() if isinstance(v, np.generic) else v


def profile(X: pd.DataFrame, label: pd.Series, n: int = 3) -> dict:
    """Cluster → [(feature, mean z), …]: the cluster's `n` most distinctive features (module note)."""
    A = X.copy()
    A.index = A.index.astype(str)
    A = A.loc[label.index.astype(str)].astype("float64")
    sd = A.std(axis=0, ddof=0)
    A = A.loc[:, sd > _EPS]
    Z = (A - A.mean(axis=0)) / sd[A.columns]
    mean = Z.groupby(label.to_numpy()).mean()
    out = {}
    for g in ordering.label_sort(mean.index):
        r = mean.loc[g]
        top = sorted(r.index, key=lambda c: (-round(abs(float(r[c])), 12), ordering.feature_key(c)))[:n]
        out[_plain(g)] = [(str(c), float(r[c])) for c in top]
    return out


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Recommendation:
    """The single recommended ML clustering and the whole candidate table.

    table   family × method × k rows: the `choose_k` columns (`chosen`: that family's and method's
            candidate), plus `family`, `method`, `stability` and `partition_stability` (candidates
            only; NaN elsewhere), `tied` (a candidate tied with the best in silhouette),
            `recommended`."""
    family: str
    method: str
    k: int
    label: pd.Series
    identity: str
    table: pd.DataFrame


def recommendation_rule(candidates: pd.DataFrame) -> tuple[int, pd.Series, pd.Series]:
    """Steps 2 and 3 of the recommendation rule (module note): from a candidate table with `family`,
    `method`, `k`, `silhouette`, `stability`, `identity` (partition identity) columns, the chosen row's
    position, the mask of the candidates tied in silhouette and the partition stability (the mean
    stability of the candidates with the same identity)."""
    a = candidates.reset_index(drop=True)
    partition = a.groupby("identity")["stability"].transform("mean")
    tied = a["silhouette"] >= a["silhouette"].max() - SILHOUETTE_TIE - _EPS
    st = partition[tied]
    e = a.loc[tied].loc[st >= st.max() - STABILITY_TIE - _EPS]
    ranked = sorted(e.index, key=lambda i: (int(e.at[i, "k"]), RECOMMENDED_FAMILIES.index(e.at[i, "family"]),
                                            METHODS.index(e.at[i, "method"])))
    return int(ranked[0]), tied, partition


_RECOMMENDATION_COLUMNS = ["family", "method", "k", "silhouette", "w", "smallest", "sizes", "eligible", "chosen",
                           "stability", "partition_stability", "tied", "recommended", "identity"]


def recommend(tables, scope: pd.DataFrame, products: pd.DataFrame | None, decision_day, *,
              features: Mapping[str, pd.DataFrame] | None = None, k_range=constants.K_RANGE,
              smallest: int = constants.SMALLEST_CLUSTER, samples: int = STABILITY_SAMPLES,
              seed: int = constants.SEED) -> Recommendation:
    """The recommended ML clustering (module note, three steps), on the scope's clustered stores.

    tables      the input of `features.feature_table` (a connection or DataFrames)
    features    if given, family → raw feature table (S1, S2; rows the clustered stores); then
                `tables` and `products` are not read."""
    from store_clustering import features as _features    # the module (the argument shadows its name)

    ids = ordering.sort_values(scope.loc[scope["clusterable"].astype(bool), "store_id"].astype(str), "store_id")
    parts, candidates = [], []
    for family in RECOMMENDED_FAMILIES:
        if features is not None:
            X = features[family]
            if ordering.sort_values(X.index.astype(str), "store_id") != ids:
                raise ValueError(f"{family}: the feature table's stores are not the scope's clustered ones")
        else:
            X = _features.feature_table(tables, ids, products, decision_day, family)
        Z = _features.standardise(X, family)
        for method in METHODS:
            k, t = choose_k(Z, method, k_range=k_range, smallest=smallest, seed=seed)
            parts.append(t.assign(family=family, method=method))
            if k is not None:
                row = t.loc[t["chosen"]].iloc[0]
                candidates.append({"family": family, "method": method, "k": k, "Z": Z,
                                   "silhouette": float(row["silhouette"]), "identity": row["identity"],
                                   "stability": stability(Z, method, k, samples=samples, seed=seed)})
    if not candidates:
        raise ValueError("no family and method has a k meeting the smallest-cluster bound")
    choice, tied, partition = recommendation_rule(pd.DataFrame([
        {c: a[c] for c in ("family", "method", "k", "silhouette", "stability", "identity")} for a in candidates]))
    o = candidates[choice]

    table = pd.concat(parts, ignore_index=True)
    table["stability"] = np.nan
    table["partition_stability"] = np.nan
    table["tied"] = False
    for i, a in enumerate(candidates):
        row = (table["family"] == a["family"]) & (table["method"] == a["method"]) & (table["k"] == a["k"])
        table.loc[row, "stability"] = a["stability"]
        table.loc[row, "partition_stability"] = float(partition[i])
        table.loc[row, "tied"] = bool(tied[i])
    table["recommended"] = ((table["family"] == o["family"]) & (table["method"] == o["method"])
                            & (table["k"] == o["k"]))
    label = ordering.sort_index(cluster(o["Z"], o["method"], o["k"], seed=seed), "store_id")
    return Recommendation(family=o["family"], method=o["method"], k=int(o["k"]), label=label,
                          identity=partition_identity(label), table=table[_RECOMMENDATION_COLUMNS])
