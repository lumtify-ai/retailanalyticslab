"""New-store assignment: a cluster from the static observables alone, before any sale is seen.

Rule: this is a decision module; it reads only the static columns of `source.scope` that come from the
published store table and the cluster labels given. It does not touch the hidden truth
(`perakende_veri`, the hidden store table) or the measurement modules (referee, metrics) (AST lock,
`tests/test_leak.py`). The assignment's accuracy against the hidden segment is measured in `metrics`.

**Static features** (`static_table`, `STATICS`): region, metro flag, climate class (from the city,
`source.CITY_CLIMATE`; a city not in the table is an error), type (Mall, High Street), log m², latitude.
All are known before the store opens. Sales, revenue, capacity and the resort flag do not enter.

**Encoding** (`_encode`). Each static is a block and the blocks are equally weighted (each block's total
variance over the clustered stores is 1; the principle of `features.standardise`): a numeric column is a
z-score; a categorical column is one-hot encoded, centred and divided by the square root of the block's
total variance. The statistics (mean, deviation, categories) come only from the **clustered** stores and
are applied to the new store as they are; a category not seen among the clustered stores is encoded 0 in
every column (before centring). A block constant among the clustered stores drops.

**Assignment** (`assign`, `METHODS`):

    knn       the majority cluster of the `neighbours` (5) nearest clustered stores; on a tie, among the
              clusters with equal votes, the nearest neighbour's cluster. The neighbour order is the
              distance, on a tie `store_id`. The default.
    centroid  the nearest cluster centre: the mean of the encoded statics of each cluster's clustered
              stores; the cluster with the smallest Euclidean distance (on a tie the smaller label). For
              comparison.

    The default's reason (a measure without the referee: in leave-one-out, the hit on the store's own
    sales cluster): sales clusters are not convex in the static space (at SS25 the largest cluster holds
    Anatolia's non-metro stores together with part of Istanbul), the centroid pulls that cluster to its
    mean; the neighbours are local. At SS25 with `neighbours` = 5 (written before the result was seen)
    the hit is 0.82, with the centroid 0.70. The choice was made after the result was seen; as it is one
    of two options the optimism is small, the report prints both.

**Leave-one-out measurement** (`leave_one_out`, spec §0/11). Each clustered store "as if new": the
clusters are rebuilt without that store, from the same feature table (`Z`, built once; Ruling R6) with
the same clustering function, and the store is assigned to those clusters with its statics alone.
Neither the store's feature row nor its statics nor its label enter its own assignment. The
leave-one-out clusters' labels are translated into the full clusters' label space (`_to_full_label`):
the leave-one-out clusters are matched to the full clusters by the one-to-one matching maximising the
shared member count (the Hungarian method; the same as the bootstrap of `metrics.stability`). It is
one-to-one: two leave-one-out clusters are never translated to the same full cluster (a majority
translation would gather the two parts of a split cluster under one label). `same_partition`: whether
the leave-one-out partition is the same as the full partition with that store removed
(`learn.partition_identity`).

**Order.** The one-hot columns stand in the Turkish order of their categories (region, climate class,
type: `ordering`), so the distances sum over them as in the Turkish edition; the neighbours' tie breaks
by the canonical `store_id` rank; the clusters sort in canonical label order.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from store_clustering import learn, ordering, source

STATICS = ("region", "metro", "climate", "type", "log_area", "latitude")
CATEGORICAL = ("region", "metro", "climate", "type")
NUMERIC = ("log_area", "latitude")
# the canonical order of each categorical static's categories (None: as text; False < True)
_CATEGORY_KIND = {"region": "region", "metro": None, "climate": "location", "type": "store_type"}
METHODS = ("knn", "centroid")
NEIGHBOURS = 5
_EPS = 1e-12


def static_table(stores: pd.DataFrame) -> pd.DataFrame:
    """Static feature table indexed by `store_id` (`STATICS` columns), in input row order.

    Input: `source.scope` rows (`store_id, city, region, type, area_sqm, latitude, metro`)."""
    m = stores.reset_index(drop=True)
    city = m["city"].astype(str)
    unknown = ordering.sort_values(set(city) - set(source.CITY_CLIMATE), "city")
    if unknown:
        raise KeyError(f"not in the city → climate table: {unknown}")
    if (pd.to_numeric(m["area_sqm"]) <= 0).any():
        raise ValueError("area_sqm must be positive")
    S = pd.DataFrame({
        "region": m["region"].astype(str).to_numpy(),
        "metro": m["metro"].astype(bool).to_numpy(),
        "climate": city.map(source.CITY_CLIMATE).to_numpy(),
        "type": m["type"].astype(str).to_numpy(),
        "log_area": np.log(pd.to_numeric(m["area_sqm"]).to_numpy(dtype="float64")),
        "latitude": pd.to_numeric(m["latitude"]).to_numpy(dtype="float64"),
    }, index=pd.Index(m["store_id"].astype(str).to_numpy(), name="store_id"))
    if S.index.has_duplicates:
        raise ValueError("a duplicated store id")
    return S


def _categories(values: pd.Series, column: str) -> list[str]:
    kind = _CATEGORY_KIND[column]
    distinct = values.astype(str).unique()
    return sorted(distinct) if kind is None else ordering.sort_values(distinct, kind)


def _encode(ref: pd.DataFrame, S: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The encoded statics of the clustered (`ref`) stores and of those to assign (`S`) (module note)."""
    A, B = [], []
    for s in STATICS:
        if s in NUMERIC:
            mu, sd = ref[s].mean(), ref[s].std(ddof=0)
            if sd <= _EPS:
                continue
            A.append(((ref[s] - mu) / sd).to_numpy()[:, None])
            B.append(((S[s] - mu) / sd).to_numpy()[:, None])
        else:
            cats = _categories(ref[s], s)
            if len(cats) < 2:
                continue
            Ra = np.column_stack([(ref[s].astype(str) == c).to_numpy(dtype="float64") for c in cats])
            Sa = np.column_stack([(S[s].astype(str) == c).to_numpy(dtype="float64") for c in cats])
            mu = Ra.mean(axis=0)
            scale = np.sqrt(Ra.var(axis=0).sum())
            A.append((Ra - mu) / scale)
            B.append((Sa - mu) / scale)
    if not A:
        raise ValueError("no static feature varies among the clustered stores")
    return np.hstack(A), np.hstack(B)


def assign(static_new: pd.DataFrame, static_clustered: pd.DataFrame, label: pd.Series, *,
           method: str = "knn", neighbours: int = NEIGHBOURS) -> pd.Series:
    """New store → cluster label (from `label`'s values), in `static_new` row order.

    static_new, static_clustered   `source.scope` rows (the statics are derived with `static_table`;
                                   no other column is read)
    label                          clustered store → cluster (indexed by `store_id`); must cover every
                                   store of the clustered table"""
    if method not in METHODS:
        raise ValueError(f"unknown method: {method!r} {METHODS}")
    new = static_table(static_new)
    ref = ordering.sort_index(static_table(static_clustered), "store_id")
    both = set(new.index) & set(ref.index)
    if both:
        raise ValueError(f"a store to assign is among the clustered ones: {ordering.sort_values(both, 'store_id')}")
    e = label.copy()
    e.index = e.index.astype(str)
    missing = ordering.sort_values(set(ref.index) - set(e.index), "store_id")
    if missing:
        raise ValueError(f"a clustered store without a label: {missing}")
    e = e.loc[ref.index].to_numpy()
    A, B = _encode(ref, new)

    clusters = np.array(ordering.label_sort(pd.unique(e)))
    if method == "centroid":
        centre = np.vstack([A[e == g].mean(axis=0) for g in clusters])
        d = ((B[:, None, :] - centre[None, :, :]) ** 2).sum(axis=2)
        out = [clusters[int(np.argmin(np.round(r, 12)))] for r in d]       # on a tie the smaller label
    else:
        d = ((B[:, None, :] - A[None, :, :]) ** 2).sum(axis=2)
        rank = ordering.rank("store_id", ref.index)
        out = []
        for r in d:
            nearest = np.lexsort((rank, np.round(r, 12)))[:neighbours]
            vote = pd.Series(e[nearest]).value_counts()
            top = set(vote.index[vote == vote.max()])
            out.append(next(e[j] for j in nearest if e[j] in top))
    return pd.Series(out, index=new.index, name="cluster")


def _to_full_label(e: pd.Series, full: pd.Series) -> dict:
    """Leave-one-out label → full partition label (module note): the one-to-one matching maximising the
    shared member count (Hungarian); the columns are all the full partition's clusters (the left-out
    store's single-store cluster included). A leave-one-out cluster left unmatched (more clusters than
    the full partition) takes its members' majority."""
    e_names = np.array(ordering.label_sort(pd.unique(e.to_numpy())))
    f_names = np.array(ordering.label_sort(pd.unique(full.to_numpy())))
    shared = (pd.crosstab(e.to_numpy(), full.loc[e.index].to_numpy())
              .reindex(index=e_names, columns=f_names, fill_value=0).to_numpy())
    row, col = linear_sum_assignment(-shared)
    mapping = {e_names[i]: f_names[j] for i, j in zip(row, col)}
    for i, g in enumerate(e_names):
        if g not in mapping:
            mapping[g] = f_names[int(np.argmax(shared[i]))]
    return mapping


def leave_one_out(static: pd.DataFrame, Z: pd.DataFrame, cluster_fn: Callable[[pd.DataFrame], pd.Series], *,
                  method: str = "knn", neighbours: int = NEIGHBOURS) -> pd.DataFrame:
    """The leave-one-out assignment of each clustered store (module note), in `store_id` order.

    static      the clustered stores' `source.scope` rows
    Z           the same stores' standardised feature table (built once; Ruling R6)
    cluster_fn  feature table → cluster label (e.g. `partial(learn.cluster, method="ward", k=5)`)

    Columns: `store_id`, `true_cluster` (in the full partition, with its own sales), `assigned` (the
    leave-one-out assignment, in the full partition's label space), `metro`, `same_partition`."""
    Z = Z.copy()
    Z.index = Z.index.astype(str)
    st = static.assign(store_id=static["store_id"].astype(str)).set_index("store_id", drop=False)
    ids = ordering.sort_values(Z.index, "store_id")
    if ordering.sort_values(st.index, "store_id") != ids:
        raise ValueError("the static table's stores are not the feature table's")
    full = cluster_fn(Z).copy()
    full.index = full.index.astype(str)
    rows = []
    for m in ids:
        others = [i for i in ids if i != m]
        e = cluster_fn(Z.loc[others]).copy()
        e.index = e.index.astype(str)
        mapping = _to_full_label(e, full)
        a = assign(st.loc[[m]], st.loc[others], e, method=method, neighbours=neighbours).iloc[0]
        rows.append({"store_id": m, "true_cluster": full[m], "assigned": mapping[a],
                     "metro": bool(st.at[m, "metro"]),
                     "same_partition": learn.partition_identity(e) == learn.partition_identity(full.loc[others])})
    return pd.DataFrame(rows, columns=["store_id", "true_cluster", "assigned", "metro", "same_partition"])
