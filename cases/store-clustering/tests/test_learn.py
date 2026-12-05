"""`store_clustering.learn`: k-means and Ward clusters, canonical labels and partition identity, silhouette,
choosing k without the referee, stability, profile, the recommended ML clustering.

The clustering tests work with hand-built point clouds (`_cloud`: separate Gaussian clusters); the
recommendation tests use the 12-store fixture of `conftest` (8 clustered stores: the k range and the
smallest-cluster bound are reduced). The hidden segment is only in the `hidden` fixture;
`test_choosing_k_without_referee` corrupts it and shows the choice does not change. The `data` test needs
the published English v4 data.
"""

import inspect

import numpy as np
import pandas as pd
import pytest
from conftest import DECISION

from store_clustering import constants, learn, ordering, source


def _cloud(centres, counts, *, spread=0.3, dim=4, seed=0, prefix="S"):
    """Separate Gaussian clusters: `counts[i]` points around `centres[i]`; index `S00`, `S01` … in a
    shuffled order (the cluster order cannot be read from the store order)."""
    rng = np.random.default_rng(seed)
    rows, truth = [], []
    for i, (m, n) in enumerate(zip(centres, counts)):
        m = np.resize(np.asarray(m, dtype=float), dim)
        rows.append(m + rng.normal(0, spread, size=(n, dim)))
        truth += [i] * n
    X = np.vstack(rows)
    order_ = rng.permutation(len(X))
    ids = [f"{prefix}{j:02d}" for j in range(len(X))]
    df = pd.DataFrame(X[order_], index=pd.Index(ids, name="store_id"),
                      columns=[f"f{c}" for c in range(dim)])
    return df, pd.Series(np.asarray(truth)[order_], index=df.index)


def _three_clusters():
    return _cloud([(0, 0), (6, 0), (0, 6)], [8, 7, 6])


# ------------------------------------------------------------------ cluster, identity


@pytest.mark.parametrize("method", ["kmeans", "ward"])
def test_kmeans_deterministic(method):
    """The same input the same labels; the row and column order does not change the labels; the true
    structure is found."""
    X, truth = _three_clusters()
    a = learn.cluster(X, method, 3)
    assert a.equals(learn.cluster(X, method, 3))
    assert a.index.name == "store_id" and list(a.index) == list(X.index) and a.dtype == "int64"
    shuffled = X.sample(frac=1.0, random_state=1)[X.columns[::-1]]
    b = learn.cluster(shuffled, method, 3)
    assert list(b.index) == list(shuffled.index)
    assert b.reindex(a.index).equals(a)                                # the same canonical labels
    assert learn.partition_identity(a) == learn.partition_identity(pd.Series(truth, index=X.index))
    if method == "kmeans":                                             # another seed, the same partition:
        assert learn.cluster(X, method, 3, seed=7).equals(a)           # a single optimum in a separate structure


def test_canonical_label_smallest_id():
    """Cluster 0 holds the smallest store id; the cluster numbers in the order of the smallest ids."""
    X, _ = _cloud([(0, 0), (6, 0), (0, 6), (6, 6)], [5, 4, 6, 3])
    for method in ("kmeans", "ward"):
        e = learn.cluster(X, method, 4)
        first = e.groupby(e).apply(lambda s: min(s.index))
        assert list(first.index) == [0, 1, 2, 3] and list(first) == sorted(first)
        assert e[min(X.index)] == 0


def test_canonical_label_canonical_store_order():
    """`ONL` ranks after every `S…` id (the Turkish `ONL` after `M…`): a cluster holding `ONL` and `S05`
    is numbered by `S05`, not by `ONL`."""
    ids = pd.Index(["ONL", "S01", "S05", "S02"], name="store_id")
    e = learn.canonical(pd.Series(["x", "y", "x", "y"], index=ids))
    assert e.to_dict() == {"ONL": 1, "S01": 0, "S05": 1, "S02": 0}


def test_identity_independent_of_labels():
    ids = pd.Index(["S01", "S02", "S03", "S04", "S05"], name="store_id")
    a = pd.Series([0, 0, 1, 1, 2], index=ids)
    perm = pd.Series([7, 7, 3, 3, 5], index=ids)                      # the same partition, other names
    rev = a.iloc[::-1]                                                 # the same partition, another row order
    named = pd.Series(["x", "x", "y", "y", "z"], index=ids)
    k = learn.partition_identity(a)
    assert learn.partition_identity(perm) == learn.partition_identity(rev) == learn.partition_identity(named) == k
    assert learn.partition_identity(pd.Series([0, 1, 1, 1, 2], index=ids)) != k   # another partition
    assert learn.partition_identity(a.rename(index={"S05": "S06"})) != k          # another store
    assert len(k) == 64
    assert learn.canonical(perm).equals(a)


def test_silhouette():
    X, truth = _three_clusters()
    e = learn.cluster(X, "kmeans", 3)
    s = learn.silhouette(X, e)
    assert 0.8 < s <= 1.0                                              # separate clusters
    assert learn.silhouette(X, e.iloc[::-1]) == pytest.approx(s)       # the label order is aligned
    mixed = pd.Series(np.arange(len(X)) % 3, index=X.index)
    assert learn.silhouette(X, mixed) < 0.2


def test_cluster_column_order_canonical():
    """The clustering sees the columns in the Turkish order of their names (the feature key), whatever the
    input's order: the canonical-ordered table and a shuffled one give bit-identical labels and silhouettes."""
    X, _ = _three_clusters()
    X.columns = ["mix/Collection/fit/slim", "mix/Collection/subcategory/Bag", "size/2", "season/01"]
    Y = learn._sorted(X)
    assert list(Y.columns) == ["size/2", "mix/Collection/subcategory/Bag", "mix/Collection/fit/slim", "season/01"]
    assert list(Y.columns) == sorted(X.columns, key=ordering.feature_key)


# ------------------------------------------------------------------ choosing k


def test_k_rule_smaller_k_on_a_tie():
    """The smallest of the eligible k's within 0.01 in silhouette; a k whose smallest cluster is below the bound
    drops."""
    t = pd.DataFrame({"k": [3, 4, 5, 6], "silhouette": [0.400, 0.405, 0.50, 0.38],
                      "smallest": [5, 4, 2, 3]})
    assert learn.k_rule(t, smallest=3) == 3                            # 5 dropped; 3 within 0.005 of 4
    t.loc[0, "silhouette"] = 0.390                                     # now 0.015 away
    assert learn.k_rule(t, smallest=3) == 4
    assert learn.k_rule(t, smallest=2) == 5
    assert learn.k_rule(t, smallest=6) is None                         # no eligible k
    assert learn.SILHOUETTE_TIE == 0.01


@pytest.mark.parametrize("method", ["kmeans", "ward"])
def test_choosing_k_smallest_cluster(method):
    """Four separate clouds, one with 2 points: the silhouette is highest at k = 4 but the smallest cluster
    2 < 3, it drops."""
    X, _ = _cloud([(0, 0), (8, 0), (0, 8), (4, 4)], [9, 9, 9, 2], spread=0.3)
    k, table = learn.choose_k(X, method)
    assert list(table["k"]) == list(constants.K_RANGE)
    t = table.set_index("k")
    assert t["silhouette"].idxmax() == 4 and t.loc[4, "smallest"] == 2 and not t.loc[4, "eligible"]
    assert k == 3 and t.loc[3, "eligible"] and t.loc[3, "chosen"]
    assert int(t["chosen"].sum()) == 1
    assert (t["smallest"] >= 1).all() and (t["eligible"] == (t["smallest"] >= constants.SMALLEST_CLUSTER)).all()
    assert t["sizes"].map(sum).eq(len(X)).all()
    assert t["w"].is_monotonic_decreasing                             # the elbow column: within-cluster squares
    k2, table2 = learn.choose_k(X, method)
    assert k2 == k and table2.equals(table)


def test_choose_k_large_k_skipped():
    """No k above n − 1 is tried (the silhouette is undefined); None if no k is eligible."""
    X, _ = _cloud([(0, 0), (6, 0)], [3, 3])
    k, table = learn.choose_k(X, "kmeans", k_range=range(2, 9), smallest=3)
    assert list(table["k"]) == [2, 3, 4, 5] and k == 2
    k, _ = learn.choose_k(X, "kmeans", k_range=range(3, 6), smallest=3)
    assert k is None


def test_stability():
    """A separate structure does not break under subsampling (ARI 1); in a cloud without structure it is low."""
    X, _ = _three_clusters()
    assert learn.stability(X, "kmeans", 3, samples=10) == pytest.approx(1.0)
    rng = np.random.default_rng(3)
    Y = pd.DataFrame(rng.normal(size=(30, 4)), index=pd.Index([f"R{i:02d}" for i in range(30)],
                                                              name="store_id"))
    d = learn.stability(Y, "kmeans", 5, samples=10)
    assert d < 0.9
    assert learn.stability(Y, "kmeans", 5, samples=10) == d             # deterministic


def test_null_silhouette():
    """No structure in the cloud with shuffled columns: the silhouette far below the real partition's."""
    X, _ = _three_clusters()
    X.columns = [f"mix/G/n/{c}" for c in X.columns]
    Z = X / X.std(ddof=0)
    s = learn.silhouette(Z, learn.cluster(Z, "kmeans", 3))
    b = learn.null_silhouette(X, "mix", "kmeans", 3, samples=4)
    assert 0 < b < 0.5 < s
    assert learn.null_silhouette(X.iloc[::-1], "mix", "kmeans", 3, samples=4) == b    # the row order


# ------------------------------------------------------------------ profile


def test_profile_distinctive():
    """A cluster's most distinctive features: |mean z| from largest to smallest, with its sign."""
    ids = pd.Index([f"S{i:02d}" for i in range(1, 9)], name="store_id")
    X = pd.DataFrame({
        "a": [10, 10, 10, 10, 0, 0, 0, 0],      # cluster 0 high: z +1
        "b": [0, 0, 1, 1, 0, 0, 1, 1],          # does not tell apart: z 0
        "c": [0, 0, 0, 1, 5, 5, 5, 4],          # cluster 1 high
        "s": [3] * 8,                           # constant: drops
    }, index=ids, dtype=float)
    e = pd.Series([0, 0, 0, 0, 1, 1, 1, 1], index=ids)
    y = learn.profile(X, e, n=2)
    assert list(y) == [0, 1]
    assert [name for name, _ in y[0]] == ["a", "c"] and [name for name, _ in y[1]] == ["a", "c"]
    assert y[0][0][1] == pytest.approx(1.0) and y[1][0][1] == pytest.approx(-1.0)
    z_c = (np.array([0, 0, 0, 1]) - X["c"].mean()).mean() / X["c"].std(ddof=0)
    assert y[0][1][1] == pytest.approx(z_c) and y[0][1][1] < 0
    assert all(name != "s" for v in y.values() for name, _ in v)
    # independent of the scale: the same profile on the standardised (weighted) table
    Z = (X - X.mean()) / X.std(ddof=0).replace(0, 1) / 3.0
    yz = learn.profile(Z, e, n=2)
    assert list(yz) == list(y)
    for c in y:
        for (a1, z1), (a2, z2) in zip(y[c], yz[c]):
            assert a1 == a2 and z1 == pytest.approx(z2)
    assert len(learn.profile(X, e)[0]) == 3


def test_profile_tie_by_the_turkish_column_order():
    """At equal |z| the features rank in the Turkish order of their names (alt_kategori < kalip), not as
    English text (fit < subcategory)."""
    ids = pd.Index([f"S{i:02d}" for i in range(1, 5)], name="store_id")
    X = pd.DataFrame({"mix/Collection/fit/slim": [1.0, 1.0, 0.0, 0.0],
                      "mix/Collection/subcategory/Bag": [1.0, 1.0, 0.0, 0.0]}, index=ids)
    e = pd.Series([0, 0, 1, 1], index=ids)
    assert [c for c, _ in learn.profile(X, e, n=2)[0]] == ["mix/Collection/subcategory/Bag", "mix/Collection/fit/slim"]


# ------------------------------------------------------------------ recommendation


def test_recommendation_rule():
    """Silhouette first; those tied in silhouette (≤ 0.01) are separated by the partition stability; those tied
    in stability (≤ 0.02) by the smaller k, then the family and method order."""
    a = pd.DataFrame([("S1", "kmeans", 5, 0.300, 0.85, "a"), ("S1", "ward", 5, 0.300, 0.90, "b"),
                      ("S2", "kmeans", 3, 0.280, 0.99, "c"), ("S2", "ward", 5, 0.270, 0.97, "d")],
                     columns=["family", "method", "k", "silhouette", "stability", "identity"])
    i, tied, partition = learn.recommendation_rule(a)
    assert i == 1 and list(tied) == [True, True, False, False]       # S2 stable but behind in silhouette
    assert list(partition) == list(a["stability"])                     # four different partitions
    a.loc[2, "silhouette"] = 0.295                                     # now tied in silhouette
    i, tied, _ = learn.recommendation_rule(a)
    assert i == 2 and list(tied) == [True, True, True, False]
    a.loc[2, "stability"] = 0.91                                       # 0.01 from S1 ward: the smaller k
    assert learn.recommendation_rule(a)[0] == 2
    a.loc[2, "k"] = 5                                                  # k tied too: the family order
    assert learn.recommendation_rule(a)[0] == 1
    a.loc[0, "stability"] = 0.90                                       # the family tied too: the method order
    assert learn.recommendation_rule(a)[0] == 0
    assert (learn.SILHOUETTE_TIE, learn.STABILITY_TIE) == (0.01, 0.02)


def test_recommendation_rule_same_partition_tied():
    """Two methods giving the same partition are tied in stability (the mean): the method order decides."""
    a = pd.DataFrame([("S1", "kmeans", 5, 0.3076, 0.851, "x"), ("S1", "ward", 5, 0.3076, 0.877, "x"),
                      ("S2", "kmeans", 3, 0.2784, 0.992, "y")],
                     columns=["family", "method", "k", "silhouette", "stability", "identity"])
    i, tied, partition = learn.recommendation_rule(a)
    assert i == 0 and list(tied) == [True, True, False]
    assert partition[0] == partition[1] == pytest.approx(0.864) and partition[2] == pytest.approx(0.992)
    a.loc[0, "stability"] = 0.70                                       # the mean changes, still tied
    assert learn.recommendation_rule(a)[0] == 0
    a.loc[1, "identity"] = "z"                                         # now a different partition: ward
    assert learn.recommendation_rule(a)[0] == 1


# fits the 8 clustered stores: in the fixture S08 (resort) stays alone, the smallest cluster 1
_SMALL = dict(k_range=range(2, 4), smallest=1, samples=5)


def _scope(tables):
    return source.scope(tables["store"], tables["store_event"], tables["sales"], DECISION)


def test_recommendation_fixture(tables):
    k = _scope(tables)
    o = learn.recommend(tables, k, tables["product"], DECISION, **_SMALL)
    assert o.family in ("S1", "S2") and o.method in ("kmeans", "ward") and o.k in (2, 3)
    assert sorted(o.label.index) == sorted(k.loc[k["clusterable"], "store_id"])   # no new store
    assert "S09" not in o.label.index
    assert o.identity == learn.partition_identity(o.label)
    t = o.table
    assert set(t["family"]) == {"S1", "S2"} and set(t["method"]) == {"kmeans", "ward"}
    assert len(t) == 2 * 2 * 2
    rec = t[t["recommended"]]
    assert len(rec) == 1 and (rec.iloc[0]["family"], rec.iloc[0]["method"], rec.iloc[0]["k"]) == (o.family, o.method, o.k)
    # candidates: the k `choose_k` chose for each (family, method); stability only for the candidates
    assert t.groupby(["family", "method"])["chosen"].sum().eq(1).all()
    assert t["stability"].notna().equals(t["chosen"]) and not (t["tied"] & ~t["chosen"]).any()
    assert t["partition_stability"].notna().equals(t["chosen"])
    assert bool(rec.iloc[0]["chosen"]) and bool(rec.iloc[0]["tied"])
    candidate = t[t["chosen"]]
    assert rec.iloc[0]["silhouette"] >= candidate["silhouette"].max() - learn.SILHOUETTE_TIE


def test_choosing_k_without_referee(tables, hidden):
    """Whether the hidden segment sits in the scope and the tables or is shuffled, the recommendation is the
    same; the interface has no referee input."""
    k = _scope(tables)
    true = k.merge(hidden, on="store_id", how="left")
    rng = np.random.default_rng(0)
    corrupt_seg = hidden.assign(segment=rng.permutation(hidden["segment"].to_numpy()))
    assert not corrupt_seg["segment"].equals(hidden["segment"])
    corrupt = k.merge(corrupt_seg, on="store_id", how="left")
    a = learn.recommend({**tables, "hidden_store": hidden}, true, tables["product"], DECISION, **_SMALL)
    b = learn.recommend({**tables, "hidden_store": corrupt_seg}, corrupt, tables["product"], DECISION, **_SMALL)
    c = learn.recommend(tables, k, tables["product"], DECISION, **_SMALL)
    for o in (b, c):
        assert (o.family, o.method, o.k, o.identity) == (a.family, a.method, a.k, a.identity)
        assert o.label.equals(a.label)
        pd.testing.assert_frame_equal(o.table, a.table)
    for f in (learn.recommend, learn.choose_k, learn.cluster, learn.stability):
        assert not {"segment", "referee", "hidden"} & set(inspect.signature(f).parameters)


_IN_PROCESS = """
import hashlib, sys
sys.path.insert(0, sys.argv[1])
from conftest import DECISION, toy_tables
from store_clustering import learn, source
t = toy_tables()
k = source.scope(t["store"], t["store_event"], t["sales"], DECISION)
o = learn.recommend(t, k, t["product"], DECISION, k_range=range(2, 4), smallest=1, samples=5)
print(o.family, o.method, o.k, o.identity,
      hashlib.sha256(o.table.to_csv(float_format="%.12g").encode()).hexdigest())
"""


def test_recommendation_deterministic_across_processes():
    """In two separate Python processes (a different string hash seed) the recommendation and the candidate
    table are the same."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    out = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([sys.executable, "-c", _IN_PROCESS, str(Path(__file__).parent)],
                           capture_output=True, text=True, encoding="utf-8", env=env, check=True)
        out.append(r.stdout.strip())
    assert out[0] == out[1] and len(out[0].split()) == 5


def test_recommendation_ready_features(tables):
    """If ready feature tables are given they are not rebuilt; the same result."""
    from store_clustering import features as ft
    k = _scope(tables)
    ids = k.loc[k["clusterable"], "store_id"]
    X = {a: ft.feature_table(tables, ids, tables["product"], DECISION, a) for a in ("S1", "S2")}
    a = learn.recommend(tables, k, tables["product"], DECISION, **_SMALL)
    b = learn.recommend(None, k, None, DECISION, features=X, **_SMALL)
    assert a.identity == b.identity
    pd.testing.assert_frame_equal(a.table, b.table)


# ------------------------------------------------------------------ real data


@pytest.mark.data
def test_recommendation_ss25():
    """The SS25 decision day, 67 clustered stores: the candidate table and the recommendation on record
    (printed with -s)."""
    from store_clustering import features as ft
    con = source.connect()
    try:
        t = source.published_tables(con, ("store", "store_event", "product"))
        sales = con.execute(
            "select distinct date::date::timestamp as date, store_id::varchar as store_id, "
            "1 as units from sales where units > 0 and date < ?", [constants.DECISION_DAY]).df()
        k = source.scope(t["store"], t["store_event"], sales, constants.DECISION_DAY)
        X_raw = {a: ft.feature_table(con, k.loc[k["clusterable"], "store_id"], t["product"],
                                     constants.DECISION_DAY, a) for a in learn.RECOMMENDED_FAMILIES}
        o = learn.recommend(con, k, t["product"], constants.DECISION_DAY)
        o2 = learn.recommend(None, k, None, constants.DECISION_DAY, features=X_raw)
        X = X_raw[o.family]
    finally:
        con.close()
    assert len(o.label) == 67 and o.label.value_counts().min() >= constants.SMALLEST_CLUSTER
    assert o.k in constants.K_RANGE and len(o.table) == 2 * 2 * len(constants.K_RANGE)
    assert o.identity == learn.partition_identity(o.label) == o2.identity
    y = learn.profile(X, o.label)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 100):
        print("\n" + o.table.drop(columns=["identity"]).to_string(index=False))
    for _, r in o.table[o.table["chosen"]].iterrows():
        print(f"null silhouette {r['family']} {r['method']} k={r['k']}: "
              f"{learn.null_silhouette(X_raw[r['family']], r['family'], r['method'], r['k']):.3f}")
    print(f"recommendation: {o.family} {o.method} k={o.k} sizes {sorted(o.label.value_counts(), reverse=True)} "
          f"identity {o.identity[:12]}")
    for c, items in y.items():
        print(c, [(a, round(z, 2)) for a, z in items])
