"""`store_clustering.new_store`: assignment by the statics and the leave-one-out measurement.

The 12-store fixture of `conftest`: 8 clustered stores (Marmara S01, S02, S05; Central Anatolia S03, S04,
S06; Aegean S07, S08) and the new S09 (Kocaeli, Marmara). The clusters are given by hand in the test (by
region) or built from points separated by region (`_Z`).
"""

import inspect
from functools import partial

import numpy as np
import pandas as pd
import pytest
from conftest import DECISION

from store_clustering import learn, new_store, source


def _scope(tables):
    return source.scope(tables["store"], tables["store_event"], tables["sales"], DECISION)


_CENTRE = {"Marmara": (0.0, 0.0), "Central Anatolia": (6.0, 0.0), "Aegean": (0.0, 6.0)}


def _Z(cl, seed=0):
    """Three separate point clouds by region (instead of sales features)."""
    rng = np.random.default_rng(seed)
    X = np.array([_CENTRE[b] for b in cl["region"]]) + rng.normal(0, 0.2, (len(cl), 2))
    return pd.DataFrame(X, index=pd.Index(cl["store_id"].to_numpy(), name="store_id"), columns=["a", "b"])


def _region_label(cl):
    rank = {"Marmara": 0, "Central Anatolia": 1, "Aegean": 2}
    return pd.Series([rank[b] for b in cl["region"]], index=pd.Index(cl["store_id"], name="store_id"))


def test_static_table(tables):
    k = _scope(tables)
    S = new_store.static_table(k)
    assert list(S.columns) == list(new_store.STATICS) and list(S.index) == list(k["store_id"])
    assert S.loc["S01", "climate"] == "temperate" and S.loc["S03", "climate"] == "continental"
    assert S.loc["S08", "climate"] == "warm_coast" and bool(S.loc["S01", "metro"])
    assert S.loc["S02", "log_area"] == pytest.approx(np.log(350))
    with pytest.raises(KeyError):
        new_store.static_table(k.assign(city="Atlantis"))


@pytest.mark.parametrize("method", new_store.METHODS)
def test_assignment_from_statics(tables, method):
    """The assignment from the statics alone: sales and other columns do not change the result; when a static
    changes the assignment changes; the interface has no sales input."""
    k = _scope(tables)
    cl, new = k[k["clusterable"]], k[k["new"]]
    e = _region_label(cl)
    a = new_store.assign(new, cl, e, method=method, neighbours=3)
    assert a.to_dict() == {"S09": 0}                                   # Kocaeli → the Marmara cluster
    noise = new.assign(history_weeks=500, name="X", istanbul=True, net_revenue=1e12)
    cl_noise = cl.assign(history_weeks=0, name="Y", net_revenue=np.arange(len(cl)))
    assert new_store.assign(noise, cl_noise, e, method=method, neighbours=3).equals(a)
    aegean = new.assign(city="Bodrum", region="Aegean", latitude=37.0, area_sqm=540)
    assert new_store.assign(aegean, cl, e, method=method, neighbours=3).to_dict() == {"S09": 2}
    two = pd.concat([new, aegean.assign(store_id="S99")])               # the rows independent of one another
    assert new_store.assign(two, cl, e, method=method, neighbours=3).to_dict() == {"S09": 0, "S99": 2}
    assert set(inspect.signature(new_store.assign).parameters) == {
        "static_new", "static_clustered", "label", "method", "neighbours"}


def test_assignment_errors(tables):
    k = _scope(tables)
    cl, new = k[k["clusterable"]], k[k["new"]]
    e = _region_label(cl)
    with pytest.raises(ValueError):
        new_store.assign(cl.iloc[:1], cl, e)                          # already clustered
    with pytest.raises(ValueError):
        new_store.assign(new, cl, e.iloc[1:])                         # a label missing
    with pytest.raises(ValueError):
        new_store.assign(new, cl, e, method="random")


def test_encoding_from_the_clustered():
    """The statistics from the clustered stores; an unseen category is encoded 0; the blocks equal variance."""
    ref = pd.DataFrame({"region": ["A", "A", "B", "B"], "metro": [True, False, True, False],
                        "climate": ["x", "x", "x", "y"], "type": ["Mall"] * 4,
                        "log_area": [1.0, 2.0, 3.0, 4.0], "latitude": [36.0, 38.0, 40.0, 42.0]})
    new = ref.iloc[:1].assign(region="C", log_area=10.0)
    A, B = new_store._encode(ref, new)
    assert A.shape[1] == 2 + 2 + 2 + 1 + 1                             # type constant: drops
    block = [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 7), slice(7, 8)]
    assert [A[:, b].var(axis=0).sum() for b in block] == pytest.approx([1.0] * 5)
    assert B[0, :2] == pytest.approx([-0.5 / np.sqrt(0.5)] * 2)          # C: 0 in both columns, centred
    assert B[0, 6] == pytest.approx((10.0 - 2.5) / np.std([1.0, 2.0, 3.0, 4.0]))


def test_encoding_categories_in_the_turkish_order():
    """The one-hot columns stand in the order of the categories' Turkish names: regions (Ege < Marmara < İç
    Anadolu), climate classes (karasal < sicak_sahil < ılıman), types (AVM < Cadde), so the distances sum
    over them as in the Turkish edition."""
    assert new_store._categories(pd.Series(["Marmara", "Central Anatolia", "Aegean"]), "region") == [
        "Aegean", "Marmara", "Central Anatolia"]
    assert new_store._categories(pd.Series(["temperate", "warm_coast", "continental"]), "climate") == [
        "continental", "warm_coast", "temperate"]
    assert new_store._categories(pd.Series(["High Street", "Mall"]), "type") == ["Mall", "High Street"]
    assert new_store._categories(pd.Series([True, False]), "metro") == ["False", "True"]


def test_knn_majority_and_tie():
    ref = pd.DataFrame({"store_id": ["A", "B", "C", "D"], "city": ["Konya"] * 4, "region": ["Central Anatolia"] * 4,
                        "type": ["Mall"] * 4, "area_sqm": [100, 110, 1000, 1100], "latitude": [37.0] * 4,
                        "metro": [False] * 4})
    e = pd.Series({"A": 0, "B": 1, "C": 1, "D": 1})
    new = ref.iloc[:1].assign(store_id="N", area_sqm=101)
    assert new_store.assign(new, ref, e, method="knn", neighbours=1).iloc[0] == 0
    assert new_store.assign(new, ref, e, method="knn", neighbours=2).iloc[0] == 0   # 1-1 tie: the nearest
    assert new_store.assign(new, ref, e, method="knn", neighbours=3).iloc[0] == 1
    assert new_store.assign(new, ref, e, method="centroid").iloc[0] == 0


def test_knn_tie_by_canonical_store_order():
    """Neighbours at an equal distance rank by the canonical store id (`ONL` after every `S…`, as `ONL` after
    `M…` in Turkish): with one neighbour, of two identical stores `S01` is the neighbour, not `ONL`."""
    ref = pd.DataFrame({"store_id": ["ONL", "S01"], "city": ["Konya"] * 2, "region": ["Central Anatolia"] * 2,
                        "type": ["Mall", "Mall"], "area_sqm": [100, 100], "latitude": [37.0, 38.0],
                        "metro": [False] * 2})
    e = pd.Series({"ONL": 0, "S01": 1})
    new = ref.iloc[:1].assign(store_id="N", latitude=37.5)            # the same distance to both
    assert new_store.assign(new, ref, e, method="knn", neighbours=1).iloc[0] == 1


def test_leave_one_out_does_not_see_itself(tables):
    """Each store's assignment is made with the clusters built without its row: the clustering function is
    called with the store left out; when the store's own feature row changes its true cluster changes, the
    (other) members of the cluster it is assigned to do not."""
    k = _scope(tables)
    cl = k[k["clusterable"]]
    Z = _Z(cl)
    calls = []

    def fn(X):
        calls.append(sorted(X.index))
        return learn.cluster(X, "ward", 3)

    b = new_store.leave_one_out(cl, Z, fn)
    ids = sorted(cl["store_id"])
    assert list(b["store_id"]) == ids and list(b.columns) == [
        "store_id", "true_cluster", "assigned", "metro", "same_partition"]
    assert calls[0] == ids and len(calls) == 1 + len(ids)
    assert [sorted(set(ids) - set(c)) for c in calls[1:]] == [[m] for m in ids]
    assert b["same_partition"].all()
    assert b["assigned"].isin(b["true_cluster"]).all()                 # in the full partition's label space
    assert b.set_index("store_id")["metro"].to_dict() == cl.set_index("store_id")["metro"].to_dict()

    def other_members(t, m):
        full = t.set_index("store_id")["true_cluster"]
        a = t.set_index("store_id").at[m, "assigned"]
        return sorted(i for i in full.index if full[i] == a and i != m)

    Z2 = Z.copy()
    Z2.loc["S01"] = _CENTRE["Aegean"]                                  # S01 sells like the Aegean
    b2 = new_store.leave_one_out(cl, Z2, partial(learn.cluster, method="ward", k=3))
    full2 = b2.set_index("store_id")["true_cluster"]
    assert sorted(i for i in full2.index if full2[i] == full2["S01"]) == ["S01", "S07", "S08"]
    assert other_members(b2, "S01") == other_members(b, "S01") == ["S02", "S05"]


def test_to_full_label_hungarian_one_to_one():
    """Leave-one-out → full label one to one, the matching maximising the shared members: a majority rule
    would turn 1 into P too (a 2-2 tie); the left-out store's single-store cluster (R) can be matched too."""
    full = pd.Series({"a": "P", "b": "P", "c": "P", "d": "P", "e": "P", "f": "Q", "f2": "Q", "g": "Q",
                      "h": "R"})
    e = pd.Series({"a": 0, "b": 0, "c": 0, "d": 1, "e": 1, "f": 1, "f2": 1, "g": 2})
    assert new_store._to_full_label(e, full) == {0: "P", 1: "Q", 2: "R"}
    # more leave-one-out clusters than the full partition: an unmatched cluster takes its majority
    e4 = pd.Series({"a": 0, "b": 0, "c": 0, "d": 1, "e": 1, "f": 3, "f2": 1, "g": 2})
    h = new_store._to_full_label(e4, full.drop("h").replace("R", "Q"))
    assert sorted(h) == [0, 1, 2, 3] and len(set(h.values())) == 2


def test_leave_one_out_input_check(tables):
    k = _scope(tables)
    cl = k[k["clusterable"]]
    with pytest.raises(ValueError):
        new_store.leave_one_out(cl.iloc[1:], _Z(cl), partial(learn.cluster, method="ward", k=3))
