"""`store_clustering.metrics` and `store_clustering.referee`: ARI/AMI, crosstab, purity, stability (between
years and bootstrap), new-store accuracy; reading the hidden segment.

The stability tests use the 12-store fixture of `conftest` (8 clustered stores; the sales start on
2024-02-05, the periods two non-overlapping 26-week windows). The `data` test needs the published English
v4 data and the v4 world (the referee); it prints its results with `-s`.
"""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import DECISION, toy_connect
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from store_clustering import constants, features, learn, metrics, ordering, referee, source

PERIOD = {"a": (pd.Timestamp("2024-08-05"), 26), "b": (DECISION, 26)}


def _scope(tables):
    return source.scope(tables["store"], tables["store_event"], tables["sales"], DECISION)


def _series(values, prefix="S"):
    return pd.Series(list(values), index=pd.Index([f"{prefix}{i:02d}" for i in range(len(values))],
                                                  name="store_id"))


# ------------------------------------------------------------------ with the referee


def test_ari_known():
    """The same as sklearn; the row order and the label names do not change the result; a missing store an
    error."""
    rng = np.random.default_rng(3)
    e = _series(rng.integers(0, 4, 40))
    g = _series(rng.choice(["a", "b", "c"], 40))
    ari, ami = metrics.ari_ami(e, g)
    assert ari == pytest.approx(adjusted_rand_score(g.to_numpy(), e.to_numpy()), abs=1e-15)
    assert ami == pytest.approx(adjusted_mutual_info_score(g.to_numpy(), e.to_numpy()), abs=1e-15)
    shuffled = e.sample(frac=1.0, random_state=1)
    assert metrics.ari_ami(shuffled, g) == pytest.approx((ari, ami), abs=1e-15)
    renamed = e.map({0: "z", 1: "y", 2: "x", 3: "w"})
    assert metrics.ari_ami(renamed, g) == pytest.approx((ari, ami), abs=1e-15)
    assert metrics.ari_ami(g, g) == (1.0, 1.0)
    with pytest.raises(KeyError):
        metrics.ari_ami(e, g.iloc[1:])


def test_ami_sees_the_labels_in_the_turkish_order():
    """The AMI sums over the contingency table in the order of the labels: the English hidden segments go to
    sklearn as codes in the order of their Turkish names, so the result is bit for bit the AMI of the Turkish
    labels (here the same labels under their Turkish names)."""
    rng = np.random.default_rng(5)
    tr = {"anatolian_family": "anadolu_aile", "metro_young": "metropol_genc", "metro_premium": "metropol_premium",
          "warm_coast": "sicak_sahil", "cold_climate": "soguk_iklim"}
    g = _series(rng.choice(list(tr), 60))
    e = _series(rng.integers(0, 5, 60))
    turkish = adjusted_mutual_info_score(g.map(tr).to_numpy(), e.to_numpy())
    assert metrics.ari_ami(e, g)[1] == turkish                       # exact, no tolerance


@pytest.mark.parametrize("segment", ["outlet", "online"])
def test_out_of_scope_segment_not_measured(segment):
    """An outlet / online segment among the measured stores is an error; its standing in the true table (not
    measured) is not."""
    e = _series([0, 0, 1, 1])
    g = _series(["a", "a", "b", segment])
    for f in (metrics.ari_ami, metrics.crosstab, metrics.purity, metrics.total_purity):
        with pytest.raises(ValueError, match="outlet/online"):
            f(e, g)
    full = pd.concat([_series(["a", "a", "b", "b"]), pd.Series({"O01": segment})])
    assert metrics.ari_ami(e, full) == (1.0, 1.0)


def test_crosstab_purity():
    e = _series([0, 0, 0, 1, 1, 1, 1])
    g = _series(["a", "a", "b", "b", "b", "c", "c"])
    t = metrics.crosstab(e, g)
    assert t.loc[0].to_dict() == {"a": 2, "b": 1, "c": 0} and t.loc[1].to_dict() == {"a": 0, "b": 2, "c": 2}
    s = metrics.purity(e, g)
    assert s.loc["a"].to_dict() == {"n": 2, "cluster": 0, "share": 1.0, "share_in_cluster": pytest.approx(2 / 3)}
    assert s.loc["b", "cluster"] == 1 and s.loc["b", "share"] == pytest.approx(2 / 3)
    assert s.loc["c", "share_in_cluster"] == pytest.approx(0.5)
    assert metrics.total_purity(e, g) == pytest.approx(4 / 7)


def test_crosstab_in_the_turkish_label_order():
    """The crosstab's rows (regions) and columns (segments) stand in the order of their Turkish names, and the
    purity's tie (equal counts in two regions) goes to the first of them in that order: Marmara before
    Central Anatolia (Marmara < İç Anadolu in Turkish), whatever the English text order."""
    e = _series(["Central Anatolia", "Central Anatolia", "Marmara", "Marmara", "Aegean"])
    g = _series(["metro_young", "anatolian_family", "metro_young", "anatolian_family", "warm_coast"])
    t = metrics.crosstab(e, g)
    assert list(t.index) == ["Aegean", "Marmara", "Central Anatolia"]               # Ege, Marmara, İç Anadolu
    assert list(t.columns) == ["anatolian_family", "metro_young", "warm_coast"]     # anadolu_aile, metropol_genc, sicak_sahil
    p = metrics.purity(e, g)
    assert list(p.index) == list(t.columns)
    assert p.loc["metro_young", "cluster"] == "Marmara" and p.loc["anatolian_family", "cluster"] == "Marmara"


# ------------------------------------------------------------------ stability


def _region_cluster(scope):
    """A fixed partition by region; at each call the label names change (a permutation)."""
    region = scope.set_index("store_id")["region"]
    rank = {b: i for i, b in enumerate(sorted(region.unique()))}
    counter = {"n": 0}

    def fn(Z):
        counter["n"] += 1
        code = [rank[region[str(m).split("#")[0]]] for m in Z.index]
        return pd.Series([f"k{(c + counter['n']) % len(rank)}" for c in code], index=Z.index)
    return fn, counter


def test_stability_permutation(tables):
    """The same partition with other label names at each call: ARI between years 1.0, change 0 in the
    bootstrap."""
    k = _scope(tables)
    fn, counter = _region_cluster(k)
    r = metrics.stability(fn, tables, k, tables["product"], PERIOD, family="S1", min_weeks=10, samples=10)
    ids = ordering.sort_values(k.loc[k["clusterable"], "store_id"], "store_id")
    assert r["ari"] == {("a", "b"): 1.0}
    assert r["bootstrap_ari"] == 1.0 and r["change_mean"] == 0.0
    assert (r["change"] == 0).all() and list(r["change"].index) == ids
    assert r["seen"].sum() > 0 and (r["seen"] <= 10).all()
    assert counter["n"] == 2 + 1 + 10                                    # two periods, full, 10 draws
    assert r["excluded"] == [] and (r["selling_weeks"] == 26).all().all()
    assert r["period"].loc["a", "start"] == pd.Timestamp("2024-02-05")
    assert r["period"].loc["a", "end"] == r["period"].loc["b", "start"] == pd.Timestamp("2024-08-05")
    assert r["period"].loc["b", "end"] == pd.Timestamp("2025-02-03")
    for d in "ab":
        assert sorted(r["labels"][d].index) == ids


def test_stability_deterministic_and_excluded(tables):
    """The same seed the same result; a store with history below the threshold does not enter the comparison
    between years."""
    k = _scope(tables)
    fn = partial(learn.cluster, method="kmeans", k=2)
    a = metrics.stability(fn, tables, k, tables["product"], PERIOD, family="S1", min_weeks=10, samples=5)
    b = metrics.stability(fn, tables, k, tables["product"], PERIOD, family="S1", min_weeks=10, samples=5)
    assert a["ari"] == b["ari"] and a["change"].equals(b["change"])
    t = {**tables, "sales": tables["sales"][~((tables["sales"]["store_id"] == "S02")
                                              & (tables["sales"]["date"] < pd.Timestamp("2024-06-03")))]}
    c = metrics.stability(fn, t, k, tables["product"], PERIOD, family="S1", min_weeks=10, samples=2)
    assert c["excluded"] == ["S02"] and c["selling_weeks"].loc["S02", "a"] == 9
    assert "S02" not in c["labels"]["a"].index and "S02" in c["change"].index


def test_stability_look_ahead_refused(tables):
    """A period's window cannot end after the decision day's window (on the calibration day the default
    periods would read the future); the error comes before any reading and clustering."""
    k = _scope(tables)
    fn, counter = _region_cluster(k)
    with pytest.raises(ValueError, match="b"):
        metrics.stability(fn, tables, k, tables["product"], PERIOD, family="S1",
                          decision_day=pd.Timestamp("2024-08-09"), min_weeks=10, samples=2)
    with pytest.raises(ValueError, match="2024"):
        metrics.stability(fn, None, k, None, family="S1", decision_day=constants.CALIBRATION_DECISION_DAY)
    assert counter["n"] == 0
    r = metrics.stability(fn, tables, k, tables["product"], {"a": PERIOD["a"]}, family="S1",
                          decision_day=pd.Timestamp("2024-08-09"), min_weeks=10, samples=2)
    assert list(r["labels"]) == ["a"]                                # may end exactly at the bound


def test_selling_weeks_same_with_connection(tables):
    ids = ["S01", "S08", "S09", "NONE"]
    start, end = features.window(DECISION, 26)
    a = metrics._selling_weeks(tables, ids, start, end)
    con = toy_connect(tables)
    try:
        b = metrics._selling_weeks(con, ids, start, end)
    finally:
        con.close()
    assert a.equals(b) and a.to_dict() == {"S01": 26, "S08": 26, "S09": 10, "NONE": 0}


def test_matched_changed():
    assert metrics._matched_changed(np.array([5, 5, 7, 7, 7, 7]), np.array([0, 0, 0, 1, 1, 1])).tolist() \
        == [False, False, True, False, False, False]
    # an extra cluster in the draw: the stores of the unmatched cluster changed
    assert metrics._matched_changed(np.array([0, 0, 1, 1, 2, 2]), np.array([0, 0, 0, 0, 1, 1])).tolist() \
        == [False, False, True, True, False, False]


# ------------------------------------------------------------------ new-store accuracy


def test_leave_one_out_accuracy():
    t = pd.DataFrame({"store_id": ["A", "B", "C", "D", "E"], "true_cluster": [0, 0, 0, 1, 1],
                      "assigned": [0, 1, 0, 1, 0], "metro": [True, True, False, False, False],
                      "same_partition": True})
    g = pd.Series({"A": "x", "B": "x", "C": "y", "D": "y", "E": "y", "Z": "q"})
    m, o = metrics.leave_one_out_accuracy(t, g)
    assert m["hidden"].tolist() == ["x", "x", "y", "y", "y"]
    # A: the others of cluster 0 B(x), C(y) → a tie: a miss (alphabetically first x, A's own segment, is not
    # written as a hit)
    assert m["assigned_segment"].tolist() == [None, "y", "x", "y", "x"]
    assert m["cluster_segment"].tolist() == [None, None, "x", "y", "y"]
    assert m["correct_cluster"].tolist() == [True, False, True, True, False]
    assert m["correct_segment"].tolist() == [False, False, False, True, False]
    assert m["cluster_correct_segment"].tolist() == [False, False, False, True, True]
    assert m["baseline_cluster"].tolist() == [False] * 5                    # A, B, C: a 2-2 tie
    assert m["baseline_segment"].tolist() == [False] * 5
    assert o.loc["all", "n"] == 5 and o.loc["all", "correct_cluster"] == pytest.approx(0.6)
    assert o.loc["metro", "n"] == 2 and o.loc["metro", "correct_segment"] == 0.0
    assert o.loc["non_metro", "cluster_correct_segment"] == pytest.approx(2 / 3)


def test_majority_tie_miss():
    assert metrics.majority(pd.Series(["b", "a", "b"])) == "b"
    assert metrics.majority(pd.Series(["b", "a"])) is None
    assert metrics.majority(pd.Series([], dtype=object)) is None


# ------------------------------------------------------------------ referee


def test_hidden_segment_from_table_and_world(hidden):
    """From an English table as it is; from a world, the generator's Turkish hidden table relabelled through
    the glossary (store ids codes.tsv, segments library.tsv sc_segment), sorted in canonical store order (`ONL` last, as
    in the Turkish edition)."""
    a = referee.hidden_segment(hidden)
    assert a.name == "segment" and a.index.name == "store_id"
    assert list(a.index) == ordering.sort_values(hidden["store_id"], "store_id") and a["S08"] == "resort"
    native = pd.DataFrame({"magaza_id": ["ONL", "M002", "M001", "M003"],
                           "segment": ["online", "anadolu_aile", "metropol_genc", "sicak_sahil"],
                           "iklim": ["ilıman", "karasal", "ilıman", "sicak_sahil"]})
    w = SimpleNamespace(gizli_magaza=native)
    b = referee.hidden_segment(w)
    assert list(b.index) == ["S001", "S002", "S003", "ONL"]
    assert b.to_dict() == {"S001": "metro_young", "S002": "anatolian_family", "S003": "warm_coast", "ONL": "online"}
    assert referee.hidden_segment(SimpleNamespace(native=w)).equals(b)        # a case's English world
    h = referee.hidden_store_table(w)
    assert list(h.columns) == ["store_id", "segment", "climate"] and list(h["store_id"]) == ["ONL", "S002", "S001", "S003"]
    assert list(h["climate"]) == ["temperate", "continental", "temperate", "warm_coast"]
    with pytest.raises(KeyError):                                     # a value the glossary does not know
        referee.hidden_segment(SimpleNamespace(gizli_magaza=native.assign(segment="unknown_segment")))
    with pytest.raises(ValueError):
        referee.hidden_segment(pd.concat([hidden, hidden.iloc[:1]]))
    with pytest.raises(KeyError):
        referee.hidden_segment(hidden[["store_id"]])


# ------------------------------------------------------------------ real data


@pytest.mark.data
def test_metrics_ss25():
    """SS25: the recommended ML clustering and the rule groups against the referee; stability; leave-one-out
    and the 2 real new stores (printed with -s)."""
    from store_clustering import new_store, rules
    con = source.connect()
    try:
        t = source.published_tables(con, ("store", "store_event", "product"))
        sales = con.execute(
            "select date, store_id::varchar as store_id, units, revenue from sales where date < ?",
            [constants.DECISION_DAY]).df()
        k = source.scope(t["store"], t["store_event"], sales, constants.DECISION_DAY)
        cl = k[k["clusterable"]]
        X = {a: features.feature_table(con, cl["store_id"], t["product"], constants.DECISION_DAY, a)
             for a in learn.RECOMMENDED_FAMILIES}
        o = learn.recommend(None, k, None, constants.DECISION_DAY, features=X)
        fn = partial(learn.cluster, method=o.method, k=o.k)
        r = metrics.stability(fn, con, k, t["product"], family=o.family, feature_table=X[o.family])
    finally:
        con.close()
    g = referee.hidden_segment()
    assert set(k["store_id"]) <= set(g.index)
    print(f"\nrecommendation {o.family} {o.method} k={o.k}")
    k2 = rules.volume_grade(sales, k, constants.DECISION_DAY)
    groups = {"ML": o.label, "K1": rules.region(k), "K2": k2, "K3": rules.region_grade(k, k2),
              "K4": rules.location(k)}
    for name, e in groups.items():
        e = e.loc[cl["store_id"]]
        ari, ami = metrics.ari_ami(e, g)
        print(f"{name}: ARI {ari:.3f} AMI {ami:.3f} purity {metrics.total_purity(e, g):.3f}")
    print(metrics.crosstab(o.label, g).to_string())
    print(metrics.purity(o.label, g).to_string())
    print(r["period"].to_string())
    print(f"ARI between years {r['ari']}, excluded {r['excluded']}")
    print(f"bootstrap ARI {r['bootstrap_ari']:.3f}, mean change {r['change_mean']:.3f}")
    print(r["change"][r["change"] > 0].sort_values(ascending=False).round(2).to_string())
    assert len(r["change"]) == 67 and 0 <= r["change_mean"] <= 1

    Z = features.standardise(X[o.family], o.family)
    for method in new_store.METHODS:
        b = new_store.leave_one_out(cl, Z, fn, method=method)
        m, summary = metrics.leave_one_out_accuracy(b, g)
        print(f"leave-one-out {method}: same partition {int(b['same_partition'].sum())}/{len(b)}")
        print(summary.round(3).to_string())
        assert len(b) == 67 and summary.loc["all", "n"] == 67
    new = new_store.assign(k[k["new"]], cl, o.label)
    print("real new stores:", new.to_dict(), {m: g[m] for m in new.index})
    assert sorted(new.index) == ["S027", "S041"]
