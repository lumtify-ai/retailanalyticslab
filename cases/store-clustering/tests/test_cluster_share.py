"""`store_clustering.cluster_share`: Initial Allocation's lookalike index at cluster level.

A toy learning table (the columns of Initial Allocation's `learning.learning_table` + `store_id`): two
clusters (`a`: S1, S2; `b`: S3, S4), four past SS options (two subcategories × two price segments) and one AW
option (outside the season filter). S5 is in cluster `a` but has no history at all (a new store); S6 is in no
cluster. The numbers are small so they can be followed by hand.
"""

import numpy as np
import pandas as pd
import pytest

from store_clustering import cluster_share

LABEL = pd.Series({"S1": "a", "S2": "a", "S3": "b", "S4": "b", "S5": "a"}, name="cluster")

# (option, season, category, subcategory, price, fit) → demand per store
_OPTIONS = {
    "P1": ("SS23", "Tops", "T-shirt", "entry", "regular", {"S1": 10, "S2": 30, "S3": 20, "S4": 20}),
    "P2": ("SS23", "Tops", "T-shirt", "mid", "regular", {"S1": 12, "S2": 28, "S3": 30, "S4": 10}),
    "P3": ("SS24", "Bottoms", "Shorts", "entry", "slim", {"S1": 5, "S2": 5, "S3": 25, "S4": 25}),
    "P4": ("SS24", "Bottoms", "Shorts", "mid", "slim", {"S1": 8, "S2": 4, "S3": 30, "S4": 18}),
    "A1": ("AW23", "Tops", "T-shirt", "entry", "regular", {"S1": 99, "S2": 1, "S3": 1, "S4": 1}),
}


def _table(options=_OPTIONS) -> pd.DataFrame:
    rows = []
    for o, (season, cat, sub, price, fit, demand) in options.items():
        for m, t in demand.items():
            rows.append({"option": o, "store": int(m[1:]), "store_id": m, "sales": int(t), "in_stock_days": 30,
                         "demand": float(t), "season_code": season, "category": cat, "subcategory": sub,
                         "price_segment": price, "fit": fit, "initial_buy": 1000})
    return pd.DataFrame(rows)


def _new(**extra) -> pd.DataFrame:
    """SS25's new options: Y1 T-shirt entry regular (matches P1 at every level), Y2 matches nothing."""
    return pd.DataFrame([{"option_id": "Y1", "category": "Tops", "subcategory": "T-shirt", "price_segment": "entry",
                          "fit": "regular"},
                         {"option_id": "Y2", "category": "Accessories", "subcategory": "Hat",
                          "price_segment": "upper", "fit": "standard"}]).assign(**extra)


def _relative(t: pd.DataFrame) -> pd.DataFrame:
    """An independent computation in the test: option × store relative rate (demand ÷ the option's mean over
    observed stores)."""
    p = t.pivot(index="option", columns="store_id", values="demand")
    return p.div(p.mean(axis=1), axis=0)


def test_hierarchy_in_the_lookalike_form():
    """The same as Initial Allocation's `lookalike.HIERARCHY` (an Initial Allocation test checks the equality)."""
    assert cluster_share.HIERARCHY == (("subcategory", "price_segment", "fit"), ("subcategory", "price_segment"),
                                       ("subcategory",), ("category",), ())
    assert cluster_share.COLUMNS == ("subcategory", "price_segment", "fit", "category")


def test_cluster_index_mean_in_the_cluster():
    """The cluster's relative rate in a past option = the mean of the member stores' relative rates; share = the
    cluster's relative rate at the option's level × the store's scale (its past relative rate's ratio to the
    cluster mean)."""
    t = _table()
    e = cluster_share.learn(t, LABEL, min_count=1)
    g = _relative(t[t["season_code"].str.startswith("SS")])
    expected = pd.DataFrame({"a": g[["S1", "S2"]].mean(axis=1), "b": g[["S3", "S4"]].mean(axis=1)})
    G = pd.DataFrame(e.relative, index=list(e.option), columns=list(e.clusters))
    pd.testing.assert_frame_equal(G.loc[expected.index, ["a", "b"]], expected, check_names=False)
    assert "A1" not in set(e.option)                                  # the season filter (SS)

    sc = cluster_share.scale(t, LABEL)
    r = g.mean(axis=0)                                                 # the store's overall relative rate
    assert sc["S1"] == pytest.approx(r["S1"] / r[["S1", "S2"]].mean())
    assert sc["S3"] == pytest.approx(r["S3"] / r[["S3", "S4"]].mean())

    # Y1: at the finest level (sub × price × fit) only P1 matches (min_count = 1)
    p = e.shares(_new(), {"Y1": ["S1", "S3"]}, sc)
    assert p[("Y1", "S1")] == pytest.approx(expected.at["P1", "a"] * sc["S1"])
    assert p[("Y1", "S3")] == pytest.approx(expected.at["P1", "b"] * sc["S3"])
    assert e.levels(_new()) == {"Y1": 0, "Y2": 4}
    # min_count = 2: 1 match at the finest level, 1 at sub × price, 2 at the subcategory (P1, P2)
    e2 = cluster_share.learn(t, LABEL, min_count=2)
    assert e2.levels(_new())["Y1"] == 2
    p2 = e2.shares(_new(), {"Y1": ["S2"]}, sc)
    assert p2[("Y1", "S2")] == pytest.approx(expected.loc[["P1", "P2"], "a"].mean() * sc["S2"])
    # Y2 matches nothing: the last level (the whole past SS Collection)
    p3 = e.shares(_new(), {"Y2": ["S4"]}, sc)
    assert p3[("Y2", "S4")] == pytest.approx(expected["b"].mean() * sc["S4"])


def test_hierarchy_can_be_cut():
    """The hierarchy may be given with its finest level skipped (the calibration's grid); the last level is
    always the general one."""
    t = _table()
    e = cluster_share.learn(t, LABEL, min_count=1, hierarchy=cluster_share.HIERARCHY[2:])
    assert e.hierarchy == cluster_share.HIERARCHY[2:]
    assert e.levels(_new()) == {"Y1": 0, "Y2": 2}                 # the index of its own hierarchy
    with pytest.raises(ValueError, match="general"):
        cluster_share.learn(t, LABEL, min_count=1, hierarchy=cluster_share.HIERARCHY[:2])
    with pytest.raises(ValueError, match="min_count"):
        cluster_share.learn(t, LABEL, min_count=0)


def test_cluster_share_every_candidate():
    """Every candidate is in the dictionary with a share > 0: the new store without history (S5) takes its
    cluster from the static assignment, its scale is its cluster's median scale. A candidate without a cluster
    or without a scale is an error (OracleArm gives 0 to a candidate not in the dictionary; an error instead
    of a silent 0)."""
    t = _table()
    e = cluster_share.learn(t, LABEL, min_count=1)
    sc = cluster_share.scale(t, LABEL)
    assert set(sc) == set(LABEL.index)
    assert sc["S5"] == pytest.approx(float(np.median([sc["S1"], sc["S2"]])))
    candidates = {"Y1": ["S1", "S2", "S3", "S4", "S5"], "Y2": ["S3", "S5"]}
    p = e.shares(_new(), candidates, sc)
    assert set(p) == {(o, m) for o, ms in candidates.items() for m in ms}
    assert all(v > 0 and np.isfinite(v) for v in p.values())
    assert p[("Y1", "S5")] == pytest.approx(p[("Y1", "S1")] / sc["S1"] * sc["S5"])
    with pytest.raises(ValueError, match="no cluster"):
        e.shares(_new(), {"Y1": ["S6"]}, {**sc, "S6": 1.0})
    with pytest.raises(ValueError, match="no scale"):
        e.shares(_new(), {"Y1": ["S1"]}, {k: v for k, v in sc.items() if k != "S1"})
    with pytest.raises(ValueError, match="attribute"):
        e.shares(_new().drop(columns=["fit"]), {"Y1": ["S1"]}, sc)
    with pytest.raises(KeyError):
        e.shares(_new(), {"NONE": ["S1"]}, sc)


def test_median_scaled():
    """The stores whose scale comes from their cluster's median: one without any observation (S5) and one
    observed only outside the season filter (S8: only AW; the case of the 19-week S041 in Initial
    Allocation). Both take their cluster's median scale; an observed store is not in the list."""
    opt = dict(_OPTIONS)
    opt["A1"] = (*opt["A1"][:5], {**opt["A1"][5], "S8": 40})
    t = _table(opt)
    lb = pd.concat([LABEL, pd.Series({"S8": "b"})])
    assert cluster_share.median_scaled(t, lb) == ["S5", "S8"]
    sc = cluster_share.scale(t, lb)
    assert sc["S8"] == pytest.approx(float(np.median([sc["S3"], sc["S4"]])))
    assert cluster_share.median_scaled(t, lb, season_kind=None) == ["S5"]       # without the filter S8 is observed


def test_no_observation_in_cluster_general_level_then_one():
    """If the cluster has no observation at the chosen level the next (more general) level's value; if none
    at any level 1. Cluster `c`'s only member is S4; S4 is observed only in Shorts."""
    opt = {o: v for o, v in _OPTIONS.items()}
    opt["P1"] = (*opt["P1"][:5], {m: x for m, x in opt["P1"][5].items() if m != "S4"})
    opt["P2"] = (*opt["P2"][:5], {m: x for m, x in opt["P2"][5].items() if m != "S4"})
    t = _table(opt)
    lb = pd.Series({"S1": "a", "S2": "a", "S3": "b", "S4": "c", "S7": "d"})
    e = cluster_share.learn(t, lb, min_count=1)
    sc = cluster_share.scale(t, lb)
    assert sc["S7"] == 1.0                                         # no observed store in its cluster
    p = e.shares(_new(), {"Y1": ["S4", "S7"]}, sc)
    g = _relative(t[t["season_code"].str.startswith("SS")])
    assert p[("Y1", "S4")] == pytest.approx(g["S4"].mean() * sc["S4"])   # no observation in T-shirt → general
    assert p[("Y1", "S7")] == pytest.approx(1.0)


def test_cluster_share_does_not_see_after_decision():
    """The share comes only from the learning table (the seasons closed on the decision day): if the decided
    option's own row shows in the table (post-decision information) `shares` does not use it silently, it
    raises. Corrupting the row outside the season filter (AW) changes neither the share nor the identity."""
    t = _table()
    e = cluster_share.learn(t, LABEL, min_count=1)
    sc = cluster_share.scale(t, LABEL)
    p = e.shares(_new(), {"Y1": ["S1", "S3"]}, sc)

    corrupt = t.copy()
    corrupt.loc[corrupt["option"] == "A1", "demand"] *= 1000              # AW: does not enter the SS decision
    ec = cluster_share.learn(corrupt, LABEL, min_count=1)
    assert ec.shares(_new(), {"Y1": ["S1", "S3"]}, cluster_share.scale(corrupt, LABEL)) == p
    assert ec.identity == e.identity

    leak = pd.concat([t, _table({"Y1": ("SS25", "Tops", "T-shirt", "entry", "regular", {"S1": 1, "S3": 50})})],
                     ignore_index=True)
    el = cluster_share.learn(leak, LABEL, min_count=1)
    with pytest.raises(ValueError, match="decided"):
        el.shares(_new(), {"Y1": ["S1", "S3"]}, sc)


def test_identity_from_content():
    """The identity from the content: the same if the row order changes; different if the demand, the threshold,
    the hierarchy or the label changes. `freeze()` keeps the digest; the order of the label names (the Series
    order) does not change the identity."""
    t = _table()
    e = cluster_share.learn(t, LABEL, min_count=1)
    shuffled = t.sample(frac=1.0, random_state=3).reset_index(drop=True)
    assert cluster_share.learn(shuffled, LABEL.sample(frac=1.0, random_state=1), min_count=1).identity == e.identity
    f = e.freeze()
    assert f.identity == e.identity and f.freeze() is f
    other = t.copy()
    other.loc[0, "demand"] += 1.0
    assert cluster_share.learn(other, LABEL, min_count=1).identity != e.identity
    assert cluster_share.learn(t, LABEL, min_count=2).identity != e.identity
    assert cluster_share.learn(t, LABEL, min_count=1, hierarchy=cluster_share.HIERARCHY[1:]).identity != e.identity
    assert cluster_share.learn(t, LABEL.replace({"a": "x"}), min_count=1).identity != e.identity
    with pytest.raises(ValueError, match="several"):
        cluster_share.learn(pd.concat([t, t.iloc[:1]]), LABEL, min_count=1)


def test_options_and_stores_in_canonical_order():
    """The past options stand in canonical option-id order (the colour code's Turkish order: BLK = SYH after
    BUR = BRD, though BLK < BUR as text) and the stores in canonical id order; the cluster's index sums over
    the options in that order."""
    rows = {"MDL0001-BLK": ("SS23", "Tops", "T-shirt", "entry", "regular", {"S1": 10, "S3": 20}),
            "MDL0001-BUR": ("SS23", "Tops", "T-shirt", "entry", "regular", {"S1": 30, "S3": 20})}
    e = cluster_share.learn(_table(rows), pd.Series({"S1": "a", "S3": "b"}), min_count=1)
    assert list(e.option) == ["MDL0001-BUR", "MDL0001-BLK"]
