"""Story choice (`story`): the ladder of spec §6, relaxing, forcing, the hidden verification, errors.

A toy world: 13 stores (12 clustered + 1 new). There are two sales profiles, `young` and `family` (the
subcategory, price segment and fit shares in the Collection mix); the ML cluster is the profile (young → 0,
family → 1). The hidden segment is only in the `hidden_build` fixture and only in the verification tests. The
real-data test (`data`) checks the CLI's real output.
"""

import json

import numpy as np
import pandas as pd
import pytest

from store_clustering import story as st

ATTRIBUTE = {   # attribute -> (values, young shares, family shares)
    "subcategory": (("T-shirt", "Trousers", "Dress"), (0.55, 0.15, 0.30), (0.25, 0.50, 0.25)),
    "price_segment": (("entry", "mid", "upper"), (0.20, 0.40, 0.40), (0.50, 0.40, 0.10)),
    "fit": (("slim", "regular"), (0.70, 0.30), (0.30, 0.70)),
}

# store_id: (city, region, istanbul, metro, profile, volume grade, clusterable)
WORLD = {
    "I1": ("Istanbul", "Marmara", True, True, "young", "C", True),
    "I2": ("Istanbul", "Marmara", True, True, "family", "C", True),
    "I3": ("Istanbul", "Marmara", True, True, "family", "B", True),
    "I4": ("Istanbul", "Marmara", True, True, "young", "B", True),
    "K1": ("Kocaeli", "Marmara", False, False, "family", "C", True),
    "A1": ("Konya", "Central Anatolia", False, False, "family", "C", True),
    "A2": ("Konya", "Central Anatolia", False, False, "family", "C", True),
    "A3": ("Kayseri", "Central Anatolia", False, False, "family", "B", True),
    "A4": ("Eskisehir", "Central Anatolia", False, False, "young", "C", True),
    "E1": ("Izmir", "Aegean", False, True, "young", "A", True),
    "E2": ("Denizli", "Aegean", False, False, "family", "C", True),
    "E3": ("Denizli", "Aegean", False, False, "family", "C", True),
    "N1": ("Bursa", "Marmara", False, False, "family", "C", False),     # a new store: not clustered
}


def scope_build(world=WORLD) -> pd.DataFrame:
    return pd.DataFrame([{"store_id": m, "city": v[0], "region": v[1], "istanbul": v[2],
                          "metro": v[3], "clusterable": v[6]} for m, v in world.items()])


def features_build(world=WORLD, seed=7) -> pd.DataFrame:
    """Store × `mix/Collection/<attribute>/<value>` shares; in each attribute the shares sum to one."""
    rng = np.random.default_rng(seed)
    rows = {}
    for m, v in world.items():
        r = {}
        for attribute, (values, young, family) in ATTRIBUTE.items():
            base = np.array(young if v[4] == "young" else family)
            share = np.clip(base + rng.normal(0, 0.03, len(base)), 0.01, None)
            share = share / share.sum()
            r.update({f"mix/Collection/{attribute}/{d}": p for d, p in zip(values, share)})
        rows[m] = r
    X = pd.DataFrame.from_dict(rows, orient="index")
    X.index.name = "store_id"
    return X


def labels_build(world=WORLD, k2=None, k3=None):
    k2 = pd.Series({m: v[5] for m, v in world.items()}, name="k2") if k2 is None else k2
    k3 = (pd.Series({m: f"{v[1]}×{v[5]}" for m, v in world.items()}, name="k3")
          if k3 is None else k3)
    ml = pd.Series({m: 0 if v[4] == "young" else 1 for m, v in world.items()}, name="cluster")
    return {"k2": k2, "k3": k3}, ml


def build(world=WORLD):
    k = scope_build(world)
    rules, ml = labels_build(world)
    X = features_build(world)
    return X.loc[k.loc[k["clusterable"], "store_id"]], k, rules, ml


def distances(X):
    Z = st.features.standardise(X, "S1")
    A = Z.to_numpy()
    D = np.sqrt(((A[:, None, :] - A[None, :, :]) ** 2).sum(-1))
    return pd.DataFrame(D, index=Z.index, columns=Z.index)


def quartiles(X):
    D = distances(X).to_numpy()
    v = D[np.triu_indices(len(D), 1)]
    return np.quantile(v, 0.25), np.quantile(v, 0.75)


# ------------------------------------------------------------------ rung 1: the strict ladder


def test_strict_ladder_properties():
    X, k, rules, ml = build()
    h = st.choose(X, k, rules, ml)
    a, b = h.pair1
    c, d = h.pair2
    kk = k.set_index("store_id")
    D = distances(X)
    q25, q75 = quartiles(X)
    assert h.relaxed == []
    # pair 1: the same region and the same volume grade, two metro stores, one Istanbul; the distance in the
    # upper quartile; different ML clusters
    assert kk.at[a, "region"] == kk.at[b, "region"] and rules["k2"][a] == rules["k2"][b]
    assert kk.at[a, "metro"] and kk.at[b, "metro"] and (kk.at[a, "istanbul"] or kk.at[b, "istanbul"])
    assert D.at[a, b] >= q75 - 1e-12 and ml[a] != ml[b]
    # pair 2: different regions, one Istanbul one not; the distance in the lower quartile; the same ML cluster
    assert kk.at[c, "region"] != kk.at[d, "region"] and kk.at[c, "istanbul"] and not kk.at[d, "istanbul"]
    assert D.at[c, d] <= q25 + 1e-12 and ml[c] == ml[d]
    assert h.distance == pytest.approx((D.at[a, b], D.at[c, d]))
    assert h.thresholds == pytest.approx({"upper": q75, "lower": q25})
    assert h.verification is None and h.rejected == 0


def test_new_store_not_chosen():
    X, k, rules, ml = build()
    h = st.choose(X, k, rules, ml)
    assert "N1" not in {*h.pair1, *h.pair2}
    rules2 = {a: s.drop("N1") for a, s in rules.items()}
    assert st.choose(X, k, rules2, ml.drop("N1")).pair1 == h.pair1        # the new store's label not needed


def test_shared_istanbul_store_preferred():
    """The lesson: if pair 1's Istanbul store is in pair 2 too a single store witnesses both lessons."""
    X, k, rules, ml = build()
    h = st.choose(X, k, rules, ml)
    assert h.pair2[0] in h.pair1 and h.pair1[0] == h.pair2[0]


def test_items_two_or_three_concrete_items():
    X, k, rules, ml = build()
    h = st.choose(X, k, rules, ml)
    assert 2 <= len(h.items) == len(h.items2) <= 3
    (a, b), (c, d) = h.pair1, h.pair2
    attributes = [name.split("/")[2] for name, _, _ in h.items]
    assert len(set(attributes)) == len(attributes)                       # at most one item per attribute
    sd = X.std(axis=0, ddof=0)
    for (name, va, vb), (name2, vc, vd) in zip(h.items, h.items2):
        assert name == name2 and name in X.columns
        assert (va, vb) == pytest.approx((X.at[a, name], X.at[b, name]))
        assert (vc, vd) == pytest.approx((X.at[c, name], X.at[d, name]))
        assert abs(va - vb) >= st.ITEM_DIFF_MIN                           # concrete: a visible difference in share
        assert abs(va - vb) / sd[name] > abs(vc - vd) / sd[name]          # separates in pair 1, not in pair 2


def test_deterministic_and_independent_of_row_order():
    X, k, rules, ml = build()
    h = st.choose(X, k, rules, ml)
    assert st.choose(X, k, rules, ml) == h
    h2 = st.choose(X.sample(frac=1, random_state=3), k.sample(frac=1, random_state=4), rules, ml)
    assert h2 == h


# ------------------------------------------------------------------ relaxing


def test_cell_relaxing_recorded():
    """In Istanbul no pair selling differently in the same volume grade; the K3 group merged → the cell relaxes."""
    d = dict(WORLD)
    d["I1"] = d["I1"][:5] + ("B",) + d["I1"][6:]       # young B
    d["I4"] = d["I4"][:5] + ("B",) + d["I4"][6:]
    d["I2"] = d["I2"][:5] + ("C",) + d["I2"][6:]       # family C
    d["I3"] = d["I3"][:5] + ("C",) + d["I3"][6:]
    k = scope_build(d)
    k3 = pd.Series({m: (f"{v[1]}×BC" if v[1] == "Marmara" and v[5] in "BC" else f"{v[1]}×{v[5]}")
                    for m, v in d.items()}, name="k3")
    rules, ml = labels_build(d, k3=k3)
    X = features_build(d)
    X = X.loc[k.loc[k["clusterable"], "store_id"]]
    h = st.choose(X, k, rules, ml)
    assert len(h.relaxed) == 1 and "K3" in h.relaxed[0]
    a, b = h.pair1
    kk = k.set_index("store_id")
    assert rules["k2"][a] != rules["k2"][b] and rules["k3"][a] == rules["k3"][b]
    assert kk.at[a, "region"] == kk.at[b, "region"] and ml[a] != ml[b]


def test_metro_condition_relaxes():
    """No pair selling differently in Istanbul (all family): pair 1 is built with Kocaeli, the metro condition
    goes."""
    d = {m: v for m, v in WORLD.items()}
    for m in ("I1", "I4"):
        d[m] = d[m][:4] + ("family",) + d[m][5:]
    d["K1"] = d["K1"][:4] + ("young",) + d["K1"][5:]
    k = scope_build(d)
    rules, ml = labels_build(d)
    X = features_build(d)
    X = X.loc[k.loc[k["clusterable"], "store_id"]]
    h = st.choose(X, k, rules, ml)
    assert any("metro" in g for g in h.relaxed)
    kk = k.set_index("store_id")
    assert "K1" in h.pair1 and kk.loc[list(h.pair1), "istanbul"].any()


def test_anatolia_condition_keeps_metro_ankara_izmir_out():
    """Pair 2's non-Istanbul store is not metro in the strict ladder; when it relaxes Izmir enters."""
    X, k, rules, ml = build()
    w = st._World(X, k, rules, ml)
    strict = st.LADDER[0]
    loose = next(g for g in st.LADDER if not g.anatolia)
    none = frozenset()
    a = st._pair2_candidates(w, strict, 1e9, none)
    b = st._pair2_candidates(w, loose, 1e9, none)
    assert a and all(not w.metro[m] or w.istanbul[m] for c in a for m in c)
    assert any("E1" in c for c in b) and not any("E1" in c for c in a)


def test_ladder_cumulative():
    k = st.LADDER[0]
    assert (k.cell, k.metro, k.istanbul1, k.istanbul2, k.anatolia, k.upper, k.lower, k.relaxed) == \
        ("region_grade", True, True, True, True, 0.75, 0.25, ())
    assert len(st.LADDER) == len(st.STEPS) + 1
    for before, after in zip(st.LADDER, st.LADDER[1:]):
        assert after.relaxed[:len(before.relaxed)] == before.relaxed
        assert len(after.relaxed) == len(before.relaxed) + 1
        assert after.upper <= before.upper and after.lower >= before.lower


def _first_rung(condition):
    return next(i for i, k in enumerate(st.LADDER) if condition(k))


def test_istanbul_flags_relax_in_separate_order():
    """Pair 1's "preferably Istanbul" condition relaxes early, pair 2's Istanbul–Anatolia condition (the cast)
    last."""
    i1 = _first_rung(lambda k: not k.istanbul1)
    i2 = _first_rung(lambda k: not k.istanbul2)
    first_quantile = _first_rung(lambda k: k.upper < st.UPPER)
    first_anatolia = _first_rung(lambda k: not k.anatolia)
    last_quantile = _first_rung(lambda k: k.upper <= 0.5)
    assert i1 < first_quantile < last_quantile < i2 == len(st.LADDER) - 1
    assert i1 < first_anatolia < i2
    assert st.LADDER[i1 - 1].istanbul2 and st.LADDER[-2].istanbul2 and st.LADDER[i2 - 1].istanbul2
    for k in st.LADDER[:i2]:
        assert k.istanbul2                                                    # lasts to the last rung
    assert st.LADDER[-1].relaxed[-1].startswith("pair 2: the Istanbul–Anatolia")


def test_candidates_grow_with_the_rungs():
    """At each relaxed rung the pair 1 and pair 2 candidate sets include the previous ones; the quantile rungs
    enlarge them."""
    X, k, rules, ml = build()
    w = st._World(X, k, rules, ml)
    none = frozenset()
    before1 = before2 = None
    counts = []
    for rung in st.LADDER:
        upper, lower = w.thresholds(rung)
        c1 = set(st._pair1_candidates(w, rung, upper, none))
        c2 = set(st._pair2_candidates(w, rung, lower, none))
        if before1 is not None:
            assert before1 <= c1 and before2 <= c2
        before1, before2 = c1, c2
        counts.append((len(c1), len(c2)))
    first = _first_rung(lambda kd: kd.upper < st.UPPER)
    n50 = _first_rung(lambda kd: kd.upper <= 0.5)
    assert sum(counts[n50]) > sum(counts[first - 1])                          # the quantile rungs add candidates


def _change(d, m, i, v):
    d[m] = d[m][:i] + (v,) + d[m][i + 1:]


def scene(d, ml_special=None):
    """`choose` for the world `d` (the ML clusters the profile; overridden per store with `ml_special`)."""
    k = scope_build(d)
    rules, ml = labels_build(d)
    for m, v in (ml_special or {}).items():
        ml[m] = v
    X = features_build(d)
    return st.choose(X.loc[k.loc[k["clusterable"], "store_id"]], k, rules, ml), k.set_index("store_id")


def test_istanbul1_rung_behaviour():
    """No pair selling differently in Istanbul (all family); the pair selling differently is in Central Anatolia:
    only when pair 1's Istanbul condition goes (rung 3) is the scene built, and pair 1 has no Istanbul store."""
    d = dict(WORLD)
    for m in ("I1", "I4"):
        _change(d, m, 4, "family")
    h, kk = scene(d)
    assert len(h.relaxed) == 3 and h.relaxed[-1] == st.STEPS[2][2]
    assert not kk.loc[list(h.pair1), "istanbul"].any()
    assert kk.at[h.pair2[0], "istanbul"] != kk.at[h.pair2[1], "istanbul"]    # pair 2 stays Istanbul–Anatolia


def test_anatolia_rung_behaviour():
    """For pair 2 only the Izmir (metro) store is in the same ML cluster as an Istanbul store: only when the
    Anatolia condition relaxes (rung 6) is the scene built."""
    d = dict(WORLD)
    _change(d, "E1", 4, "family")
    ml = {m: 5 for m, v in d.items() if not v[3]}                            # every non-metro store in its own cluster
    h, kk = scene(d, ml)
    assert len(h.relaxed) == 6 and h.relaxed[-1] == st.STEPS[5][2]
    assert "E1" in h.pair2 and kk.at["E1", "metro"] and not kk.at["E1", "istanbul"]
    assert kk.at[h.pair2[0], "istanbul"] != kk.at[h.pair2[1], "istanbul"]


def test_istanbul2_relaxes_last():
    """No Istanbul store is in the same ML cluster as another store: pair 2 is built from two non-Istanbul
    stores only at the last rung (8th), no rung before does it."""
    d = dict(WORLD)
    ml = {m: 5 for m, v in d.items() if not v[2]}
    ml.update({"I1": 7, "I2": 8, "I3": 8, "I4": 7})
    h, kk = scene(d, ml)
    assert len(h.relaxed) == len(st.STEPS) == 8
    assert h.relaxed[-1] == st.STEPS[-1][2]
    assert not kk.loc[list(h.pair2), "istanbul"].any()
    assert kk.at[h.pair2[0], "region"] != kk.at[h.pair2[1], "region"]


def test_error_if_not_found():
    X, k, rules, ml = build()
    with pytest.raises(ValueError, match="story"):
        st.choose(X, k, rules, pd.Series(0, index=ml.index))                 # everyone in one ML cluster


def test_missing_label_error():
    X, k, rules, ml = build()
    with pytest.raises(ValueError, match="ML"):
        st.choose(X, k, rules, ml.drop("A1"))
    with pytest.raises(KeyError):
        st.choose(X, k, {"k2": rules["k2"]}, ml)                             # no k3


# ------------------------------------------------------------------ forcing


def test_force_valid_pair():
    X, k, rules, ml = build()
    h = st.choose(X, k, rules, ml, force=(("I1", "I3"), ("I2", "A1")))
    assert h.pair1 == ("I1", "I3") and h.pair2 == ("I2", "A1")
    assert "forced" in h.relaxed[0]
    assert 2 <= len(h.items) <= 3 and h.items[0][1] != h.items[0][2]
    assert h.alternative is None


@pytest.mark.parametrize("force", [
    (("I1", "ZZ"), ("I2", "A1")),            # an unknown store
    (("I1", "N1"), ("I2", "A1")),            # a new store is not clustered
    (("I1", "I1"), ("I2", "A1")),            # the same store
])
def test_force_invalid_error(force):
    X, k, rules, ml = build()
    with pytest.raises(ValueError):
        st.choose(X, k, rules, ml, force=force)


def test_force_unmet_measure_recorded():
    """If a forced pair does not meet the measures it is not an error but a record: which measure does not hold."""
    X, k, rules, ml = build()
    weak = st.choose(X, k, rules, ml, force=(("I1", "I4"), ("A1", "A2")))   # pair 1 the same ML; pair 2 the same region
    assert weak.relaxed[0].startswith("forced")
    assert any(g.startswith("pair 1") and "ML" in g for g in weak.relaxed)
    assert any(g.startswith("pair 2") and "region" in g for g in weak.relaxed)
    fit = st.choose(X, k, rules, ml, force=(("I1", "I2"), ("I2", "A1")))
    assert not any("ML" in g or "region" in g for g in fit.relaxed)


# ------------------------------------------------------------------ hidden verification


def hidden_build(d=WORLD):
    return pd.Series({m: ("metro_young" if v[4] == "young" else "anatolian_family") for m, v in d.items()},
                     name="segment")


def test_hidden_verifies():
    X, k, rules, ml = build()
    h0 = st.choose(X, k, rules, ml)
    h = st.choose(X, k, rules, ml, hidden=hidden_build())
    assert (h.pair1, h.pair2) == (h0.pair1, h0.pair2) and h.rejected == 0
    assert h.verification == {"pair1_differ": True, "pair2_same": True,
                              "segments": {m: hidden_build()[m] for m in (*h.pair1, *h.pair2)}}


def test_hidden_rejects_the_first_candidate():
    """If the hidden segment is the same in pair 1's first candidate (the referee does not approve) the next
    candidate is chosen; the rejected are counted."""
    X, k, rules, ml = build()
    h0 = st.choose(X, k, rules, ml)
    g = hidden_build()
    g[h0.pair1[1]] = g[h0.pair1[0]]                                       # the first candidate's pair in the same segment
    h = st.choose(X, k, rules, ml, hidden=g)
    assert h.rejected >= 1
    assert (h.pair1, h.pair2) != (h0.pair1, h0.pair2)
    assert g[h.pair1[0]] != g[h.pair1[1]] and g[h.pair2[0]] == g[h.pair2[1]]
    assert h.verification["pair1_differ"] and h.verification["pair2_same"]


def test_hidden_error_if_no_scene_verified():
    X, k, rules, ml = build()
    g = pd.Series("anatolian_family", index=ml.index)                      # the segments always the same
    with pytest.raises(ValueError, match="referee"):
        st.choose(X, k, rules, ml, hidden=g)


# ------------------------------------------------------------------ alternative scene


def test_alternative_with_other_stores():
    """In the default world Istanbul's second pair and the stores in Central Anatolia give a second scene."""
    X, k, rules, ml = build()
    h = st.choose(X, k, rules, ml)
    al = h.alternative
    assert al is not None
    assert not {*h.pair1, *h.pair2} & {*al.pair1, *al.pair2}
    assert al.alternative is None and 2 <= len(al.items) <= 3
    assert len(al.relaxed) >= len(h.relaxed)
    assert al.pair1 != h.pair1 and al.pair2 != h.pair2


def test_no_alternative_none():
    """A five-store world: the first scene uses three stores; the remaining two (the same ML) cannot build a
    pair 1."""
    d = {m: WORLD[m] for m in ("I1", "I2", "A1", "A2", "A3")}
    h, _ = scene(d)
    assert len({*h.pair1, *h.pair2}) == 3
    assert h.alternative is None


def test_json_form():
    X, k, rules, ml = build()
    h = st.choose(X, k, rules, ml)
    s = h.as_dict()
    assert s["pair1"] == list(h.pair1) and s["relaxed"] == h.relaxed
    assert s["items"][0]["feature"] == h.items[0][0]
    assert all(e["reading"].startswith("the share of ") and " units in the " in e["reading"]
               for e in s["items"] + s["items2"])
    assert [e["reading"] for e in s["items"]] == [e["reading"] for e in s["items2"]]
    json.dumps(s, ensure_ascii=False)


# ------------------------------------------------------------------ real data


@pytest.mark.data
def test_real_data_scene():
    """The SS25 decision day: the strict ladder finds a scene and the referee verifies it (what the CLI does;
    printed with `-s`)."""
    from store_clustering import story_run
    g = story_run.inputs()
    h, without, hidden = story_run.run(g)
    k = g["scope"].set_index("store_id")
    assert h.relaxed == [] and h.rejected == 0
    assert h.verification["pair1_differ"] and h.verification["pair2_same"]
    assert (without.pair1, without.pair2) == (h.pair1, h.pair2)
    a, b = h.pair1
    c, d = h.pair2
    assert k.at[a, "istanbul"] and k.at[b, "istanbul"] and a == c
    assert not k.at[d, "metro"] and k.at[a, "region"] != k.at[d, "region"]
    assert 2 <= len(h.items) <= 3
    print(json.dumps(story_run.record(g, h, without, hidden), ensure_ascii=False, indent=1))


def test_reading_text():
    assert st.reading("mix/Collection/subcategory/Sweatshirt") == \
        "the share of Collection units in the Sweatshirt subcategory"
    assert st.reading("mix/Collection/fit/regular") == "the share of Collection units in the regular fit"
    assert st.reading("mix/Basic+NOS/price_segment/entry") == \
        "the share of Basic and NOS units in the entry price segment"
    assert st.reading("season/03") == "season/03"                                # an unknown column as it is


def test_items_tie_by_the_turkish_column_order():
    """Features with an equal score rank in the Turkish order of their names (alt_kategori before kalip), not as
    English text (fit before subcategory)."""
    names = ["mix/Collection/fit/slim", "mix/Collection/subcategory/Bag"]
    assert sorted(names, key=lambda s: (-1.0, st.ordering.feature_key(s))) == list(reversed(names))
