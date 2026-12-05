"""A small, self-consistent fake `result.json` content for the report's and the demo's tests.

8 clustered stores (S01–S08) and 1 new store (S09). The labels by hand; the crosstabs, ARIs and partition
identities computed with the package's own functions (so the conservation checks hold). The numbers are not
real data. The Turkish `tests/sahte_sonuc.py` in English: the same numbers, the glossary's names.
"""

import copy

import pandas as pd

from store_clustering import game, learn, metrics, ordering

CLUSTERED = [f"S0{i}" for i in range(1, 9)]
NEW = "S09"
ALL = CLUSTERED + [NEW]

_STORE = {   # name, city, region, type, m², metro, istanbul
    "S01": ("Istanbul 1", "Istanbul", "Marmara", "Mall", 700, True, True),
    "S02": ("Istanbul 2", "Istanbul", "Marmara", "High Street", 350, True, True),
    "S03": ("Ankara 1", "Ankara", "Central Anatolia", "Mall", 650, True, False),
    "S04": ("Bursa 1", "Bursa", "Marmara", "Mall", 600, False, False),
    "S05": ("Konya 1", "Konya", "Central Anatolia", "High Street", 320, False, False),
    "S06": ("Antalya 1", "Antalya", "Mediterranean", "Mall", 540, False, False),
    "S07": ("Erzurum 1", "Erzurum", "Eastern Anatolia", "High Street", 300, False, False),
    "S08": ("Eskisehir 1", "Eskisehir", "Central Anatolia", "High Street", 280, False, False),
    "S09": ("Kocaeli 1", "Kocaeli", "Marmara", "Mall", 900, False, False),
}
HIDDEN = {"S01": "metro_young", "S02": "anatolian_family", "S03": "metro_young", "S04": "anatolian_family",
          "S05": "anatolian_family", "S06": "warm_coast", "S07": "cold_climate", "S08": "anatolian_family",
          "S09": "anatolian_family"}
K1 = {m: _STORE[m][2] for m in ALL}
K2 = {"S01": "A", "S02": "C", "S03": "A", "S04": "B", "S05": "C", "S06": "B", "S07": "C", "S08": "C", "S09": "C"}
K3 = {m: f"{K1[m]}×{'ABC' if K1[m] != 'Marmara' else ('AB' if K2[m] != 'C' else 'C')}" for m in ALL}
K4 = {"S01": "metro", "S02": "metro", "S03": "metro", "S04": "temperate", "S05": "continental",
      "S06": "warm_coast", "S07": "cold", "S08": "continental", "S09": "temperate"}
ML = {"S01": 1, "S02": 0, "S03": 1, "S04": 0, "S05": 0, "S06": 2, "S07": 2, "S08": 0}
REVENUE = {"S01": 9e7, "S02": 2e7, "S03": 8e7, "S04": 5e7, "S05": 1.5e7, "S06": 4e7, "S07": 1e7, "S08": 1.2e7,
           "S09": 0.0}
FEATURE = "mix/Collection/fit/regular"


def _s(d: dict, ids=CLUSTERED) -> pd.Series:
    return pd.Series({m: d[m] for m in ids})


def _crosstab(e: pd.Series, g: pd.Series) -> dict:
    t = metrics.crosstab(e, g)
    return {"rows": [game._j(x) for x in t.index], "columns": [str(c) for c in t.columns],
            "values": t.to_numpy().tolist()}


def _grouping(label: dict) -> dict:
    e, g = _s(label), _s(HIDDEN)
    ari, ami = metrics.ari_ami(e, g)
    met = [m for m in CLUSTERED if _STORE[m][5]]
    non = [m for m in CLUSTERED if not _STORE[m][5]]
    split = {}
    for name, ids in (("metro", met), ("non_metro", non)):
        a2, m2 = metrics.ari_ami(_s(label, ids), _s(HIDDEN, ids))
        split[name] = {"n": len(ids), "ari": a2, "ami": m2, "groups": len({label[m] for m in ids}),
                       "segments": len({HIDDEN[m] for m in ids})}
    pu = metrics.purity(e, g)
    return {"ari": ari, "ami": ami, "total_purity": metrics.total_purity(e, g), "groups": int(e.nunique()),
            "crosstab": _crosstab(e, g), "split": split,
            "purity": {s: {"n": int(pu.at[s, "n"]), "cluster": game._j(pu.at[s, "cluster"]),
                           "share": float(pu.at[s, "share"]), "share_in_cluster": float(pu.at[s, "share_in_cluster"])}
                       for s in pu.index}}


def _candidate(family, method, k, label, *, chosen=False, recommended=False, stability=None, ari=0.1, silhouette=0.2):
    size = sorted(pd.Series(label).value_counts().tolist(), reverse=True)
    return {"family": family, "method": method, "k": k, "silhouette": silhouette, "w": 10.0 / k, "smallest": min(size),
            "sizes": size, "eligible": min(size) >= 2, "chosen": chosen, "stability": stability,
            "partition_stability": stability, "tied": recommended, "recommended": recommended,
            "identity": learn.partition_identity(pd.Series(label)), "ari": ari, "ami": ari}


def _two(label_k3: dict) -> dict:
    return {m: (0 if v == 0 else 1) for m, v in label_k3.items()}


def _grid(ari3: float, k2ari: float = 0.05) -> list[dict]:
    rows = []
    for method in ("kmeans", "ward"):
        for k, e in ((2, _two(ML)), (3, ML)):
            r = _candidate("x", method, k, e, chosen=(k == 3), ari=ari3 if k == 3 else 0.2,
                           silhouette=0.31 if k == 3 else 0.2)
            rows.append({c: r[c] for c in ("method", "k", "silhouette", "smallest", "sizes", "eligible", "chosen", "ari",
                                           "ami", "identity")} | {"ari_k2": k2ari})
    return rows


def _demo() -> dict:
    out = {}
    for family in ("S1", "S2", "S4"):
        for k in (4, 5, 6, 7, 8):
            size = [8 - (k - 1)] + [1] * (k - 1)
            out[f"{family}|{k}"] = {"ari": 0.5 + k / 100, "stability": 0.9 - k / 100, "smallest": min(size),
                                    "silhouette": 0.25 + k / 1000,
                                    "clusters": [{"cluster": i, "stores": b, "feature": FEATURE, "z": 1.0}
                                                 for i, b in enumerate(size)]}
    return out


def _new_summary(right: int, met: int) -> dict:
    return {"all": {"n": 8, "correct_cluster": right, "correct_segment": right, "cluster_correct_segment": 8,
                    "baseline_cluster": 4, "baseline_segment": 4},
            "metro": {"n": 3, "correct_cluster": met, "correct_segment": met, "cluster_correct_segment": 3,
                      "baseline_cluster": 1, "baseline_segment": 1},
            "non_metro": {"n": 5, "correct_cluster": right - met, "correct_segment": right - met,
                          "cluster_correct_segment": 5, "baseline_cluster": 3, "baseline_segment": 3}}


def result() -> dict:
    """A fake `result.json` content (the conservation checks hold)."""
    scope = [{"store_id": m, "name": a, "city": c, "region": b, "type": t, "area_sqm": m2, "latitude": 39.0,
              "istanbul": ist, "metro": met, "history_weeks": 0 if m == NEW else (40 if m == "S06" else 104),
              "clusterable": m != NEW, "new": m == NEW}
             for m, (a, c, b, t, m2, met, ist) in _STORE.items()]
    ft = {"blocks": ["mix"], "stores": 8, "column_count": 6, "standard_columns": 6, "block_columns": {"mix": 6},
          "sub_blocks": {"mix": 6}, "filled": {}, "dropped_sales": {}, "identity": "a" * 64}
    ml_identity = learn.partition_identity(pd.Series(ML))
    ml_ari = metrics.ari_ami(_s(ML), _s(HIDDEN))[0]
    candidates = [_candidate("S1", "kmeans", 2, _two(ML), ari=0.4),
                  _candidate("S1", "kmeans", 3, ML, chosen=True, recommended=True, stability=0.85, ari=ml_ari,
                             silhouette=0.31),
                  _candidate("S1", "ward", 3, ML, chosen=True, stability=0.87, ari=ml_ari, silhouette=0.31),
                  _candidate("S2", "kmeans", 2, _two(ML), chosen=True, stability=0.99, ari=0.05, silhouette=0.27)]
    groupings = {"k1": _grouping(K1), "k2": _grouping(K2), "k3": _grouping(K3), "k4": _grouping(K4), "ml": _grouping(ML)}
    k4 = _s(K4)
    km = ordering.crosstab(k4.to_numpy(), _s(ML).to_numpy())
    counts = _s(HIDDEN).value_counts()
    s = {
        "version": game.RECORD_VERSION, "code": "k" * 64, "data_fingerprint": ["lumoda-v4.duckdb", 1, 2],
        "data": {"decision_day": "2025-02-07", "launch": "2025-02-10",
                 "type_counts": {"Mall": 5, "High Street": 5, "Online": 1, "Outlet": 1}, "physical": 10,
                 "excluded": [{"store_id": "S10", "name": "Istanbul 3", "reason": "closed or closure decided",
                               "opening": "2016-05-02", "closing": "2024-09-18"}],
                 "scope": scope, "feature_window": ["2023-02-06", "2025-02-02"],
                 "calibration_feature_window": {"decision_day": "2024-02-09", "start": "2022-02-07", "end": "2024-02-04",
                                                "weeks": 104, "first_sale": "2023-01-01", "data_weeks": 57},
                 "revenue_window": ["2024-02-07", "2025-02-06"], "history_weeks_threshold": 26},
        "rule": {"labels": {"k1": K1, "k2": K2, "k3": K3, "k4": K4}, "net_revenue": REVENUE,
                 "thresholds": {"A": 8e7, "B": 4e7}, "annualised_short": ["S06"], "fractions": {"A": 0.2, "B": 0.3},
                 "k3_min": 3},
        "features": {a: {**ft, "identity": ("b" * 64 if a == "S1" else "c" * 64)}
                     for a in ("S1", "S2", "S4", "S5", "S1+scale", "S1_in_stock")},
        "ml": {"candidate_table": candidates,
               "null_silhouette": [{"family": r["family"], "method": r["method"], "k": r["k"], "null_silhouette": 0.05}
                                   for r in candidates if r["chosen"]],
               "stability_first": {"family": "S2", "method": "kmeans", "k": 2, "stability": 0.99, "silhouette": 0.27,
                                   "ari": 0.05},
               "best_by_referee": {"family": "S1", "method": "kmeans", "k": 3, "ari": ml_ari},
               "recommendation": {"family": "S1", "method": "kmeans", "k": 3, "identity": ml_identity, "label": ML,
                                  "sizes": [4, 2, 2], "feature_identity": "b" * 64},
               "profile": {str(c): [{"feature": FEATURE, "z": 1.2, "cluster_mean": 0.3, "overall_mean": 0.25}]
                           for c in (0, 1, 2)},
               "smallest_cluster": 3, "silhouette_tie": 0.01, "stability_tie": 0.02, "stability_samples": 50,
               "stability_fraction": 0.8, "null_samples": 10},
        "referee": {"segment_counts": {k: int(counts[k]) for k in ordering.sort_values(counts.index, "segment")},
                    "groupings": groupings,
                    "k4_ml": {"ari": 0.4, "crosstab": {"rows": list(km.index), "columns": [int(c) for c in km.columns],
                                                       "values": km.to_numpy().tolist()}},
                    "city_climate": {"cities": 9, "matching": 8, "differing": [{"city": "Izmir", "case": "warm_coast",
                                                                                "simulator": ["temperate"]}],
                                     "case_table": 26}},
        "stability": {"periods": [{"period": "2023", "start": "2023-01-02", "end": "2023-12-31", "weeks": 52, "stores": 7},
                                  {"period": "2024", "start": "2024-02-05", "end": "2025-02-02", "weeks": 52, "stores": 7}],
                      "excluded": ["S06"], "selling_weeks_excluded": {"S06": {"2023": 0, "2024": 40}},
                      "ari": {"2023|2024": 0.64}, "period_sizes": {"2023": [4, 2, 1], "2024": [3, 2, 2]},
                      "period_referee_ari": {"2023": 0.9, "2024": 0.7},
                      "change": {m: (0.0 if i % 2 else 0.25) for i, m in enumerate(CLUSTERED)},
                      "seen": {m: 30 for m in CLUSTERED}, "change_mean": 0.125, "bootstrap_ari": 0.8, "samples": 50,
                      "subsample": 0.85, "rule_ari": {"k2": 0.83, "k3": 0.91}, "k2_changed": 1, "rule_stores": 7},
        "new_store": {"neighbours": 5, "default": "knn",
                      "methods": {m_: {"same_partition": 8, "summary": _new_summary(d, mt),
                                       "stores": [{"store_id": m, "true_cluster": ML[m], "assigned": ML[m],
                                                   "metro": _STORE[m][5], "correct_cluster": True,
                                                   "correct_segment": True} for m in CLUSTERED]}
                                  for m_, d, mt in (("knn", 7, 2), ("centroid", 6, 1))},
                      "static_rules": {"k1": _new_summary(5, 1), "k4": _new_summary(5, 0)},
                      "actual": {NEW: {"knn": 0, "centroid": 0, "name": "Kocaeli 1", "city": "Kocaeli", "region": "Marmara",
                                       "type": "Mall", "area_sqm": 900, "metro": False, "history_weeks": 0,
                                       "k1": K1[NEW], "k2": "C", "k3": K3[NEW], "k4": K4[NEW],
                                       "hidden": "anatolian_family", "knn_segment": "anatolian_family",
                                       "centroid_segment": "anatolian_family"}},
                      "cluster_majority_segment": {"0": "anatolian_family", "1": "metro_young", "2": None}},
        "ablation": {"sub_block": {a: _grid(1.0 if a in ("S1", "S1_in_stock") else 0.1)
                                   for a in ("S1", "S2", "S4", "S5", "S1+scale", "S1_in_stock")},
                     "column": {a: _grid(0.9) for a in ("S1", "S2")}, "k2_ml_ari": 0.03,
                     "agreement": {"S1|S1_in_stock": 1.0, "S2|S4": 1.0, "S1|S1+scale": 0.1, "S2|S5": 0.4},
                     "fixed_k": 3, "fixed_method": "kmeans"},
        "story": {"pair1": ["S02", "S01"], "pair2": ["S02", "S05"],
                  "items": [{"feature": FEATURE, "a": 0.30, "b": 0.13}],
                  "items2": [{"feature": FEATURE, "c": 0.30, "d": 0.31}],
                  "distance": [1.8, 0.6], "thresholds": {"upper": 1.6, "lower": 1.0}, "tails": [0.75, 0.25],
                  "relaxed": [], "rejected": 0,
                  "verification": {"pair1_differ": True, "pair2_same": True,
                                   "segments": {m: HIDDEN[m] for m in ("S02", "S01", "S05")}},
                  "alternative": None,
                  "stores": {m: {"name": _STORE[m][0], "city": _STORE[m][1], "region": _STORE[m][2],
                                 "type": _STORE[m][3], "area_sqm": _STORE[m][4], "istanbul": _STORE[m][6],
                                 "k2": K2[m], "k3": K3[m], "k4": K4[m], "ml_cluster": ML[m], "net_revenue": REVENUE[m],
                                 "hidden_segment": HIDDEN[m]} for m in ("S02", "S01", "S05")},
                  "ml": {"family": "S1", "method": "kmeans", "k": 3, "identity": ml_identity},
                  "same_without_referee": True},
        "demo": _demo(),
        "hidden_scope": HIDDEN,
    }
    return copy.deepcopy(s)
