"""The run (measurement side): rule groups, all families × methods × k, the recommendation, the referee,
stability, the new store, the ablation, the story and the demo combinations in a single run;
`output/result.json`, `output/story.json` and `clusters.json`, which goes into git.

    cd cases\\store-clustering
    ..\\..\\.venv\\Scripts\\python -m store_clustering.game

This is a **measurement** module (`tests/test_leak.py`, `ALLOWED_MODULES`): it reads the hidden segment
from `referee` and only measures afterwards. No choice (k, family, method, recommendation, new-store
assignment, story order) looks at the hidden segment; the choices are in the decision modules (`rules`,
`learn`, `new_store`, `story`) and are only called here. Every number the report (`report.py`) prints is
in `result.json`; the report does not read the data or run the clustering.

**Identity.** `result.json` carries the digest of today's package code (`code_digest`: `store_clustering/
*.py`, line endings LF) and the fingerprint of the v4 file (`data_fingerprint`: name, size, modification
time); the report compares both with today's (if they differ the run is stale: first this module).

**Blocks** (`run`, in this order; each is a key of `result.json`):

    data        scope (69 candidates, 67 clustered, 2 new), the physical stores left out, the windows
    rule        K1–K4 labels (every store of the scope), net revenue, the volume grade thresholds
    features    per family the size, filled / dropped cells, identity
    ml          the recommendation's candidate table (S1, S2 × kmeans, ward × k; the referee ARI added
                afterwards), the null silhouette (candidates), the candidate the stability-first rule would
                choose (the explanation of Ruling R9), the recommendation's profile
    referee     K1–K4 and the recommendation: ARI, AMI, total purity, crosstab, segment purity; the metro /
                non-metro split; K4 ↔ recommendation (without the referee)
    stability   the recommendation's stability between years and in the bootstrap (`metrics.stability`),
                the referee ARI of the period partitions, K2's and K3's ARI between years (the same stores)
    new_store   leave-one-out (knn, centroid) and accuracy; the static rules (K1, K4) segment hit; the two
                real new stores (the knn assignment goes into `clusters.json`, Ruling R10)
    ablation    S1, S2, S4, S5, S1 + scale, S1 in stock (sub-block weighting) and S1, S2 with
                column-proportional weighting (Ruling R7) × method × k: silhouette, sizes, referee ARI/AMI,
                ARI with K2
    story       `story_run.record` (with the same inputs; `output/story.json` is written too)
    demo        {S1, S2, S4} × k {4..8}, k-means: referee ARI, stability (`learn.stability`), the smallest
                cluster, silhouette, the clusters (largest first) and their most distinctive features

**K2/K3 between years.** On the same stores as the recommendation's comparison between years (those with
`HISTORY_WEEKS_THRESHOLD` selling weeks in both periods) and with the same period end days
(`metrics.PERIODS`): the volume grade from the 12 months' revenue before the period's end
(`rules.volume_grade`; for annualising a short history `history_weeks` from that day's `source.scope`),
the ranking only among these stores. K1 and K4 are static: their ARI between years is 1 by definition.

**The static rules' hit on a new store.** K1 and K4 are built from static information alone; a new store
gets its group before any sale. The segment hit by the rule of `metrics.leave_one_out_accuracy`: the group's
majority segment with the store itself excluded (a tie is a miss).

**Order.** Every list of stores, labels, cities and segments written here stands in canonical order
(`store_clustering.ordering`), so `result.json` holds the Turkish run's lists in the Turkish order.
"""

import hashlib
import json
import math
import sys
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from store_clustering import (constants, features, learn, metrics, new_store, ordering, referee, rules, source,
                              story, story_run)

RECORD_VERSION = 1
PACKAGE = Path(__file__).resolve().parent
RESULT = constants.OUTPUT / "result.json"
STORY = constants.OUTPUT / "story.json"
CLUSTERS = constants.ROOT / "clusters.json"

FEATURE_FAMILIES = ("S1", "S2", "S4", "S5")
# ablation families: name → (base family, blocks); S1 + scale uses S5's scale block, S1 in stock S4's mix
# block (the blocks are built separately; a column subset of the same table)
ABLATION_FAMILIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "S1": ("S1", ("mix",)),
    "S2": ("S2", ("mix", "size", "season")),
    "S4": ("S4", ("mix_in_stock", "size_in_stock", "season_in_stock")),
    "S5": ("S5", ("mix", "size", "season", "scale")),
    "S1+scale": ("S5", ("mix", "scale")),
    "S1_in_stock": ("S4", ("mix_in_stock",)),
}
COLUMN_WEIGHT_FAMILIES = ("S1", "S2")       # Ruling R7: the column-proportional weighting ablation
DEMO_FAMILIES = ("S1", "S2", "S4")
DEMO_K = (4, 5, 6, 7, 8)
DEMO_METHOD = "kmeans"
PROFILE_N = 3
RULES = ("k1", "k2", "k3", "k4")
HIDDEN_FIELD = "measured_hidden_segment"   # clusters.json: measurement only (the oracle cluster arm)


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def code_digest(package: Path = PACKAGE) -> str:
    """The name + content SHA-256 of the package sources (`*.py`, by name); line endings LF."""
    h = hashlib.sha256()
    for path in sorted(Path(package).glob("*.py")):
        h.update(path.name.encode("utf-8") + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def data_fingerprint(path: Path | None = None) -> list:
    """The v4 DuckDB file's identity: name, size, modification time ("missing" if absent)."""
    path = Path(path) if path is not None else Path(source.DATABASE)
    if not path.exists():
        return ["missing", path.name]
    d = path.stat()
    return [path.name, d.st_size, d.st_mtime_ns]


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def _j(x):
    """A JSON-ready value (numpy, pandas, tuple, NaN → None)."""
    if isinstance(x, dict):
        return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(float(x)) else float(x)
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    return x


def _labels(s: pd.Series) -> dict:
    """store_id → label (in id order)."""
    s = s.copy()
    s.index = s.index.astype(str)
    return {m: _j(s[m]) for m in ordering.sort_values(s.index, "store_id")}


def _crosstab(e: pd.Series, hidden: pd.Series) -> dict:
    t = metrics.crosstab(e, hidden)
    return {"rows": [_j(v) for v in t.index], "columns": [str(c) for c in t.columns],
            "values": [[int(v) for v in r] for r in t.to_numpy()]}


def text(content: dict) -> str:
    return json.dumps(_j(content), ensure_ascii=False, indent=1) + "\n"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _raw_sales(con, start, end) -> pd.DataFrame:
    s = con.execute("select * from sales where date >= ? and date < ?",
                    [pd.Timestamp(start).to_pydatetime(), pd.Timestamp(end).to_pydatetime()]).df()
    s["store_id"] = s["store_id"].astype(str)
    return s


def inputs(con, decision_day=constants.DECISION_DAY) -> dict:
    """From the published v4: the scope, the raw feature tables (S1, S2, S4, S5) and the rule groups."""
    t = source.published_tables(con, ("store", "store_event", "product"))
    daily = con.execute(
        "select distinct date::date::timestamp as date, store_id::varchar as store_id, "
        "1 as units from sales where units > 0 and date < ?", [decision_day]).df()
    k = source.scope(t["store"], t["store_event"], daily, decision_day)
    raw = _raw_sales(con, decision_day - pd.DateOffset(years=1), decision_day)
    ids = k.loc[k["clusterable"], "store_id"]
    X = {a: features.feature_table(con, ids, t["product"], decision_day, a) for a in FEATURE_FAMILIES}
    k2 = rules.volume_grade(raw, k, decision_day)
    return {"tables": t, "daily": daily, "scope": k, "X": X, "revenue": rules.net_revenue(raw, k, decision_day),
            "k1": rules.region(k), "k2": k2, "k3": rules.region_grade(k, k2), "k4": rules.location(k)}


def family_table(X: dict, name: str) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """An ablation family's raw table and blocks (`ABLATION_FAMILIES`)."""
    base, blocks = ABLATION_FAMILIES[name]
    T = X[base]
    columns = [c for c in T.columns if str(c).split(features.SEPARATOR, 1)[0] in blocks]
    return T[columns], blocks


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def data_block(g: dict, decision_day) -> dict:
    m = g["tables"]["store"]
    k = g["scope"]
    type_ = m["type"].astype(str)
    physical = m[~type_.isin(source.EXCLUDED_TYPES)]
    launch = source.launch_day(decision_day)
    excluded = []
    for _, r in physical[~physical["store_id"].astype(str).isin(k["store_id"])].iterrows():
        opening = pd.Timestamp(r["opening_date"])
        reason = "opens after the launch" if opening > launch else "closed or closure decided"
        excluded.append({"store_id": str(r["store_id"]), "name": str(r["name"]), "reason": reason,
                         "opening": opening, "closing": pd.Timestamp(r["closing_date"])
                         if pd.notna(r["closing_date"]) else None})
    start, end = features.window(decision_day)
    # Ruling R6: on the calibration season's (SS24) decision day the feature window opens before the data
    # starts; how many completed weeks of the window carry data (from the first Monday after the first sale day)
    cs, cend = features.window(constants.CALIBRATION_DECISION_DAY)
    first = pd.Timestamp(g["daily"]["date"].min()).normalize()
    first_monday = first + pd.Timedelta(days=(7 - first.weekday()) % 7)
    types = type_.value_counts()
    return {
        "decision_day": pd.Timestamp(decision_day), "launch": launch,
        "type_counts": {str(a): int(types[a]) for a in ordering.sort_values(types.index, "store_type")},
        "physical": len(physical),
        "excluded": sorted(excluded, key=lambda d: ordering.key("store_id", d["store_id"])),
        "scope": [{c: _j(r[c]) for c in ("store_id", "name", "city", "region", "type", "area_sqm", "latitude",
                                          "istanbul", "metro", "history_weeks", "clusterable", "new")}
                  for _, r in k.iterrows()],
        "feature_window": [start, end - pd.Timedelta(days=1)],
        "calibration_feature_window": {"decision_day": constants.CALIBRATION_DECISION_DAY, "start": cs,
                                       "end": cend - pd.Timedelta(days=1), "weeks": constants.FEATURE_WEEKS,
                                       "first_sale": first,
                                       "data_weeks": int(max(0, (cend - max(cs, first_monday)).days // 7))},
        "revenue_window": [pd.Timestamp(decision_day) - pd.DateOffset(years=1),
                           pd.Timestamp(decision_day) - pd.Timedelta(days=1)],
        "history_weeks_threshold": constants.HISTORY_WEEKS_THRESHOLD,
    }


def rule_block(g: dict) -> dict:
    k = g["scope"]
    clustered = k.loc[k["clusterable"], "store_id"]
    revenue, k2 = g["revenue"], g["k2"]
    threshold = {s: float(revenue[clustered][k2[clustered] == s].min()) for s in ("A", "B")}
    annual = k.set_index("store_id")
    short = ordering.sort_values((m for m in clustered if annual.at[m, "history_weeks"] < constants.FULL_YEAR_WEEKS),
                                 "store_id")
    return {"labels": {r: _labels(g[r]) for r in RULES}, "net_revenue": _labels(revenue),
            "thresholds": threshold, "annualised_short": short,
            "fractions": {"A": constants.GRADE_A, "B": constants.GRADE_B}, "k3_min": constants.K3_MIN}


def feature_block(X: dict) -> dict:
    out = {}
    for name in ABLATION_FAMILIES:
        T, blocks = family_table(X, name)
        Z = features.standardise(T, blocks)
        filled = {b: int(n) for b, n in X[ABLATION_FAMILIES[name][0]].attrs.get("filled", {}).items()
                  if b in blocks}
        dropped = {b: int(n) for b, n in X[ABLATION_FAMILIES[name][0]].attrs.get("dropped_sales", {}).items()
                   if b.split(features.SEPARATOR, 1)[0] in blocks}
        out[name] = {"blocks": list(blocks), "stores": int(T.shape[0]), "column_count": int(T.shape[1]),
                     "standard_columns": int(Z.shape[1]),
                     "block_columns": {b: int(sum(str(c).split(features.SEPARATOR, 1)[0] == b for c in T.columns))
                                       for b in blocks},
                     "sub_blocks": {b: len({features.sub_block(c) for c in T.columns
                                            if str(c).split(features.SEPARATOR, 1)[0] == b}) for b in blocks},
                     "filled": filled, "dropped_sales": dropped, "identity": features.feature_identity(T)}
    return out


def _rows(table: pd.DataFrame) -> list[dict]:
    return [{c: _j(r[c]) for c in table.columns} for _, r in table.iterrows()]


def ml_block(g: dict, o: learn.Recommendation, hidden: pd.Series) -> dict:
    X = g["X"]
    table = o.table.copy()
    ari, ami = [], []
    Z = {a: features.standardise(X[a], a) for a in learn.RECOMMENDED_FAMILIES}
    for _, r in table.iterrows():
        e = learn.cluster(Z[r["family"]], r["method"], int(r["k"]))
        a, b = metrics.ari_ami(e, hidden)
        ari.append(a)
        ami.append(b)
    table["ari"], table["ami"] = ari, ami
    candidate = table[table["chosen"]]
    null = [{"family": r["family"], "method": r["method"], "k": int(r["k"]),
             "null_silhouette": learn.null_silhouette(X[r["family"]], r["family"], r["method"], int(r["k"]))}
            for _, r in candidate.iterrows()]
    # Ruling R9: the candidate the rule would choose if stability were primary (the first draft's rule)
    kk = candidate.sort_values(["stability", "k"], ascending=[False, True]).iloc[0]
    prof = learn.profile(X[o.family], o.label, n=PROFILE_N)
    raw = X[o.family].copy()
    raw.index = raw.index.astype(str)
    raw = raw.loc[o.label.index]
    profile = {}
    for c, items in prof.items():
        members = o.label.index[o.label == c]
        profile[str(c)] = [{"feature": f, "z": z, "cluster_mean": float(raw.loc[members, f].mean()),
                            "overall_mean": float(raw[f].mean())} for f, z in items]
    best = table[table["eligible"]].sort_values(["ari", "k"], ascending=[False, True]).iloc[0]
    return {"candidate_table": _rows(table), "null_silhouette": null,
            "stability_first": {"family": kk["family"], "method": kk["method"], "k": int(kk["k"]),
                                "stability": float(kk["stability"]), "silhouette": float(kk["silhouette"]),
                                "ari": float(kk["ari"])},
            "best_by_referee": {"family": best["family"], "method": best["method"], "k": int(best["k"]),
                                "ari": float(best["ari"])},
            "recommendation": {"family": o.family, "method": o.method, "k": o.k, "identity": o.identity,
                               "label": _labels(o.label),
                               "sizes": sorted(o.label.value_counts().tolist(), reverse=True),
                               "feature_identity": features.feature_identity(X[o.family])},
            "profile": profile, "smallest_cluster": constants.SMALLEST_CLUSTER,
            "silhouette_tie": learn.SILHOUETTE_TIE, "stability_tie": learn.STABILITY_TIE,
            "stability_samples": learn.STABILITY_SAMPLES, "stability_fraction": learn.STABILITY_FRACTION,
            "null_samples": learn.NULL_SAMPLES}


def _groupings(g: dict, o: learn.Recommendation) -> dict[str, pd.Series]:
    clustered = list(o.label.index)
    return {**{r: g[r].loc[clustered] for r in RULES}, "ml": o.label}


def city_climate_agreement(stores: pd.DataFrame, hidden_table: pd.DataFrame) -> dict:
    """The case's written city → climate table (`source.CITY_CLIMATE`) against the simulator's store
    climate axis (hidden; measurement only) per city (Ruling R5). The cities of every non-online store.
    `hidden_table`: `referee.hidden_store_table()` (English: the generator's two spellings of the
    temperate class, "ilıman" and "ılıman", are one English value)."""
    m = stores[stores["type"].astype(str) != "Online"][["store_id", "city"]].astype(str)
    gt = hidden_table.assign(store_id=hidden_table["store_id"].astype(str))
    t = m.merge(gt[["store_id", referee.CLIMATE]], on="store_id", how="inner")
    t[referee.CLIMATE] = t[referee.CLIMATE].astype(str)
    cities, differing = ordering.sort_values(t["city"].unique(), "city"), []
    for city in cities:
        actual = ordering.sort_values(t.loc[t["city"] == city, referee.CLIMATE].unique(), "climate")
        if actual != [source.CITY_CLIMATE.get(city)]:
            differing.append({"city": city, "case": source.CITY_CLIMATE.get(city), "simulator": actual})
    return {"cities": len(cities), "matching": len(cities) - len(differing), "differing": differing,
            "case_table": len(source.CITY_CLIMATE)}


def referee_block(g: dict, o: learn.Recommendation, hidden: pd.Series) -> dict:
    k = g["scope"].set_index("store_id")
    clustered = list(o.label.index)
    metro = k.loc[clustered, "metro"].astype(bool)
    counts = hidden.loc[clustered].value_counts()
    out = {"segment_counts": {str(s): int(counts[s]) for s in ordering.sort_values(counts.index, "segment")},
           "groupings": {}}
    for name, e in _groupings(g, o).items():
        ari, ami = metrics.ari_ami(e, hidden)
        split = {}
        for sub, mask in (("metro", metro), ("non_metro", ~metro)):
            ee = e[mask.to_numpy()]
            a2, m2 = metrics.ari_ami(ee, hidden)
            split[sub] = {"n": int(len(ee)), "ari": a2, "ami": m2, "groups": int(ee.nunique()),
                          "segments": int(hidden.loc[ee.index].nunique())}
        pu = metrics.purity(e, hidden)
        out["groupings"][name] = {
            "ari": ari, "ami": ami, "total_purity": metrics.total_purity(e, hidden), "groups": int(e.nunique()),
            "crosstab": _crosstab(e, hidden), "split": split,
            "purity": {s: {"n": int(pu.at[s, "n"]), "cluster": _j(pu.at[s, "cluster"]), "share": float(pu.at[s, "share"]),
                           "share_in_cluster": float(pu.at[s, "share_in_cluster"])} for s in pu.index}}
    k4 = g["k4"].loc[clustered]
    km = ordering.crosstab(k4.to_numpy(), o.label.to_numpy())
    out["k4_ml"] = {"ari": float(adjusted_rand_score(ordering.codes(k4.to_numpy()), o.label.to_numpy())),
                    "crosstab": {"rows": ordering.label_sort(k4.unique()),
                                 "columns": sorted(int(c) for c in o.label.unique()),
                                 "values": km.to_numpy().tolist()}}
    out["city_climate"] = city_climate_agreement(g["tables"]["store"], referee.hidden_store_table())
    return out


def _k2_period(g: dict, con, common: list[str], day: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    t = g["tables"]
    kd = source.scope(t["store"], t["store_event"], g["daily"], day)
    kd = kd[kd["store_id"].isin(common)].copy()
    if ordering.sort_values(kd["store_id"], "store_id") != ordering.sort_values(common, "store_id"):
        raise ValueError(f"{day.date()}: the period's scope does not hold the common stores")
    kd["clusterable"] = True
    kd["new"] = False
    raw = _raw_sales(con, day - pd.DateOffset(years=1), day)
    k2 = rules.volume_grade(raw, kd, day)
    return k2, rules.region_grade(kd, k2)


def stability_block(g: dict, con, o: learn.Recommendation, hidden: pd.Series) -> dict:
    fn = partial(learn.cluster, method=o.method, k=o.k)
    r = metrics.stability(fn, con, g["scope"], g["tables"]["product"], family=o.family, feature_table=g["X"][o.family])
    names = list(metrics.PERIODS)
    common = list(r["labels"][names[0]].index)
    period_referee = {d: metrics.ari_ami(e, hidden)[0] for d, e in r["labels"].items()}
    rule_ari = {}
    k2s, k3s = {}, {}
    for d, (day, _) in metrics.PERIODS.items():
        k2s[d], k3s[d] = _k2_period(g, con, common, pd.Timestamp(day))
    for name, s in (("k2", k2s), ("k3", k3s)):
        rule_ari[name] = float(adjusted_rand_score(ordering.codes(s[names[0]].loc[common].to_numpy()),
                                                   ordering.codes(s[names[1]].loc[common].to_numpy())))
    k2_changed = int((k2s[names[0]].loc[common] != k2s[names[1]].loc[common]).sum())
    return {
        "periods": [{"period": d, "start": row["start"], "end": row["end"] - pd.Timedelta(days=1),
                     "weeks": int(row["weeks"]), "stores": int(row["stores"])} for d, row in r["period"].iterrows()],
        "excluded": r["excluded"],
        "selling_weeks_excluded": {m: {d: int(r["selling_weeks"].at[m, d]) for d in names} for m in r["excluded"]},
        "ari": {f"{a}|{b}": v for (a, b), v in r["ari"].items()},
        "period_sizes": {d: sorted(e.value_counts().tolist(), reverse=True) for d, e in r["labels"].items()},
        "period_referee_ari": period_referee,
        "change": _labels(r["change"]), "seen": _labels(r["seen"]),
        "change_mean": r["change_mean"], "bootstrap_ari": r["bootstrap_ari"], "samples": metrics.BOOTSTRAP_SAMPLES,
        "subsample": float(o.table.loc[o.table["recommended"], "stability"].iloc[0]),
        "rule_ari": rule_ari, "k2_changed": k2_changed, "rule_stores": len(common),
    }


def _summary(summary: pd.DataFrame, table: pd.DataFrame) -> dict:
    groups = {"all": table, "metro": table[table["metro"]], "non_metro": table[~table["metro"]]}
    out = {}
    for name, d in groups.items():
        out[name] = {"n": int(summary.at[name, "n"]),
                     **{o: int(d[o].sum()) for o in ("correct_cluster", "correct_segment", "cluster_correct_segment",
                                                     "baseline_cluster", "baseline_segment")}}
    return out


def new_store_block(g: dict, o: learn.Recommendation, hidden: pd.Series) -> dict:
    k = g["scope"]
    clustered = k[k["clusterable"]]
    Z = features.standardise(g["X"][o.family], o.family)
    fn = partial(learn.cluster, method=o.method, k=o.k)
    out = {"neighbours": new_store.NEIGHBOURS, "default": "knn", "methods": {}}
    for method in new_store.METHODS:
        b = new_store.leave_one_out(clustered, Z, fn, method=method)
        t, summary = metrics.leave_one_out_accuracy(b, hidden)
        out["methods"][method] = {
            "same_partition": int(b["same_partition"].sum()), "summary": _summary(summary, t),
            "stores": [{"store_id": r["store_id"], "true_cluster": int(r["true_cluster"]),
                        "assigned": int(r["assigned"]), "metro": bool(r["metro"]),
                        "correct_cluster": bool(r["correct_cluster"]), "correct_segment": bool(r["correct_segment"])}
                       for _, r in t.iterrows()]}
    static = {}
    ids = list(o.label.index)
    for name in ("k1", "k4"):
        e = g[name].loc[ids]
        tb = pd.DataFrame({"store_id": ids, "true_cluster": e.to_numpy(), "assigned": e.to_numpy(),
                           "metro": clustered.set_index("store_id").loc[ids, "metro"].astype(bool).to_numpy()})
        t, summary = metrics.leave_one_out_accuracy(tb, hidden)
        static[name] = _summary(summary, t)
    out["static_rules"] = static
    new = k[k["new"]]
    actual = {}
    majority = {int(c): metrics.majority(hidden.loc[o.label.index[o.label == c]])
                for c in sorted(o.label.unique())}
    for method in new_store.METHODS:
        a = new_store.assign(new, clustered, o.label, method=method)
        for m, c in a.items():
            actual.setdefault(m, {})[method] = int(c)
    for _, r in new.iterrows():
        m = r["store_id"]
        actual[m].update({"name": r["name"], "city": r["city"], "region": r["region"], "type": r["type"],
                          "area_sqm": int(r["area_sqm"]), "metro": bool(r["metro"]),
                          "history_weeks": int(r["history_weeks"]),
                          **{name: _j(g[name][m]) for name in RULES}, "hidden": str(hidden[m]),
                          "knn_segment": majority[actual[m]["knn"]],
                          "centroid_segment": majority[actual[m]["centroid"]]})
    out["actual"] = {m: actual[m] for m in ordering.sort_values(actual, "store_id")}
    out["cluster_majority_segment"] = {str(c): s for c, s in majority.items()}
    return out


def _grid(Z: pd.DataFrame, k2: pd.Series, hidden: pd.Series) -> list[dict]:
    rows = []
    for method in learn.METHODS:
        chosen, t = learn.choose_k(Z, method)
        for _, r in t.iterrows():
            e = learn.cluster(Z, method, int(r["k"]))
            ari, ami = metrics.ari_ami(e, hidden)
            rows.append({"method": method, "k": int(r["k"]), "silhouette": float(r["silhouette"]),
                         "smallest": int(r["smallest"]), "sizes": [int(v) for v in r["sizes"]],
                         "eligible": bool(r["eligible"]), "chosen": bool(r["chosen"]), "ari": ari, "ami": ami,
                         "ari_k2": float(adjusted_rand_score(ordering.codes(k2.loc[e.index].to_numpy()), e.to_numpy())),
                         "identity": r["identity"]})
    return rows


def ablation_block(g: dict, o: learn.Recommendation, hidden: pd.Series) -> dict:
    ids = list(o.label.index)
    k2 = g["k2"].loc[ids]
    out = {"sub_block": {}, "column": {},
           "k2_ml_ari": float(adjusted_rand_score(ordering.codes(k2.to_numpy()), o.label.to_numpy()))}
    for name in ABLATION_FAMILIES:
        T, blocks = family_table(g["X"], name)
        out["sub_block"][name] = _grid(features.standardise(T, blocks), k2, hidden)
    for name in COLUMN_WEIGHT_FAMILIES:
        T, blocks = family_table(g["X"], name)
        out["column"][name] = _grid(features.standardise(T, blocks, weighting="column"), k2, hidden)
    # S1 ↔ S1 in stock and S2 ↔ S4: the agreement of two partitions with the recommendation's method and k
    # (without the referee)
    agreement = {}
    for a, b in (("S1", "S1_in_stock"), ("S2", "S4"), ("S1", "S1+scale"), ("S2", "S5")):
        ea = learn.cluster(features.standardise(*family_table(g["X"], a)), o.method, o.k)
        eb = learn.cluster(features.standardise(*family_table(g["X"], b)), o.method, o.k)
        agreement[f"{a}|{b}"] = float(adjusted_rand_score(ea.loc[ids].to_numpy(), eb.loc[ids].to_numpy()))
    out["agreement"] = agreement
    out["fixed_k"] = o.k
    out["fixed_method"] = o.method
    return out


def demo_block(g: dict, hidden: pd.Series) -> dict:
    out = {}
    for family in DEMO_FAMILIES:
        X = g["X"][family]
        Z = features.standardise(X, family)
        for k in DEMO_K:
            e = learn.cluster(Z, DEMO_METHOD, k)
            size = e.value_counts()
            ranked = sorted(size.index, key=lambda c: (-int(size[c]), int(c)))
            prof = learn.profile(X, e, n=1)
            out[f"{family}|{k}"] = {
                "ari": metrics.ari_ami(e, hidden)[0], "stability": learn.stability(Z, DEMO_METHOD, k),
                "smallest": int(size.min()), "silhouette": learn.silhouette(Z, e),
                "clusters": [{"cluster": int(c), "stores": int(size[c]), "feature": prof[int(c)][0][0],
                              "z": float(prof[int(c)][0][1])} for c in ranked]}
    return out


def clusters_record(result: dict) -> dict:
    """`clusters.json`, which goes into git: the decision day's mappings (Ruling R3; Initial Allocation path
    0 reads it).

    `rule` K1–K4 for every store of the scope (the new ones included); `ml` the recommendation's clustered
    stores and the new stores' static assignment (knn, Ruling R10); `measured_hidden_segment` is for
    measurement only (the oracle cluster arm: the best structure clustering can reach); decision code does
    not read it."""
    v = result["data"]
    o = result["ml"]["recommendation"]
    ns = result["new_store"]
    rule_names = {"k1": "region", "k2": "sales volume grade", "k3": "region × sales volume grade", "k4": "location"}
    rule_labels = result["rule"]["labels"]
    return {
        "version": RECORD_VERSION,
        "decision_day": v["decision_day"],
        "code": result["code"],
        "scope": {"clustered": [r["store_id"] for r in v["scope"] if r["clusterable"]],
                  "new": [r["store_id"] for r in v["scope"] if r["new"]]},
        "rule": {name: {"name": rule_names[name], "label": rule_labels[name],
                        "identity": learn.partition_identity(pd.Series(rule_labels[name]))} for name in RULES},
        "ml": {"family": o["family"], "method": o["method"], "k": o["k"], "identity": o["identity"],
               "feature_identity": o["feature_identity"], "label": o["label"],
               "new_store": {"method": ns["default"], "neighbours": ns["neighbours"],
                             "assignment": {m: r[ns["default"]] for m, r in ns["actual"].items()}}},
        HIDDEN_FIELD: {
            "note": "MEASUREMENT ONLY: the hidden segment (referee); decision code does not read it. For the "
                    "oracle cluster arm.",
            "label": result["hidden_scope"]},
    }


def read_clusters(path: Path = CLUSTERS, measure: bool = False) -> dict:
    """Reads `clusters.json`. The hidden segment field (`HIDDEN_FIELD`) is returned only with `measure=True`:
    every reader other than the oracle cluster arm (measurement) (Initial Allocation's K1, K2, ML arms) never
    sees it. This module is the measurement side; decision modules do not import it (the leak lock), they
    take the labels as arguments."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist: first `python -m store_clustering.game`")
    k = json.loads(path.read_text(encoding="utf-8"))
    if k.get("version") != RECORD_VERSION:
        raise ValueError(f"{path.name}: record version {k.get('version')} (expected {RECORD_VERSION})")
    if not measure:
        k.pop(HIDDEN_FIELD, None)
    return k


def run(decision_day=constants.DECISION_DAY, progress=None) -> dict:
    """Every block (module note); the content of `result.json`."""
    say = progress or (lambda m: None)
    con = source.connect()
    try:
        say("inputs")
        g = inputs(con, decision_day)
        say("referee (world)")
        hidden_all = referee.hidden_segment()
        ids = list(g["scope"].loc[g["scope"]["clusterable"], "store_id"])
        hidden = hidden_all.loc[ids]
        say("recommendation")
        o = learn.recommend(None, g["scope"], None, decision_day,
                            features={a: g["X"][a] for a in learn.RECOMMENDED_FAMILIES})
        result = {"version": RECORD_VERSION, "code": code_digest(), "data_fingerprint": data_fingerprint(),
                  "data": data_block(g, decision_day), "rule": rule_block(g), "features": feature_block(g["X"])}
        say("ml")
        result["ml"] = ml_block(g, o, hidden)
        say("referee")
        result["referee"] = referee_block(g, o, hidden)
        say("stability")
        result["stability"] = stability_block(g, con, o, hidden)
    finally:
        con.close()
    say("new store")
    result["new_store"] = new_store_block(g, o, hidden_all)
    say("ablation")
    result["ablation"] = ablation_block(g, o, hidden)
    say("story")
    sg = {"scope": g["scope"], "features": g["X"][story.FAMILY], "k1": g["k1"], "k2": g["k2"],
          "k3": g["k3"], "k4": g["k4"], "revenue": g["revenue"], "recommendation": o}
    h, without, hidden_s = story_run.run(sg)
    result["story"] = story_run.record(sg, h, without, hidden_s)
    say("demo")
    result["demo"] = demo_block(g, hidden)
    result["hidden_scope"] = _labels(hidden_all.loc[list(g["scope"]["store_id"])])
    return _j(result)


def write(result: dict, result_path: Path = RESULT, clusters_path: Path = CLUSTERS, story_path: Path = STORY) -> None:
    Path(result_path).parent.mkdir(parents=True, exist_ok=True)
    Path(result_path).write_text(text(result), encoding="utf-8", newline="\n")
    Path(story_path).write_text(json.dumps(result["story"], ensure_ascii=False, indent=1) + "\n",
                                encoding="utf-8", newline="\n")
    Path(clusters_path).write_text(text(clusters_record(result)), encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    # numpy 2.5 + pandas 2.3: a "generic unit" warning inside Timedelta (not ours; the same filter as in pyproject)
    warnings.filterwarnings("ignore", message=".*generic.*unit.*", category=DeprecationWarning)
    start = time.monotonic()

    def say(m):
        print(f"[{time.monotonic() - start:6.0f} s] {m}", file=sys.stderr, flush=True)

    result = run(progress=say)
    write(result)
    say(f"written: {RESULT}, {CLUSTERS}, {STORY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
