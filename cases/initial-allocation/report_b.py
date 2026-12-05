"""The data half of the report: the input of every number `report.py` prints comes from here.

This file **does not run the engine**. It opens the game runs from `output/runs/`, with the
key in `output/game.json` (and in `output/paths.json`), read-only (`Cache`): a run is
invalid if its meta is missing, if its key differs from the measured record's, if a Parquet
file is missing, or if the record was not written with today's run code, v4 file and
library versions. Unlike `engine.run` the reader does not delete a broken record and does
not run a missing run. The measured record's measure code (`measure_code`) must be today's
`game.measure_code()`.

Inputs:

    output/game.json, choice.json, calibration.json, story.json, paths.json   (measured records)
    output/cluster_calibration.json, cluster_shares.json   (cluster arms: the choice without runs,
                                                            the arms' share dictionaries)
    the Store Clustering case's clusters.json  (path 0's clusters; ML ↔ hidden segment agreement,
                                                measurement; `store_clustering.game.CLUSTERS`)
    output/runs/<name>_<key[:20]>/            (the runs' tables, hidden truth, arm logs)
    data/output/en/lumoda-v4.duckdb           (the published world: DATA; equal to the `lumoda`
                                               run, the equivalence test)
    site/src/data/scenarios/initial-allocation.json (the demo; must equal `scenarios.build()`)

**Final and draft.** `prepare()` (final) raises `RuntimeError` if an input is missing or
invalid (the report prints nothing to stdout). `prepare(draft=True)` writes what is missing
to `ReportData.missing` and goes on; the report then passes over the lines that rest on a
missing run with "[missing: …]" (a format check before the grid has finished; its output
cannot be a source for the articles, exit code 2).

From the world (`engine.world`, not a run; ~40 s) only these are read: the `lumoda` run's
clip table (`engine.clip_table`), the options' pack count under Lumoda's rule (`initial_buy ×
0.70 ÷ pack units`) and the primary demand of the early window (`metrics.early_cell_days`;
the oracle's independence assumption, spec §0/11).

**Cluster arms** (`cluster_check`): the arm of every cluster run (path 0 and the paths) is
`OracleArm`; the share identity in its decisions equals the identity recomputed from the
content of the dictionary in `cluster_shares.json` (the run was run with that dictionary);
every candidate (option, store) in its decisions is in the dictionary with a share > 0
(spec §0/12); level −1, no fallback. The report prints these as conservation checks in the
CLUSTER section.

The cluster arms come from the Store Clustering case (`vakalar/kumeleme` in the Turkish
edition). Its English port, the package `store_clustering`, is imported only where it is
needed (`_clustering`); without it those inputs are missing (`Missing`), the rest of the
report is unaffected.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import scenarios
from initial_allocation import constants, engine, game, metrics, ordering, source, story
from initial_allocation import paths as paths_module
from initial_allocation.apportion import pack_units
from initial_allocation.policy import OracleArm

OUTPUT = constants.OUTPUT
CACHE = engine.RUN_DIR
SEASON, LINE = constants.GAME_SEASON, constants.LINE
KEY_FIELDS = ("name", "parameters", "types", "policies", "demand_seed", "operations_seed", "scale",
              "n_days", "code", "data", "versions")
PHYSICAL_TYPES = ("Mall", "High Street")
# The oracle's independence assumption (spec §0/11): the primary demand of the early window
# must equal `lumoda`'s cell-day by cell-day in these runs (path 0; on the paths
# p<p>_lumoda ↔ p<p>_oracle).
INDEPENDENCE_GROUPS = ("share", "fixed_schedule")
CLUSTERING_PACKAGE = "store_clustering"


class Missing(RuntimeError):
    """A run or file the report reads is not there (in a draft the line "[missing: …]" is
    printed)."""

    def __init__(self, *names: str):
        self.names = tuple(names)
        super().__init__("missing: " + ", ".join(names))


def _clustering(module: str):
    """`store_clustering.<module>`, the English port of the Store Clustering case; `Missing`
    (naming the package) if it is not installed."""
    try:
        return importlib.import_module(f"{CLUSTERING_PACKAGE}.{module}")
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] == CLUSTERING_PACKAGE:
            raise Missing(f"{CLUSTERING_PACKAGE} (the English port of the Store Clustering case, "
                          "vakalar/kumeleme, is not installed: the cluster arms need it)") from e
        raise


def read_json(path: Path) -> dict | None:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# ---------------------------------------------------------------------------
# Cache (read-only)
# ---------------------------------------------------------------------------


def current_identity() -> dict:
    """Today's run code digest, the v4 file's fingerprint, the library versions."""
    return {"code": engine.code_digest(), "data": engine.data_fingerprint(),
            "versions": {p: engine._version(p) for p in engine.VERSION_PACKAGES}}


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def record_problems(meta: dict, expected_key: str, current: dict) -> list[str]:
    """The inconsistencies of a cached run record with today's code, data and the measured
    record (empty if valid): the same key; `code`, `data`, `versions` current; the digest of
    the meta's key fields is the key itself (`engine.run` looks it up with the same digest)."""
    problems = []
    if meta.get("key") != expected_key:
        problems.append("key differs from the measured record's")
    for a in ("code", "data", "versions"):
        if not _same(meta.get(a), current.get(a)):
            problems.append(f"{a} differs from today's")
    content = {a: meta[a] for a in KEY_FIELDS if a in meta}
    if engine._digest(content) != meta.get("key"):
        problems.append("the digest of the meta fields does not give the key")
    return problems


class Cache:
    """Opens the runs of the measured records (name → {key, same_as?}) from the cache,
    read-only. The `same_as` alias opens the base's folder (Ruling R30)."""

    def __init__(self, runs: dict, folder: Path = CACHE, current: dict | None = None):
        self.runs, self.folder = runs, Path(folder)
        self.current = current if current is not None else current_identity()
        self.opened: set[str] = set()

    def _folder(self, name: str) -> Path:
        e = self.runs[name]
        return engine._folder(self.folder, e.get("same_as", name), e["key"])

    def problems(self, name: str) -> list[str]:
        if name not in self.runs:
            return ["not in the measured record (game.json / paths.json)"]
        d = self._folder(name)
        meta_path = d / "meta.json"
        if not meta_path.is_file():
            return [f"not in the cache ({d.name})"]
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        files = ([d / f"table_{a}.parquet" for a in meta.get("tables", [])]
                 + [d / f"log_{a}.parquet" for a in meta.get("logs", [])] + [d / "truth.parquet"])
        missing = [p.name for p in files if not p.is_file()]
        problems = [f"file missing: {', '.join(missing)}"] if missing else []
        return problems + record_problems(meta, self.runs[name]["key"], self.current)

    def open(self, name: str) -> engine.RunRecord:
        problems = self.problems(name)
        if problems:
            raise RuntimeError(f"{name}: " + "; ".join(problems))
        d = self._folder(name)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        logs = {a: pd.read_parquet(d / f"log_{a}.parquet") for a in meta.get("logs", [])}
        self.opened.add(name)
        return engine.RunRecord(folder=d, meta=meta, logs=logs, from_cache=True)


# ---------------------------------------------------------------------------
# The published world (DATA)
# ---------------------------------------------------------------------------

_GAME = f"""select distinct option_id, wave from product where season_code = '{SEASON}' and line = '{LINE}'"""
_PHYS = "select store_id, city from store where type in ('Mall', 'High Street')"


def build_published(con) -> dict:
    """The tables of the DATA section (the published v4; the game season's `LINE` options).
    The packs come in the Turkish order of their size sets (`ordering.LABELS["size_set"]`; the
    Turkish SQL sorted them by their Turkish names)."""
    q = lambda s: con.execute(s).df()  # noqa: E731
    waves = q(f"""
        with o as ({_GAME}),
        buy as (select s.option_id, sum(s.units) as ordered,
                       sum(case when s.actual_delivery is not null then s.units else 0 end) as delivered
                from purchase_order s join o using (option_id) where s.type = 'initial' group by 1),
        alloc as (select u.option_id, sum(v.units) as initial_allocation, count(distinct v.destination) as stores
                  from shipment v join product u using (product_id) join o using (option_id)
                  where v.type = 'initial_allocation' and v.destination in (select store_id from ({_PHYS}))
                  group by 1)
        select o.wave, count(*) as options, sum(buy.ordered) as initial_buy, sum(buy.delivered) as delivered,
               sum(alloc.initial_allocation) as initial_allocation, max(alloc.stores) as most_stores
        from o left join buy using (option_id) left join alloc using (option_id)
        group by 1 order by 1""")
    launch = q(f"select wave, launch_date, markdown_start, exit_date from season "
               f"where season_code = '{SEASON}' order by wave")
    stores = q(f"""
        with o as ({_GAME})
        select f.store_id, f.city = 'Istanbul' as istanbul
        from ({_PHYS}) f where f.store_id in (
            select distinct v.destination from shipment v join product u using (product_id) join o using (option_id)
            where v.type = 'initial_allocation')""")
    sizes = q(f"""
        with o as ({_GAME}),
        five as (select option_id from product join o using (option_id) group by 1 having count(*) = 5)
        select u.size_order, sum(s.units) as units from purchase_order s join product u using (product_id)
        where s.type = 'initial' and u.option_id in (select option_id from five) group by 1 order by 1""")
    packs = q(f"""
        select p.size_set, p.size_order, p.units from pack p
        where p.size_set in (select distinct size_set from product join ({_GAME}) o using (option_id))""")
    packs = ordering.sort_frame(packs, [("size_set", "size_set"), "size_order"]).reset_index(drop=True)
    five_options = q(f"""
        with o as ({_GAME}) select count(*) as n from (
            select option_id from product join o using (option_id) group by 1 having count(*) = 5)""")["n"].iloc[0]
    return {"waves": waves, "launch": launch, "stores": stores, "size_units": sizes, "packs": packs,
            "five_size_options": int(five_options)}


# ---------------------------------------------------------------------------
# Lumoda's rule, U, clipping, the candidate set (from the world and the cache)
# ---------------------------------------------------------------------------


def arm_decision_summary(log: pd.DataFrame) -> pd.DataFrame:
    """The per-option summary of the arm's own decisions (the `policy` log, Ruling R17): arg0,
    U, total, shipped (packs), candidate (number of stores), at_cap."""
    k = log[log["arm"].to_numpy(dtype=bool)]
    g = k.groupby("arg0")
    return pd.DataFrame({"U": g["U"].first(), "total": g["total"].first(), "shipped": g["value"].sum(),
                         "candidate": g["index"].agg(lambda i: int((i >= 0).sum())),
                         "at_cap": g["at_cap"].first()}).reset_index()


def lookalike_levels(log: pd.DataFrame) -> dict[int, int]:
    """The hierarchy level (`level`, 0 = the finest; the order of `hierarchy` in
    `calibration.json`) the lookalike arm used per option in its own decisions → number of
    options. An option must have one level."""
    k = log[log["arm"].to_numpy(dtype=bool)]
    g = k.groupby("arg0")["level"]
    if (g.nunique() > 1).any():
        raise RuntimeError("lookalike: more than one hierarchy level in an option's decision")
    return {int(d): int(n) for d, n in g.first().value_counts().sort_index().items()}


def hold_summary(log: pd.DataFrame, w) -> dict:
    """The hold rate t in an arm's own decisions (per option; the `t` column of the policy
    log): min, max and the mean weighted by initial buy. The t_o the uncertainty arm actually
    applied (the `inputs` field of game.json is the knowledge of the process that ran it; the
    log is the run itself)."""
    k = log[log["arm"].to_numpy(dtype=bool)]
    t = k.groupby("arg0")["t"].first()
    a = np.asarray(w.initial_buy, dtype=float)[t.index.to_numpy()]
    return {"option": int(len(t)), "t_min": float(t.min()), "t_max": float(t.max()),
            "t_mean": float((t.to_numpy() * a).sum() / a.sum())}


def lumoda_rule(w, lumoda: engine.RunRecord, equal: engine.RunRecord) -> dict:
    """In the game options: the pack count of Lumoda's rule (initial buy × 0.70 ÷ pack units), U
    (from the equal arm's log; at t = 0 every arm sees the same U), the candidate set, the
    engine's clipping of Lumoda."""
    opt = source.game_options(w, SEASON)
    ids = w.options["option_id"].astype(str).to_numpy()
    pk = np.array([pack_units(w, int(o)) for o in opt], dtype=np.int64)
    rule = np.array([int(w.initial_buy[o] * constants.LUMODA_INITIAL_SHARE // p) for o, p in zip(opt, pk)],
                    dtype=np.int64)
    oz = arm_decision_summary(equal.logs["initial_allocation"]).set_index("arg0").reindex(opt)
    if oz["U"].isna().any():
        raise RuntimeError("share_equal: a game option without a decision in its log")
    U = oz["U"].to_numpy(dtype=np.int64)
    sizes = np.bincount(np.asarray(w.sku_option, dtype=np.int64), minlength=len(w.options))[opt]
    kt = engine.clip_table(lumoda, w)
    kt = kt[kt["option_id"].isin(set(ids[opt]))]
    pk_id = dict(zip(ids[opt], pk))
    clipped_packs = (kt["requested_packs"] - kt["shipped_packs"]).to_numpy(dtype=np.int64)
    clipped_units = int((clipped_packs * kt["option_id"].map(pk_id).to_numpy(dtype=np.int64)).sum())
    return {
        "option": int(len(opt)), "initial_buy": int(np.asarray(w.initial_buy, dtype=np.int64)[opt].sum()),
        "pack_units": sorted(set(pk.tolist())), "rule_packs": int(rule.sum()), "rule_units": int((rule * pk).sum()),
        "u_packs": int(U.sum()), "u_units": int((U * pk).sum()), "u_binding": int((U < rule).sum()),
        "u_above_rule": int((U > rule).sum()),
        "candidate_cells": int(oz["candidate"].sum()),
        "candidate_sku_cells": int((oz["candidate"].to_numpy() * sizes).sum()),
        "candidate_stores_mean": float(oz["candidate"].mean()),
        "candidate_stores_min": int(oz["candidate"].min()), "candidate_stores_max": int(oz["candidate"].max()),
        "clipped_options": int(kt["option_id"].nunique()), "clipped_cells": int(len(kt)),
        "clipped_packs": int(clipped_packs.sum()), "clipped_units": clipped_units,
    }


def rule_cells(lumoda: engine.RunRecord) -> pd.DataFrame:
    """The (option, physical store) cells of Lumoda's initial allocation, with the same
    definitions as the story choice (`story.cells`: initial units that arrived, share rank,
    28- / 14-day sales, plan rank)."""
    product = lumoda.table("product", ["product_id", "option_id", "model_name", "colour", "category",
                                       "season_code", "line"])
    sku = set(story._game_products(product, SEASON)["product_id"])
    initial = story.initial_table(lumoda.table("shipment", ["type", "destination", "product_id", "units",
                                                            "arrival_date"], sku), product)
    sales = story.sales_table(lumoda.table("sales", ["date", "store_id", "product_id", "units"], sku), product)
    empty = pd.DataFrame({"option_id": pd.Series([], dtype=str), "store_id": pd.Series([], dtype=str),
                          "units": pd.Series([], dtype=np.int64)})
    return story.cells(initial, sales, lumoda.table("store"), lumoda.table("store_plan"), empty)


def plan_table(lumoda: engine.RunRecord) -> pd.DataFrame:
    """The game season's store plan (physical stores): store_id, category, sales_target, rank."""
    plan, stores = lumoda.table("store_plan"), lumoda.table("store")
    rank = story.plan_rank(plan, stores, SEASON)
    p = plan[(plan["season_code"].astype(str) == SEASON).to_numpy()]
    p = pd.DataFrame({"store_id": p["store_id"].astype(str).to_numpy(),
                      "category": p["category"].astype(str).to_numpy(),
                      "sales_target": p["sales_target"].to_numpy(dtype=float)})
    return rank.merge(p, on=["store_id", "category"], how="left")


def independence(w, cmap, cache: Cache, base: str, names: list[str]) -> dict[str, bool | None]:
    """Is the primary demand of the early window (`metrics.early_cell_days`) equal cell-day by
    cell-day to the `base` run's (name → bool); a run that cannot be opened None. Also returns
    "_base": (rows, Σ demand)."""
    ref = metrics.early_cell_days(cache.open(base), w, cmap)
    out: dict = {"_base": (int(len(ref)), int(ref["demand"].sum()))}
    for name in names:
        try:
            k = cache.open(name)
        except RuntimeError:
            out[name] = None
            continue
        out[name] = bool(metrics.early_cell_days(k, w, cmap).equals(ref))
    return out


def cluster_check(run: engine.RunRecord, shares: dict | None, w) -> dict:
    """The check inputs of a cluster run's (path 0 or path p) log (module note). `shares` is
    its record in `cluster_shares.json` (the `share` identity, a list of `[option_id, store_id,
    share]`) or None."""
    par = run.meta.get("policies", {}).get("initial_allocation", {}).get("parameters", {})
    dictionary = {(str(o), str(m)): float(x) for o, m, x in (shares or {}).get("shares", [])}
    r = run.logs["initial_allocation"]
    r = r[r["arm"].to_numpy(dtype=bool) & (r["index"] >= 0).to_numpy()]
    oid = w.options["option_id"].astype(str).to_numpy()
    sid = w.stores["store_id"].astype(str).to_numpy()
    pairs = set(zip(oid[r["arg0"].to_numpy(dtype=np.int64)], sid[r["index"].to_numpy(dtype=np.int64)]))
    return {"class_name": run.meta.get("types", {}).get("initial_allocation"), "arm": par.get("arm"),
            "identity_run": par.get("early_demand"), "identity_log": (shares or {}).get("share"),
            "identity_dict": (OracleArm(None, None, early_demand=dictionary).parameters()["early_demand"]
                              if dictionary else None),
            "dict_pairs": len(dictionary), "candidate": len(pairs),
            "candidates_in_dict": sum(c in dictionary for c in pairs),
            "candidate_positive": sum(dictionary.get(c, 0.0) > 0 for c in pairs),
            "candidate_stores": len({m for _, m in pairs}),
            "level": sorted(int(d) for d in pd.unique(r["level"])), "fallback": int(r["fallback"].astype(bool).sum())}


def cluster_agreement(clusters_path: Path | None = None, decision_day=None) -> dict:
    """Path 0's clusters (`clusters.json`; `game.clusters_json_structures`) against the hidden
    segment: ARI and AMI per structure (over every store in scope and over the clustered ones
    only) and the stores where ML and the hidden segment diverge (the ML cluster's majority
    segment differs from the store's). Measurement only (the hidden segment).

    Order: the stores in canonical store-id order (`retail_analytics.order`, as the Turkish
    sorted its ids). The majority segment's tie-break follows the crosstab's columns: the
    hidden segment labels in the order of their Turkish names (`store_clustering.ordering.
    crosstab`, proved against glossary/hidden.tsv), as the Turkish `pd.crosstab` sorted them."""
    cl_game = _clustering("game")
    cl_metrics = _clustering("metrics")
    clusters_path = cl_game.CLUSTERS if clusters_path is None else clusters_path
    k = cl_game.read_clusters(clusters_path, measure=False)
    y = game.clusters_json_structures(decision_day or k["decision_day"], clusters_path)
    lb, hd = y["label"], y["label"]["hidden"].astype(str)
    clustered = ordering.sort_values(k["scope"]["clustered"], "store_id")
    out = {"structure": {}, "clustered": len(clustered), "candidate": int(len(hd)), "code": k.get("code"),
           "identity": {st: b["identity"] for st, b in y["info"].items() if not st.startswith("_")},
           "recommendation_identity": k["ml"]["identity"]}
    for st, e in lb.items():
        a, m = cl_metrics.ari_ami(e.astype(str), hd)
        a2, m2 = cl_metrics.ari_ami(e.astype(str).loc[clustered], hd.loc[clustered])
        out["structure"][st] = {"ari": a, "ami": m, "ari_clustered": a2, "ami_clustered": m2}
    ml = lb["ml"].astype(str)
    cl_ordering = _clustering("ordering")
    majority = cl_ordering.crosstab(ml.loc[clustered].to_numpy(), hd.loc[clustered].to_numpy()).idxmax(axis=1)
    out["diverging"] = [{"store_id": m, "ml": ml[m], "ml_majority": majority.get(ml[m]), "hidden": hd[m],
                         "new": m not in set(clustered)}
                        for m in ordering.sort_values(ml.index, "store_id") if majority.get(ml[m]) != hd[m]]
    return out


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


@dataclass
class ReportData:
    """Every input of the report (`prepare`)."""

    game: dict
    cal: dict
    choice: dict | None = None
    story: dict | None = None
    paths: dict | None = None
    demo: dict | None = None              # scenarios.build() (from today's cache)
    demo_file: dict | None = None         # the file on the site
    measure_code: str = ""
    valid: set = field(default_factory=set)            # measured in game.json and valid in the cache
    path_valid: set = field(default_factory=set)       # (path, short name)
    published: dict | None = None
    rule: dict | None = None
    cells: pd.DataFrame | None = None
    plan: pd.DataFrame | None = None
    independence: dict | None = None
    lookalike_level: dict | None = None   # the lookalike arm's hierarchy level per option → number of options
    uncertainty_t: dict | None = None     # the t_o summary in the uncertainty run's decisions
    path_independence: dict | None = None
    paths_code: str | None = None
    cluster_cal: dict | None = None       # output/cluster_calibration.json
    cluster_check: dict | None = None     # cluster run name (path 0 and p<p>_) → `cluster_check`
    cluster_agreement: dict | None = None  # `cluster_agreement` (path 0's clusters ↔ the hidden segment)
    opened: set = field(default_factory=set)
    missing: list = field(default_factory=list)
    draft: bool = False


def required_runs() -> list[str]:
    """Every name of the grid (path 0; `game.GRID`)."""
    return list(game.all_run_specs())


def prepare(output: Path = OUTPUT, cache: Path = CACHE, draft: bool = False,
            demo_target: Path = scenarios.TARGET) -> ReportData:
    """Reads and validates the inputs (module note). In final mode the first missing input is a
    `RuntimeError`."""
    missing: list[str] = []

    def absent(reason: str) -> None:
        if not draft:
            raise RuntimeError(reason)
        missing.append(reason)

    game_k = read_json(Path(output) / "game.json")
    cal = read_json(Path(output) / "calibration.json")
    if game_k is None or cal is None:
        raise RuntimeError("output/game.json or output/calibration.json missing: first the grid "
                           "(python -m initial_allocation.game)")
    v = ReportData(game=game_k, cal=cal, draft=draft, missing=missing, measure_code=game.measure_code())
    for name, file in (("choice", "choice.json"), ("story", "story.json"), ("paths", "paths.json"),
                       ("cluster_cal", game.CLUSTER_CALIBRATION_FILE)):
        setattr(v, name, read_json(Path(output) / file))
        if getattr(v, name) is None:
            absent(f"output/{file} missing")
    cluster_shares = read_json(Path(output) / game.CLUSTER_SHARES_FILE) or {}
    try:
        v.cluster_agreement = cluster_agreement()
    except (FileNotFoundError, ValueError, Missing) as e:
        absent(f"clusters.json: {e}")

    runs = game_k.get("runs", {})
    ob = Cache(runs, cache)
    for name in required_runs():
        if name not in runs:
            absent(f"{name}: no measured record in game.json (the grid has not finished)")
    for name, e in runs.items():
        problems = ob.problems(name)
        if e.get("measure_code") != v.measure_code:
            problems.append("measure code differs from today's")
        if problems:
            absent(f"{name}: " + "; ".join(problems))
        else:
            v.valid.add(name)

    con = source.connect()
    try:
        v.published = build_published(con)
    finally:
        con.close()

    if {"lumoda", "share_equal"} <= v.valid:
        w = engine.world("full")
        cmap = source.build_map(w)
        lum = ob.open("lumoda")
        v.rule = lumoda_rule(w, lum, ob.open("share_equal"))
        v.cells = rule_cells(lum)
        v.plan = plan_table(lum)
        if "share_lookalike_uncapped" in v.valid:
            v.lookalike_level = lookalike_levels(ob.open("share_lookalike_uncapped").logs["initial_allocation"])
        if "uncertainty" in v.valid:
            v.uncertainty_t = hold_summary(ob.open("uncertainty").logs["initial_allocation"], w)
        names = sorted((a for a in v.valid if a != "lumoda" and "same_as" not in runs[a]
                        and runs[a].get("group") in INDEPENDENCE_GROUPS), key=ordering.run_key)
        v.independence = independence(w, cmap, ob, "lumoda", names)
        v.cluster_check = {name: cluster_check(ob.open(name), cluster_shares.get(name), w)
                           for name in sorted(v.valid, key=ordering.run_key)
                           if runs[name].get("resolution", {}).get("arm") == "cluster" and "same_as" not in runs[name]}
        if v.paths is not None:
            v.path_independence, path_ob = {}, None
            for p in range(constants.PATH_COUNT):
                y = v.paths.get("paths", {}).get(str(p), {})
                for short in game.PATH_ARMS + game.PATH_CLUSTER_ARMS:
                    if short not in y.get("runs", {}):
                        absent(f"path {p} {short}: no measured record in paths.json (the paths have not finished)")
            for p, y in sorted(v.paths.get("paths", {}).items(), key=lambda x: int(x[0])):
                record = {k["name"]: k for k in y.get("runs", {}).values()}
                path_ob = Cache(record, cache, ob.current)
                for short, k in y.get("runs", {}).items():
                    problems = path_ob.problems(k["name"])
                    if k.get("measure_code") != v.measure_code:
                        problems.append("measure code differs from today's")
                    if problems:
                        absent(f"path {p} {short}: " + "; ".join(problems))
                    else:
                        v.path_valid.add((p, short))
                for short in game.PATH_CLUSTER_ARMS:
                    if int(p) > 0 and (p, short) in v.path_valid:
                        name = y["runs"][short]["name"]
                        v.cluster_check[name] = cluster_check(path_ob.open(name), cluster_shares.get(name), w)
                if int(p) > 0 and {(p, "lumoda"), (p, "oracle")} <= v.path_valid:
                    lumoda_name, oracle_name = y["runs"]["lumoda"]["name"], y["runs"]["oracle"]["name"]
                    v.path_independence[p] = independence(w, cmap, path_ob, lumoda_name, [oracle_name])[oracle_name]
                ob.opened |= {f"p{p}:{a}" for a in path_ob.opened}
            try:
                v.paths_code = paths_module.code_digest()
            except ImportError as e:        # the digest covers the Store Clustering package (paths.py)
                absent(f"paths code digest: {e}")
    else:
        absent("lumoda / share_equal not valid: RULE, DATA's U and the oracle's independence cannot be printed")

    try:
        v.demo = scenarios.build(game_k, cache=cache, version="report")
    except RuntimeError as e:
        absent(f"demo: {e}")
    v.demo_file = read_json(demo_target)
    if v.demo_file is None:
        absent(f"demo file missing ({Path(demo_target).name}): first `python scenarios.py`")
    v.opened = set(ob.opened)
    return v
