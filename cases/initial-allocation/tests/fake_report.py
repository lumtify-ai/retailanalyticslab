"""The fake inputs of test_report: a complete `report_b.ReportData` example whose conservation
checks hold (no real data, no runs). The numbers are invented; they test only the report's format,
sections and checks. The same numbers as the Turkish `tests/sahte_rapor.py` (ids and labels in
English), so the two fake reports can be compared line by line.

Two stand-ins (`install`, called by test_report's fixture):

    game.EXISTING_KEYS       the Turkish edition holds its own run's five keys there; the English
                             one is empty until the first English run (game.py). The fake data
                             gives the five runs fake keys and puts them there, so the report's
                             "the key of the existing run did not change" checks run.
    store_clustering         the English port of the Store Clustering case is not installed yet;
                             a stub with the two constants the report reads (the calibration
                             decision day and the cluster share hierarchy, the Turkish values)
                             stands in for it when the real package is missing.
"""

import copy
import dataclasses
import importlib.util
import sys
import types

import numpy as np
import pandas as pd

import report_b
import scenarios
from initial_allocation import constants, game

U_UNITS = 824_165
CLIPPED = 14_357
CAP_LEFT = 100_000
MATCHED_T = round(CAP_LEFT / U_UNITS, 3)          # matched hold-back: the share the capped arm left in the DC
CAL = {
    "season": "SS24", "decision_day": "2024-02-09", "min_count": 80, "cap": True, "gamma": 2.0, "tbar": 0.3,
    "uncertainty_base": "forecast", "uncertainty_measure": "lookalike_forecast_divergence",
    "uncertainty_spearman": 0.1067, "source": "forecast", "at_grid_edge": ["min_count"],
    "gamma_availability_range_pts": 0.0316, "gamma_leftover_range_pts": 0.1756, "gamma_threshold_pts": 0.3,
    "hierarchy": [["subcategory", "price_segment", "fit"], ["subcategory", "price_segment"], ["subcategory"],
                  ["category"], []],
    "forecast_parameters": {"num_leaves": 63, "learning_rate": 0.05, "n_estimators": 400, "min_child_samples": 100},
    "offline": [
        {"stage": "base", "candidate": "lumoda", "wape": 0.2363, "n_option": 210, "chosen": False, "min_count": None,
         "num_leaves": None, "min_child_samples": None, "spearman": None},
        {"stage": "base", "candidate": "equal", "wape": 0.2924, "n_option": 210, "chosen": False, "min_count": None,
         "num_leaves": None, "min_child_samples": None, "spearman": None},
        {"stage": "lookalike", "candidate": "min_count=40", "wape": 0.2350, "n_option": 210, "chosen": False,
         "min_count": 40.0, "num_leaves": None, "min_child_samples": None, "spearman": None},
        {"stage": "lookalike", "candidate": "min_count=80", "wape": 0.2347, "n_option": 210, "chosen": True,
         "min_count": 80.0, "num_leaves": None, "min_child_samples": None, "spearman": None},
        {"stage": "forecast", "candidate": "63/100", "wape": 0.1968, "n_option": 210, "chosen": True,
         "min_count": None, "num_leaves": 63.0, "min_child_samples": 100.0, "spearman": None},
        {"stage": "forecast", "candidate": "31/100", "wape": 0.1973, "n_option": 210, "chosen": False,
         "min_count": None, "num_leaves": 31.0, "min_child_samples": 100.0, "spearman": None},
        {"stage": "uncertainty", "candidate": "lookalike_spread", "wape": None, "n_option": 210, "chosen": False,
         "min_count": None, "num_leaves": None, "min_child_samples": None, "spearman": -0.03},
        {"stage": "uncertainty", "candidate": "lookalike_level", "wape": None, "n_option": 210, "chosen": False,
         "min_count": None, "num_leaves": None, "min_child_samples": None, "spearman": None},
        {"stage": "uncertainty", "candidate": "lookalike_forecast_divergence", "wape": None, "n_option": 210,
         "chosen": True, "min_count": None, "num_leaves": None, "min_child_samples": None, "spearman": 0.1067},
    ],
    "simulation": [
        {"name": "lumoda", "availability": 73.05, "season_end_leftover_pct": 24.17, "chosen": False, "t_min": None},
        {"name": "cal_lookalike_capped", "availability": 74.89, "season_end_leftover_pct": 23.18, "chosen": False,
         "t_min": None},
        {"name": "cal_lookalike_uncapped", "availability": 73.18, "season_end_leftover_pct": 24.37, "chosen": False,
         "t_min": None},
        {"name": "cal_forecast_capped", "availability": 75.54, "season_end_leftover_pct": 24.55, "chosen": True,
         "t_min": None},
        {"name": "cal_forecast_uncapped", "availability": 74.24, "season_end_leftover_pct": 23.76, "chosen": False,
         "t_min": None},
        {"name": "cal_uncertainty_g2", "availability": 75.73, "season_end_leftover_pct": 24.32, "chosen": True,
         "t_min": 0.04, "t_max": 0.58},
    ],
}

# Fake keys for the five runs `game.EXISTING_KEY_RUNS` (the Turkish fake used the real Turkish keys)
EXISTING_KEYS = {name: f"{i:02d}" + "e" * 62 for i, name in enumerate(game.EXISTING_KEY_RUNS)}
# The stub of the Store Clustering port: the Turkish `kumeleme.sabitler.KAL_KARAR_GUNU` and
# `kumeleme.kume_payi.HIYERARSI`, in English
CLUSTERING_DECISION_DAY = pd.Timestamp("2024-02-09")
CLUSTERING_HIERARCHY = (("subcategory", "price_segment", "fit"), ("subcategory", "price_segment"), ("subcategory",),
                        ("category",), ())


def install(monkeypatch) -> None:
    """The stand-ins of the module note."""
    monkeypatch.setattr(game, "EXISTING_KEYS", dict(EXISTING_KEYS))
    if importlib.util.find_spec(report_b.CLUSTERING_PACKAGE) is None:
        pkg = types.ModuleType(report_b.CLUSTERING_PACKAGE)
        pkg.__path__ = []
        cons = types.ModuleType(f"{report_b.CLUSTERING_PACKAGE}.constants")
        cons.CALIBRATION_DECISION_DAY = CLUSTERING_DECISION_DAY
        share = types.ModuleType(f"{report_b.CLUSTERING_PACKAGE}.cluster_share")
        share.HIERARCHY = CLUSTERING_HIERARCHY
        pkg.constants, pkg.cluster_share = cons, share
        for m in (pkg, cons, share):
            monkeypatch.setitem(sys.modules, m.__name__, m)


def _metrics(i: int) -> dict:
    """Every metric field; i gives small differences from run to run."""
    o = {"availability": 68.97698 + 0.137 * i, "availability_first4": 96.4695 + 0.01 * i, "demand_units": 1_602_767.0,
         "sales_units": 1_040_137.0 + 1000 * i, "lost_sales_rate": 35.1037 - 0.1 * i, "substitution_share": 26.84,
         "permanent_loss_rate": 25.68, "total_goods": 1_515_866.0, "rpt_units": 343_680.0 + 500 * i,
         "leftover_store_units": 147_142.0, "leftover_dc_units": 152_556.0, "leftover_dc_extra_units": 489.0,
         "season_end_leftover_pct": 19.7707 - 0.11 * i, "initial_allocation_units": float(U_UNITS),
         "replenishment_units": 370_692.0 + 100 * i, "manual_transfer_units": 3551.0,
         "full_price_str": 52.6934 + 0.07 * i,
         "markdown_try_physical": 39_176_516.53, "markdown_try_online": 9_956_615.02,
         "markdown_try": 49_133_131.55 - 1000 * i,
         "gross_profit_try_physical": 462_538_117.09, "gross_profit_try_online": 71_894_987.97,
         "gross_profit_try": 534_433_105.06 + 10_000 * i, "online_sales": 237_708.0 + 10 * i,
         "share_wape": 0.2347 - 0.003 * i,
         "initial_cells": 5351.0, "sitting_cells": 1065.0, "fast_sellout_cells": 230.0, "clipped_units": 0.0,
         "cap_binding": 0.0, "cap_left_units": 0.0, "options_without_candidates": 0.0, "in_stock_pair_days": 665_135.0,
         "broken_pair_share_pct": 25.27, "size_loss_share": 42.31 - 0.2 * i, "sold_out_cell_pct": 80.92}
    for b, (d, a, t) in enumerate(((0.0, 1.76, 25.7), (9.08, 10.7, 8.4), (37.49, 38.6, 9.7), (58.33, 59.07, 31.1),
                                   (16.64, 18.12, 25.06)), start=1):
        o.update({f"left_in_dc_size_{b}": d, f"left_from_buy_size_{b}": a, f"first_sold_out_size_{b}": t})
    return o


def _choice() -> dict:
    return {"arm": "forecast", "cap": False, "name": "share_forecast_uncapped", "threshold_pts": 0.3,
            "rule": "rule text",
            "candidates": [{"name": "share_lookalike_uncapped", "arm": "lookalike", "availability": 69.51,
                            "season_end_leftover_pct": 19.65},
                           {"name": "share_forecast_uncapped", "arm": "forecast", "availability": 70.41,
                            "season_end_leftover_pct": 17.74}]}     # Ruling R43: the uncapped best


def _runs(choice: dict) -> dict:
    runs = {}
    for i, (block, specs) in enumerate(game.GRID.items()):
        for j, k in enumerate(specs):
            if k.hold_source is not None:                  # matched hold-back: the t run_all resolves
                k = dataclasses.replace(k, hold=MATCHED_T)
            c = game.resolve(k, CAL, choice)
            o = _metrics(len(runs))
            if c["arm"] == "lumoda":
                o["clipped_units"] = float(CLIPPED)
            elif c["cap"]:
                o["cap_left_units"], o["initial_allocation_units"] = float(CAP_LEFT), float(U_UNITS - CAP_LEFT)
                o["cap_binding"] = 4000.0
            if c["hold"]:
                o["initial_allocation_units"] = float(round(U_UNITS * (1 - c["hold"])))
                o["cap_left_units"] = 0.0
            if c["arm"] == "uncertainty":
                o["initial_allocation_units"] = float(round(U_UNITS * 0.7))
            if c["schedule"]:
                o["rpt_units"], o["total_goods"] = 343_680.0, 1_515_866.0
            key = EXISTING_KEYS.get(k.name, f"{len(runs):04d}" + "a" * 60)
            runs[k.name] = {"group": block, "run_spec": {"name": k.name}, "resolution": c,
                            "signature": game.signature(c), "key": key, "measure_code": "measure", "metrics": o}
    runs["lumoda_scheduled"]["metrics"] = copy.deepcopy(runs["lumoda"]["metrics"])
    for name, base in (("hold_best_t00", "share_forecast_uncapped"), ("demo_forecast_t15", "hold_best_t15"),
                       ("demo_forecast_t30", "hold_best_t30")):
        runs[name] = {**runs[base], "group": runs[name]["group"], "same_as": base}
    return runs


def _cells() -> pd.DataFrame:
    """The fake cells of Lumoda's initial allocation: the scene option (overflowing, sold out) + filler
    (5,351 in all)."""
    scene = pd.DataFrame({
        "option_id": ["MDL0553-IND"] * 3, "name": ["Bodycon Dress Indigo"] * 3,
        "category": ["Dresses & Jumpsuits"] * 3,
        "store_id": ["S029", "S069", "S001"], "units": [448, 112, 3808],
        "arrival": pd.to_datetime(["2025-03-17"] * 3), "store_name": ["Izmir 4", "Erzurum 2", "Istanbul 1"],
        "veli": [True, True, False], "sales_28": [33, 228, 1000], "sales_14": [16, 102, 3000],
        "plan_rank": [1, 24, 2]})
    n = 5351 - 3
    rng = np.random.default_rng(0)
    units = rng.integers(50, 300, n)
    filler = pd.DataFrame({
        "option_id": [f"O{i % 207:03d}" for i in range(n)], "name": "Product", "category": "Tops",
        "store_id": [f"S{i // 207:03d}" for i in range(n)], "units": units, "arrival": pd.Timestamp("2025-02-10"),
        "store_name": "Store", "veli": True, "sales_28": (units * 0.5).astype(int), "sales_14": (units * 0.3).astype(int),
        "plan_rank": 5})
    sitting = 1065 - 1                                                  # the overflowing store in the scene sits
    filler.loc[: sitting - 1, "sales_28"] = 0
    fast = 230 - 1                                                      # the sold-out store in the scene is fast
    sel = slice(sitting, sitting + fast - 1)
    filler.loc[sel, "sales_14"] = filler.loc[sel, "units"]
    filler.loc[sel, "sales_28"] = filler.loc[sel, "units"]
    h = pd.concat([scene, filler], ignore_index=True)
    g = h.groupby("option_id")["units"]
    h["total"], h["store_count"] = g.transform("sum"), g.transform("size")
    h["share_rank"] = g.rank(method="min", ascending=False).astype(np.int64)
    h["arm_units"] = 0
    return h


def _story(runs: dict) -> dict:
    a = {"option_id": "MDL0553-IND", "name": "Bodycon Dress Indigo", "category": "Dresses & Jumpsuits",
         "overflow_store_id": "S029", "overflow_store": "Izmir 4", "sellout_store_id": "S069",
         "sellout_store": "Erzurum 2",
         "overflow_initial_units": 448, "overflow_sales_28": 33, "sellout_initial_units": 112, "sellout_sales_14": 102,
         "overflow_plan_rank": 1, "arm_overflow_units": 70, "arm_sellout_units": 364, "sitting": 415,
         "sellout_ratio": 102 / 112, "overflow_share": 448 / 4368, "sellout_share": 112 / 4368, "total": 4368,
         "store_count": 3}
    return {"arm": {"arm": "forecast", "name": "share_forecast_uncapped"}, "step": 0,
            "source": {a: {"name": name, "folder": f"{name}_{runs[name]['key'][:20]}", "key": runs[name]["key"],
                           "key_source": "output/game.json", "same_as": None}
                       for a, name in (("lumoda", "lumoda"), ("arm", "share_forecast_uncapped"))},
            "scene": {"relaxed": []}, "detail": a, "candidate_counts": [1, 4, 6, 7, 9],
            "alternative_scene": {"option_id": "MDL0564-TER", "name": "Regular Fit Shirt Terracotta", "step": 1,
                                  "relaxed": ["1: in 28 days sales ≤ 20%"], "overflow_store": "Antalya 3",
                                  "overflow_initial_units": 539, "overflow_sales_28": 63, "overflow_plan_rank": 2,
                                  "arm_overflow_units": 189, "sellout_store": "Van 2", "sellout_initial_units": 140,
                                  "sellout_sales_14": 162, "arm_sellout_units": 322}}


HIERARCHY = CAL["hierarchy"]
CLUSTER_CHOICE = {"k2": (0, 80), "k1": (3, 3), "k3": (2, 10), "ml": (0, 40), "hidden": (3, 20)}
CLUSTER_SIZES = {"k2": [35, 20, 14], "k1": [20, 14, 10, 9, 8, 4, 4], "k3": [11, 9, 8, 7, 6, 6, 5, 5, 4, 3, 3, 2],
                 "ml": [32, 14, 9, 7, 7], "hidden": [32, 14, 9, 7, 7]}


def _clustering(structure: str, source: str) -> dict:
    b = {"source": source, "identity": f"{structure}identity" + "c" * 50, "stores": 69,
         "group": len(CLUSTER_SIZES[structure]), "sizes": CLUSTER_SIZES[structure]}
    if structure == "ml":
        b.update(family="S1", method="kmeans", k=5, recommendation_identity="ef31468e311a" + "d" * 52,
                 new_assignment={"S027": 1, "S041": 0})
    return b


def _cluster_inputs(structure: str, source: str, share: str) -> dict:
    start, min_count = CLUSTER_CHOICE[structure]
    return {"start": start, "min_count": min_count,
            "level_full": {str(start): 120, "4": 90} if start < 4 else {"4": 210},
            "median_scaled": {"S027": 0.97, "S041": 1.02}, "unlabelled_candidates": [], "share": share,
            "pairs": 5354, "zero_share": 0, "clustering": _clustering(structure, source)}


def _cluster_cal() -> dict:
    table = [{"structure": st, "start": b_, "min_count": e, "wape": 0.24 - 0.001 * b_ + 0.0001 * i, "n_option": 210,
              "level": {}, "level_full": {str(b_): 210}, "unlabelled_candidates": 1}
             for st in CLUSTER_CHOICE for b_ in range(5) for i, e in enumerate((3, 5, 10, 20, 40, 80))]
    return {"season": "SS24", "decision_day": "2024-02-09", "closed_seasons": ["SS23"],
            "grid": {"start": [0, 1, 2, 3, 4], "min_count": [3, 5, 10, 20, 40, 80]}, "hierarchy": HIERARCHY,
            "rule": "the smallest share WAPE per structure",
            "choice": {st: {"start": b_, "min_count": e, "wape": min(r["wape"] for r in table if r["structure"] == st),
                            "hierarchy": HIERARCHY[b_:], "at_grid_edge": False}
                       for st, (b_, e) in CLUSTER_CHOICE.items()},
            "clusters": {st: _clustering(st, "rebuilt (2024-02-09)") for st in CLUSTER_CHOICE}
            | {"_scope": {"decision_day": "2024-02-09", "candidate": 69, "clustered": 68, "new": ["S021"]}},
            "table": table}


def _cluster_check(share: str) -> dict:
    return {"class_name": "initial_allocation.policy.OracleArm", "arm": "oracle", "identity_run": share,
            "identity_log": share, "identity_dict": share, "dict_pairs": 5400, "candidate": 5354,
            "candidates_in_dict": 5354, "candidate_positive": 5354, "candidate_stores": 69, "level": [-1],
            "fallback": 0}


def _paths(runs: dict) -> dict:
    paths = {}
    for p in range(constants.PATH_COUNT):
        k = {}
        for short, s_ in game.path_list(p, CAL):
            if p == 0:
                e = runs[s_.name]
                k[short] = {"name": s_.name, "key": e["key"], "measure_code": "measure", "metrics": e["metrics"],
                            "resolution": e["resolution"]}
            else:
                o = _metrics(p + len(k))
                o["demand_units"] += 100 * p                      # the path's customer flow differs
                k[short] = {"name": s_.name, "key": f"p{p}{short}" + "b" * 50, "measure_code": "measure",
                            "metrics": o, "resolution": game.resolve(s_, CAL, None)}
            if s_.arm == "cluster":
                g = _cluster_inputs(s_.cluster, "clusters.json" if p == 0 else "rebuilt (2025-02-07)",
                                    f"share_{s_.name}")
                k[short]["cluster"] = {a: g[a] for a in ("start", "min_count", "share", "pairs", "zero_share",
                                                         "clustering")}
        paths[str(p)] = {"code": "pathcode", "done": True, "demand_seed": game.demand_seed(p), "runs": k,
                         "inputs": {"learning_rows": 15859, "decision_day": "2025-02-07",
                                    "source": "published" if p == 0 else k["lumoda"]["key"],
                                    "index": f"index{p}", "forecaster": f"forecaster{p}"}}
    return {"n": constants.PATH_COUNT, "base": constants.DEMAND_SEED_BASE, "arms": list(game.PATH_ARMS),
            "paths": paths}


def _demo(runs: dict) -> dict:
    dmap = game.demo_map(runs, CAL)
    res = {}
    for p in scenarios.SHARES:
        for t in scenarios.HOLDS:
            o = runs[dmap[p][scenarios.map_key(t)]]["metrics"]
            res[scenarios.key(p, t)] = {"summary": {m: scenarios.round_to(o[metric], d) for m, (metric, d) in
                                                    scenarios.SUMMARY_METRICS.items()}, "rows": []}
    return {"version": "report", "parameters": scenarios.PARAMETERS, "results": res}


def full_data() -> report_b.ReportData:
    choice = _choice()
    runs = _runs(choice)
    mh = {f"matched_{k}": {"source": f"share_{k}_capped", "key": runs[f"share_{k}_capped"]["key"], "hold": MATCHED_T,
                           "raw": CAP_LEFT / U_UNITS, "u_units": U_UNITS, "shipped_units": U_UNITS - CAP_LEFT}
          for k in ("lookalike", "forecast")}
    game_k = {"runs": runs, "uncertainty_gamma": 2.0, "matched_hold": mh, "demo": game.demo_map(runs, CAL),
              "inputs": {"uncertainty": {"measure": "lookalike_forecast_divergence", "gamma": 2.0, "t_min": 0.04,
                                         "t_max": 0.57, "t_mean": 0.3},
                         "cluster": {s_.cluster: _cluster_inputs(s_.cluster, "clusters.json", f"share_{s_.name}")
                                     for s_ in game.GRID["cluster"]}},
              "cluster_calibration": {"season": "SS24", "decision_day": "2024-02-09", "choice": _cluster_cal()["choice"]}}
    published = {
        "waves": pd.DataFrame({"wave": [1, 2, 3], "options": [66, 75, 69], "initial_buy": [421290, 430550, 346450],
                               "delivered": [421290, 430550, 346450], "initial_allocation": [289439, 296319, 238407],
                               "most_stores": [39, 35, 30]}),
        "launch": pd.DataFrame({"wave": [1, 2, 3],
                                "launch_date": pd.to_datetime(["2025-02-10", "2025-03-17", "2025-04-21"]),
                                "markdown_start": pd.to_datetime(["2025-06-30"] * 3),
                                "exit_date": pd.to_datetime(["2025-08-25"] * 3)}),
        "stores": pd.DataFrame({"store_id": [f"S{i:03d}" for i in range(69)], "istanbul": [i < 12 for i in range(69)]}),
        "size_units": pd.DataFrame({"size_order": [1, 2, 3, 4, 5], "units": [100, 220, 320, 240, 120]}),
        "packs": pd.DataFrame({"size_set": ["Women's Alpha"] * 5 + ["One Size"], "size_order": [1, 2, 3, 4, 5, 1],
                               "units": [1, 2, 2, 1, 1, 6]}),
        "five_size_options": 193,
    }
    rule = {"option": 210, "initial_buy": 1_198_290, "pack_units": [6, 7], "rule_packs": 120_054,
            "rule_units": U_UNITS + CLIPPED, "u_packs": 118_003, "u_units": U_UNITS, "u_binding": 177, "u_above_rule": 0,
            "candidate_cells": 5354, "candidate_sku_cells": 25162, "candidate_stores_mean": 25.5,
            "candidate_stores_min": 16, "candidate_stores_max": 39, "clipped_options": 177, "clipped_cells": 1791,
            "clipped_packs": 2051, "clipped_units": CLIPPED}
    plan = pd.DataFrame({"store_id": ["S029", "S069", "S001"], "category": ["Dresses & Jumpsuits"] * 3,
                         "rank": [1, 24, 2], "sales_target": [18132.0, 4631.0, 15000.0]})
    valid = set(runs)
    pl = _paths(runs)
    demo = _demo(runs)
    ind = {"_base": (358179, 697107)}
    ind.update({a: True for a, e in runs.items() if e["group"] in ("share", "fixed_schedule") and a != "lumoda"})
    return report_b.ReportData(
        game=game_k, cal=copy.deepcopy(CAL), choice=choice, story=_story(runs), paths=pl, demo=demo,
        demo_file=copy.deepcopy(demo), measure_code="measure", valid=valid,
        path_valid={(p, k) for p, y in pl["paths"].items() for k in y["runs"]}, published=published,
        rule=rule, cells=_cells(), plan=plan, independence=ind, lookalike_level={1: 10, 3: 133, 4: 67},
        uncertainty_t={"option": 210, "t_min": 0.04, "t_max": 0.57, "t_mean": 0.3},
        path_independence={str(p): True for p in range(1, constants.PATH_COUNT)}, paths_code="pathcode",
        opened={"lumoda", "share_equal"}, cluster_cal=_cluster_cal(),
        cluster_check={name: _cluster_check(f"share_{name}") for name in [s_.name for s_ in game.GRID["cluster"]] + [
            k["name"] for p, y_ in pl["paths"].items() if int(p) > 0
            for short, k in y_["runs"].items() if short in game.PATH_CLUSTER_ARMS]},
        cluster_agreement={"candidate": 69, "clustered": 67, "code": "code",
                           "identity": {st: _clustering(st, "clusters.json")["identity"] for st in CLUSTER_CHOICE},
                           "recommendation_identity": _clustering("ml", "clusters.json")["recommendation_identity"],
                           "structure": {st: {"ari": a, "ami": a, "ari_clustered": a2, "ami_clustered": a2}
                                         for st, a, a2 in (("k2", 0.03, 0.035), ("k1", 0.2, 0.209), ("k3", 0.1, 0.104),
                                                           ("ml", 0.96, 1.0), ("hidden", 1.0, 1.0))},
                           "diverging": [{"store_id": "S027", "ml": "1", "ml_majority": "metro_young",
                                          "hidden": "anatolian_family", "new": True}]})


def break_(v: report_b.ReportData, breaking: str) -> None:
    """Breaks one conservation check of `full_data()`."""
    k = v.game["runs"]
    if breaking == "scheduled_differs":
        k["lumoda_scheduled"]["metrics"]["availability"] += 1e-6
    elif breaking == "fixed_rpt_differs":
        k["fixed_equal"]["metrics"]["rpt_units"] += 7
    elif breaking == "demo_file_differs":
        v.demo_file["results"]["equal|15"]["summary"]["availability"] += 0.1
    elif breaking == "sales_exceed_demand":
        k["share_equal"]["metrics"]["sales_units"] = k["share_equal"]["metrics"]["demand_units"] + 1
    elif breaking == "path0_key_differs":
        v.paths["paths"]["0"]["runs"]["equal"]["key"] = "x" * 64
    elif breaking == "matched_source_differs":
        v.game["matched_hold"]["matched_forecast"]["key"] = "y" * 64
    elif breaking == "matched_goods_differ":
        k["matched_lookalike"]["metrics"]["initial_allocation_units"] -= 10_000
    elif breaking == "path_inputs_from_path0":
        v.paths["paths"]["3"]["inputs"]["source"] = "published"
    elif breaking == "story_source_differs":
        v.story["source"]["lumoda"]["key"] = "other"
    elif breaking == "cluster_clipped":
        k["cluster_ml"]["metrics"]["clipped_units"] = 12.0
    elif breaking == "cluster_goods_differ":
        k["cluster_k2"]["metrics"]["initial_allocation_units"] -= 70
    elif breaking == "cluster_share_identity_differs":
        v.cluster_check["cluster_k1"]["identity_dict"] = "other"
    elif breaking == "cluster_candidate_missing":
        v.cluster_check["cluster_hidden"]["candidates_in_dict"] -= 1
    elif breaking == "cluster_calibration_differs":
        v.game["inputs"]["cluster"]["ml"]["min_count"] = 3
    elif breaking == "existing_key_differs":
        k["share_forecast_uncapped"]["key"] = "z" * 64
    elif breaking == "cluster_k1_on_path":
        y3 = v.paths["paths"]["3"]["runs"]
        y3["cluster_k1"] = copy.deepcopy(y3["cluster_ml"])
    elif breaking == "path_cluster_k3_from_path0":
        v.paths["paths"]["2"]["runs"]["cluster_k3"]["cluster"]["clustering"]["source"] = "clusters.json"
    elif breaking == "cluster_k3_clipped":
        k["cluster_k3"]["metrics"]["clipped_units"] = 5.0
    elif breaking == "cluster_clusters_stale":
        v.cluster_agreement["identity"]["k1"] = "new" + "e" * 60
    elif breaking == "cluster_calibration_stale":
        v.game["cluster_calibration"]["choice"]["ml"]["min_count"] = 5
    elif breaking == "cluster_calibration_decision_day":
        v.cluster_cal["decision_day"] = "2024-02-16"
    elif breaking == "path_cluster_candidate_missing":
        v.cluster_check["p2_cluster_ml"]["candidate_positive"] -= 1
    elif breaking == "path_cluster_goods_differ":
        v.paths["paths"]["3"]["runs"]["cluster_hidden"]["metrics"]["initial_allocation_units"] += 7
    else:
        raise ValueError(breaking)


def empty_data(draft: bool = False, missing: list | None = None) -> report_b.ReportData:
    return report_b.ReportData(game={"runs": {}}, cal={}, draft=draft, missing=list(missing or []), opened={"x"})
