"""Fake inputs for the report and demo tests: `game.json`, `analysis.json`, `story.json`, `clusters.json` (no real
data, no runs). Four stores (S1, S2 large; S3 medium; S4 small), two five-size options and an accessory; the
grid's 23 records (`game.grid_list`), pm_12 → p3_12 and p2_raw → p2 aliased. Every conservation check holds;
the tests break one field.

`write(tmp_path, ...)` writes the inputs to disk (the runs' cache `meta.json` files and the demo file
included) and returns the keyword arguments of `report.prepare`.

Ported from the Turkish `tests/sahte_rapor.py`: the same numbers; ids and labels are the glossary's English
for the Turkish ones (store ids M1 → S1, the profiles buyuk / kucuk / orta → large / small / medium, the K
values magaza / sabit → store / fixed, `Kadın Harf` → `Women's Alpha`, `İstanbul` → `Istanbul`, the arm
`dogrulama` → `validation`, run names y<p>_ → path<p>_), so that the fake-report parity can compare the
Turkish report of the Turkish fake inputs with the English report of these, line by line. Dict orders follow
the Turkish ones (the profile counts large, small, medium as buyuk, kucuk, orta).
"""

import copy
import json
from pathlib import Path

import scenarios
from size_and_pack import game

MEASURE = "o" * 64
ANALYSIS = "a" * 64
STORY = "h" * 64
STORES = ("S1", "S2", "S3", "S4")
PROFILE = {"S1": "large", "S2": "large", "S3": "medium", "S4": "small"}
PATTERNS = {"p1": ["1-1-2-2-1"], "p2": ["1-1-2-2-1", "1-2-2-1-1"], "p1_12": ["1-3-4-3-1"],
            "p3_12": ["1-2-3-4-2", "1-3-4-3-1", "2-3-4-2-1"], "pm_12": ["1-2-3-4-2", "1-3-4-3-1", "2-3-4-2-1"],
            "p2_raw": ["1-1-2-2-1", "1-2-2-1-1"], "p2_12": ["1-2-4-3-2", "2-3-4-2-1"], "p1_14": ["2-2-4-4-2"]}
ASSIGNMENT = {"p1": dict.fromkeys(STORES, "1-1-2-2-1"),
              "p2": {"S1": "1-1-2-2-1", "S2": "1-1-2-2-1", "S3": "1-1-2-2-1", "S4": "1-2-2-1-1"},
              "p1_12": dict.fromkeys(STORES, "1-3-4-3-1"),
              "p3_12": {"S1": "1-2-3-4-2", "S2": "1-2-3-4-2", "S3": "1-3-4-3-1", "S4": "2-3-4-2-1"}}
ASSIGNMENT["pm_12"] = ASSIGNMENT["p3_12"]
ASSIGNMENT["p2_12"] = {"S1": "1-2-4-3-2", "S2": "1-2-4-3-2", "S3": "1-2-4-3-2", "S4": "2-3-4-2-1"}
ASSIGNMENT["p1_14"] = dict.fromkeys(STORES, "2-2-4-4-2")
ASSIGNMENT["p2_raw"] = ASSIGNMENT["p2"]
K_VALUE = {"p1": 1, "p2": 2, "p1_12": 1, "p3_12": 3, "pm_12": "store", "p2_raw": 2, "p2_12": 2, "p1_14": "fixed"}
# arm → difference from Lumoda in (first-4-weeks availability, size loss, broken sets, gross profit)
EFFECT = {"validation": (0, 0, 0, 0), "p1": (0.31, -1.2, -2.0, 50_000), "p2": (0.42, -1.5, -2.2, 70_000),
          "p1_12": (0.2, -4.0, -3.0, 300_000), "p3_12": (0.5, -6.0, -3.5, 350_000),
          "p2_12": (0.4, -5.0, -3.2, 320_000), "p1_14": (0.25, -2.0, -2.4, 90_000)}


def metrics(arm: str, path: int) -> dict:
    d4, sl, br, gp = EFFECT[arm]
    o = {"availability": 69.0 + 0.1 * path + d4 / 3, "availability_first4": 80.0 + 0.1 * path + d4,
         "size_loss_share": 45.0 + 0.2 * path + sl, "broken_pair_share_pct": 31.0 + br,
         "size_loss_share_first4": 40.04 + 0.2 * path + sl, "broken_pair_share_pct_first4": 30.0 + br,
         "season_end_leftover_pct": 20.0 - sl / 10,
         "full_price_str": 50.0 - sl / 10, "lost_sales_rate": 30.0, "gross_profit_try": 100_000_000.0 + 1_000 * path + gp,
         "markdown_try": 1_000.0,
         "initial_allocation_units": 7_000.0 if arm in ("validation", "p1", "p2") else 7_012.0,
         "replenishment_units": 500.0, "sold_out_cell_pct": 70.0, "demand_units": 10_000.0 + path,
         "clipped_units": 100.0 if arm == "validation" else 0.0, "clipped_options": 2.0 if arm == "validation" else 0.0}
    o |= {f"first_sold_out_size_{b}": (10.0, 15.0, 5.0, 30.0, 40.0)[b - 1] for b in range(1, 6)}
    return o


def game_record() -> dict:
    runs = {}
    for path, arm in game.grid_list("all"):
        name = game.run_name(path, arm)
        base = {"pm_12": "p3_12", "p2_raw": "p2"}.get(arm, arm)
        k = game.ARMS[arm]
        e = {"name": name, "path": path, "arm": arm, "pack_units": k.units,
             "K": None if arm == "validation" else K_VALUE[arm],
             "patterns": ["1-2-2-1-1"] if arm == "validation" else list(PATTERNS[arm]),
             "assignment": None if arm == "validation" else dict(ASSIGNMENT[arm]), "key": f"{name:_<20}" + "k" * 44,
             "measure_code": MEASURE, "demand_seed": None if path == 0 else 20261019 + path,
             "metrics": metrics(base, path), "conservation": {"cells": 8, "diff_cells": 0, "diff_units": 0, "net_diff_units": 0},
             "same_goods": None if arm == "validation" else True,
             "pre_check": {"options": 0, "option_sizes": 0, "excess_units": 0, "checked_options": 2}}
        if k.units == 12:
            e["conversion"] = {"lumoda_units": 7_000, "arm_units": 7_012, "diff_units": 12, "cells": 8, "zero_cells": 0,
                               "options": 2, "option_max_diff": 6, "option_diff_limit": 6}
        elif k.units == 14:
            e["conversion"] = {"lumoda_units": 7_000, "arm_units": 6_993, "diff_units": -7, "cells": 8, "zero_cells": 0,
                               "options": 2, "option_max_diff": 7, "option_diff_limit": 13}
        if "conversion" in e:
            e["conservation"] = {"cells": 8, "diff_cells": 4, "diff_units": 20,
                                 "net_diff_units": e["conversion"]["diff_units"]}
        if arm == "validation":
            e["initial_allocation"] = {"matching": 51, "compared": 51, "differing": []}
        if base != arm:
            e["same"] = game.run_name(path, base)
            e["key"] = f"{game.run_name(path, base):_<20}" + "k" * 44
        runs[name] = e
    paths = {str(p): {"curve": {"kappa": 12800.0, "profile": {"large": 2, "small": 1, "medium": 1}},
                      "ns": {"packs": 1_000}} for p in range(5)}
    return {"scale": "full", "runs": runs, "paths": paths, "not_run": game.NOT_RUN}


def _k(units, K, patterns, pp, same=None, optimal=True):
    return {"units": units, "K": K, "patterns": patterns, "total_mismatch": pp * 1000, "per_pack": pp,
            "is_optimal": None if K == "lumoda" else optimal, "method": None if K == "lumoda" else "full",
            "dc_feasible": None if K == "lumoda" else True, "same": same}


def analysis_record(game_k: dict) -> dict:
    scope = [{"store_id": m, "name": f"Store {m}", "city": "Istanbul" if m == "S4" else "Konya", "region": "Marmara",
              "istanbul": m == "S4", "type": "Mall", "history_weeks": 100, "new": False} for m in STORES]
    design = {"lumoda": {"pack_units": 7, "patterns": ["1-2-2-1-1"], "shipped_true_l1": 0.30, "shipped_curve_l1": 0.31}}
    for arm in ("p1", "p2", "p1_12", "p3_12", "pm_12", "p2_12", "p1_14", "p2_raw"):
        count = {}
        for d in ASSIGNMENT[arm].values():
            count[d] = count.get(d, 0) + 1
        design[arm] = {"pack_units": game.ARMS[arm].units, "K": K_VALUE[arm], "curve": game.ARMS[arm].curve,
                       "patterns": list(PATTERNS[arm]), "assignment": dict(ASSIGNMENT[arm]),
                       "pattern_stores": {d: count.get(d, 0) for d in PATTERNS[arm]},
                       "pattern_weight": {d: count.get(d, 0) / 4 for d in PATTERNS[arm]},
                       "profile_pattern": {"rows": ["large", "small", "medium"], "columns": PATTERNS[arm],
                                           "values": [[sum(1 for m in STORES if PROFILE[m] == p and ASSIGNMENT[arm][m] == d)
                                                       for d in PATTERNS[arm]] for p in ("large", "small", "medium")]},
                       "total_mismatch": 100.0, "per_pack": 0.5, "is_optimal": arm != "p1_14",
                       "method": "fixed" if arm == "p1_14" else "full", "dc_feasible": True,
                       "same": {"pm_12": "p3_12", "p2_raw": "p2"}.get(arm),
                       "shipped_true_l1": 0.2, "shipped_curve_l1": 0.18}
    k_curve = [_k(7, "lumoda", ["1-2-2-1-1"], 0.95), _k(7, 1, PATTERNS["p1"], 0.85), _k(7, 2, PATTERNS["p2"], 0.58),
               _k(7, 3, PATTERNS["p2"], 0.58, 2), _k(7, 4, PATTERNS["p2"], 0.58, 2), _k(7, "store", PATTERNS["p2"], 0.58, 2),
               _k(12, 1, PATTERNS["p1_12"], 1.31), _k(12, 2, ["1-2-4-3-2", "2-3-4-2-1"], 0.68),
               _k(12, 3, PATTERNS["p3_12"], 0.55), _k(12, 4, PATTERNS["p3_12"], 0.55, 3),
               _k(12, "store", PATTERNS["p3_12"], 0.55, 3)]
    curve = {
        "kappa": 12800.0, "kappa_grid": [0.0, 1600.0, 12800.0],
        "kappa_table": [{"kappa": 0.0, "l1": 0.027899, "stores": 4}, {"kappa": 1600.0, "l1": 0.027853, "stores": 4},
                        {"kappa": 12800.0, "l1": 0.027646, "stores": 4}],
        "stores": 4, "readable": 4, "unreadable": [], "min_units": 500, "n_median": 120_000.0, "n_min": 46_000.0,
        "weight_median": 0.9, "weight_min": 0.78, "small_sample": {"S3": {"n": 46_000.0, "w": 0.78, "l1": 0.03, "shift": 0}},
        "profile": {"large": 2, "small": 1, "medium": 1}, "profile_readable": {"large": 2, "small": 1, "medium": 1},
        "profile_store": dict(PROFILE), "profile_curve": {"small": [0.16, 0.28, 0.3, 0.18, 0.08],
                                                          "medium": [0.1, 0.22, 0.32, 0.24, 0.12],
                                                          "large": [0.07, 0.16, 0.28, 0.31, 0.18]},
        "chain": [0.1023, 0.2184, 0.3111, 0.2449, 0.1233],
        "new_choice": {"choice": "profile", "l1_profile": 0.17421, "l1_chain": 0.17511, "hit_rate": 0.515, "stores": 4},
        "new": {}, "censoring_diagnosis": {"cells": 10, "units": 1000.0, "stockless_sold_cells": 1,
                                           "stockless_sold_units": 3.0, "few_day_cells": 2, "sparse_cells": 1,
                                           "sparse_demand_share": 0.0009, "largest_multiplier": 242.7},
        "l1": {"raw": 0.0530, "corrected": 0.0337, "shrunk": 0.0333, "profile": 0.0328, "chain": 0.1655},
        "l1_stores": 4, "censoring_max": 0.0201, "censoring_mean": 0.0053,
        "line": {"pool": {"refereed_raw": 0.0530, "refereed_corrected": 0.0337, "stores": 4, "censoring_max": 0.0201,
                          "censoring_mean": 0.0053, "unrefereed_corrected": 0.0279, "unrefereed_chosen": 0.0276,
                          "kappa": 12800.0, "unrefereed_stores": 4},
                 "Collection": {"refereed_raw": 0.083, "refereed_corrected": 0.0289, "stores": 4, "censoring_max": 0.0489,
                                "censoring_mean": 0.0128, "unrefereed_corrected": 0.0302, "unrefereed_chosen": 0.0300,
                                "kappa": 12800.0, "unrefereed_stores": 4},
                 "Basic+NOS": {"refereed_raw": 0.05, "refereed_corrected": 0.0359, "stores": 4, "censoring_max": 0.0202,
                               "censoring_mean": 0.0047, "unrefereed_corrected": 0.0290, "unrefereed_chosen": 0.0288,
                               "kappa": 12800.0, "unrefereed_stores": 4}},
        "stability": {"l1": 0.0061, "stores": 4, "calibration_day": "2024-02-09"}, "ari": 1.0, "ari_stores": 4,
        "raw_shift_2": 1,
        "profile_shift": {"rows": ["large", "small", "medium"], "columns": [-1, 0, 1],
                          "values": [[0, 0, 2], [1, 0, 0], [0, 1, 0]]},
        "raw_corrected_l1": {"mean": 0.026, "max": 0.061},
    }
    return {
        "version": 1, "scale": "full", "code": ANALYSIS, "game_measure_code": MEASURE, "lumoda": "validation_x",
        "lumoda_key": game_k["runs"]["validation"]["key"],
        "data": {"decision_day": "2025-02-07", "scope": scope, "game_options": 3, "five_size_options": 2,
                 "size_sets": {"Women's Alpha": 2, "One Size": 1}, "ns": {"cells": 12, "packs": 1_000, "stores": 4},
                 "source": "published"},
        "pack": {"lumoda": [1, 2, 2, 1, 1], "units": 7, "chain": curve["chain"], "chain_l1": 0.1617,
                 "store_l1": {"mean": 0.25, "min": 0.1, "max": 0.4, "max_store": "S1", "stores": 4},
                 "true_l1": {"mean": 0.26, "max": 0.41, "stores": 4},
                 "initial_order": [1100, 2200, 3200, 2400, 1200], "dc": [1000, 2150, 3150, 2350, 1150],
                 "initial_allocation_sizes": [1000, 2000, 2000, 1000, 1000], "replenishment": [10, 50, 150, 200, 40],
                 "candidates_7": 70, "candidates_12": 715,
                 "pack_table": {"five_size_sets": 2, "pack_types_per_set": [1], "patterns": ["1-2-2-1-1"],
                                "one_size_sets": 1, "one_size_units": [6]}},
        "curve": curve, "design": design, "k_curve": k_curve,
        "oracle": {"same_assignment": False, "differing_stores": ["S3"], "stores": 4, "ari": 1.0, "ari_stores": 4,
                   "mismatch_true_design": 66.4, "mismatch_true_oracle": 64.8, "differing_weight_share": 0.021,
                   "differing": {"S3": {"design": "1-1-2-2-1", "oracle": "1-2-2-1-1", "source": "profile", "packs": 21.0}},
                   "shipped_true_l1_oracle": 0.19},
        "dc": {"initial_order": [1100, 2200, 3200, 2400, 1200], "net_of_defects": [1000, 2150, 3150, 2350, 1150],
               "share": {"7": {"order": [0.157, 0.314, 0.457, 0.343, 0.171], "net_of_defects": [1 / 7, 0.31, 0.45, 0.34, 0.16],
                               "game": [0.157, 0.314, 0.457, 0.343, 0.171]},
                         "12": {"order": [0.157, 0.314, 0.457, 0.343, 0.171], "net_of_defects": [0.143, 0.31, 0.45, 0.34, 0.16],
                                "game": [0.157, 0.314, 0.457, 0.343, 0.171]}},
               "design_same": {k: {"both_definitions": True}
                               for k in ("p1", "p2", "p1_12", "p3_12", "pm_12", "p2_12", "p1_14", "p2_raw")}},
        "initial_allocation": {str(p): {"key_same": True, "in_cache": True} for p in range(5)},
    }


def _scene_store(m: str, role: str) -> dict:
    received = [3 * k for k in (1, 2, 2, 1, 1)]
    sold_out = {"large": (None, 5, 4, 1, 2), "small": (1, 2, 5, 5, None)}[role]
    return {"store": m, "istanbul": m == "S4", "profile": role, "curve": [0.07, 0.16, 0.28, 0.31, 0.18],
            "option": "OPT-A", "season": "SS24", "size_set": "Women's Alpha", "arrival": "2024-02-12", "start": "2024-02-12",
            "pattern": "1-2-2-1-1", "packs": 3, "sales": 30,
            "sizes": [{"size_order": b + 1, "size": ("XS", "S", "M", "L", "XL")[b], "received": received[b], "sales": 6,
                       "sold_out_week": sold_out[b], "empty_days": 0 if sold_out[b] is None else 10,
                       "left": 1 if sold_out[b] is None else 0}
                      for b in range(5)]}


def story_record() -> dict:
    return {"version": 1, "code": STORY, "decision_day": "2025-02-07", "large": _scene_store("S1", "large"),
            "small": _scene_store("S4", "small"), "step": 2, "relaxed": ["early window: 3 weeks", "early window: 4 weeks"],
            "roles": "cast", "chain": [0.1023, 0.2184, 0.3111, 0.2449, 0.1233], "rejected": 0,
            "check": {"shift": {"S1": 1, "S4": -1}, "large": True, "small": True}, "window_weeks": 8,
            "alternative": None, "stores": {"S1": {"name": "Konya 1", "city": "Konya", "region": "Central Anatolia",
                                                   "type": "Mall", "area_sqm": 400, "istanbul": False},
                                            "S4": {"name": "Istanbul 1", "city": "Istanbul", "region": "Marmara",
                                                   "type": "Mall", "area_sqm": 900, "istanbul": True}},
            "unrefereed_same": True,
            "first_condition": {"added_later": True, "same": False,
                                "without": {"large": "S2", "small": "S4", "option_large": "OPT-B", "option_small": "OPT-A",
                                            "step": 1, "relaxed": ["early window: 3 weeks"], "roles": "cast"}}}


def clusters_record() -> dict:
    return {"ml": {"family": "S1", "method": "kmeans", "k": 2, "label": {"S1": 0, "S2": 1, "S3": 0, "S4": 1},
                   "new_store": {"assignment": {}}}}


def inputs() -> dict:
    """An independent copy on every call (the tests break a field; module constants are not shared)."""
    o = game_record()
    return copy.deepcopy({"game": o, "analysis": analysis_record(o), "story": story_record(),
                          "clusters": clusters_record()})


def write(tmp_path: Path, g: dict | None = None, *, demo: bool = True) -> dict:
    """Writes the inputs to `tmp_path`; the keyword arguments of `report.prepare` (clusters included)."""
    g = inputs() if g is None else copy.deepcopy(g)
    output = Path(tmp_path) / "output"
    cache = output / "runs"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("game", "analysis", "story"):
        if g.get(name) is not None:
            (output / f"{name}.json").write_text(json.dumps(g[name], ensure_ascii=False), encoding="utf-8")
    for e in g["game"]["runs"].values():
        d = cache / f"{e.get('same') or e['name']}_{e['key'][:20]}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps({"key": e["key"]}), encoding="utf-8")
    demo_path = Path(tmp_path) / "size-and-pack.json"
    if demo:
        scenarios.write(scenarios.build_content(g["game"], g["analysis"]), demo_path)
    return {"output": output, "demo_path": demo_path, "measure_code": MEASURE, "analysis_code": ANALYSIS,
            "story_code": STORY, "cache": cache, "clusters": g["clusters"]}
