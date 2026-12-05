"""Fake inputs for the report and demo tests: `game.json` (47 runs and the forecast accuracy), the plan cache's
JSON files, the runs' cache `meta.json` files, `analysis.json`, `story.json`, the demo file (no real data, no
runs). The measurement dicts are in the schema of `metrics.measure`, the analysis in `analysis.build`'s, the story
in `story.build`'s; every conservation check holds; the tests break one field.

`write(tmp_path, g)` writes the inputs to disk and returns `report.prepare`'s keywords.

Ported from the Turkish `tests/sahte_rapor.py`: the same numbers, the same structure, the same key order; keys,
ids and labels in English through the glossary (S005 Istanbul 5, S007, S040…S044 Konya 0…4, MDL0442-KHK, Khaki).
The Turkish fake's scene option is a "Kaşe Kaban" in the subcategory "Kaban", labels the glossary does not have;
the glossary's Parka (subcategory Coat) stands in (labels only: no number depends on them). The toy plan ids of
the overlap (`O`, `O-1`, `V1`, `A`, …) and the opaque keys and digests stay as they are.
`tests/parity/tr_fake_report.py` renders the Turkish report of the Turkish fake inputs;
`tests/parity/en_fake_report.py` this one's; the two are compared line by line (`tests/parity/lines.py`).
"""

import copy
import json
from pathlib import Path

import pandas as pd
from retail_lab_data import glossary

import report
import scenarios
from broken_sizes import constants, game
from broken_sizes.plan import Plan

G = glossary.load()

MEASURE = "o" * 64
ANALYSIS = "a" * 64
STORY = "h" * 64
DATA = ["lumoda-v4.duckdb", 219164672, 1790588309530439400]
# the runs' meta.json identity (a fake `report.run_identity()`)
IDENTITY = {"case": "v" * 64, "code": "m" * 64, "data": DATA, "versions": {"numpy": "2.5.4", "pandas": "2.3.3"}}
DECISION_CODES = {k: (("k" if k == "oracle" else "p") * 64) for k in game.ARMS}
PULP = game._version("pulp")
DATES = {"AW24": {"decision": "2024-12-09", "markdown": "2025-01-02", "exit": "2025-02-24", "outlet_end": "2025-05-19",
                  "last_day": "2025-12-31"},
         "SS25": {"decision": "2025-06-02", "markdown": "2025-06-30", "exit": "2025-08-25", "outlet_end": "2025-11-17",
                  "last_day": "2025-12-31"}}
SNAPSHOT_DATES = {"AW24": ("2024-12-09", "2024-12-16", "2024-12-30", "2025-02-17"),
                  "SS25": ("2025-06-02", "2025-06-09", "2025-06-23", "2025-08-18")}
# arm → (units, routes, broken-size reduction, field sell-through, effect rate, revenue gap TRY)
ARM = {"rule": (550, 310, 260, 0.62, 0.30, 90_000.0), "rule_28": (520, 300, 230, 0.58, 0.27, 70_000.0),
       "opt": (2_100, 270, 420, 0.70, 0.45, 600_000.0), "opt_set": (1_070, 320, 380, 0.66, 0.38, 330_000.0),
       "oracle": (2_000, 250, 450, 0.75, 0.52, 720_000.0)}
SEASON_FACTOR = {"AW24": 1.0, "SS25": 0.8}
ISTANBUL = G.value("magaza", "sehir", "İstanbul")


def key(name: str) -> str:
    return f"{name:_<20}"[:20] + "x" * 44


def identity(name: str) -> str:
    return f"{name:_<20}"[:20] + "i" * 44


def _summary(stocked: int, broken_pairs: int, broken_sizes: int, missing: int) -> dict:
    sizes, ratio = 5 * stocked, 7 * stocked
    return {"stocked_pairs": stocked, "broken_pairs": broken_pairs, "narrow_broken_pairs": int(broken_pairs * 0.75),
            "broken_sizes": broken_sizes, "sizes": sizes, "missing_units": missing, "ratio_units": ratio,
            "net_rate": broken_sizes / sizes, "gross_rate": missing / ratio, "broken_pair_rate": broken_pairs / stocked}


def _scope(stocked: int, broken_sizes: int, reduction: int) -> dict:
    lum = _summary(stocked, broken_sizes // 2, broken_sizes, int(broken_sizes * 1.4))
    arm = _summary(stocked, (broken_sizes - reduction) // 2, broken_sizes - reduction,
                   int((broken_sizes - reduction) * 1.4))
    difference = {m: arm[m] - lum[m] for m in ("broken_sizes", "broken_pairs", "stocked_pairs", "missing_units")}
    sold_arm, sold_lum = -(abs(reduction) // 3), 7 if reduction else 0   # adds up to the gap (broken_size_decomposition)
    return {"arm": arm, "lumoda": lum, "difference": difference,
            "decomposition": {"common": difference["broken_sizes"] - sold_arm - sold_lum, "sold_out_in_arm": sold_arm,
                              "sold_out_in_lumoda": sold_lum, "sold_out_in_arm_pairs": abs(sold_arm) // 2,
                              "sold_out_in_lumoda_pairs": 3 if reduction else 0}}


def _windowed(f: float, m: float, o: float) -> dict:
    return {"full_price": f, "markdown": m, "outlet": o, "total": f + m + o}


def measurement(arm: str, season: str, path: int = 0) -> dict:
    units, routes, reduction, field, effect, revenue = ARM[arm]
    c = SEASON_FACTOR[season] * (1 - 0.03 * path)
    units, reduction, revenue = int(units * c), int(reduction * c), revenue * c
    snapshots = {}
    for i, (name, day) in enumerate(zip(("decision", "after_arrival", "before_markdown", "before_exit"),
                                        SNAPSHOT_DATES[season])):
        a = 0 if name == "decision" else reduction - 20 * i
        snapshots[name] = {"date": day, "scopes": {
            "transferred_receiver": _scope(400, 900, a), "transferred_donor": _scope(500, 1_100, -a // 5),
            "transferred": _scope(900, 2_000, a - a // 5), "all": _scope(4_000, 4_100 + 50 * i, a - a // 5)}}
    received = units
    md, ex = int(received * field * 0.7), int(received * field)
    e_total = int(units * effect)
    effect_units = _windowed(int(e_total * 0.6), int(e_total * 0.3),
                             e_total - int(e_total * 0.6) - int(e_total * 0.3))
    cost, net = {}, {}
    cost_value = 280.0 * units
    for p, pk in constants.COST_PACKAGES.items():
        m = {"picking": pk.picking_unit_try * units, "carriage": pk.carriage_route_try * routes,
             "wear": pk.wear_rate * cost_value}
        m["total"] = m["picking"] + m["carriage"] + m["wear"]
        cost[p] = m
        net[p] = revenue - m["total"]
    revenue_arm = _windowed(20e6 + revenue * 0.7, 9e6 + revenue * 0.2, 3e6 + revenue * 0.1)
    revenue_lum = _windowed(20e6, 9e6, 3e6)
    stock_sub = lambda a: {"store_units": a, "dc_units": 2 * a, "units": 3 * a, "list_value": 3 * a * 700.0,  # noqa: E731
                           "cost_value": 3 * a * 280.0}
    return {
        "season": season, "dates": DATES[season], "broken_sizes": snapshots,
        "sell_through": {"received_units": received, "sold_to_markdown": md, "sold_to_exit": ex,
                         "field_to_markdown": md / received, "field_to_exit": ex / received,
                         "effect_units": effect_units,
                         "effect_units_physical": {p: int(x * 0.9) for p, x in effect_units.items()},
                         "effect_rate": e_total / units, "donor_loss_units": -int(units * 0.2),
                         "receiver_gain_units": int(units * 0.5)},
        "money": {"revenue": {k: {"arm": revenue_arm, "lumoda": revenue_lum,
                                  "difference": {p: revenue_arm[p] - revenue_lum[p] for p in revenue_arm}}
                              for k in ("transferred", "season")},
                  "gross_profit_difference": {"transferred": revenue * 0.6, "season": revenue * 0.6},
                  "moved_cost_value": cost_value, "cost": cost, "net": net},
        "stock": {k: {"left_at_exit": {"arm": stock_sub(900), "lumoda": stock_sub(1_000),
                                       "difference": {a: stock_sub(900)[a] - stock_sub(1_000)[a] for a in stock_sub(1)}},
                      "to_outlet": {"arm": {"units": 1_500, "list_value": 1e6, "cost_value": 4e5},
                                    "lumoda": {"units": 1_600, "list_value": 1.1e6, "cost_value": 4.4e5},
                                    "difference": {"units": -100, "list_value": -1e5, "cost_value": -4e4}},
                      "dead_stock": {"arm": {"units": 300, "cost_value": 9e4},
                                     "lumoda": {"units": 320, "cost_value": 9.6e4},
                                     "difference": {"units": -20, "cost_value": -6e3}}}
                  for k in ("transferred", "season")} | {"dates": {"exit_snapshot": SNAPSHOT_DATES[season][3],
                                                                  "dead_stock": "2025-06-23"}},
        "side_effects": {"replenishment_units_difference": {"season": -40, "all": -35},
                         "manual_transfer_units_difference": {"season": -3, "all": -2},
                         "unmet_demand_difference": -int(units * 0.3), "unmet_demand_lumoda": 50_000,
                         "off_test_revenue_difference": 12_000.0, "off_test_revenue_lumoda": 3e8,
                         "continuous_order_units_difference": 4},
        "plan": {"moves": int(units * 0.8), "units": units, "routes": routes, "options": 80, "receiver_pairs": 200,
                 "receiver_stores": 60, "donor_pairs": 500, "donor_stores": 66, "completed_sets": 190,
                 "donors_per_receiver_median": 2.0, "units_per_route_median": units / routes,
                 "solver": {} if arm.startswith("rule") else {"status": "optimal", "gap": 0.011, "source": "narrowed"},
                 **plan_source(arm, units, routes)},
    }


def plan_source(arm: str, units: int, routes: int) -> dict:
    """The `metrics.plan_source` schema: the rule family takes from broken sets, the opt family mostly from full
    sets."""
    full = 0 if arm.startswith("rule") else int(units * 0.9)
    return {"from_full_set_units": full, "from_full_set_share": full / units,
            "full_set_donor_pairs": 0 if not full else 350, "donor_cells": 690, "emptied_cells": 300 if not full else 4,
            "full_set_donor_cells": 0 if not full else 600, "full_set_emptied_cells": 0 if not full else 2,
            "single_unit_routes": routes // 2}


MOVES = ["option_id", "product_id", "size_order", "donor", "receiver", "units"]
OVERLAP = {("opt", "AW24"): [("O", "O-1", 1, "V1", "A", 3), ("O", "O-2", 2, "V2", "A", 1)],
           ("oracle", "AW24"): [("O", "O-1", 1, "V2", "A", 2), ("O", "O-2", 2, "V2", "A", 1),
                                ("O", "O-1", 1, "V1", "B", 2)],
           ("opt", "SS25"): [("P", "P-1", 1, "V1", "A", 2)], ("oracle", "SS25"): [("P", "P-1", 1, "V1", "A", 2)]}


def overlap_plan(arm: str, season: str) -> Plan:
    return Plan(arm=arm, season=season, moves=pd.DataFrame(OVERLAP[(arm, season)], columns=MOVES))


def plan_info(arm: str) -> dict:
    if arm.startswith("rule"):
        return {"windows": ["std", 7, 14, 28] if arm == "rule" else [28], "solution": "rule",
                "completed_receivers": [[f"O{i}", G.id("store_id", "M1")] for i in range(200)],
                "skipped_receivers": [[f"O{i}", G.id("store_id", "M2")] for i in range(330)], "score_count": 13_000}
    return {"solution": "model", "status": "optimal", "source": "root" if arm == "opt_set" else "narrowed",
            "gap": 0.017 if arm == "opt_set" else 0.011, "gap_lp": 0.09 if arm == "opt_set" else 0.011,
            "bound": 1.0e6, "objective": 0.99e6, "route_count": ARM[arm][1], "receiver_count": 700}


def accuracy(c: float) -> dict:
    def field(f, o):
        return {"forecast": f, "oracle": o, "wape": 0.42, "bias": f / o - 1}
    a = {"cells": 30_000, "mu_full": field(9_000 * c, 8_000.0), "mu_markdown": field(11_000 * c, 10_000.0),
         "total": field(20_000 * c, 18_000.0)}
    r = {"cells": 1_500, "mu_full": field(900 * c, 700.0), "mu_markdown": field(1_100 * c, 1_000.0),
         "total": field(2_000 * c, 1_700.0)}
    return {"all": a, "receiver": r, "receiver_cells": 1_500}


def game_record() -> dict:
    lumoda, runs = {}, {}
    for i in game.grid_list():
        if i.arm == game.LUMODA:
            lumoda[str(i.path)] = {"name": i.name, "key": key(i.name), "demand_seed": None if i.path == 0 else 7 + i.path}
            continue
        runs[i.name] = {"name": i.name, "arm": i.arm, "season": i.season, "path": i.path, "key": key(i.name),
                        "lumoda_key": key(game.run_name(game.LUMODA, None, i.path)),
                        "plan_identity": overlap_plan(i.arm, i.season).identity
                        if (i.arm, i.season) in OVERLAP and i.path == 0 else identity(i.name),
                        "measure_digest": MEASURE,
                        "conservation": dict.fromkeys(report.CONSERVATION_CONDITIONS, True), "valid": True,
                        "measurement": measurement(i.arm, i.season, i.path)}
    forecast = {str(p): {z: {"lumoda_key": lumoda[str(p)]["key"],
                             "plan_identity": runs[game.run_name("opt", z, p)]["plan_identity"],
                             "measure_digest": MEASURE, "decision_code": DECISION_CODES["oracle"], "valid": True,
                             "accuracy": accuracy(1.1 + 0.05 * p if z == "AW24" else 1.25)}
                         for z in constants.TEST_SEASONS} for p in game.PATHS}
    return {"scale": "full", "lumoda": lumoda, "runs": runs, "forecast": forecast}


def _week(h: int, stocked: int, broken_sizes: int) -> dict:
    summ = _summary(stocked, broken_sizes // 2, broken_sizes, int(broken_sizes * 1.45))
    slow = {s: {"n": n, "units": 4 * n, "cost_value": 4 * n * 290.0} for s, n in
            (("non_selling", 200), ("slow", 500), ("selling", 3_000), ("new", 0))}
    return {"date": f"2024-12-{9 + h:02d}" if h >= 0 else "2024-11-25", "week": h, "week_from_launch": 16 + h,
            "all": summ, "type": {"Mall": summ, "High Street": summ},
            "slow": {"pair": {f"x{x}": copy.deepcopy(slow) for x in constants.SLOW_SENSITIVITY},
                     "sku": copy.deepcopy(slow),
                     "broken_slow": {"broken": copy.deepcopy(slow), "full": copy.deepcopy(slow)},
                     "broken_slow_remaining": {"broken": copy.deepcopy(slow), "full": copy.deepcopy(slow)}}}


def analysis_record() -> dict:
    season, funnel = {}, {}
    for z in ("AW23", "SS24", "AW24", "SS25"):
        weeks = [_week(h, 4_000, 3_000 + 200 * (h + 4)) for h in range(-4, 2)]
        ref = weeks[1]
        if z in constants.TEST_SEASONS:      # the decision morning = path 0 Lumoda's decision snapshot (the report checks)
            ref["all"] = measurement("rule", z)["broken_sizes"]["decision"]["scopes"]["all"]["lumoda"]
        season[z] = {"days": {"launch": "2024-08-19", "markdown": "2025-01-02", "exit": "2025-02-24",
                              "reference": "2024-12-09"}, "days_to_markdown": 24, "weekly": weeks,
                     "reference": {"date": ref["date"], "week": ref["week"], "all": ref["all"], "type": ref["type"],
                                   "size_orders": [{"size_order": i, "ratio": a, "broken_pairs": 700 + 10 * i,
                                                    "share": (700 + 10 * i) / 4_000, "missing_units": a * (700 + 10 * i)}
                                                   for i, a in enumerate(constants.SIZE_RATIO, start=1)]}}
    for z in constants.TEST_SEASONS:
        summ = season[z]["reference"]["all"]
        funnel[z] = {"decision": DATES[z]["decision"], "days_to_markdown": 24, "summary": summ,
                     "steps": [{"name": a, "pairs": n, "options": o} for a, n, o in
                               (("stocked", summ["stocked_pairs"], 181), ("broken", summ["broken_pairs"], 181),
                                ("not_in_dc", 1_126, 145), ("no_open_order", 819, 115), ("store_eligible", 819, 115))],
                     "reason": {"eligible": 819, "in_dc": summ["broken_pairs"] - 1_126, "open_order": 307, "store": 0},
                     "discovery": {"options": 181, "stores": 69, "skus": 905, "skus_in_dc": 392, "options_without_dc": 42,
                                   "options_total": 181, "stocked_per_option_median": 23.0,
                                   "broken_per_option_median": 10.0, "last28_threshold": 6, "last28_above": 3_510,
                                   "physical_stores": 74, "eligible_stores": 69}}
    return {"version": 1, "scale": "full", "code": ANALYSIS, "source": "published", "data": DATA,
            "data_days": {"first": "2023-01-01", "last": "2025-12-31"}, "seasons": ["AW23", "SS24", "AW24", "SS25"],
            "previous": {"AW24": "AW23", "SS25": "SS24"}, "season": season, "funnel": funnel}


def story_record(o: dict) -> dict:
    r = o["runs"]["rule_AW24"]
    option = G.id("option_id", "MDL0442-HAK")
    candidate = {"receiver": G.id("store_id", "M005"), "option_id": option, "received": 6, "city": ISTANBUL,
                 "donors": 4, "donors_outside_istanbul": 3, "donors_outside_city": 3, "broken_sizes": 2,
                 "dc_empty": True, "lumoda_broken": True}
    return {"version": 1, "code": STORY, "scale": "full", "season": "AW24", "arm": "rule", "path": 0,
            "run": {"name": "rule_AW24", "key": r["key"]}, "lumoda_key": o["lumoda"]["0"]["key"],
            "plan_identity": r["plan_identity"], "measure_digest": MEASURE, "receiver_pairs": 200, "level": "full",
            "levels": {"full": 4, "two_donors": 9, "out_of_city": 30},
            "candidates": [candidate, {**candidate, "receiver": G.id("store_id", "M007"), "received": 5}],
            "scene": {"option": {"option_id": option, "model_name": G.value("urun", "model_adi", "Parka Mont"),
                                 "colour": G.value("urun", "renk", "Haki"),
                                 "subcategory": G.value("urun", "alt_kategori", "Mont"), "list_price": 2_499.99},
                      "receiver": {"store_id": G.id("store_id", "M005"), "name": G.store_name("İstanbul 5"),
                                   "city": ISTANBUL},
                      "donors": [{"store_id": G.id("store_id", f"M04{i}"), "name": G.store_name(f"Konya {i}"),
                                  "city": G.value("magaza", "sehir", "Konya"), "units": 2 if i == 0 else 1,
                                  "sizes": {0: {"M": 1, "L": 1}, 1: {"L": 1}}.get(i, {"M": 1}),
                                  "arrival_day": (1, 1, 2, 4, 4)[i],
                                  "lumoda": ({"L": {"units": 1, "first_day": 3, "first_price": 1629.99},
                                              "M": {"units": 0, "first_day": None, "first_price": None}} if i == 0
                                             else {"M": {"units": 2, "first_day": 30, "first_price": 1140.99}})}
                                 for i in range(5)],
                      "decision": {"sizes": {"XS": 1, "S": 1, "M": 0, "L": 0, "XL": 1},
                                   "size_ratio": {"XS": 1, "S": 2, "M": 2, "L": 1, "XL": 1}, "broken_sizes": ["M", "L"],
                                   "broken_dc": {"M": 0, "L": 0}},
                      "received": 6, "received_sizes": {"M": 4, "L": 2}, "earliest_arrival_day": 1,
                      "latest_arrival_day": 4,
                      "budget": {"receiver": {"units": 5, "try": 8150.2}, "donors": {"units": -5, "try": -6683.1},
                                 "net": {"units": 0, "try": 1467.1}, },
                      "carriage": {"routes": 5, "low": 1500.0, "medium": 2500.0},
                      "sales_to_markdown": {"rule": {"received_sku": 4, "option": 6},
                                            "lumoda": {"received_sku": 0, "option": 2}},
                      "field_to_markdown": 4,
                      "before_markdown": {"rule": {"sizes": {"XS": 1, "S": 1, "M": 1, "L": 0, "XL": 1}, "broken": True,
                                                   "broken_sizes": ["L"], "stock": 4},
                                          "lumoda": {"sizes": {"XS": 1, "S": 0, "M": 0, "L": 0, "XL": 1},
                                                     "broken": True, "broken_sizes": ["S", "M", "L"], "stock": 2}},
                      "dates": {"decision": "2024-12-09", "markdown": "2025-01-02", "before_markdown": "2024-12-30"},
                      "days_to_markdown": 24, "days_to_before_markdown": 21}}


def inputs() -> dict:
    """An independent copy on every call (the tests break one field)."""
    o = game_record()
    return copy.deepcopy({"game": o, "analysis": analysis_record(), "story": story_record(o)})


def plan_json(r: dict, code: str) -> dict:
    content = {"arm": r["arm"], "season": r["season"], "path": r["path"], "scale": "full",
               "lumoda_key": r["lumoda_key"], "code": code, "pulp": PULP}
    info = plan_info(r["arm"]) | {"input": {"path": r["path"], "lumoda_key": r["lumoda_key"]}}
    return {"key": game.plan_key(content), "content": content, "identity": r["plan_identity"], "arm": r["arm"],
            "season": r["season"], "info": info}


def write(tmp_path: Path, g: dict | None = None, *, demo: bool = True, metas: dict | None = None,
          plans: dict | None = None) -> dict:
    """Writes the inputs to `tmp_path`; `report.prepare`'s keywords. `metas`: run name → `meta.json`, `plans`: run
    name → plan JSON (the ones not given are sound: `plan_json` with today's decision code)."""
    g = inputs() if g is None else copy.deepcopy(g)
    output = Path(tmp_path) / "output"
    cache, plan_dir = output / "runs", output / "plans"
    for d in (output, cache, plan_dir):
        d.mkdir(parents=True, exist_ok=True)
    for name in ("game", "analysis", "story"):
        if g.get(name) is not None:
            (output / f"{name}.json").write_text(json.dumps(g[name], ensure_ascii=False), encoding="utf-8")
    o = g["game"]
    records = [e for e in list(o["runs"].values()) + list(o["lumoda"].values()) if e.get("key")]
    for e in records:
        d = cache / f"{e['name']}_{e['key'][:20]}"
        d.mkdir(parents=True, exist_ok=True)
        m = (metas or {}).get(e["name"]) or {"key": e["key"], **IDENTITY}
        (d / "meta.json").write_text(json.dumps(m), encoding="utf-8")
    for r in o["runs"].values():
        pj = (plans or {}).get(r["name"]) or plan_json(r, DECISION_CODES[r["arm"]])
        stem = plan_dir / f"{r['arm']}_{r['season']}_p{r['path']}_{pj['key'][:20]}"
        stem.with_suffix(".json").write_text(json.dumps(pj, ensure_ascii=False), encoding="utf-8")
        if r["path"] == 0 and (r["arm"], r["season"]) in OVERLAP:
            overlap_plan(r["arm"], r["season"]).moves.to_parquet(stem.with_suffix(".parquet"), index=False)
    demo_path = Path(tmp_path) / f"{scenarios.SERIES}.json"
    if demo:
        scenarios.write(scenarios.build(o), demo_path)
    return {"output": output, "demo_path": demo_path, "cache": cache, "plans": plan_dir, "measure_code": MEASURE,
            "analysis_code": ANALYSIS, "story_code": STORY, "decision_codes": DECISION_CODES, "identity": IDENTITY}
