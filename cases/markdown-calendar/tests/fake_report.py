"""Fake inputs for the report and demo tests: `game.json`, `calibration.json`, `analysis.json`, `story.json` (no
real data, no runs). The grid's 83 + 14 records (`report.grid()`), 8 options in each test season; every
conservation check holds; the tests break one field.

`write(tmp_path, ...)` writes the inputs to disk (the runs' cache `meta.json` files and the demo file
included) and returns `report.prepare`'s keywords.

Ported from the Turkish `tests/sahte_rapor.py`: the same numbers; keys, ids and labels in English (the
glossary's: Dresses & Jumpsuits, Tops, Dungarees, Navy, the Lumberjack Shirt, Green, S040 Izmir 4, S060
Malatya 1, MDL0606-NVY, MDL0605-NVY, MDL0563-GRN). `tests/parity/tr_fake_report.py` renders the Turkish
report of the Turkish fake inputs; the parity test compares the two reports line by line.
"""

import copy
import json
from pathlib import Path

import analysis
import report
import scenarios
from markdown_calendar import constants, game

MEASURE = "o" * 64
ANALYSIS = "a" * 64
STORY = "h" * 64
# the runs' meta.json identity (a fake `report.run_identity()`)
IDENTITY = {"case": "v" * 64, "code": "m" * 64, "data": ["lumoda-v4.duckdb", 219164672, 17927882035426312],
            "versions": {"numpy": "2.5.4", "pandas": "2.3.3"}, "ablation_code": "b" * 16}
OPTIONS = 8
SEASON_BASE = {"SS25": 1.0, "AW24": 0.8, "AW23": 0.7, "SS24": 0.9}
# arm → (contribution, markdown TRY, dead stock, marked-down options) gap to Lumoda (unit: TRY, TRY, units, options)
EFFECT = {"lumoda": (0, 0, 0, 0), "uniform": (-110_000, 900_000, 40, 0), "rule": (330_000, 6_100_000, -2_600, -1),
          "opt_trap": (380_000, 150_000, 30, -3), "opt": (530_000, 4_600_000, -2_000, -1),
          "opt_calendar": (90_000, 1_300_000, -200, 0), "opt_no_early": (290_000, 560_000, -190, -1),
          "opt_floor": (370_000, 4_700_000, -2_040, 0), "oracle": (710_000, 3_500_000, -1_950, -1),
          "rule_calendar": (120_000, 3_000_000, -1_300, -2), "rule_no_dc": (40_000, 1_000_000, -500, -4)}
SHARES = (0.125, 0.5, 0.25, 0.125)
SUMMED = ("season_revenue", "outlet_revenue", "total_revenue", "gross_profit", "contribution", "markdown_try",
          "markdown_try_online", "promotion_try", "transaction_discount_try", "outlet_discount_try", "supply_units",
          "supply_cost", "exit_left_units", "exit_left_store_units", "exit_left_dc_units", "exit_left_list_value",
          "exit_left_cost", "dead_stock_units", "dead_stock_cost", "marked_down_options", "option_count")
DRESSES, TOPS = "Dresses & Jumpsuits", "Tops"
SCENE = {"many": "MDL0606-NVY", "few": "MDL0605-NVY", "shirt": "MDL0563-GRN"}


def metrics(arm: str, season: str, path: int = 0, cal: float = 0.0) -> dict:
    t = SEASON_BASE[season]
    dk, dm, do, di = EFFECT.get(arm, EFFECT["rule"])
    contribution = 20_000_000 * t + dk + 7_000 * path + cal
    o = {"option_count": float(OPTIONS), "season_revenue": 40_000_000 * t + dk, "outlet_revenue": 4_000_000 * t,
         "gross_profit": 22_000_000 * t + dk / 2, "markdown_try": 3_300_000 * t + dm,
         "markdown_try_online": 1_100_000 * t + dm / 3, "promotion_try": 6_000_000 * t,
         "transaction_discount_try": 600_000 * t, "outlet_discount_try": 8_000_000 * t - dm / 3,
         "supply_units": 60_000.0 * t, "supply_cost": 24_000_000 * t, "full_price_str": 46.5 - dm / 1e6,
         "end_str": 82.3 + dm / 1e6, "exit_left_store_units": 6_700.0 * t + do / 2,
         "exit_left_dc_units": 8_700.0 * t + do / 2, "exit_left_list_value": 15_700_000 * t,
         "exit_left_cost": 5_700_000 * t, "dead_stock_units": 4_250.0 * t + do, "dead_stock_cost": 1_340_000 * t,
         "marked_down_options": float(OPTIONS + di),
         "first_markdown_week_median": 0.0 if arm in ("lumoda", "uniform", "opt_calendar", "opt_no_early") else -6.0,
         "mean_deepest": 41.25, "exempt_markdown_start_str": 108.57 if di else float("nan"), "availability": 56.91,
         "lost_sales_rate": 47.46}
    o["total_revenue"] = o["season_revenue"] + o["outlet_revenue"]
    o["contribution"] = contribution
    o["exit_left_units"] = o["exit_left_store_units"] + o["exit_left_dc_units"]
    return o


def quartiles(o: dict) -> list[dict]:
    rows = []
    for c, p in enumerate(SHARES, start=1):
        r = {k: (v * p if isinstance(v, float) and k in SUMMED else v) for k, v in o.items()}
        r.update(quartile=c, str_low=20.0 * c, str_high=20.0 * c + 15.0, option_count=2.0,
                 marked_down_options=2.0 if c < 4 or o["marked_down_options"] == OPTIONS else 1.0)
        rows.append(r)
    return rows


def total(oo: list[dict]) -> dict:
    t = {k: sum(o[k] for o in oo) for k in SUMMED}
    for k in ("full_price_str", "end_str", "first_markdown_week_median", "mean_deepest", "exempt_markdown_start_str",
              "availability", "lost_sales_rate"):
        t[k] = sum(o[k] for o in oo) / len(oo)
    return t


SIDE = {"revenue_gap_non_test": 547_000.0, "revenue_non_test_lumoda": 237_000_000.0, "revenue_gap_basic": 163_000.0,
        "revenue_gap_collection": -13_000.0, "revenue_gap_nos": 363_000.0, "revenue_gap_outlet": 33_000.0,
        "substitute_received": 6110.0, "substitute_received_lumoda": 6294.0, "substitute_received_gap": -184.0,
        "substituted": 10043.0, "substituted_lumoda": 9270.0, "substituted_gap": 773.0, "manual_transfer_gap": -6.0,
        "manual_transfer_gap_test": 32.0}
CAL = {"rule": 1.25, "uniform": 0.40}


def key(name: str) -> str:
    return f"{name:_<20}"[:20] + "k" * 44


def game_record() -> dict:
    runs = {}
    for k in report.grid():
        e = {"name": k.name, "path": k.path, "arm": k.arm, "season": k.season, "value": k.value,
             "calibration": k.value is not None, "key": key(k.name), "lumoda_key": key(game.run_name(k.path, game.LUMODA)),
             "measure_code": MEASURE, "demand_seed": None if k.path == 0 else constants.DEMAND_SEED_BASE + k.path}
        if k.arm == game.LUMODA:
            sz = game.lumoda_seasons(k.path)
            e["metrics"] = {z: metrics("lumoda", z, k.path) for z in sz}
            e["quartiles"] = {z: quartiles(e["metrics"][z]) for z in sz}
            e["option_table"] = {z: f"measure/{k.name}_{z}.parquet" for z in sz}
            e["parameters"], e["valid"] = {}, True
        else:
            gap = 0.0 if k.value is None else 1_000.0 * k.value
            e["metrics"] = metrics(k.arm, k.season, k.path, gap)
            e["quartiles"] = quartiles(e["metrics"])
            e["accuracy"] = ({"wape": float("nan"), "bias": float("nan"), "wape_first": float("nan"), "rows": 0.0}
                             if k.arm == "uniform" else {"wape": 32.6, "bias": -15.3, "wape_first": 38.4, "rows": 472.0})
            e["conservation"] = dict.fromkeys(report.CONSERVATION_FIELDS, True)
            e["side_effects"] = dict(SIDE)
            e["option_table"] = f"measure/{k.name}.parquet"
            e["valid"] = True
            d = k.value if k.value is not None else CAL.get(k.arm)
            if k.arm in game.ABLATION_ARMS:
                d = CAL["rule"]
            e["parameters"] = ({"arm": k.arm, "alpha": d} if k.arm in ("rule", *game.ABLATION_ARMS) else
                               {"arm": "uniform", "rate": d, "floor": d} if k.arm == "uniform" else {"arm": k.arm})
        runs[k.name] = e
    totals = {}
    for p in (0, *game.PATHS):
        for arm in (game.LUMODA, *(game.PATH0_ARMS + game.ABLATION_ARMS if p == 0 else game.PATH_ARMS)):
            if arm == game.LUMODA:
                lu = runs[game.run_name(p, arm)]
                oo, names = [lu["metrics"][z] for z in constants.TEST_SEASONS], [lu["name"]]
                side = None
            else:
                rr = [runs[game.run_name(p, arm, z)] for z in constants.TEST_SEASONS]
                oo, names = [r["metrics"] for r in rr], [r["name"] for r in rr]
                side = {a: sum(r["side_effects"][a] for r in rr) for a in SIDE}
            totals.setdefault(str(p), {})[arm] = {"metrics": total(oo), **({"side_effects": side} if side else {}),
                                                  "valid": True, "runs": names}
    lrn = {z: {"eps_plain": 0.164, "eps_markdown": {"*": 1.28, DRESSES: 1.47, TOPS: 1.30},
               "eps_promotion": {"*": 1.75, DRESSES: 1.88, TOPS: 1.77},
               "true_eps": {"*": 1.85, DRESSES: 1.92, TOPS: 1.87}, "salvage": 0.13,
               "returns": {"store": 0.065, "online": 0.29}} for z in constants.TEST_SEASONS}
    paths = {str(p): {"path": p, "source": game.PUBLISHED if p == 0 else f"case:p{p}_lumoda", "learning": copy.deepcopy(lrn)}
             for p in (0, *game.PATHS)}
    return {"scale": "full", "runs": runs, "totals": totals, "paths": paths}


def calibration_record(o: dict) -> dict:
    out = {"scale": "full", "measure_code": MEASURE}
    for arm, name in (("rule", "alpha"), ("uniform", "rate")):
        table = []
        for d in game.CAL_VALUES[arm]:
            names = [game.run_name(0, arm, z, d) for z in constants.CALIBRATION_SEASONS]
            row = {"value": d, **{z: o["runs"][a]["metrics"]["contribution"]
                                  for z, a in zip(constants.CALIBRATION_SEASONS, names)},
                   "valid": True, "runs": names}
            row["total"] = sum(row[z] for z in constants.CALIBRATION_SEASONS)
            table.append(row)
        out[arm] = {name: CAL[arm], "table": table, "at_grid_edge": False}
    return out


def _funnel(o: dict) -> dict:
    h = {"supply": o["supply_units"], "supply_initial": o["supply_units"] * 0.75, "supply_rpt": o["supply_units"] * 0.25,
         "supply_cost": o["supply_cost"], "sales_full": 41_255.0, "sales_early": 3_936.0, "sales_before": 45_191.0,
         "sales_markdown": 5_851.0, "revenue_markdown": 4_994_511.0, "md_markdown": 3_207_377.0,
         "md_markdown_net": 2_730_000.0, "promotion_markdown": 0.0, "gross_markdown": 6_120_693.0,
         "list_markdown": 9_331_331.0, "left_store": o["exit_left_store_units"] + 2, "left_dc": o["exit_left_dc_units"],
         "left": o["exit_left_units"] + 2,
         "left_list": 15_698_025.0, "left_cost": 5_703_327.0, "outlet_transfer": 15_232.0, "outlet_sales": 11_779.0,
         "outlet_revenue": 4_358_495.0, "outlet_gross": 4_644_244.0, "outlet_list": 12_890_092.0,
         "outlet_discount": 8_243_661.0, "outlet_discount_net": 7_750_000.0, "dead_stock": o["dead_stock_units"],
         "dead_stock_cost": 1_338_293.0, "rpt_late_units": 6_020.0,
         "markdown_price_share": 0.6559, "outlet_price_share": 0.3603, "options": OPTIONS, "rpt_late_options": 5,
         "rpt_options": 3}
    return h


def metrics_block(lu: dict, qr: list[dict]) -> dict:
    left = sum(c["exit_left_units"] for c in qr)
    cc = [{"quartile": c["quartile"], "options": int(c["option_count"]), "str_low": c["str_low"], "str_high": c["str_high"],
           "left": c["exit_left_units"], "left_share": c["exit_left_units"] / left, "markdown_try": c["markdown_try"],
           "dead_stock": c["dead_stock_units"], "contribution": c["contribution"], "supply": c["supply_units"]} for c in qr]
    return {"metrics": {k: lu[k] for k in analysis.METRIC_FIELDS}, "quartiles": cc,
            "str": {"p10": 41.55, "p50": 66.67, "p90": 97.38},
            "low_half_left_share": (cc[0]["left"] + cc[1]["left"]) / left}


def analysis_record(o: dict) -> dict:
    seasons = {}
    for z in ("SS23", "AW23", "SS24", "AW24", "SS25"):
        lu = o["runs"]["lumoda"]["metrics"].get(z) or metrics("lumoda", "SS24")
        qr = o["runs"]["lumoda"]["quartiles"].get(z) or quartiles(lu)
        seasons[z] = {"metrics": metrics_block(lu, qr),
            "days": {"first_launch": "2025-02-10", "markdown": "2025-06-30", "exit": "2025-08-25"}, "funnel": _funnel(lu),
            "steps": {"distribution": {"0.30": 6, "0.70": 2}, "early_marked_down": 2, "marked_down_before_lumoda": 0},
            "str": {"p10": 41.55, "p50": 66.67, "p90": 97.38, "low_half_left_share": 0.815,
                    "quartiles": [{"quartile": c, "options": 2, "str_low": 20.0 * c, "str_high": 20.0 * c + 15,
                                   "str_mean": 20.0 * c + 7, "left": 4_000.0 - 900 * c, "left_share": 0.25,
                                   "md_markdown": 600_000.0 * c, "md_markdown_net": 550_000.0 * c, "dead_stock": 900.0,
                                   "supply": 15_000.0} for c in range(1, 5)],
                    "option_str": {}},
            "weekly": [{"week": h, "units": 5_000.0 - 300 * (h + 8)} for h in range(-8, 8)]}
    return {"version": 1, "scale": "full", "code": ANALYSIS, "source": game.PUBLISHED,
            "lumoda_key": o["runs"]["lumoda"]["key"],
            "data": {"first_day": "2023-01-01", "last_day": "2025-12-31"},
            "analysis_seasons": ["SS23", "AW23", "SS24", "AW24", "SS25"], "seasons": seasons}


def _series(start_week: int, n: int) -> list[dict]:
    return [{"week_start": f"2025-{1 + (i // 4):02d}-0{1 + i % 4}", "week": start_week + i, "launch_week": i,
             "sales": float(500 - 10 * i), "rate": 0.0 if start_week + i < 0 else 0.3, "outlet_rate": None,
             "store_stock": float(6_000 - 100 * i), "outlet_stock": 0.0, "dc": 600.0} for i in range(n)]


def _spread(day: str) -> dict:
    return {"day": day, "store": 3_500.0, "dc": 3_088.0, "istanbul": 425.0, "anatolia": 3_075.0, "store_count": 60,
            "largest": [{"store_id": "S040", "name": "Izmir 4", "city": "Izmir", "units": 557.0, "istanbul": False},
                        {"store_id": "S060", "name": "Malatya 1", "city": "Malatya", "units": 419.0, "istanbul": False}]}


def _jumpsuit(oid: str, wave: int, supply: int) -> dict:
    series = _series(-20 if wave == 1 else -10, 40 if wave == 1 else 30)
    return {"option_id": oid, "model_name": "Dungarees", "colour": "Navy", "wave": wave, "list_price": 869.99,
            "cost_price": 334.55, "category": DRESSES, "subcategory": "Jumpsuit", "season": "SS25",
            "launch": "2025-02-10", "markdown": "2025-06-30", "exit": "2025-08-25",
            "decision_day": series[12]["week_start"], "markdown_monday": "2025-06-30",
            "supply_initial": supply, "supply_rpt": 0, "supply": supply, "rpt": [], "weekly": series,
            "sales_before": supply * 0.4, "str_markdown": 40.0, "decision_stock": _spread(series[12]["week_start"]),
            "markdown_stock": _spread("2025-06-30"), "exit_left": {"store": 1_500.0, "dc": 2_000.0},
            "dead_stock": 2_944.0, "lumoda": {"deepest": 0.7, "first_markdown_week": -4}}


def _arm_result(arm: str, role: str) -> dict:
    early = arm in ("opt", "opt_floor", "oracle", "rule")
    path = [{"week": h, "rate": (0.3 if (early and h >= -8) or h >= 0 else 0.0) if role != "few" or arm == "lumoda" else 0.0}
            for h in range(-20, 8)]
    dead = {"lumoda": 2_944.0}.get(arm, 1_200.0 if early else 2_500.0)
    return {"price_path": path, "first_markdown_week": next((r["week"] for r in path if r["rate"] > 0), None),
            "deepest": max(r["rate"] for r in path),
            "result": {"supply_units": 8_390.0, "sales_to_exit": 6_000.0, "sales_to_markdown": 5_000.0,
                       "exit_left_store_units": 900.0, "exit_left_dc_units": 1_400.0, "exit_left_units": 2_300.0,
                       "dead_stock_units": dead, "season_revenue": 4_500_000.0, "outlet_revenue": 300_000.0,
                       "total_revenue": 4_800_000.0, "markdown_try": 400_000.0, "supply_cost": 2_806_874.0,
                       "contribution": 1_993_126.0},
            "decision_day_log": None}


def story_record(o: dict) -> dict:
    scene = dict(SCENE)
    arms = {}
    for arm in report.PATH0:
        name = game.run_name(0, arm) if arm == game.LUMODA else game.run_name(0, arm, "SS25")
        arms[arm] = {"run": name, "key": o["runs"][name]["key"],
                     "options": {role: _arm_result(arm, role) for role in scene}}
    eps = [{"name": a, "eps": e, "clearance_raw": t, "clearance_step": k, "dp_rate": d, "dp_path": [d] * 8 + [0.4] * 8,
            "dp_left": 500.0, "dp_sales": 6_000.0, "dp_revenue": 4_000_000.0}
           for a, e, t, k, d in (("plain", 0.164, 0.99, 0.7, 0.0), ("markdown", 1.47, 0.42, 0.5, 0.0),
                                 ("promotion", 1.88, 0.35, 0.4, 0.3), ("true", 1.92, 0.34, 0.4, 0.3))]
    sh = {"option_id": "MDL0563-GRN", "model_name": "Lumberjack Shirt", "colour": "Green", "wave": 3,
          "list_price": 479.99, "cost_price": 182.43, "supply": 13_050, "supply_initial": 8_700, "supply_rpt": 4_350,
          "sales_before_physical": 5_000.0, "sent_to_stores": 7_700.0, "sales_before": 5_500.0, "str_lumoda": 0.65,
          "str_supply": 0.42, "dead_stock": 5_447.0,
          "rpt": [{"ordered": "2025-06-02", "delivered": "2025-07-02", "units": 4_350, "delivered_to_markdown_days": 2,
                   "ordered_to_markdown_days": -28}],
          "lumoda": {"deepest": 0.3, "first_markdown_week": 0}, "weekly": _series(-10, 30)}
    mlist = {"day": "2025-05-05", "options": 70, "marked_down": 12, "rates": {"0.00": 58, "0.30": 12},
             "rows": [{"option_id": "MDL0606-NVY", "rate": 0.3, "forecast_sales": 6_000.0, "sellable": 6_588.0,
                       "expected_left": 588.0}]}
    jumpsuits = {"many": _jumpsuit("MDL0606-NVY", 1, 8_390), "few": _jumpsuit("MDL0605-NVY", 3, 4_470)}
    for role, t in jumpsuits.items():                  # the published data = path 0 Lumoda's option table (conservation)
        arms["lumoda"]["options"][role]["result"].update(
            supply_units=float(t["supply"]), dead_stock_units=t["dead_stock"], exit_left_dc_units=t["exit_left"]["dc"],
            exit_left_store_units=t["exit_left"]["store"] - 3,
            exit_left_units=t["exit_left"]["dc"] + t["exit_left"]["store"] - 3)
    return {"version": 1, "code": STORY, "scale": "full", "season": "SS25", "scene": scene, "scene_fallback": False,
            "lumoda_key": o["runs"]["lumoda"]["key"], "measure_code": MEASURE,
            "jumpsuits": jumpsuits, "shirt": sh,
            "arms": arms, "missing_arms": [],
            "elasticity": {"option_id": "MDL0606-NVY", "day": "2025-05-05", "weeks_to_markdown": -8, "sellable": 6_588.0,
                           "demand": 3_100.0, "list_price": 869.99, "salvage": 0.13, "category": DRESSES, "eps_rows": eps,
                           "checks": {k: {"log": {}, "computed": {}, "sellable_options": 70, "sellable_equal": 70,
                                          "equal": True} for k in ("opt", "opt_trap")},
                           "arm_decisions": {"opt": 0.3, "opt_trap": 0.0, "oracle": 0.3, "rule": 0.0}, "learnt": "x"},
            "lesson": {"many_opt_first_markdown_week": -8, "lumoda_start_week": -4, "many_before_lumoda": True,
                       "many_before_markdown": True, "few_opt_marked_down": False, "few_opt_first_markdown_week": None},
            "monday_list": {"decision_day": mlist, "markdown_day": {**mlist, "day": "2025-06-30"}},
            "decision_day_consistent": True,
            "markdown_weeks": {arm: {z: {"week": {"-6": 3, "0": OPTIONS + EFFECT[arm][3] - 3}, "none": -EFFECT[arm][3],
                                         "options": OPTIONS} for z in constants.TEST_SEASONS} for arm in report.PATH0}}


def inputs() -> dict:
    """An independent copy on every call (the tests break one field)."""
    o = game_record()
    return copy.deepcopy({"game": o, "calibration": calibration_record(o), "analysis": analysis_record(o),
                          "story": story_record(o)})


def meta(e: dict) -> dict:
    """A run's cache `meta.json`: the key and today's identity (in the R24 arms `parameters()["code"]` too)."""
    m = {"key": e["key"], "parameters": {"case": IDENTITY["case"]},
         **{a: IDENTITY[a] for a in ("code", "data", "versions")}}
    if e["arm"] in game.ABLATION_ARMS:
        m["policies"] = {"markdown": {"parameters": {"arm": e["arm"], "code": IDENTITY["ablation_code"]}}}
    return m


def write(tmp_path: Path, g: dict | None = None, *, demo: bool = True, metas: dict | None = None) -> dict:
    """Writes the inputs to `tmp_path`; `report.prepare`'s keywords. `metas`: run name → `meta.json` (the ones not
    given `meta(e)`)."""
    g = inputs() if g is None else copy.deepcopy(g)
    output = Path(tmp_path) / "output"
    cache = output / "runs"
    output.mkdir(parents=True, exist_ok=True)
    for name in ("game", "calibration", "analysis", "story"):
        if g.get(name) is not None:
            (output / f"{name}.json").write_text(json.dumps(g[name], ensure_ascii=False), encoding="utf-8")
    for e in g["game"]["runs"].values():
        d = cache / f"{e['name']}_{e['key'][:20]}"
        d.mkdir(parents=True, exist_ok=True)
        m = (metas or {}).get(e["name"]) or meta(e)
        (d / "meta.json").write_text(json.dumps(m), encoding="utf-8")
    demo_path = Path(tmp_path) / f"{scenarios.SERIES}.json"
    if demo:
        scenarios.write(scenarios.build(g["game"]), demo_path)
    return {"output": output, "demo_path": demo_path, "measure_code": MEASURE, "analysis_code": ANALYSIS,
            "story_code": STORY, "cache": cache, "identity": IDENTITY}
