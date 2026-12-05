"""A fake of the report's inputs: `game.json`, `analysis.json`, `calibration.json` and `scene.json`.

The report reads the output of a 5-hour grid; that output is not here in a test and **must not** be (`output/`
may be in flight). So the records here are built from scratch, but their shapes are not made up:

* the accuracy record is computed with the **real** `metrics.accuracy` / `metrics.decompose` on a toy
  `referee.Trend` and packed with `game._accuracy_row` / `game._window_weight` / `game._curve_length` — every
  field name the report reads comes from the code the grid writes with;
* the money record is built by hand (no simulation can run) but its metrics follow the **definitions** of
  Markdown calendar's `summarise` (`total_revenue = season_revenue + outlet_revenue`, `contribution =
  total_revenue − supply_cost`, `exit_left_units = store + DC`) and `cost` is computed with the real
  `game.cost_record`;
* `supply_cost` and `supply_units` are **byte-identical** across arms (Markdown calendar R4; Task 7's M15
  measurement), so the contribution gap = the revenue gap holds in the fake data too.

`broken=` breaks a field on purpose (`test_broken_check_is_caught`): the keys are in `MUTATIONS`.

Ported from the Turkish `tests/sahte_rapor.py`.
"""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from markdown_calendar import game as md_game

from life_cycle_curve import constants, game, metrics, referee, story

CURVE_COLUMNS = ["season_type", "level", "group", "wave", "week", "multiplier", "source"]
SUBCATEGORIES = (("Jumper", "Tops", 1, 4.0), ("Jumper", "Tops", 2, 3.0),
                 ("Shirt", "Tops", 1, 2.0), ("Skirt", "Bottoms", 1, 1.0))
WEEKS = 24
MEASURE_CODE = "a" * 64
# Path 0's Lumoda run covers the calibration seasons too (the measured record: AW23, SS24); the other paths'
# Lumoda carries the test seasons only. `totals` sums the **test** seasons only.
CALIBRATION_SEASONS = frozenset({"AW23", "SS24"})
# The curve base per arm: the truth is 0.85; E3 exact, E1 over-forecasts the most, E2b the best (so it resembles
# the order the grid measures and the report's reading lines mean something on the fake data too)
BASES = {"E0": 0.78, "E1": 0.90, "E2a": 0.88, "E2b": 0.87, "E3": 0.85,
         "E2b_diff": 0.92, "E2b_level": 0.93,
         "E2a_b2_t200": 0.885, "E2a_b4_t200": 0.88, "E2a_b2_t50": 0.884, "E2a_b4_t50": 0.879}
# A subcategory the record never had (the `sub` set mutation adds it)
INTRUDER_SUBCATEGORY = "Waistcoat"


# ---------------------------------------------------------------------------
# The toy world
# ---------------------------------------------------------------------------


def curve_table(base: float, season_type: str, length: int = WEEKS) -> pd.DataFrame:
    """A made-up curve in the `Learnt.life_cycle` schema: `base ** week` at every level."""
    rows = []
    for level, groups in (("subcategory", ("Jumper", "Shirt", "Skirt")),
                          ("category", ("Tops", "Bottoms")), ("line", ("Collection",))):
        for group in groups:
            for wave in (1, 2, 3):
                rows += [(season_type, level, group, wave, h, base ** h, level) for h in range(length)]
    t = pd.DataFrame(rows, columns=CURVE_COLUMNS)
    t["wave"] = t["wave"].astype(np.int64)
    t["week"] = t["week"].astype(np.int64)
    t.attrs = {"own_links": 1300, "e1_fallback": 0, "no_link": 0, "excluded_unmeasurable": 0}
    return t


def trend(season: str, path: int = 0) -> referee.Trend:
    """A closed-form `Trend`: the true curve is exactly `0.85^h`; the path scale shifts the cell size."""
    rows = []
    for no, (sub, cat, wave, scale) in enumerate(SUBCATEGORIES):
        for h in range(WEEKS):
            b = {name: 1.0 for name in referee.COMPONENTS}
            b["static"] = scale * (1.0 + 0.05 * path)
            b["life"] = 0.85 ** h
            b["seasonal"] = 1.0 + 0.004 * h          # a non-life component departs from 1 as well
            lam0_trend = 7 * math.prod(b[name] for name in referee.TREND_COMPONENTS)
            rows.append({"cell": no, "subcategory": sub, "category": cat, "wave": wave,
                         "week": h, "days": 7, "lam0_trend": lam0_trend, "lam0": lam0_trend, **b})
    info = {"season": season, "cells": 4, "cell_weeks": 4 * WEEKS,
            "measured_cell_days": 3_700_000 + 1000 * path, "closed_cell_days": 296_000 + 100 * path,
            "pre_launch_cell_days": 940_000 + 200 * path}
    info["dropped_cell_days"] = info["closed_cell_days"] + info["pre_launch_cell_days"]
    return referee.Trend(pd.DataFrame(rows), info)


def input_info(path: int, season: str) -> dict:
    """Record counts in the form of `PathInput.info()[season]` (analysis.json is built consistent with them)."""
    t = 1 if season == "AW24" else 2
    return {"record_rows": 358_957 + 1000 * path + 7000 * t, "raw_rows": 522_845 + 1300 * path + 9000 * t,
            "cells": 24_680 + 100 * path + 300 * t, "learnt": f"identity{path}{t}",
            "exposure_nan_share": 0.0, "exposure_mean": 0.20481036284987808 + 0.001 * path}


# ---------------------------------------------------------------------------
# The accuracy record
# ---------------------------------------------------------------------------


# A different best arm per season: in SS25 E2a has the base closest to the truth (0.85), E2b the furthest. The
# numbers are **computed** (the real `metrics.accuracy`), not set by hand: within a cell the four measures still
# agree, but the two seasons choose different arms. That is finding 1's branch.
# `E2a_b4_t200` is the sweep's **default cell**, i.e. by definition E2a itself: the report's
# `sweep·default cell equals E2a` check tests that, the two must be shifted together.
SEASON_BASES = {"SS25": {"E2a": 0.86, "E2a_b4_t200": 0.86, "E2b": 0.90}}


def bases(season: str, seasons_differ: bool = False) -> dict:
    """Arm → curve base; with `seasons_differ` with `SEASON_BASES`' season shift."""
    if not seasons_differ:
        return BASES
    return {**BASES, **SEASON_BASES.get(season, {})}


def accuracy_record(paths=constants.PATHS, seasons=constants.TEST_SEASONS,
                    arms=game.ACCURACY_ARMS, scale: str = "full",
                    seasons_differ: bool = False) -> dict:
    """The block `game.accuracy_grid` writes into `game.json`, in the toy world with the **real** measures."""
    rows, detail = [], {}
    for path in paths:
        for season in seasons:
            e = trend(season, path)
            actual = referee.true_curve(e, season[:2])
            base = bases(season, seasons_differ)
            curves = {name: curve_table(base[name], season[:2]) for name in arms}
            if "E3" in curves:
                # The oracle is the truth itself (`referee.e3_oracle`): its curve is **the same** as the true
                # curve, otherwise the report's "E3 error-free" check would fail by construction on fake data
                e3 = actual.copy()
                e3.attrs = {"oracle": True}
                curves["E3"] = e3
            arm_records = {}
            for name in arms:
                d = metrics.accuracy(curves[name], e, actual=actual)
                arm_records[name] = d
                rows.append(game._accuracy_row(path, season, name, d, curves[name]))
            dec_arm = "E1"
            detail[f"{path}_{season}"] = {
                "arms": arm_records, "decomposition": metrics.decompose(curves[dec_arm], e),
                "decomposition_arm": dec_arm, "referee_info": e.info,
                "phases": {int(d): list(v) for d, v in metrics.PHASES[season].items()},
                "window_weight": game._window_weight(e, metrics.PHASES[season]),
                "input": input_info(path, season),
                "curve_length": {name: game._curve_length(curves[name]) for name in arms},
                "curve_info": {name: game.curve_info(curves[name]) for name in arms}}
    return {"scale": scale, "arms": list(arms), "paths": [int(y) for y in paths],
            "seasons": list(seasons), "rows": rows, "detail": detail}


# ---------------------------------------------------------------------------
# The money record
# ---------------------------------------------------------------------------

# Arm × path contribution shift (TRY m); E3 the highest, E1 the base. The spread across paths is volatile enough to
# make the sign count (`direction_count`) below 5: the report's "in how many paths the same direction" line means
# something.
CONTRIBUTION_SHIFT = {"E1": (0.0, 0.0, 0.0, 0.0, 0.0),
                      "E2a": (-1.8, 0.4, -0.6, 0.3, -0.5),
                      "E2b": (-1.2, 0.7, -0.2, 0.5, -0.1),
                      "E3": (-0.3, 1.1, 1.6, 0.6, 2.4)}
SIDE_SHIFT = {"E1": (0.0, 0.0, 0.0, 0.0, 0.0),
              "E2a": (0.9, 0.2, 0.3, 0.1, 0.4),
              "E2b": (0.7, 0.3, 0.2, 0.2, 0.3),
              "E3": (-0.2, 0.5, 0.7, 0.3, 0.9)}
RULE_SHIFT = (-4.0, -3.4, -3.9, -3.1, -4.4)
LUMODA_SHIFT = (-9.0, -8.2, -8.8, -7.9, -9.4)


def _metrics(season_revenue: float, outlet_revenue: float, supply_cost: float, supply_units: float,
             store: float, dc: float) -> dict:
    """A metric dict following the definitions of Markdown calendar's `summarise` (the report's checks test
    them)."""
    revenue = season_revenue + outlet_revenue
    return {"option_count": 1456.0, "season_revenue": season_revenue, "outlet_revenue": outlet_revenue,
            "total_revenue": revenue, "gross_profit": revenue - 0.62 * supply_cost,
            "contribution": revenue - supply_cost,
            "markdown_try": 0.11 * revenue, "markdown_try_online": 0.02 * revenue,
            "promotion_try": 0.03 * revenue, "transaction_discount_try": 0.01 * revenue,
            "outlet_discount_try": 0.04 * revenue,
            "supply_units": supply_units, "supply_cost": supply_cost,
            "full_price_str": 61.25, "end_str": 88.4,
            "exit_left_units": store + dc, "exit_left_store_units": store,
            "exit_left_dc_units": dc, "exit_left_list_value": 3.1 * (store + dc),
            "exit_left_cost": 1.2 * (store + dc), "dead_stock_units": 0.4 * dc,
            "dead_stock_cost": 1.2 * 0.4 * dc, "marked_down_options": 1290.0,
            "first_markdown_week_median": -3.0, "mean_deepest": 38.5, "exempt_markdown_start_str": 72.1,
            "availability": 96.42, "lost_sales_rate": 3.58}


def _side_effects(gap: float, lumoda_base: float) -> dict:
    return {"revenue_gap_non_test": gap, "revenue_non_test_lumoda": lumoda_base,
            "revenue_gap_basic": 0.6 * gap, "revenue_gap_collection": 0.1 * gap,
            "revenue_gap_nos": 0.2 * gap, "revenue_gap_outlet": 0.1 * gap,
            "substitute_received": 4788.0, "substitute_received_lumoda": 4647.0,
            "substitute_received_gap": 141.0,
            "substituted": 8144.0, "substituted_lumoda": 7074.0, "substituted_gap": 1070.0,
            "manual_transfer_gap": 5.0, "manual_transfer_gap_test": -10.0}


def _run(name: str, path: int, arm: str, season: str | None, metrics_: dict, *, curve: str | None = None,
         side: dict | None = None, alpha: float | None = None, lumoda_key: str = "",
         seasons: tuple | None = None) -> dict:
    """A run record. If `season is None` (Lumoda) `metrics` and `option_table` are **season keyed** and the
    record carries no contract (`conservation`) — the measured record has that shape
    (`test_lumoda_record_is_season_keyed`). `seasons` are the seasons Lumoda covers."""
    season_set = tuple(seasons or constants.TEST_SEASONS)
    r = {"name": name, "path": int(path), "arm": arm, "season": season, "value": alpha, "calibration": False,
         "description": arm, "parameters": {"arm": arm} | ({"alpha": alpha} if alpha is not None else {}),
         "key": f"key_{name}", "lumoda_key": lumoda_key, "measure_code": MEASURE_CODE,
         "metrics": metrics_, "valid": True,
         "option_table": (f"measurement/{name}.parquet" if season is not None
                          else {s: f"measurement/{name}_{s}.parquet" for s in season_set})}
    if season is not None:
        # Contracts only on arm runs: Lumoda is the base run, `run_one` writes no `conservation` for it
        r["conservation"] = {a: True for a in ("rpt_identical", "initial_allocation_identical",
                                               "supply_identical", "ladder", "no_shallowing", "window",
                                               "calendar_floor")}
    if side is not None:
        r["side_effects"] = side
    if curve is not None:
        r["curve"] = curve
        r["curve_identity"] = f"identity_{curve}_{path}_{season}"
    return r


def money_records(paths=constants.PATHS, seasons=constants.TEST_SEASONS,
                  arms=constants.MONEY_ARMS) -> tuple[dict, dict]:
    """(`runs`, the `paths` info): per path Lumoda, per season the four `opt` arms and `rule`."""
    runs, path_info = {}, {}
    for path in paths:
        path = int(path)
        lum_key = f"key_{game.run_name(path, md_game.LUMODA)}"
        for season in seasons:
            t = 1 if season == "AW24" else 2
            supply_cost = 17_316_741.90 + 1_000_000 * path + 500_000 * t     # BYTE-IDENTICAL across arms
            supply_units = 1_284_310.0 + 10_000 * path + 5_000 * t
            base = 382_000_000.0 + 3_000_000 * path + 11_000_000 * t
            for arm in arms:
                name = game.run_name(path, constants.CONSUMER, season, arm)
                revenue = base + 1e6 * CONTRIBUTION_SHIFT[arm][path]
                runs[name] = _run(name, path, constants.CONSUMER, season,
                                  _metrics(0.93 * revenue, 0.07 * revenue, supply_cost, supply_units,
                                           74_000.0 + 10 * path, 31_000.0 + 10 * t),
                                  curve=arm, side=_side_effects(1e6 * SIDE_SHIFT[arm][path], 223_347_449.5),
                                  lumoda_key=lum_key)
            name = game.run_name(path, constants.CONTROL, season)
            revenue = base + 1e6 * RULE_SHIFT[path]
            runs[name] = _run(name, path, constants.CONTROL, season,
                              _metrics(0.93 * revenue, 0.07 * revenue, supply_cost, supply_units,
                                       74_000.0 + 10 * path, 31_000.0 + 10 * t),
                              side=_side_effects(1e6 * -0.4, 223_347_449.5), alpha=1.0,
                              lumoda_key=lum_key)
        name = game.run_name(path, md_game.LUMODA)
        # Lumoda's metrics are **per season**; path 0 covers the calibration seasons too
        lum_seasons = tuple(seasons) + (tuple(sorted(CALIBRATION_SEASONS)) if path == 0 else ())
        lum_metrics = {}
        for i, season in enumerate(lum_seasons, start=1):
            revenue = 382_000_000.0 + 3_000_000 * path + 11_000_000 * i + 1e6 * LUMODA_SHIFT[path]
            lum_metrics[season] = _metrics(0.93 * revenue, 0.07 * revenue,
                                           17_316_741.90 + 1_000_000 * path + 500_000 * i,
                                           1_284_310.0 + 10_000 * path + 5_000 * i,
                                           74_000.0 + 10 * path, 31_000.0 + 10 * i)
        runs[name] = _run(name, path, md_game.LUMODA, None, lum_metrics, lumoda_key=lum_key, seasons=lum_seasons)
        runs[name]["key"] = lum_key
        path_info[str(path)] = {"path": path, "source": "published" if path == 0 else "run",
                                "lumoda": game.run_name(path, md_game.LUMODA), "lumoda_key": lum_key,
                                "curve_input": {s: input_info(path, s) for s in seasons}}
    return runs, path_info


def _sum(runs: dict, names: list[str], field_: str) -> dict:
    first = runs[names[0]][field_]
    return {a: sum(float(runs[name][field_][a]) for name in names) for a in first}


def _sum_blocks(blocks: list[dict]) -> dict:
    """Sums several metric dicts (like Lumoda's season blocks)."""
    return {a: sum(float(b[a]) for b in blocks) for a in blocks[0]}


def totals(runs: dict, paths=constants.PATHS, seasons=constants.TEST_SEASONS,
           arms=constants.MONEY_ARMS) -> dict:
    """The `game.totals_record` form: the **sum** of the two seasons (the record's metrics are summed instead of
    the parquet; fields whose definition is not additive (STR, median) are not apportioned — the report does not
    read them from the totals)."""
    result: dict = {}
    for path in paths:
        path = int(path)
        for arm in (md_game.LUMODA, constants.CONTROL, *arms):
            if arm == md_game.LUMODA:
                names = [game.run_name(path, md_game.LUMODA)]
                side = None
            elif arm == constants.CONTROL:
                names = [game.run_name(path, constants.CONTROL, s) for s in seasons]
                side = _sum(runs, names, "side_effects")
            else:
                names = [game.run_name(path, constants.CONSUMER, s, arm) for s in seasons]
                side = _sum(runs, names, "side_effects")
            # `totals_record` **joins** the two seasons' option tables and calls `summarise`: units and amounts
            # sum (`option_count` = the join's row count sums too), ratios and medians are computed again. The
            # fake record keeps that distinction. Lumoda's blocks are season keyed **inside one run**, so its
            # total comes from there (test seasons only).
            if arm == md_game.LUMODA:
                blocks = [runs[names[0]]["metrics"][s] for s in seasons]
                o = _sum_blocks(blocks)
                first_block = blocks[0]
            else:
                o = _sum(runs, names, "metrics")
                first_block = runs[names[0]]["metrics"]
            for a in ("full_price_str", "end_str", "first_markdown_week_median", "mean_deepest",
                      "exempt_markdown_start_str", "availability", "lost_sales_rate"):
                o[a] = float(first_block[a])
            result.setdefault(str(path), {})[arm] = {
                "metrics": o, **({"side_effects": side} if side is not None else {}),
                "valid": True, "runs": names}
    return result


def cost(runs: dict, totals_: dict, paths=constants.PATHS,
         seasons=constants.TEST_SEASONS, arms=constants.MONEY_ARMS) -> dict:
    """The same as `game.cost_record`: the real `metrics.cost`."""
    return game.cost_record(runs, totals_, paths, seasons, arms)


# ---------------------------------------------------------------------------
# analysis.json and calibration.json
# ---------------------------------------------------------------------------

SUB_SHARES = {"Jumper": 0.42, "Shirt": 0.34, "Skirt": 0.24}


def analysis_record(path: int = 0, seasons=constants.TEST_SEASONS, scale: str = "full",
                    code: str = "analysiscode") -> dict:
    """A fake record in the form of `analysis.measure`'s output; its numbers **consistent** with `input_info`
    (the report's cross check tests that the two say the same thing)."""
    season_block = {}
    for season in seasons:
        g = input_info(path, season)
        rows = g["record_rows"]
        in_stock = 5 * rows
        sub = {}
        for name, share in SUB_SHARES.items():
            sub[name] = {"rows": int(round(share * rows)), "in_stock_days": float(round(share * in_stock)),
                         "adjusted_sales": float(round(share * 0.3 * in_stock))}
        # so the total does not drift once the shares are rounded: the remainder goes to the first subcategory
        first = next(iter(SUB_SHARES))
        sub[first]["rows"] += rows - sum(a["rows"] for a in sub.values())
        sub[first]["in_stock_days"] += in_stock - sum(a["in_stock_days"] for a in sub.values())
        sub[first]["adjusted_sales"] += 0.3 * in_stock - sum(a["adjusted_sales"] for a in sub.values())
        bins = {"-1": 0, "0": rows // 4, "1": rows // 4, "2": rows // 4, "3": rows - 3 * (rows // 4)}
        season_block[season] = {
            "records": {"rows": rows, "cells": g["cells"], "options": 1456, "stores": 80,
                        "subcategories": len(SUB_SHARES), "max_week": 26, "in_stock_days": float(in_stock),
                        "adjusted_sales": 0.3 * in_stock, "sub": sub},
            "raw": {"rows": g["raw_rows"], "cells": g["cells"], "gross_sales": 0.33 * in_stock,
                    "days": 7.0 * g["raw_rows"]},
            "exposure": {"rows": rows, "unmeasurable": 0, "unmeasurable_share": 0.0,
                         "mean": g["exposure_mean"], "p10": 0.02, "p50": 0.17, "p90": 0.46,
                         "bin_edges": [0.06, 0.17, 0.31], "bin_rows": bins,
                         "siblings_mean": 18.4, "siblings_min": 0, "siblings_max": 61,
                         "rows_without_siblings": 912, "continuity_mean": 4.3, "continuity_max": 11},
            "learnt": g["learnt"], "end": "learning end"}
    return {"version": 1, "scale": scale, "code": code, "path": int(path), "source": "published",
            "seasons": season_block}


def calibration_record(measure_code: str = MEASURE_CODE) -> dict:
    """The form of the measured calibration: the α table is **flat** (the gap between the best and the second
    is 0.04%)."""
    return {"scale": "full", "measure_code": measure_code, "lumoda_key": "key_lumoda",
            "criterion": "contribution (the sum of the two calibration seasons)",
            "earliest_decision": {"AW23": "2023-11-13", "SS24": "2024-05-06"},
            "rule": {"alpha": 1.0, "at_grid_edge": False,
                     "table": [{"value": 0.6, "total": 700_298_940.10, "valid": True},
                               {"value": 0.8, "total": 707_465_484.21, "valid": True},
                               {"value": 1.0, "total": 709_701_545.99, "valid": True},
                               {"value": 1.25, "total": 709_419_886.47, "valid": True},
                               {"value": 1.5, "total": 706_122_310.08, "valid": True}]},
            "uniform": {"rate": 0.40, "at_grid_edge": False,
                        "table": [{"value": 0.30, "total": 682_419_474.54, "valid": True},
                                  {"value": 0.40, "total": 683_642_947.94, "valid": True},
                                  {"value": 0.50, "total": 681_997_969.91, "valid": True}]}}


# ---------------------------------------------------------------------------
# The scene record (output/scene.json)
# ---------------------------------------------------------------------------

# The injected pool is measured with the **real** `story` code (as the accuracy record is measured with
# `metrics.accuracy`): every field name and every identity the report reads comes from the writing code.
# Window weeks 0–1, phase 1 week 3, phase 2 weeks 4–6 (half-open ranges); the window's daily trend rate is 10,
# its daily λ0 rate 25 (the two are NOT a fixed multiple of each other).
SCENE_PHASES = metrics.Phases(window=(0, 2), phase1=(3, 4), phase2=(4, 7))
# The middle week of phase 2 is in stock on **one** day only (so its daily rate is high): that the actual ratio
# is a `day-weighted` mean can only be measured on unequal days — if every week has 7 days the weighted mean is
# the plain mean itself and a mutation dropping the weight cannot be told apart in the fixture (in the measured
# report every week has 7 days: no distinction can be made there).
SCENE_BASE = {0: (7, 140.0, 70.0), 1: (7, 210.0, 70.0), 2: (7, 140.0, 70.0), 3: (7, 140.0, 70.0),
              4: (7, 70.0, 35.0), 5: (1, 28.0, 14.0), 6: (7, 14.0, 7.0)}
SCENE_SUB, SCENE_CAT = "Jumper", "Tops"
SCENE_STORES = (("S001", 3.0), ("S002", 2.0), ("S003", 1.0))
# The multiplier shift per store: `0.0054 + 0.013 · i`. The shift must **not be zero**, otherwise the ratios come
# out exact at three decimals and an implementation computing the weekly `excess` from the RAW values gives the
# same number as the gap of the printed cells: the fixture cannot tell that mutation apart. 0.0054 lifts week 4
# of the scene's cell above the rounding boundary (0.xxx5) — raw gap 0.613, gap of the printed cells 0.612 (the
# measured real report has the same split: week 16).
SCENE_SHIFT = (0.0054, 0.013)
# option → (wave, phase 2 trend multiplier). A small multiplier means a low actual, i.e. a large **excess**.
# `JMP9`'s multiplier is 4: the actual stays ABOVE E1 (negative excess); it counts in the pool but cannot be a
# candidate. `JMP0` has the smallest multiplier but a microscopic cell (0 units): the candidate filter drops it
# as well, i.e. the scene is NOT the pool's largest excess — the record's `scene` search really does work.
SCENE_OPTIONS = (("JMP1", 1, 0.25), ("JMP2", 1, 0.50), ("JMP3", 1, 0.80),
                 ("JMP4", 2, 0.20), ("JMP5", 2, 0.45), ("JMP6", 2, 0.75),
                 ("JMP7", 3, 0.30), ("JMP8", 3, 0.60), ("JMP9", 3, 4.00))
SCENE_MICRO = ("JMP0", 1, 0.15, 0.0005)


def _scene_cell(multiplier: float, scale: float, shift: float = 0.0) -> dict:
    """Week → (days, λ0, λ0 trend): the phase 2 trend is scaled by `multiplier + shift` (the actual ratio, i.e.
    the excess, changes), the whole λ0 grows with `scale` (the excess expected units change, the ratios do not).
    `shift` gives a small difference per store: so the percentiles' neighbours do not come out equal, otherwise a
    mutation breaking the interpolation weight cannot be told apart in the fixture."""
    return {h: (g, lam * scale, tr * scale * (multiplier + shift if h >= 4 else 1.0))
            for h, (g, lam, tr) in SCENE_BASE.items()}


def scene_trend() -> referee.Trend:
    """The Jumper pool: 9 options × 3 stores + a microscopic cell (28 cells, three waves)."""
    rows = []
    cells = {(o, m, wave): _scene_cell(multiplier, scale, SCENE_SHIFT[0] + SCENE_SHIFT[1] * i)
             for o, wave, multiplier in SCENE_OPTIONS
             for i, (m, scale) in enumerate(SCENE_STORES)}
    o, wave, multiplier, scale = SCENE_MICRO
    cells[(o, SCENE_STORES[0][0], wave)] = _scene_cell(multiplier, scale)
    for (option, store, wave), weeks in cells.items():
        for week, (days, lam0, lam0_trend) in weeks.items():
            rows.append({"option_id": option, "store_id": store, "wave": int(wave),
                         "subcategory": SCENE_SUB, "category": SCENE_CAT, "week": week,
                         "days": days, "lam0": lam0, "lam0_trend": lam0_trend})
    return referee.Trend(pd.DataFrame(rows), {"season": "AW24"})


SCENE_CURVE = [1.0, 1.0, 1.0, 1.0, 0.7153, 0.8, 0.8]


def scene_curve() -> pd.DataFrame:
    """The same curve in three waves: 1.0 in the window, 0.7153 · 0.8 · 0.8 in phase 2. The first phase 2 week's
    multiplier is **not exact**: in the scene's cell the raw gap of the weekly excess (0.613) departs from the gap
    of the printed cells (0.612), i.e. the fixture can bite the `·week·excess from printed ratios` check too
    (the measured report has the same split in week 16)."""
    return pd.DataFrame([{"season_type": "AW", "level": "subcategory", "group": SCENE_SUB,
                          "wave": d, "week": h, "multiplier": c, "source": "subcategory"}
                         for d in (1, 2, 3) for h, c in enumerate(SCENE_CURVE)])


def scene_record(scale: str = "full") -> dict:
    """A fake `output/scene.json`: with the **real** `story` code, on an injected pool."""
    e, curve = scene_trend(), scene_curve()
    phases = {d: SCENE_PHASES for d in (1, 2, 3)}
    chart = story.scene_chart(e, curve, sub=SCENE_SUB, phases=phases)
    candidates = story.sort_candidates(story.lesson_carriers(chart)).head(5).copy()
    candidates["name"] = [f"{x} Jumper" for x in candidates["option_id"]]
    candidates["store_name"] = [f"Store {x[-1]}" for x in candidates["store_id"]]
    head = candidates.iloc[0]
    weeks = story.cell_weeks(e, curve, head["option_id"], head["store_id"],
                             int(story._scene_row(chart, head)["wave"]), sub=SCENE_SUB, phases=phases)
    return story.record(candidates, chart, weeks, path=0, season="AW24", phases=SCENE_PHASES,
                        sub=SCENE_SUB, scale=scale)


# ---------------------------------------------------------------------------
# The whole record and the mutations
# ---------------------------------------------------------------------------


_CACHE: dict = {}


def game_record(paths=constants.PATHS, seasons=constants.TEST_SEASONS, scale: str = "full",
                seasons_differ: bool = False) -> dict:
    """The whole `game.json` record. **Cached**, and every call returns a deep copy: the accuracy block runs the
    real `metrics.accuracy` for 5 paths × 2 seasons × 11 arms (seconds) and the mutation tests must not rebuild
    it. Without the copy one test's mutation would leak into another."""
    key = (tuple(int(y) for y in paths), tuple(seasons), scale, seasons_differ)
    if key not in _CACHE:
        runs, path_info = money_records(paths, seasons)
        tot = totals(runs, paths, seasons)
        _CACHE[key] = {"scale": scale, "runs": runs, "paths": path_info, "totals": tot,
                       "accuracy": accuracy_record(paths, seasons, scale=scale,
                                                   seasons_differ=seasons_differ),
                       "cost": cost(runs, tot, paths, seasons), "curve_overlap": []}
    return copy.deepcopy(_CACHE[key])


def _detail(o: dict, path: int = 0, season: str = "AW24") -> dict:
    return o["accuracy"]["detail"][f"{path}_{season}"]


def _row(o: dict, arm: str, path: int = 0, season: str = "AW24") -> dict:
    for s in o["accuracy"]["rows"]:
        if s["arm"] == arm and s["path"] == path and s["season"] == season:
            return s
    raise KeyError((arm, path, season))


def _opt(o: dict, arm: str, path: int = 0, season: str = "AW24") -> dict:
    return o["runs"][game.run_name(path, constants.CONSUMER, season, arm)]


def _rule(o: dict, path: int = 0, season: str = "AW24") -> dict:
    return o["runs"][game.run_name(path, constants.CONTROL, season)]


def _breakdown(o: dict, arm: str = "E1", path: int = 0, season: str = "AW24") -> dict:
    return _detail(o, path, season)["arms"][arm]


def _exp(a: dict, season: str = "AW24") -> dict:
    return a["seasons"][season]["exposure"]


def _rec(a: dict, season: str = "AW24") -> dict:
    return a["seasons"][season]["records"]


P2_LUMODA = game.run_name(2, md_game.LUMODA)

# Every mutation targets a separate conservation **family**; the test runs them one by one and checks that the
# report fails and that the message names that family. The second field is the text that **must appear** in the
# message (mostly the section name; for mutations falling to the input check, that check's sentence).
MUTATIONS: dict = {
    # DISCOVERY
    "discovery_record_rows": (lambda o, a, k: a["seasons"]["AW24"]["records"].update(rows=1), "DISCOVERY"),
    "discovery_bin_total": (lambda o, a, k: a["seasons"]["AW24"]["exposure"]["bin_rows"]
                            .update({"0": 7}), "DISCOVERY"),
    "discovery_sub_total": (lambda o, a, k: a["seasons"]["AW24"]["records"]["sub"]["Skirt"].update(rows=3),
                            "DISCOVERY"),
    "discovery_referee_dropped": (lambda o, a, k: _detail(o)["referee_info"].update(dropped_cell_days=5),
                                  "DISCOVERY"),
    "discovery_window_lam0": (lambda o, a, k: _detail(o)["window_weight"].update(lam0=5.0), "DISCOVERY"),
    "discovery_cross_cells": (lambda o, a, k: a["seasons"]["AW24"]["records"].update(cells=9), "DISCOVERY"),
    "discovery_percentile": (lambda o, a, k: a["seasons"]["AW24"]["exposure"].update(p50=0.9), "DISCOVERY"),
    # ACCURACY
    "accuracy_sub_lam0": (lambda o, a, k: _detail(o)["arms"]["E1"]["sub"]["Jumper"].update(lam0=5.0),
                          "ACCURACY"),
    "accuracy_coverage": (lambda o, a, k: _row(o, "E1").update(coverage=0.5), "ACCURACY"),
    "accuracy_bias": (lambda o, a, k: _row(o, "E1").update(bias_phase1=9.0), "ACCURACY"),
    "accuracy_oracle": (lambda o, a, k: _row(o, "E3").update(wape=0.3), "ACCURACY"),
    "accuracy_cross_arm_lam0": (lambda o, a, k: _row(o, "E2a").update(lam0=5.0), "ACCURACY"),
    "accuracy_weekly_share": (lambda o, a, k: _detail(o)["arms"]["E1"]["weekly"][3]
                              .update(weight_share=0.9), "ACCURACY"),
    "accuracy_tail_n": (lambda o, a, k: _detail(o)["arms"]["E1"]["tail"].update(n=3), "ACCURACY"),
    "accuracy_pooled_wape": (lambda o, a, k: _row(o, "E1").update(wape=0.5), "ACCURACY"),
    # DECOMPOSITION
    "decomposition_product": (lambda o, a, k: _detail(o)["decomposition"]["phase1"]["components"]
                              .update(seasonal=2.0), "DECOMPOSITION"),
    "decomposition_log_share": (lambda o, a, k: _detail(o)["decomposition"]["phase1"]["log_share"]
                                .update(life=0.1), "DECOMPOSITION"),
    "decomposition_non_life": (lambda o, a, k: _detail(o)["decomposition"]["phase1"].update(non_life=3.0),
                               "DECOMPOSITION"),
    "decomposition_bias": (lambda o, a, k: _detail(o)["decomposition"]["phase1"].update(bias=7.0),
                           "DECOMPOSITION"),
    "decomposition_actual": (lambda o, a, k: _detail(o)["decomposition"]["phase2"].update(actual=0.9),
                             "DECOMPOSITION"),
    # MONEY
    "money_total_revenue": (lambda o, a, k: _opt(o, "E1")["metrics"].update(total_revenue=1.0), "MONEY"),
    "money_contribution": (lambda o, a, k: _opt(o, "E1")["metrics"].update(contribution=1.0), "MONEY"),
    "money_supply_cost": (lambda o, a, k: _opt(o, "E2b")["metrics"].update(supply_cost=1.0), "MONEY"),
    "money_left": (lambda o, a, k: _opt(o, "E1")["metrics"].update(exit_left_units=1.0), "MONEY"),
    "money_total_contribution": (lambda o, a, k: o["totals"]["0"]["E1"]["metrics"].update(contribution=1.0),
                                 "MONEY"),
    "money_median": (lambda o, a, k: o["cost"]["AW24"]["e3_minus_e1"].update(median=1.0), "MONEY"),
    "money_direction_count": (lambda o, a, k: o["cost"]["AW24"]["e3_minus_e1"].update(direction_count=5),
                              "MONEY"),
    "money_path_gap": (lambda o, a, k: o["cost"]["AW24"]["e3_minus_e1"]["path_gaps"].update({"2": 1.0}),
                       "MONEY"),
    "money_overlap": (lambda o, a, k: o.update(curve_overlap=[{"path": 0, "season": "AW24",
                                                               "arms": ["E1", "E2a"]}]), "MONEY"),
    "money_curve_label": (lambda o, a, k: _opt(o, "E2a").update(curve="E1"), "MONEY"),
    "money_contract": (lambda o, a, k: _opt(o, "E1")["conservation"].update(supply_identical=False), "MONEY"),
    "money_summary_error": (lambda o, a, k: o.update(summary_error={"cost": "KeyError: contribution"}),
                            "summary error"),
    # CONTROL
    "control_alpha": (lambda o, a, k: o["runs"][game.run_name(0, constants.CONTROL, "AW24")]
                      ["parameters"].update(alpha=0.6), "CONTROL"),
    "control_curve": (lambda o, a, k: o["runs"][game.run_name(0, constants.CONTROL, "AW24")]
                      .update(curve="E1"), "CONTROL"),
    "control_measure_code": (lambda o, a, k: _opt(o, "E1").update(measure_code="b" * 64), "CONTROL"),
    # --- second round: conservation families not covered by a mutation in the first round ---
    "discovery_sub_in_stock": (lambda o, a, k: _rec(a)["sub"]["Skirt"].update(in_stock_days=3.0),
                               "DISCOVERY"),
    "discovery_sub_sales": (lambda o, a, k: _rec(a)["sub"]["Skirt"].update(adjusted_sales=3.0), "DISCOVERY"),
    "discovery_subcategory_count": (lambda o, a, k: _rec(a).update(subcategories=9), "DISCOVERY"),
    "discovery_continuity_siblings": (lambda o, a, k: _exp(a).update(continuity_mean=99.0), "DISCOVERY"),
    "discovery_exposure_range": (lambda o, a, k: _exp(a).update(p90=1.4), "DISCOVERY"),
    "discovery_bin_edge_order": (lambda o, a, k: _exp(a).update(bin_edges=[0.3, 0.1, 0.2]), "DISCOVERY"),
    "discovery_bin_edge_count": (lambda o, a, k: _exp(a).update(bin_edges=[0.1, 0.2]), "DISCOVERY"),
    "discovery_unmeasurable_bin": (lambda o, a, k: _exp(a)["bin_rows"].update({"-1": 5}), "DISCOVERY"),
    "discovery_unmeasurable_share": (lambda o, a, k: _exp(a).update(unmeasurable_share=0.5), "DISCOVERY"),
    "discovery_cross_raw": (lambda o, a, k: a["seasons"]["AW24"]["raw"].update(rows=5), "DISCOVERY"),
    "discovery_cross_exposure": (lambda o, a, k: _exp(a).update(mean=0.5), "DISCOVERY"),
    "discovery_referee_season": (lambda o, a, k: _detail(o)["referee_info"].update(season="SS25"),
                                 "DISCOVERY"),
    "discovery_referee_measured": (lambda o, a, k: _detail(o)["referee_info"].update(measured_cell_days=5),
                                   "DISCOVERY"),
    "discovery_empty_window": (lambda o, a, k: _detail(o)["window_weight"].update(empty_window=2),
                               "DISCOVERY"),
    "discovery_window_groups": (lambda o, a, k: _detail(o)["window_weight"].update(group_count=0),
                                "DISCOVERY"),
    "discovery_window_shares": (lambda o, a, k: _detail(o)["window_weight"].update(phase1_share=0.9),
                                "DISCOVERY"),
    "accuracy_actual_across_arms": (lambda o, a, k: _row(o, "E2a").update(phase1_actual=0.9), "ACCURACY"),
    "accuracy_oracle_forecast": (lambda o, a, k: _row(o, "E3").update(phase1_forecast=0.9), "ACCURACY"),
    "accuracy_oracle_bias": (lambda o, a, k: _row(o, "E3").update(bias_phase2=1.4), "ACCURACY"),
    "accuracy_sub_wape": (lambda o, a, k: _breakdown(o)["sub"]["Jumper"].update(wape=0.9), "ACCURACY"),
    "accuracy_sub_symmetric": (lambda o, a, k: _breakdown(o)["sub"]["Jumper"].update(symmetric_wape=0.9),
                               "ACCURACY"),
    "accuracy_sub_weight": (lambda o, a, k: _breakdown(o)["sub"]["Jumper"].update(weight=0.9), "ACCURACY"),
    "accuracy_sub_bias": (lambda o, a, k: _breakdown(o)["sub"]["Jumper"]["trend_bias"]
                          .update(phase2=9.0), "ACCURACY"),
    "accuracy_sub_set": (lambda o, a, k: _breakdown(o, "E2a")["sub"]
                         .update({INTRUDER_SUBCATEGORY: dict(_breakdown(o, "E2a")["sub"]["Jumper"])}),
                         "ACCURACY"),
    "accuracy_trend_bias": (lambda o, a, k: _breakdown(o)["trend_bias"].update(phase2=9.0), "ACCURACY"),
    "accuracy_tail_share": (lambda o, a, k: _breakdown(o)["tail"].update(weight_share=0.012), "ACCURACY"),
    "accuracy_tail_start": (lambda o, a, k: _breakdown(o)["tail"].update(start=5), "ACCURACY"),
    "accuracy_curve_length": (lambda o, a, k: _row(o, "E1").update(last_week_min=99), "ACCURACY"),
    "accuracy_curve_groups": (lambda o, a, k: _row(o, "E1").update(curve_group_count=0), "ACCURACY"),
    "accuracy_sweep_label": (lambda o, a, k: _row(o, "E2a_b2_t50").update(threshold=200), "ACCURACY"),
    "accuracy_negative_measure": (lambda o, a, k: _row(o, "E1").update(symmetric_wape=-0.1), "ACCURACY"),
    "accuracy_sweep_default": (lambda o, a, k: _row(o, "E2a_b4_t200").update(wape=0.9), "ACCURACY"),
    "accuracy_arm_set": (lambda o, a, k: o["accuracy"]["arms"].remove("E2a_b2_t50"), "ACCURACY"),
    "accuracy_row_repeat": (lambda o, a, k: o["accuracy"]["rows"]
                            .append(dict(o["accuracy"]["rows"][0])), "ACCURACY"),
    "accuracy_season_set": (lambda o, a, k: o["accuracy"].update(seasons=["AW24"]), "ACCURACY"),
    "accuracy_path_set": (lambda o, a, k: o["accuracy"].update(paths=[0, 1, 2, 3]), "ACCURACY"),
    "accuracy_scale": (lambda o, a, k: o["accuracy"].update(scale="small"), "ACCURACY"),
    "decomposition_sub_product": (lambda o, a, k: _detail(o)["decomposition"]["sub"]["Jumper"]["phase2"]
                                  ["components"].update(seasonal=2.0), "DECOMPOSITION"),
    "decomposition_component_set": (lambda o, a, k: _detail(o)["decomposition"]["phase1"].update(
        components=dict(reversed(list(_detail(o)["decomposition"]["phase1"]["components"].items())))),
        "DECOMPOSITION"),
    "decomposition_arm": (lambda o, a, k: _detail(o).update(decomposition_arm="E2a"), "DECOMPOSITION"),
    "money_supply_units": (lambda o, a, k: _opt(o, "E2b")["metrics"].update(supply_units=1.0), "MONEY"),
    "money_option_count": (lambda o, a, k: _opt(o, "E2b")["metrics"].update(option_count=1.0), "MONEY"),
    "money_cost_key": (lambda o, a, k: o["cost"]["AW24"].pop("e2a_minus_e1"), "MONEY"),
    "money_cost_path_count": (lambda o, a, k: o["cost"]["AW24"]["e3_minus_e1"].update(path_count=3),
                              "MONEY"),
    "money_curve_identity_same": (lambda o, a, k: _opt(o, "E2a").update(
        curve_identity=_opt(o, "E2b")["curve_identity"]), "MONEY"),
    "money_curve_identity_missing": (lambda o, a, k: _opt(o, "E2a").update(curve_identity=""), "MONEY"),
    "money_run_invalid": (lambda o, a, k: _opt(o, "E1").update(valid=False), "MONEY"),
    "money_lumoda_key": (lambda o, a, k: _opt(o, "E1").update(lumoda_key="otherkey"), "MONEY"),
    "money_total_invalid": (lambda o, a, k: o["totals"]["0"]["E1"].update(valid=False), "MONEY"),
    "money_total_arm_set": (lambda o, a, k: o["totals"]["0"].update(
        E9=dict(o["totals"]["0"]["E1"])), "MONEY"),
    "money_total_runs": (lambda o, a, k: o["totals"]["0"]["E1"].update(runs=[]), "MONEY"),
    "money_lumoda_season_missing": (lambda o, a, k: o["runs"][md_game.LUMODA]["metrics"].pop("SS25"),
                                    "MONEY"),
    "money_lumoda_option_table": (lambda o, a, k: o["runs"][md_game.LUMODA]["option_table"]
                                  .pop("AW24"), "MONEY"),
    "money_lumoda_season_contribution": (lambda o, a, k: o["runs"][P2_LUMODA]["metrics"]["AW24"]
                                         .update(contribution=1.0), "MONEY"),
    # Breaks only the season total: the block stays CONSISTENT within itself (revenue = season + outlet,
    # contribution = revenue − supply_cost), so the `metric·…` checks stay silent and the order has to be held by
    # `Lumoda·season contributions sum` alone
    "money_lumoda_season_total": (lambda o, a, k: o["runs"][P2_LUMODA]["metrics"]["AW24"]
                                  .update(season_revenue=o["runs"][P2_LUMODA]["metrics"]["AW24"]
                                          ["season_revenue"] + 1.0,
                                          total_revenue=o["runs"][P2_LUMODA]["metrics"]["AW24"]
                                          ["total_revenue"] + 1.0,
                                          contribution=o["runs"][P2_LUMODA]["metrics"]["AW24"]
                                          ["contribution"] + 1.0), "MONEY"),
    "money_side_separate_key": (lambda o, a, k: o["cost"]["AW24"].update(side_effects=None), "MONEY"),
    "money_side_same_as_headline": (lambda o, a, k: o["cost"]["AW24"]["side_effects"]["e3_minus_e1"].update(
        median=o["cost"]["AW24"]["e3_minus_e1"]["median"]), "MONEY"),
    "money_side_path_gap": (lambda o, a, k: o["cost"]["total"]["side_effects"]["e3_minus_e1"]
                            ["path_gaps"].update({"2": 1.0}), "MONEY"),
    # A mutation at the scale of TRY 12,000: the printed window (0.015 TRY m = TRY 15,000) **lets it through**,
    # the raw identity catches it. This is the check that pays for the band's widening (round 4 review item 3).
    "money_cost_path_gap_fine": (lambda o, a, k: o["cost"]["AW24"]["e3_minus_e1"]["path_gaps"]
                                 .update({"2": o["cost"]["AW24"]["e3_minus_e1"]["path_gaps"]["2"]
                                          + 12_000.0}), "MONEY"),
    "money_side_path_gap_fine": (lambda o, a, k: o["cost"]["total"]["side_effects"]["e2b_minus_e1"]
                                 ["path_gaps"].update(
                                     {"3": o["cost"]["total"]["side_effects"]["e2b_minus_e1"]
                                      ["path_gaps"]["3"] + 12_000.0}), "MONEY"),
    "money_side_median": (lambda o, a, k: o["cost"]["total"]["side_effects"]["e2a_minus_e1"]
                          .update(median=1.0), "MONEY"),
    "money_gross_profit": (lambda o, a, k: _opt(o, "E1")["metrics"].update(gross_profit=1.0), "MONEY"),
    # Lumoda's metrics are season keyed: the mutation must follow the shape, otherwise it breaks the record's
    # **shape** rather than the record
    "money_supply_zero": (lambda o, a, k: [b.update(supply_units=0.0)
                                           for x in o["runs"].values()
                                           for b in (x["metrics"].values() if x["arm"] == md_game.LUMODA
                                                     else [x["metrics"]])], "MONEY"),
    "control_calibration_chosen": (lambda o, a, k: k["rule"].update(alpha=0.8), "CONTROL"),
    "control_at_grid_edge": (lambda o, a, k: k["rule"].update(at_grid_edge=True), "CONTROL"),
    "control_grid_edge_record": (lambda o, a, k: k["uniform"].update(at_grid_edge=True), "CONTROL"),
    "control_calibration_scale": (lambda o, a, k: k.update(scale="small"), "CONTROL"),
    "control_short_grid": (lambda o, a, k: k["rule"].update(table=k["rule"]["table"][:2]), "CONTROL"),
    "control_repeated_value": (lambda o, a, k: k["rule"]["table"].append(dict(k["rule"]["table"][0])),
                               "CONTROL"),
    "control_rule_arm": (lambda o, a, k: _rule(o).update(arm=constants.CONSUMER), "CONTROL"),
    "limits_asymmetry": (lambda o, a, k: _row(o, "E0").update(
        bias_phase1=1.5, phase1_forecast=_row(o, "E0")["phase1_actual"] * 1.5), "LIMITS"),
    "limits_tail_heavy": (lambda o, a, k: [x["tail"].update(weight_share=0.5)
                                           for x in _detail(o)["arms"].values()], "LIMITS"),
    "limits_tail_median": (lambda o, a, k: _breakdown(o)["tail"].update(median=None), "LIMITS"),
    # --- third round: newly added tripwires ---
    "money_markdown_above_revenue": (lambda o, a, k: _opt(o, "E1")["metrics"].update(markdown_try=9e9),
                                     "MONEY"),
    "money_marked_down_options": (lambda o, a, k: _opt(o, "E1")["metrics"].update(marked_down_options=9e9),
                                  "MONEY"),
    "money_no_option_table": (lambda o, a, k: _opt(o, "E1").update(option_table=""), "MONEY"),
    "accuracy_sub_weight_zero": (lambda o, a, k: [x.update(weight=0.0) for x in
                                                  _breakdown(o)["sub"].values()], "ACCURACY"),
    "discovery_options_above_cells": (lambda o, a, k: _rec(a).update(options=9_999_999), "DISCOVERY"),
    "discovery_rows_without_siblings": (lambda o, a, k: _exp(a).update(rows_without_siblings=9_999_999),
                                        "DISCOVERY"),
    "discovery_cross_learnt": (lambda o, a, k: a["seasons"]["AW24"].update(learnt="otheridentity"),
                               "DISCOVERY"),
    "decomposition_phase_ratio": (lambda o, a, k: _detail(o)["decomposition"]["phase1"].update(forecast=0.0),
                                  "DECOMPOSITION"),
    # The measurement SCENE's preface rests on: the scene's subcategory is the largest in λ0 weight
    "scene_sub_weight": (lambda o, a, k: _swap_weight(o), "SCENE"),
}


def _swap_weight(o: dict, season: str = "AW24") -> None:
    """**Swaps** the λ0 weight of the scene's subcategory with another subcategory's: SCENE's preface says "the
    heaviest subcategory" and that sentence rests on a `finding` check. The swap does not break the weight total
    (1) or positivity — so only that finding fails, not the neighbouring checks."""
    for arm in _detail(o, 0, season)["arms"].values():
        sub = arm["sub"]
        other = sorted(a for a in sub if a != story.SUBCATEGORY)[0]
        sub[story.SUBCATEGORY]["weight"], sub[other]["weight"] = (
            sub[other]["weight"], sub[story.SUBCATEGORY]["weight"])


def _move_week(sh: dict) -> None:
    """Moves the summary's week to a phase 2 week where the excess is not the largest — **and the candidate copy**
    to the same week. The target week is computed once: a mutation computing the two copies separately picked
    another week after the first update and split them, dropping the `·head of the candidate list` check too
    (the mutation took two checks at once)."""
    target = int([h["week"] for h in sh["weeks"]
                  if int(h["week"]) != int(sh["scene"]["week"])][0])
    sh["scene"]["week"] = target
    sh["candidates"][0]["week"] = target


# The scene mutations take the **scene record** (the others the three records); `write` knows which signature to
# call from membership of `SCENE_MUTATIONS`. Every mutation isolates a **single** check as far as possible: the
# comments say which check it drops and whether it isolates it.
SCENE_MUTATIONS: dict = {
    # The record's freshness is checked in `prepare` (not a check, `Missing`): the message names the file
    "scene_code": (lambda sh: sh.update(code="oldcode"), story.SCENE_NAME),
    "scene_version": (lambda sh: sh.update(version=99), story.SCENE_NAME),
    "scene_scale": (lambda sh: sh.update(scale="small"), story.SCENE_NAME),
    "scene_path": (lambda sh: sh.update(path=3), "SCENE"),          # ·path, season and subcategory
    # The scene's identity departs from the head of the candidate list (a MANDATORY check; it isolates: the
    # order and the ratios stay as they are)
    "scene_candidate_head": (lambda sh: sh["scene"].update(option_id=sh["candidates"][1]["option_id"]),
                             "SCENE"),
    # The candidate list's order breaks, the scene stays in place (it isolates: ·candidates ordered by excess)
    "scene_candidate_order": (lambda sh: sh["candidates"].insert(1, sh["candidates"].pop(3)), "SCENE"),
    # The summary's excess departs from the two printed ratios (it isolates: ·scene·excess from printed
    # ratios; the range and percentile checks are insensitive to a shift of one thousandth)
    "scene_excess": (lambda sh: sh["scene"].update(excess=sh["scene"]["excess"] - 0.001), "SCENE"),
    # A week's excess departs from its printed cells (·week·excess from printed ratios)
    "scene_weekly_excess": (lambda sh: sh["weeks"][2].update(
        excess=sh["weeks"][2]["excess"] + 0.002), "SCENE"),
    # The summary's week is NOT the week with the largest printed excess (which week that is is read from the
    # record: in the fixture the largest excess is in the last week, a fixed index left the mutation without
    # effect). The candidate copy is moved along so that only `·week of the largest excess` fails (otherwise
    # `·head of the candidate list` fails too and the mutation takes two checks at once)
    "scene_week": (_move_week, "SCENE"),
    "scene_weeks_above": (lambda sh: sh["scene"].update(
        weeks_above=sh["scene"]["weeks_above"] - 1), "SCENE"),
    "scene_phase2_range": (lambda sh: sh["scene"].update(
        phase2_range=[sh["scene"]["phase2_range"][0], sh["scene"]["phase2_range"][1] + 1]),
        "SCENE"),
    "scene_phase2_days": (lambda sh: sh["scene"].update(phase2_days=sh["scene"]["phase2_days"] + 7),
                          "SCENE"),
    "scene_fractional_days": (lambda sh: sh["weeks"][0].update(days=6.5), "SCENE"),
    # Departing from the day-weighted mean: the summary's actual ratio shifts by two thousandths, `excess` and the
    # candidate copy are shifted along so that only this check fails
    "scene_actual_ratio": (lambda sh: (sh["scene"].update(
        actual_ratio=sh["scene"]["actual_ratio"] + 0.002, excess=sh["scene"]["excess"] - 0.002),
        sh["candidates"][0].update(actual_ratio=sh["candidates"][0]["actual_ratio"] + 0.002)), "SCENE"),
    "scene_e1_ratio": (lambda sh: (sh["scene"].update(
        e1_ratio=sh["scene"]["e1_ratio"] - 0.002, excess=sh["scene"]["excess"] - 0.002),
        sh["candidates"][0].update(e1_ratio=sh["candidates"][0]["e1_ratio"] - 0.002)), "SCENE"),
    # The sum of the weekly units departs from the summary (it isolates: ·excess expected units from the weeks;
    # the build from the definition reads the `excess` column, not the weekly units)
    "scene_weekly_units": (lambda sh: sh["weeks"][0].update(
        excess_expected_units=sh["weeks"][0]["excess_expected_units"] * 3), "SCENE"),
    # The build from the definition falls out of its window (it isolates: ·excess expected units from the
    # definition)
    "scene_window_lam0": (lambda sh: sh["scene"].update(
        window_lam0=sh["scene"]["window_lam0"] * 1.2), "SCENE"),
    "scene_wave_cells": (lambda sh: sh["location"]["waves"][0].update(
        cells=sh["location"]["waves"][0]["cells"] + 1), "SCENE"),
    # The option block's cell count falls below the store count: impossible in an (option × store) set (it
    # isolates: the wave-sum identity does not see the option block)
    "scene_option_cells": (lambda sh: sh["location"]["option"].update(cells=1), "SCENE"),
    # The E1 ratio changes across the option's stores: the curve is read at option-wave level, so it cannot
    # change — the report's sentence "the E1 ratio is the same in these cells" rests on this
    "scene_option_e1": (lambda sh: sh["location"]["option"].update(
        min_e1=sh["location"]["option"]["max_e1"] - 0.01), "SCENE"),
    "scene_pool_range": (lambda sh: sh["location"]["waves"][0].update(
        min_excess=sh["location"]["waves"][0]["max_excess"]), "SCENE"),
    # The median rises above percentile 90 but stays inside the ends (it isolates: ·percentiles ordered)
    "scene_percentile_order": (lambda sh: sh["location"]["pool"].update(
        median_excess=sh["location"]["pool"]["percentile"]["90"] + 0.001), "SCENE"),
    # The interpolation weight (it isolates: ·percentile from neighbouring order statistics)
    "scene_percentile_weight": (lambda sh: sh["location"]["pool"]["percentile_neighbours"]["95"].update(
        weight=0.0), "SCENE"),
    "scene_percentile_at_or_above": (lambda sh: sh["location"]["pool"]["percentile_at_or_above"].update(
        **{"95": sh["location"]["pool"]["percentile_at_or_above"]["90"] + 5}), "SCENE"),
    # The scene's excess falls outside its wave's range (the set's own range stays ordered)
    "scene_outside_wave": (lambda sh: [
        d.update(max_excess=d["median_excess"]) for d in sh["location"]["waves"]
        if int(d["wave"]) == int(sh["scene"]["wave"])], "SCENE"),
}
MUTATIONS = {**MUTATIONS, **SCENE_MUTATIONS}


def split_measures(o: dict, path: int = 0, seasons=constants.TEST_SEASONS) -> None:
    """Lowers E2a's tail measure below E2b's: E2b stays the best on the pooled measures, E2a becomes the best in
    the tail. That is the character of the real measurement (E2b wins pooled, E2a in the tail); in the fake record
    every measure's best is E2b, so the report's reading sentence could not be tested there.

    It touches only the row's `tail_mean_abs` field: no check ties that field to another printed value (the
    breakdown's `tail` is read separately), so the record stays consistent."""
    for season in seasons:
        e2b = _row(o, "E2b", path, season)["tail_mean_abs"]
        _row(o, "E2a", path, season)["tail_mean_abs"] = 0.5 * e2b


def sign_headline(o: dict, sign: int, side_zero: bool = False) -> None:
    """Scales E3's contribution shift by `sign`: the headline median becomes positive (+1), **negative** (−1) or
    exactly zero (0). In the real measurement the headline is **negative** (E3 makes less money than E1), i.e. the
    report's reading sentence has to say all three cases right.

    `side_zero` also zeroes the side-effect gaps: then a season's headline median and side-effect median are
    **both exactly 0** and the `side effects·apart from the headline` check cannot hold for that cell (an
    inequality claim). The report must **drop** that cell, not loosen the threshold. The revenue is shifted in
    the same proportion so that the metrics stay consistent within the record."""
    for path in constants.PATHS:
        for season in constants.TEST_SEASONS:
            for arm in constants.MONEY_ARMS:
                r = _opt(o, arm, int(path), season)
                if arm == "E3":
                    base = _opt(o, "E1", int(path), season)["metrics"]
                    shift = sign * (r["metrics"]["total_revenue"] - base["total_revenue"])
                    revenue = base["total_revenue"] + shift
                    r["metrics"].update(_metrics(0.93 * revenue, 0.07 * revenue,
                                                 r["metrics"]["supply_cost"],
                                                 r["metrics"]["supply_units"],
                                                 r["metrics"]["exit_left_store_units"],
                                                 r["metrics"]["exit_left_dc_units"]))
                if side_zero:
                    r["side_effects"]["revenue_gap_non_test"] = float(
                        _opt(o, "E1", int(path), season)["side_effects"]["revenue_gap_non_test"])
    tot = totals(o["runs"], constants.PATHS, constants.TEST_SEASONS)
    o["totals"] = tot
    o["cost"] = cost(o["runs"], tot, constants.PATHS, constants.TEST_SEASONS)


def write(output: Path, broken: str | None = None, paths=constants.PATHS,
          seasons=constants.TEST_SEASONS, scale: str = "full", analysis_code: str = "analysiscode",
          calibration: dict | None = None, measures_differ=False,
          seasons_differ: bool = False, headline_sign: int | None = None,
          side_zero: bool = False) -> dict:
    """Writes a fake `game.json`, `analysis.json`, `calibration.json` and `scene.json` to `output`; if `broken`
    is given `MUTATIONS[broken]` is applied. It writes **only** to the given folder (in a test `tmp_path`)."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    o = game_record(paths, seasons, scale, seasons_differ)
    a = analysis_record(0, seasons, scale, analysis_code)
    k = calibration if calibration is not None else calibration_record()
    sh = scene_record(scale)
    if measures_differ:
        # `measures_differ="AW24"` splits only that season: LIMITS' "one cell differs, the other agrees" branch
        # (the message's season list) runs only like this
        split_measures(o, seasons=((measures_differ,) if isinstance(measures_differ, str)
                                   else constants.TEST_SEASONS))
    if headline_sign is not None or side_zero:
        sign_headline(o, 1 if headline_sign is None else headline_sign, side_zero)
    if broken is not None:
        if broken in SCENE_MUTATIONS:
            MUTATIONS[broken][0](sh)
        else:
            MUTATIONS[broken][0](o, a, k)
    for name, content in (("game.json", o), ("analysis.json", a), ("calibration.json", k),
                          (story.SCENE_NAME, sh)):
        (output / name).write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"game": o, "analysis": a, "calibration": k, "scene": sh}
