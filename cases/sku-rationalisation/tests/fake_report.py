"""Fake inputs for the report tests: `game.json`, the decision records, the run cache's `meta.json` files,
`analysis.json`, `story.json` (no real data and no runs). The grid's 65 records (`report.grid()`), 210 candidates
per season; every conservation check holds; the tests break a single field.

The findings are built as in the real grid (Ruling R13, R20): `model` and `oracle_share` cut on no path (their key
is Lumoda's, the gap 0); `oracle_demand` cuts 1 option only in path 0's winter season; `rule` cuts 21,
`rule_d05` 10, `rule_d20` 42 options.

The port of the Turkish `tests/sahte_rapor.py`: the same numbers, the names in English (the subcategories and
price segments through the glossary, in the Turkish file's order), so that the English report of these inputs
equals the Turkish report of its own line by line (`tests/test_parity.py`).

`write(tmp_path, g=None, story=True)` writes the inputs to disk and returns `report.prepare`'s keyword arguments.
"""

import copy
import hashlib
import json
from pathlib import Path

import pandas as pd
from retail_lab_data import glossary

import report
from sku_rationalisation import game
from sku_rationalisation import story as story_module

G = glossary.load()

MEASURE = "o" * 64
DECISION = "k" * 64
ANALYSIS = "a" * 64
STORY = "h" * 64
CANDIDATES = 210
LUMODA_CONTRIBUTION = {"AW24": 2_983_249_295.06, "SS25": 3_226_132_456.10}
# label → (path 0 contribution gap TRY, options cut) per season; path p's gap = path 0's + p × PATH_STEP
EFFECT = {"rule": {"AW24": (-7_686_393.48, 21), "SS25": (-7_518_322.83, 21)},
          "rule_d05": {"AW24": (-2_104_512.0, 10), "SS25": (-1_998_000.0, 10)},
          "rule_d20": {"AW24": (-16_500_250.0, 42), "SS25": (-15_210_400.0, 42)}}
PATH_STEP = 151_250.0
ORACLE_DEMAND_GAIN = 732_818.0
# the Turkish file's subcategories, in its order (Turkish alphabetical), in English
SUBCATEGORIES = tuple(G.domains["subcategory"][a] for a in (
    "Bluz", "Ceket", "Elbise", "Etek", "Gömlek", "Jean", "Kazak", "Kemer", "Mont", "Pantolon", "Sweatshirt", "Tişört",
    "Trençkot", "Tulum", "Çanta", "Şal", "Şort"))
SHIRT, BELT, BAG = (G.domains["subcategory"][a] for a in ("Gömlek", "Kemer", "Çanta"))
MID, PREMIUM = G.domains["price_segment"]["orta"], G.domains["price_segment"]["premium"]
CHAIN = {"AW24": 0.11228285647542757, "SS25": 0.0631}
LOWEST_OPTION = G.id("option_id", "MDL0478-GRM")
COLOUR = LOWEST_OPTION.split("-")[1]
OTHER_COLOUR = G.id("option_id", "MDL0478-SYH").split("-")[1]
FAKE_NAME = f"Fake Model {G.value('urun', 'renk', 'Siyah')}"


def key(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def expected(spec, multipliers) -> str:
    """A fake of `report.expected_key`: an arm that cuts nothing is its path's Lumoda."""
    if spec.arm == game.LUMODA or not multipliers:
        return key(report.lumoda_name(spec.path))
    return key(spec.name)


def _contribution(k: float) -> dict:
    game_k = 0.14 * k
    other = k - game_k
    left = 74_934_584.27
    g = {"revenue": game_k + 350_000_000.0 + left, "cost_of_sold": 350_000_000.0, "leftover_cost": left,
         "units_sold": 949_275.0, "units_left": 166_049.0, "contribution": game_k}
    o = {"revenue": other + 1_700_000_000.0, "cost_of_sold": 1_700_000_000.0, "units_sold": 5_986_591.0,
         "line": {"Basic": 0.6 * other, "Collection": 0.1 * other, "NOS": 0.25 * other, "Outlet": 0.05 * other},
         "contribution": other}
    return {"contribution": k, "revenue": g["revenue"] + o["revenue"], "cost_of_sold": g["cost_of_sold"] + o["cost_of_sold"],
            "leftover_cost": left, "game_season": g, "other": o, "window": ["2024-08-19", "2025-05-19"]}


CONSERVATION = {a: True for a in report.CONSERVATION_FIELDS}


def _diagnosis(cut: int, leftover_cost: float) -> dict:
    demand = 1_530 * cut
    moved = round(0.155 * demand)
    return {"cut_count": cut, "cut_plan_units": 969 * cut, "cut_true_demand": demand,
            "substituted": moved, "permanent_loss": demand - moved, "cut_true_demand_lumoda": 2_353 * cut,
            "moq_excess": 0, "leftover_cost": leftover_cost, "markdown_try": 37_835_972.52 - 31_000.0 * cut,
            "availability": 69.28 - 0.078 * cut, "availability_kept": 69.18 if cut else 69.28}


def _value(cut: int, net_min: float) -> dict:
    return {"n": CANDIDATES, "cut": cut, "net_negative": cut, "expected_carry": 442_871_885.3,
            "expected_cut": 61_293_179.5, "net_total": 381_578_705.8, "net_min": net_min, "net_median": 1_361_387.9,
            "net_max": 9_699_415.2, "lowest_net": [{"option_id": LOWEST_OPTION, "net": net_min}]}


def _options(z: str, n: int) -> list[str]:
    return [f"MDL{z}{i:03d}-{COLOUR}" for i in range(n)]


def _arm(spec, lum: dict) -> tuple[dict, dict]:
    """(the game.json record, the decision record)."""
    z, p = spec.season, spec.path
    lk = LUMODA_CONTRIBUTION[z] + 1_000.0 * p
    multipliers, cut_n, f, net_min = {}, 0, 0.0, 69_470.39 + p
    if spec.label in EFFECT:
        f0, cut_n = EFFECT[spec.label][z]
        f = f0 + PATH_STEP * p
        multipliers = {o: 0.0 for o in _options(z, cut_n)}
    elif spec.arm == "oracle_demand" and p == 0 and z == "AW24":
        cut_n, f, net_min = 1, ORACLE_DEMAND_GAIN, -632_654.98
        multipliers = {LOWEST_OPTION: 0.0, **{o: 1.0065772287839965 for o in _options(z, 8)}}
    elif spec.arm == "oracle_demand":
        net_min = 72_867.0 + p
    same = not multipliers
    a = lum["key"] if same else expected(spec, multipliers)
    cut = sorted(o for o, c in multipliers.items() if c == 0.0)
    kt = _contribution(lk + f)
    diagnosis = _diagnosis(cut_n, kt["leftover_cost"])
    increased = [o for o, c in multipliers.items() if c > 1.0]
    e = {"name": spec.name, "path": p, "arm": spec.arm, "season": z, "depth": spec.depth, "label": spec.label,
         "key": a, "lumoda_key": lum["key"], "same_as_lumoda": same, "decision_code": DECISION,
         "measure_code": MEASURE, "source_identity": lum["source_identity"], "cut_count": cut_n, "cut": cut,
         "increased_count": len(increased),
         "largest_multiplier": max((multipliers[o] for o in increased), default=None),
         "value_summary": None if spec.arm == "rule" else _value(cut_n, net_min),
         "value_table": None if spec.arm == "rule" else f"decisions/{spec.name}_value.parquet",
         "contribution": kt, "diagnosis": diagnosis, "conservation": dict(CONSERVATION),
         "increase": {"options_increased": len(increased), "requested_extra_units": 470 if increased else 0,
                      "given_extra_units": 470 if increased else 0, "options_clipped": 0},
         "contribution_gap": kt["contribution"] - lk, "valid": True}
    decision = {"name": spec.name, "key": a, "decision_code": DECISION, "multipliers": multipliers, "cut": cut,
                "lumoda_key": lum["key"]}
    return e, decision


def _transfer_error(z: str, p: int) -> list[dict]:
    rows = []
    for i, sc in enumerate(SUBCATEGORIES):
        truth = (0.20, 0.25, 0.30, 0.40)[i % 4]
        chain = i % 3 == 1
        est = CHAIN[z] if chain else (0.362 if sc == SHIRT else 0.05 * (i % 5) + 0.001 * p)
        rows.append({"subcategory": sc, "estimate": est, "truth": truth, "error": est - truth,
                     "source": "chain" if chain else "subcategory"})
    return rows


def game_record() -> tuple[dict, dict]:
    """(game.json, {name: decision record})."""
    runs, decisions = {}, {}
    for spec in report.grid():
        if spec.arm != game.LUMODA:
            continue
        p = spec.path
        runs[spec.name] = {
            "name": spec.name, "path": p, "arm": game.LUMODA, "key": expected(spec, None), "measure_code": MEASURE,
            "source_identity": 'v4:["retail.duckdb", 219164672, 1]' if p == 0 else f"run:{key(spec.name)}",
            "demand_seed": None if p == 0 else 1000 + p,
            "seasons": {z: {"contribution": _contribution(LUMODA_CONTRIBUTION[z] + 1_000.0 * p),
                            "diagnosis": _diagnosis(0, 74_934_584.27), "conservation": dict(CONSERVATION)}
                        for z in report.SEASONS}}
    for spec in report.grid():
        if spec.arm == game.LUMODA:
            continue
        e, k = _arm(spec, runs[report.lumoda_name(spec.path)])
        runs[spec.name], decisions[spec.name] = e, k
    paths = {str(p): {"path": p, "lumoda_key": runs[report.lumoda_name(p)]["key"],
                      "source_identity": runs[report.lumoda_name(p)]["source_identity"],
                      "transfer_error": {z: _transfer_error(z, p) for z in report.SEASONS}} for p in report.PATHS}
    o = {"scale": "full", "runs": runs, "paths": paths, "cost": game.cost_table(runs), "stop": []}
    return o, decisions


def analysis_record(o: dict) -> dict:
    runs = o["runs"]
    discovery = {}
    for z, (days, plan) in {"AW24": (217, 1_532_340), "SS25": (217, 1_701_980)}.items():
        discovery[z] = {
            "candidates": CANDIDATES, "plan_total": plan, "plan_min": 630 if z == "AW24" else 400, "plan_max": 21_400,
            "decision_day": "2024-01-15" if z == "AW24" else "2024-07-08",
            "first_launch": "2024-08-19" if z == "AW24" else "2025-02-10", "decision_launch_days": days,
            "history_options": 630, "history_closed": 420, "history_open": 210, "history_planned_closed": 420,
            "history_seasons": {"AW23": {"options": 210, "closed": 0}, "SS23": {"options": 210, "closed": 210},
                                "AW22": {"options": 210, "closed": 210}},
            "ratio_sales": 0.912, "ratio_demand": 1.087, "initial_buy_same": True,
            "moq_options": 0 if z == "AW24" else 1, "capacity_clipped": 0 if z == "AW24" else 1,
            "suppliers": 13 if z == "AW24" else 17, "full_suppliers": 3 if z == "AW24" else 6,
            "full_options": 46 if z == "AW24" else 106, "fullest": 0.9995 if z == "AW24" else 1.0}
    oracles, decision_key = {}, {}
    for p in report.PATHS:
        oracles[str(p)] = {}
        for z in report.SEASONS:
            kt = runs[game.RunSpec(p, z, "oracle_demand").name]
            decision_key[kt["name"]] = kt["key"]
            above = (175 if z == "AW24" else 182) - p
            oracles[str(p)][z] = {
                "n": CANDIDATES, "d_above_q": above, "d_below_q": CANDIDATES - above - 1,
                "total_d": 2_650_000 + 10_000 * p, "total_q": 1_532_340, "oracle_demand": {
                    "cut": kt["cut_count"], "net_negative": kt["cut_count"],
                    "net_min": kt["value_summary"]["net_min"], "net_min_option": LOWEST_OPTION,
                    "net_min_d_below_q": kt["value_summary"]["net_min"], "cut_d_below_q": True}}
    transfer = {z: {"event_count": 5_209 if z == "AW24" else 5_905, "chain": CHAIN[z],
                    "placebo": -0.002 if z == "AW24" else 0.006, "placebo_windows": 20_000,
                    "truth": 0.298 if z == "AW24" else 0.302, "estimate": 0.110 if z == "AW24" else 0.073,
                    "weight": {a: 1.0 for a in SUBCATEGORIES}} for z in report.SEASONS}
    return {"code": ANALYSIS, "scale": "full", "source": "published",
            "lumoda_key": {str(p): runs[report.lumoda_name(p)]["key"] for p in report.PATHS},
            "decision_key": decision_key, "discovery": discovery, "oracles": oracles, "transfer": transfer}


def _option_table(cut: list[str]) -> pd.DataFrame:
    """A fake of `story.option_table`: its totals equal `_diagnosis(len(cut))` (plan 969, Lumoda demand 2,353, demand
    when cut 1,530 per option; the moved total round(0.155 × demand)). The first option's share is above the pool's
    (the moved direction), the second's zero (the lost direction; the rule cuts no other option of its group); the
    first 10 options Belt, the rest Bag. The group counts reconcile: group_options = neighbour_options +
    cut_in_group."""
    n = len(cut)
    t = _diagnosis(n, 0.0)
    moved = [600, 0] + [0] * (n - 2)
    rest = t["substituted"] - 600
    for i in range(2, n):
        moved[i] = rest // (n - 2) + (1 if i - 2 < rest % (n - 2) else 0)
    rows = []
    for i, o in enumerate(cut):
        margin = 10.0
        value = moved[i] * margin
        same = 0 if i == 1 else 1
        rows.append({"option_id": o, "name": FAKE_NAME, "subcategory": BELT if i < 10 else BAG,
                     "price_segment": PREMIUM if i == 1 else MID, "plan_units": 969, "true_demand": 2_353,
                     "demand_when_cut": 1_530, "substituted": moved[i], "permanent_loss": 1_530 - moved[i],
                     "lumoda_contribution": value + 10_000.0 + i, "group_options": 3 + same, "cut_in_group": same,
                     "neighbour_options": 3, "neighbour_units": 400, "neighbour_margin": margin,
                     "substitution_value": value, "contribution_gap": -(10_000.0 + i), "model_carries": True})
    return pd.DataFrame(rows, columns=story_module.COLUMNS)


def _demo(o: dict, tables: dict) -> dict:
    """The demo's raw measurement: Belt (the table's first 10 options) and 2 options not cut; the rule cuts the 10,
    oracle_demand cuts in another subcategory on path 0's winter season (its run is separate: the subcategory
    contribution a little different)."""
    runs = o["runs"]
    seasons = {}
    for z in report.SEASONS:
        t = tables[z].iloc[:10]
        options = sorted(list(t["option_id"]) + [f"MDL{z}9{i}-{OTHER_COLOUR}" for i in range(2)])
        lum = 1_250_000.0 + (0.0 if z == "AW24" else 100_000.0)
        arms = {}
        for arm in story_module.DEMO_ARMS:
            x = {"cut": [], "cut_plan_units": 0, "cut_demand": 0, "substituted": 0, "permanent_loss": 0,
                 "sub_contribution": lum}
            if arm == "rule":
                x = {"cut": sorted(t["option_id"]), "cut_plan_units": int(t["plan_units"].sum()),
                     "cut_demand": int(t["demand_when_cut"].sum()), "substituted": int(t["substituted"].sum()),
                     "permanent_loss": int(t["permanent_loss"].sum()), "sub_contribution": lum - 612_345.67}
            elif arm != game.LUMODA and not runs[f"{arm}_{z}"]["same_as_lumoda"]:
                x["sub_contribution"] = lum + 1_234.0
            arms[arm] = x
        seasons[z] = {"options": options, "sub_contribution_lumoda": lum, "arms": arms}
    return {"subcategory": BELT, "arms": list(story_module.DEMO_ARMS), "seasons": seasons}


def collection_base() -> dict:
    """A fake of `story.collection_base`: the analysis's path 0 ΣD and Σq (2,650,000, 1,532,340), 210 pairs; the
    median 12,619 ÷ 7,297 ≈ 1.73 (below the cut options' 2,353 ÷ 969 ≈ 2.43)."""
    pairs = [[12_619, 7_297]] * (CANDIDATES - 1) + [[12_629, 7_267]]
    return {"n": CANDIDATES, "total_demand": sum(d for d, _ in pairs), "total_plan": sum(p for _, p in pairs),
            "median_ratio": 12_619 / 7_297, "pairs": pairs}


def story_record(o: dict) -> dict:
    """Built with `story.record` (the structure of the real record); consistent with the rule runs' diagnosis."""
    runs = o["runs"]
    tables = {z: _option_table(runs[f"rule_{z}"]["cut"]) for z in report.SEASONS}
    names = ["lumoda"] + [f"{k}_{z}" for z in report.SEASONS for k in ("rule", "model", "oracle_demand", "oracle_share")]
    return story_module.record(code=STORY, lumoda_key=runs["lumoda"]["key"],
                               run_keys={a: runs[a]["key"] for a in names}, tables=tables,
                               bases={z: collection_base() for z in report.SEASONS},
                               measured={z: runs[f"rule_{z}"]["contribution_gap"] for z in report.SEASONS},
                               demo=_demo(o, tables))


def inputs() -> dict:
    o, k = game_record()
    return {"game": o, "decisions": k, "analysis": analysis_record(o), "story": story_record(o)}


def _write_json(path: Path, x) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")


def write(tmp_path: Path, g: dict | None = None, *, story: bool = True, not_cached: tuple = ()) -> dict:
    """Writes the inputs to `tmp_path` (the runs' `meta.json` files included; not those of the `not_cached` names)
    and returns `report.prepare`'s keyword arguments."""
    g = inputs() if g is None else copy.deepcopy(g)
    output, cache = Path(tmp_path) / "output", Path(tmp_path) / "runs"
    _write_json(output / "game.json", g["game"])
    for name, k in g["decisions"].items():
        _write_json(output / "decisions" / f"{name}.json", k)
    if g.get("analysis") is not None:
        _write_json(output / "analysis.json", g["analysis"])
    if story and g.get("story") is not None:
        _write_json(output / "story.json", g["story"])
    runs = g["game"]["runs"]
    for name, e in runs.items():
        if name in not_cached:
            continue
        lum = runs.get(report.lumoda_name(e["path"])) or {}
        folder = report.lumoda_name(e["path"]) if e["arm"] != game.LUMODA and e["key"] == lum.get("key") else name
        _write_json(cache / f"{folder}_{e['key'][:20]}" / "meta.json", {"key": e["key"]})
    return {"output": output, "cache": cache, "measure_code": MEASURE, "decision_code": DECISION,
            "analysis_code": ANALYSIS, "story_code": STORY, "key": expected}
