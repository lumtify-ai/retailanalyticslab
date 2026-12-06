"""The story's scene and the demo's measurement (plan Task 9; spec §7): the options `rule` cut and `model` kept
on path 0; the scene puts two options side by side in Banu's meeting.

    contribution_table(k, season)                    per SKU window contribution (spec §5 split by SKU)
    option_table(lum, arm, cut, season, …)           per cut option: plan, demand, substitution, permanent loss, contribution gap
    pool(table)                                      pure: the cut options' totals and substitution share
    candidates(table, n=5)                           pure: the candidates carrying the lesson, sorted in two directions
    choose_scene(candidates)                         pure: the scene's two options (the heads of the two directions)
    collection_base(lum, season)                     the season's Collection demand ÷ plan base (totals, median, pairs)
    scene_season(candidates), build_scene(...)       pure: the first season with candidates in both directions, and its scene
    scene_candidates(season, n=5, source=None)       the candidate list from the real runs (path 0)
    demo_measure(source, subcategory, season)        the demo subcategory's raw measurement per arm
    story_record(source=None)                        the content of `output/story.json`
    write(source=None)                               writes the record (CLI)

    cd cases\\sku-rationalisation
    ..\\..\\.venv\\Scripts\\python -m sku_rationalisation.story        # output/story.json
    ..\\..\\.venv\\Scripts\\python scenarios.py                         # story.json + the site's demo file

**On the measurement side** (`simulation.RUN_EXCLUDED`, `tests/test_leak.py` `MEASURE_MODULES`): it reads the
runs' hidden truth (`truth`). It runs nothing: the runs are opened from the cache with their keys in
`output/game.json` (`Source`), otherwise `LookupError`. No estimator is tuned to it (Ruling R8): this module
only chooses and measures.

**Why the `rule`'s cuts** (Ruling R13, R20). On path 0 `model` and `oracle_share` cut no option,
`oracle_demand` cuts 1 in the winter season and 0 in the summer season; `rule` cuts 21 a season. The pair
"the rule cuts, the model keeps" is therefore every cut of the `rule` (the model cuts none of them); the
`model_carries` column checks this on every row.

**The contribution table** (`contribution_table`). The same reading as `metrics.contribution`
(`_sales_total`, `_leftover_units`): per SKU in the window `[start, end)` `gross = sales revenue − units
sold × cost`, in the game season's Collection SKUs `leftover_cost = units left on end's morning × cost`
(0 in the others), `contribution = gross − leftover_cost`. Its total is the run's contribution (test); a
subcategory or option total is the part of spec §5's metric that falls on that part.

**The option table** (`option_table`; `COLUMNS`). For every option the arm run cut:

    plan_units        Lumoda's initial order units (the plan estimate, spec §4)
    true_demand       the window demand in Lumoda's world (`referee.true_demand`; met + unmet)
    demand_when_cut   the same option's window demand in the arm's world = substituted + permanent_loss
                      (`metrics.cut_table`; no markdown is applied to a cut option, Ruling R16: its demand
                      can fall)
    lumoda_contribution   the option's contribution in Lumoda's world (`contribution_table`, the option total):
                      what is lost by cutting
    group_options     the other options of the same (subcategory, price segment) group (every line and
                      season): the number with sales in the window in Lumoda's world or cut by the arm too
    cut_in_group      of these, those the arm cut too (a cut sibling); `group_options − cut_in_group` is the
                      options left in the group after the cut. An option whose sibling was cut too finds no
                      place for its demand to go: a low substitution share is the result of the joint cut,
                      not of the option
    neighbour_*       in the arm's world the options of the same (subcategory, price segment) group not cut
                      (every line and season; substitution goes to this group, spec §2): the number with
                      sales, the net units sold, the unit gross profit (Σ gross ÷ Σ units, rounded to the
                      kuruş; 0 without sales)
    substitution_value   substituted × neighbour_margin: the gross profit the demand moved to the neighbours
                      brings (approximately)
    contribution_gap  substitution_value − lumoda_contribution: the approximate cost of the cut that falls on
                      this option (negative: it loses)
    model_carries     the option is not among those `model` cut

`contribution_gap` **is a calculation per option, not a measurement**: it assumes the neighbours' average
margin and does not see the kept options affecting each other. The report prints its total beside the
measured contribution gap of the path 0 rule run; that gap only tests the option calculation. The headline
is the path median in the HEADLINE section (spec §5, §8), neither this calculation nor path 0.

**The Collection base** (`collection_base`). Over all the game season's Collection options (210 in FULL)
the demand and the plan in Lumoda's world (`referee.true_demand`, `referee.initial_buy`: the ORACLES
section's ΣD and Σq, the same source as `analysis.oracle_mechanism`): the totals, the median of demand ÷ plan
per option and the (demand, plan) pairs (the report recomputes the median from them). Demand is all of the
window's demand, the plan only the initial order; "demand > plan" is true of almost every option, so the
comparison is with the Collection median.

**The candidate ladder** (`candidates`; the Initial allocation and Life-cycle curve precedent). The pool:
every cut of the arm; the pool's substitution share `Σ substituted ÷ Σ demand_when_cut` (the DIAGNOSIS
section's share). The lesson filter: `model_carries`, demand ÷ plan > the season's Collection median (in
the tail by plan, its demand above the middle of the Collection) and `contribution_gap < 0` (cutting
loses). The direction: `moved` if the substitution share is above the pool's (more of its demand than the
pool's moved to a neighbour), `lost` if below; a `lost` candidate also needs `cut_in_group == 0` (an option
whose demand did not move although its sibling was not cut: the lesson is the neighbourhood's, not the
cut's). The `moved` side has no such condition: a cut sibling only lowers the substitution, it does not
weaken the lesson of an option whose demand moved. Order: `moved` by substitution share descending, `lost`
ascending; ties by demand ÷ plan descending, then option_id. At most `n` per direction.

**The scene** (`choose_scene`, `scene_season`; Ruling R24). The heads of the two directions of the first
game season (in `GAME_SEASONS` order) with candidates in both: one option more of whose demand than the
pool's moved to a neighbour, the other less of whose demand moved although its sibling was not cut. The
lesson: the tail looks weak against the plan, not in demand; substitution saves part of the loss, not all
of it.

**The demo** (`demo_measure`, Ruling R25). `DEMO_ARMS` × two seasons, in the subcategory of the scene's
`lost` option: the options the arm cut in that subcategory, their planned units, their demand in the arm's
world, substituted and permanent loss; the subcategory's contribution (`contribution_table`, the
subcategory total: every line and season; substitution stays inside the subcategory, so the sales moved to
the neighbours are in it too) in the arm's and in Lumoda's world. The cards are built from the values
printed in `report.demo_cards` (`scenarios.py`); this module writes only the raw measurement.

**The record** (`story_record`): `code` (the digest of this module, `metrics` and `referee`), `lumoda_key`
(Ruling R21), `run_keys` (the game.json key of every run read); the report checks all three, an old record is
`Missing`.

**Order.** Option ids, subcategories and run names sort in the Turkish edition's order (`ordering`): the
neighbours' margins sum over options in canonical order.
"""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from initial_allocation import engine
from initial_allocation import game as ia_game

from sku_rationalisation import constants, metrics, ordering, referee, simulation

OUTPUT = simulation.PACKAGE_ROOT.parent / "output"
LUMODA = "lumoda"
RULE, MODEL = "rule", "model"
DEMO_ARMS = (LUMODA, RULE, MODEL, "oracle_demand", "oracle_share")
CANDIDATE_COUNT = 5
VERSION = 1

COLUMNS = ["option_id", "name", "subcategory", "price_segment", "plan_units", "true_demand", "demand_when_cut",
           "substituted", "permanent_loss", "lumoda_contribution", "group_options", "cut_in_group",
           "neighbour_options", "neighbour_units", "neighbour_margin", "substitution_value", "contribution_gap",
           "model_carries"]
# plan Task 9's columns first; then the direction, the rank and the calculation's parts
CANDIDATE_COLUMNS = ["option_id", "name", "subcategory", "plan_units", "true_demand", "substituted",
                     "permanent_loss", "contribution_gap", "direction", "rank", "price_segment", "demand_when_cut",
                     "substitution_share", "demand_plan", "lumoda_contribution", "group_options", "cut_in_group",
                     "neighbour_options", "neighbour_units", "neighbour_margin", "substitution_value",
                     "model_carries"]
DIRECTIONS = ("moved", "lost")
_INTEGER = ("plan_units", "true_demand", "demand_when_cut", "substituted", "permanent_loss", "group_options",
            "cut_in_group", "neighbour_options", "neighbour_units")


# ---------------------------------------------------------------------------
# Source: game.json and the cached runs (runs nothing)
# ---------------------------------------------------------------------------


def open_run(folder: Path, key: str) -> engine.RunRecord:
    """The lazy record of a cached run; `LookupError` if its key does not match or it is missing. Runs
    nothing, deletes nothing."""
    meta_path = Path(folder) / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LookupError(f"the run is not in the cache: {folder}") from None
    if meta.get("key") != key:
        raise LookupError(f"the run's key is not game.json's: {folder}")
    return engine.RunRecord(folder=Path(folder), meta=meta, logs={})


@dataclass
class Source:
    """Path 0 runs, from the cache with their records in `game.json` (key and cut options). The run of an arm
    that cuts nothing is the path's Lumoda run (`game` module note)."""

    output: Path = OUTPUT
    cache: Path = simulation.RUN_DIR
    game: dict = field(default=None)
    _open: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.game is None:
            path = Path(self.output) / "game.json"
            if not path.is_file():
                raise LookupError(f"{path} is missing: first python -m sku_rationalisation.game grid … --measure")
            self.game = json.loads(path.read_text(encoding="utf-8"))

    def record(self, name: str) -> dict:
        e = (self.game.get("runs") or {}).get(name)
        if e is None:
            raise LookupError(f"{name} is not in game.json")
        return e

    def name(self, arm: str, season: str | None) -> str:
        return LUMODA if arm == LUMODA else f"{arm}_{season}"

    def cut(self, arm: str, season: str) -> list[str]:
        return [] if arm == LUMODA else ordering.sort_values(map(str, self.record(self.name(arm, season))["cut"]),
                                                              "option_id")

    def key(self, arm: str, season: str | None) -> str:
        return self.record(self.name(arm, season))["key"]

    def run(self, arm: str, season: str | None = None):
        name = self.name(arm, season)
        if name not in self._open:
            e = self.record(name)
            if arm != LUMODA and (e.get("same_as_lumoda") or e["key"] == self.record(LUMODA)["key"]):
                self._open[name] = self.run(LUMODA)
            else:
                self._open[name] = open_run(Path(self.cache) / f"{name}_{e['key'][:20]}", e["key"])
        return self._open[name]


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def contribution_table(k, season: str) -> pd.DataFrame:
    """Per SKU window contribution (module note); its total is `metrics.contribution(k, season)["contribution"]`."""
    u = referee.product_table(k)
    sc = referee.scope(u, season)
    start, end = referee.window(k, season, u)
    s = metrics._sales_total(k, start, end)
    outside = ordering.sort_values(set(s["product_id"].astype(str)) - set(u["product_id"]), "product_id")
    if outside:
        raise ValueError(f"an SKU in the sales not in the product table: {outside[:5]}")
    t = u[["product_id", "option_id", "line", "season_code", "subcategory", "price_segment", "cost_price"]].copy()
    s = s.assign(product_id=s["product_id"].astype(str)).set_index("product_id")
    t["units"] = t["product_id"].map(s["units"]).fillna(0).astype(np.int64)
    t["revenue"] = t["product_id"].map(s["revenue"]).fillna(0.0).astype(float)
    t["gross"] = t["revenue"] - t["units"].astype(float) * t["cost_price"]
    left = metrics._leftover_units(k, sc["product_id"], end)
    t["units_left"] = t["product_id"].map(left).fillna(0).astype(np.int64)
    t["leftover_cost"] = t["units_left"].astype(float) * t["cost_price"]
    t["contribution"] = t["gross"] - t["leftover_cost"]
    return t.reset_index(drop=True)


def _names(k) -> pd.Series:
    """option_id → a readable name (`model_name colour`; option_id if the table lacks them)."""
    u = k.table("product")
    o = u["option_id"].astype(str)
    if {"model_name", "colour", "subcategory"} <= set(u.columns):
        # a model name that repeats its subcategory at the end ("Wide Belt Belt") loses the repeat (the
        # Turkish generator writes such names; the English model names have none)
        models = [m[: -len(a)].rstrip() if m.endswith(" " + a) and m[: -len(a)].rstrip().endswith(a) else m
                  for m, a in zip(u["model_name"].astype(str), u["subcategory"].astype(str))]
        name = pd.Series(models, index=u.index) + " " + u["colour"].astype(str)
    else:
        name = o
    return pd.Series(name.to_numpy(), index=o.to_numpy()).groupby(level=0).first()


def option_table(lum, arm, cut, season: str, *, model_cut=(), lum_ct: pd.DataFrame | None = None,
                 arm_ct: pd.DataFrame | None = None) -> pd.DataFrame:
    """The measurement per option the arm run cut (module note; `COLUMNS`). `lum_ct`, `arm_ct`: the
    `contribution_table`s computed beforehand."""
    u = referee.product_table(lum)
    sc = referee.scope(u, season)
    c = metrics._cut_scope(cut, sc)
    oi = sc.drop_duplicates("option_id").set_index("option_id")
    lum_ct = contribution_table(lum, season) if lum_ct is None else lum_ct
    arm_ct = contribution_table(arm, season) if arm_ct is None else arm_ct
    ct = metrics.cut_table(arm, c, season).set_index("option_id")
    plan = referee.initial_buy(lum, season)
    demand = referee.true_demand(lum, season)
    lc = lum_ct.groupby("option_id")["contribution"].sum()
    neighbours = arm_ct[~arm_ct["option_id"].isin(c)]
    keys = [("subcategory", "subcategory"), ("price_segment", "price_segment"), ("option_id", "option_id")]
    opt = ordering.sort_frame(
        neighbours.groupby(["subcategory", "price_segment", "option_id"], sort=False)[["units", "gross"]].sum()
        .reset_index(), keys)
    group = opt.groupby(["subcategory", "price_segment"]).agg(
        neighbour_options=("units", lambda x: int((x > 0).sum())), neighbour_units=("units", "sum"),
        gross=("gross", "sum"))
    lum_opt = lum_ct.groupby(["subcategory", "price_segment", "option_id"])["units"].sum().reset_index()
    selling = lum_opt[lum_opt["units"] > 0]
    members = {g: set(x["option_id"]) for g, x in selling.groupby(["subcategory", "price_segment"])}
    cut_groups = {}
    for o in c:
        cut_groups.setdefault((str(oi.at[o, "subcategory"]), str(oi.at[o, "price_segment"])), set()).add(o)
    names = _names(lum)
    rows = []
    for o in c:
        sub, seg = str(oi.at[o, "subcategory"]), str(oi.at[o, "price_segment"])
        g = group.loc[(sub, seg)] if (sub, seg) in group.index else None
        n_units = int(g["neighbour_units"]) if g is not None else 0
        margin = round(float(g["gross"]) / n_units, 2) if n_units > 0 else 0.0
        moved = int(ct.at[o, "substituted"])
        sub_value = moved * margin
        lcontribution = float(lc.get(o, 0.0))
        siblings = cut_groups[(sub, seg)] - {o}
        group_n = len((members.get((sub, seg), set()) | siblings) - {o})
        rows.append({
            "option_id": o, "name": str(names.get(o, o)), "subcategory": sub, "price_segment": seg,
            "plan_units": int(plan.get(o, 0)), "true_demand": int(demand.get(o, 0)),
            "demand_when_cut": int(ct.at[o, "demand"]), "substituted": moved,
            "permanent_loss": int(ct.at[o, "permanent_loss"]), "lumoda_contribution": lcontribution,
            "group_options": group_n, "cut_in_group": len(siblings),
            "neighbour_options": int(g["neighbour_options"]) if g is not None else 0, "neighbour_units": n_units,
            "neighbour_margin": margin, "substitution_value": sub_value, "contribution_gap": sub_value - lcontribution,
            "model_carries": o not in set(map(str, model_cut))})
    return pd.DataFrame(rows, columns=COLUMNS)


# ---------------------------------------------------------------------------
# Choice (pure)
# ---------------------------------------------------------------------------


def _share(moved, demand) -> float:
    return float(moved) / float(demand) if demand else 0.0


def pool(table: pd.DataFrame, median: float = 1.0) -> dict:
    """The totals of every cut of the arm (the same quantities as DIAGNOSIS) and the substitution share
    (module note)."""
    lesson = _lesson_mask(table, median)
    t = {c: int(table[c].sum()) for c in ("plan_units", "true_demand", "demand_when_cut", "substituted",
                                          "permanent_loss")}
    return {"cut": len(table), "model_carried": int(table["model_carries"].sum()), "lesson_carrying": int(lesson.sum()),
            **t, "substitution_share": _share(t["substituted"], t["demand_when_cut"]),
            "contribution_gap": float(table["contribution_gap"].sum())}


def _lesson_mask(table: pd.DataFrame, median: float = 1.0) -> pd.Series:
    """model carries ∧ demand ÷ plan > `median` (the Collection median; 1: demand > plan) ∧ contribution gap
    < 0."""
    return (table["model_carries"].astype(bool) & (table["plan_units"] > 0)
            & (table["true_demand"] > median * table["plan_units"]) & (table["contribution_gap"] < 0))


def candidates(table: pd.DataFrame, n: int = CANDIDATE_COUNT, median: float = 1.0) -> pd.DataFrame:
    """The candidates carrying the lesson, sorted in two directions, at most `n` per direction (module note;
    `CANDIDATE_COLUMNS`). `median`: the season's Collection demand ÷ plan median (`collection_base`)."""
    pool_share = pool(table)["substitution_share"]
    t = table[_lesson_mask(table, median)].copy()
    t["substitution_share"] = [_share(g, d) for g, d in zip(t["substituted"], t["demand_when_cut"])]
    t["demand_plan"] = t["true_demand"] / t["plan_units"].where(t["plan_units"] > 0)
    parts = []
    directions = (("moved", t["substitution_share"] > pool_share, False),
                  ("lost", (t["substitution_share"] < pool_share) & (t["cut_in_group"] == 0), True))
    for direction, mask, ascending in directions:
        p = ordering.sort_frame(t[mask], ["substitution_share", "demand_plan", ("option_id", "option_id")],
                                ascending=[ascending, False, True]).head(n)
        parts.append(p.assign(direction=direction, rank=np.arange(1, len(p) + 1)))
    return pd.concat(parts, ignore_index=True)[CANDIDATE_COLUMNS]


def choose_scene(cands: pd.DataFrame) -> tuple[dict, dict]:
    """(moved, lost): the heads of the two directions (Ruling R24). `ValueError` if a direction is empty."""
    result = []
    for direction in DIRECTIONS:
        p = cands[cands["direction"] == direction]
        if p.empty:
            raise ValueError(f"no scene can be built: no candidate in the {direction} direction")
        result.append(_row_dict(p.sort_values("rank").iloc[0]))
    return result[0], result[1]


def scene_season(cands: dict, seasons=constants.GAME_SEASONS) -> str:
    """The first season with candidates in both directions (Ruling R24); `ValueError` if none."""
    for z in seasons:
        a = cands.get(z)
        if a is not None and all((a["direction"] == d).any() for d in DIRECTIONS):
            return z
    raise ValueError("no scene can be built: no season has candidates in both directions")


def collection_base(lum, season: str) -> dict:
    """Over all the season's Collection options the demand and the plan in Lumoda's world (module note, "The
    Collection base")."""
    D = referee.true_demand(lum, season)
    q = referee.initial_buy(lum, season).reindex(D.index)
    if q.isna().any() or (q <= 0).any():
        raise ValueError(f"{season}: a Collection option with no plan")
    return {"n": int(len(D)), "total_demand": int(D.sum()), "total_plan": int(q.sum()),
            "median_ratio": float((D / q).median()),
            "pairs": [[int(d), int(p)] for d, p in zip(D.to_numpy(), q.to_numpy())]}


def _row_dict(r: pd.Series) -> dict:
    d = {}
    for c, x in r.items():
        if c in _INTEGER or c == "rank":
            d[c] = int(x)
        elif c == "model_carries":
            d[c] = bool(x)
        elif isinstance(x, (float, np.floating)):
            d[c] = float(x)
        else:
            d[c] = x.item() if isinstance(x, np.generic) else x
    return d


# ---------------------------------------------------------------------------
# From the real runs
# ---------------------------------------------------------------------------


class _Measure:
    """A source's contribution tables and option tables (once per season × arm)."""

    def __init__(self, source: Source):
        self.k = source
        self._ct: dict = {}
        self._ot: dict = {}
        self._base: dict = {}

    def base(self, season: str) -> dict:
        if season not in self._base:
            self._base[season] = collection_base(self.k.run(LUMODA), season)
        return self._base[season]

    def ct(self, arm: str, season: str) -> pd.DataFrame:
        a = self.k.key(arm, season if arm != LUMODA else None)
        if (a, season) not in self._ct:
            self._ct[(a, season)] = contribution_table(self.k.run(arm, season), season)
        return self._ct[(a, season)]

    def ot(self, season: str) -> pd.DataFrame:
        if season not in self._ot:
            self._ot[season] = option_table(
                self.k.run(LUMODA), self.k.run(RULE, season), self.k.cut(RULE, season), season,
                model_cut=self.k.cut(MODEL, season), lum_ct=self.ct(LUMODA, season),
                arm_ct=self.ct(RULE, season))
        return self._ot[season]


def scene_candidates(season: str, n: int = CANDIDATE_COUNT, source: Source | None = None) -> pd.DataFrame:
    """The candidates carrying the lesson among the options `rule` cut and `model` kept on path 0 (module
    note)."""
    o = _Measure(Source() if source is None else source)
    return candidates(o.ot(season), n, o.base(season)["median_ratio"])


def demo_measure(measure: _Measure, subcategory: str, season: str) -> dict:
    """The demo subcategory's raw measurement per `DEMO_ARMS` (module note)."""
    k = measure.k
    lum = k.run(LUMODA)
    sc = referee.scope(referee.product_table(lum), season)
    options = ordering.sort_values(sc.loc[sc["subcategory"] == subcategory, "option_id"].unique(), "option_id")
    if not options:
        raise ValueError(f"no {subcategory} Collection option in {season}")
    plan = referee.initial_buy(lum, season)
    sub_lum = float(measure.ct(LUMODA, season).query("subcategory == @subcategory")["contribution"].sum())
    arms = {}
    for arm in DEMO_ARMS:
        cut = ordering.sort_values(set(k.cut(arm, season)) & set(options), "option_id")
        x = {"cut": cut, "cut_plan_units": int(plan.reindex(cut).sum()), "cut_demand": 0,
             "substituted": 0, "permanent_loss": 0}
        if cut:
            ct = metrics.cut_table(k.run(arm, season), cut, season)
            x.update(cut_demand=int(ct["demand"].sum()), substituted=int(ct["substituted"].sum()),
                     permanent_loss=int(ct["permanent_loss"].sum()))
        x["sub_contribution"] = (sub_lum if arm == LUMODA else
                                 float(measure.ct(arm, season).query("subcategory == @subcategory")["contribution"].sum()))
        arms[arm] = x
    return {"options": options, "sub_contribution_lumoda": sub_lum, "arms": arms}


def code_digest() -> str:
    """The digest of the code that fixes the story (LF): this module, `metrics`, `referee`, `VERSION`."""
    h = hashlib.sha256()
    for m in (sys.modules[__name__], metrics, referee):
        p = Path(m.__file__)
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    h.update(str(VERSION).encode())
    return h.hexdigest()


def build_scene(tables: dict, bases: dict, n: int = CANDIDATE_COUNT) -> tuple[str, dict, dict]:
    """Pure: (season, moved, lost) (Ruling R24)."""
    a = {z: candidates(t, n, bases[z]["median_ratio"]) for z, t in tables.items()}
    z = scene_season(a, [x for x in constants.GAME_SEASONS if x in a])
    return (z, *choose_scene(a[z]))


def record(*, code: str, lumoda_key: str, run_keys: dict, tables: dict, bases: dict, measured: dict,
           demo: dict, n: int = CANDIDATE_COUNT) -> dict:
    """Pure: the content of `story.json`. `tables[season]` = `option_table` (rule), `bases[season]` =
    `collection_base`, `measured[season]` = the measured contribution gap of the path 0 rule run, `demo` =
    {subcategory, seasons: {season: demo_measure}}."""
    cands = {}
    for z, t in tables.items():
        m = bases[z]["median_ratio"]
        a = candidates(t, n, m)
        cands[z] = {"pool": pool(t, m), "collection": bases[z], "measured_contribution_gap": float(measured[z]),
                    "rows": [_row_dict(r) for _, r in a.iterrows()]}
    z, moved, lost = build_scene(tables, bases, n)
    return {"code": code, "lumoda_key": lumoda_key, "run_keys": ordering.sorted_dict(run_keys, "run"),
            "scene": {"season": z, "moved": moved, "lost": lost}, "candidates": cands, "demo": demo}


def story_record(source: Source | None = None, seasons=constants.GAME_SEASONS, n: int = CANDIDATE_COUNT) -> dict:
    """The content of `story.json` from the real runs (path 0; module note)."""
    k = Source() if source is None else source
    measure = _Measure(k)
    tables = {z: measure.ot(z) for z in seasons}
    bases = {z: measure.base(z) for z in seasons}
    _, _, lost = build_scene(tables, bases, n)
    sub = lost["subcategory"]
    demo = {"subcategory": sub, "arms": list(DEMO_ARMS),
            "seasons": {z: demo_measure(measure, sub, z) for z in seasons}}
    names = {LUMODA} | {k.name(arm, z) for z in seasons for arm in (RULE, MODEL, *DEMO_ARMS) if arm != LUMODA}
    return record(code=code_digest(), lumoda_key=k.key(LUMODA, None),
                  run_keys={a: k.record(a)["key"] for a in names}, tables=tables, bases=bases,
                  measured={z: k.record(k.name(RULE, z))["contribution_gap"] for z in seasons}, demo=demo, n=n)


def write(source: Source | None = None, path: Path | None = None) -> Path:
    k = Source() if source is None else source
    path = Path(k.output) / "story.json" if path is None else Path(path)
    ia_game.write_json(path, story_record(k))
    return path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    argparse.ArgumentParser(prog="python -m sku_rationalisation.story", description=__doc__.splitlines()[0]).parse_args(argv)
    print(f"written: {write()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
