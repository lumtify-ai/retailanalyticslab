"""Story selection (spec §6): the scene of article 1 ("The plan says so"), from the grid's `lumoda` run
(the published v4 itself; its clean tables in the cache) and the best arm's run.

    ..\\..\\.venv\\Scripts\\python -m initial_allocation.story                   # output/story.json
    ..\\..\\.venv\\Scripts\\python -m initial_allocation.story --story MDL0702-BUR --candidates

The scene: on one of the game season's (SS25) `LINE` (Collection) options Lumoda's plan-share rule
piled the goods on one store and that store hardly sold them ("overflow"); another store that took
little of the same option sold out fast ("sellout"); both are in Veli's region and the best arm
(`output/choice.json`), with pre-decision information only, would have sent clearly less to the
overflow store and more to the sellout store.

**Ladder** (`LADDER`; every step widens the previous one by relaxing one criterion):

    1  concentration  the overflow store took the largest quantity of the option's initial allocation
                      to the physical stores (`share_rank` 1) and sold ≤ 10% of its initial units in
                      the 28 days from arrival (`overflow_sales`)
    2  sellout        another store on the same option took a small share (its units do not exceed
                      the option's physical-store mean or the overflow store's) and sold ≥ 80% of its
                      initial units in the 14 days from arrival
    3  Veli           both are physical stores outside Istanbul (not outlet or online; the rule of
                      `source.CellMap.store_istanbul` / `store_physical`, `store_table`)
    4  plan           the overflow store's sales-target rank in `store_plan` (game season × the
                      option's category, among the physical stores, 1 = the largest) ≤ 3
                      (`plan_rank`)
    5  arm            the best arm sent the overflow store ≤ 50% (`arm_ratio`), the sellout store
                      more than Lumoda

Relaxation order (spec §6, brief): the thresholds of 1 (28-day sales ≤ 20%, then top 3 by share) →
4 drops → 5's ratio ≤ 70%. 2 and 3 do not relax; 5 drops on no step (arm ratio < 1). If no step has
a scene `StoryNotFound`.

"Sold out" is not tested separately: selling ≥ 80% of the initial units in 14 days covers selling
out the initial units (the stock is not rebuilt; the same window and threshold as the "fast
sellout" definition of `metrics`).

**Ranking.** On a step the best pair per option: the one with more units sitting at the overflow
store (initial units − 28-day sales), on a tie the one with the higher 14-day sales ratio at the
sellout store, then the ids. The options are ranked by the same key; the scene is the first option
of the first step, `alternative` the first other option after it on the ladder (the same or a later
step). `force` (CLI `--story`) picks that option on the first step that holds it.

**Units.** "Initial units" are the option's initial allocation that arrived at the store
(`shipment` type `initial_allocation`, SKUs summed; arrival = the first arrival day), sales the
positive `sales` rows (returns not netted), with the sitting / fast sellout windows of `metrics`
(arrival day included, [0, 28) and [0, 14)). For Lumoda the engine clips, so the arrived units can be
below its decision: the story tells what stands in the store. The arm's "decision log" is the
initial allocation in the `shipment` of the arm's run: for an arm log ↔ `shipment` is one to one
(the engine does not clip, `metrics.compute` conservation; read by store id, without the world).

This module is on the decision list (`tests/test_leak.py`): it does not import `engine`,
`perakende_veri` or the referee; the selection functions take DataFrames. The thin CLI reads the
cached runs (with the key of `output/game.json`, `output/runs/<name>_<key[:20]>`, the naming the
same as `engine._folder`, tested) straight from Parquet; `game` imports the engine, so it cannot be
read through it. The hidden truth is not read.

ORDER. The ranking's last tie-breaks are the option id and the two store ids: they go through the
canonical keys (`initial_allocation.ordering`), so the scene and the alternative are the Turkish
edition's. The initial table is sorted the same way.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from initial_allocation import constants, ordering

OVERFLOW_DAYS = 28       # the overflow store's sales window (from arrival)
SELLOUT_DAYS = 14        # the sellout store's sales window
SELLOUT_SHARE = 0.80     # the smallest share the sellout store sold in 14 days
_EPS = 1e-9


@dataclass(frozen=True)
class Step:
    """One step of the ladder: the thresholds and the criteria relaxed up to that step."""

    relaxed: tuple[str, ...]
    share_rank: int              # the overflow store's units rank within the option, at most
    overflow_sales: float        # the overflow store's 28-day sales ≤ this × initial units
    plan_rank: int | None        # the overflow store's plan rank at most; None: the criterion dropped
    arm_ratio: float             # the arm sends the overflow store ≤ this × Lumoda's units


_S20, _P3, _PL, _A70 = ("1: 28-day sales ≤ 20%", "1: top 3 by share", "4: plan rank dropped",
                        "5: arm to the overflow store ≤ 70%")
LADDER = (
    Step((), 1, 0.10, 3, 0.50),
    Step((_S20,), 1, 0.20, 3, 0.50),
    Step((_S20, _P3), 3, 0.20, 3, 0.50),
    Step((_S20, _P3, _PL), 3, 0.20, None, 0.50),
    Step((_S20, _P3, _PL, _A70), 3, 0.20, None, 0.70),
)


@dataclass(frozen=True)
class Story:
    option_id: str
    name: str
    overflow_store: str
    sellout_store: str
    overflow_initial_units: int
    overflow_sales_28: int
    sellout_initial_units: int
    sellout_sales_14: int
    overflow_plan_rank: int       # 0: the overflow store has no plan in that category
    arm_overflow_units: int
    arm_sellout_units: int
    relaxed: list[str]
    alternative: str | None


class StoryNotFound(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Helper tables (from tables in the published schema: a run's tables or DuckDB)
# ---------------------------------------------------------------------------


def _game_products(product: pd.DataFrame, season: str, line: str = constants.LINE) -> pd.DataFrame:
    p = product[(product["season_code"].astype(str) == season).to_numpy()
                & (product["line"].astype(str) == line).to_numpy()]
    return pd.DataFrame({"product_id": p["product_id"].astype(str).to_numpy(),
                         "option_id": p["option_id"].astype(str).to_numpy(),
                         "name": (p["model_name"].astype(str) + " " + p["colour"].astype(str)).to_numpy(),
                         "category": p["category"].astype(str).to_numpy()})


def initial_table(shipment: pd.DataFrame, product: pd.DataFrame, season: str = constants.GAME_SEASON) -> pd.DataFrame:
    """The units of the initial allocation that arrived per (option, store) and the first arrival day
    (`season`'s `LINE` options): option_id, name, category, store_id, units, arrival."""
    sv = shipment[(shipment["type"].astype(str) == "initial_allocation").to_numpy()]
    sv = pd.DataFrame({"product_id": sv["product_id"].astype(str).to_numpy(),
                       "store_id": sv["destination"].astype(str).to_numpy(),
                       "units": sv["units"].to_numpy(dtype=np.int64),
                       "arrival": pd.to_datetime(sv["arrival_date"]).to_numpy()})
    sv = sv.merge(_game_products(product, season), on="product_id")
    t = sv.groupby(["option_id", "name", "category", "store_id"], as_index=False).agg(
        units=("units", "sum"), arrival=("arrival", "min"))
    return ordering.sort_frame(t, [("option_id", "option_id"), ("store_id", "store_id")]).reset_index(drop=True)


def sales_table(sales: pd.DataFrame, product: pd.DataFrame, season: str = constants.GAME_SEASON) -> pd.DataFrame:
    """The `sales` rows mapped to `season`'s `LINE` options: option_id, store_id, date, units."""
    s = pd.DataFrame({"product_id": sales["product_id"].astype(str).to_numpy(),
                      "store_id": sales["store_id"].astype(str).to_numpy(),
                      "date": pd.to_datetime(sales["date"]).to_numpy(),
                      "units": sales["units"].to_numpy(dtype=np.int64)})
    s = s.merge(_game_products(product, season)[["product_id", "option_id"]], on="product_id")
    return s[["option_id", "store_id", "date", "units"]].reset_index(drop=True)


def store_table(stores: pd.DataFrame) -> pd.DataFrame:
    """store_id, name, istanbul, physical, veli (in the row order of `stores`). The rule of
    `source.build_map`: Istanbul = the city Istanbul; physical = type not Online or Outlet; Veli =
    physical and outside Istanbul (one to one with the map in the test)."""
    ist = (stores["city"].astype(str) == "Istanbul").to_numpy(dtype=bool)
    phys = ~np.isin(stores["type"].astype(str).to_numpy(), ("Online", "Outlet"))
    return pd.DataFrame({"store_id": stores["store_id"].astype(str).to_numpy(),
                         "name": stores["name"].astype(str).to_numpy(), "istanbul": ist, "physical": phys,
                         "veli": phys & ~ist})


def plan_rank(plan: pd.DataFrame, stores: pd.DataFrame, season: str = constants.GAME_SEASON) -> pd.DataFrame:
    """The rank of the store's `season` × category sales target among the physical stores (1 = the
    largest, on a tie the smallest rank): store_id, category, rank."""
    m = store_table(stores)
    phys = set(m.loc[m["physical"], "store_id"])
    p = pd.DataFrame({"season_code": plan["season_code"].astype(str).to_numpy(),
                      "store_id": plan["store_id"].astype(str).to_numpy(),
                      "category": plan["category"].astype(str).to_numpy(),
                      "sales_target": plan["sales_target"].to_numpy(dtype=float)})
    p = p[(p["season_code"] == season) & p["store_id"].isin(phys)].copy()
    p["rank"] = p.groupby("category")["sales_target"].rank(method="min", ascending=False).astype(np.int64)
    return p[["store_id", "category", "rank"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def _window_sales(i: pd.DataFrame, sales: pd.DataFrame, days: int) -> np.ndarray:
    s = sales[sales["units"].to_numpy() > 0]
    s = pd.DataFrame({"option_id": s["option_id"].astype(str).to_numpy(),
                      "store_id": s["store_id"].astype(str).to_numpy(),
                      "date": pd.to_datetime(s["date"]).to_numpy(), "units": s["units"].to_numpy(dtype=np.int64)})
    s = s.merge(i[["option_id", "store_id", "arrival"]], on=["option_id", "store_id"])
    d = (s["date"] - s["arrival"]).dt.days.to_numpy()
    total = s[(d >= 0) & (d < days)].groupby(["option_id", "store_id"])["units"].sum()
    return total.reindex(pd.MultiIndex.from_frame(i[["option_id", "store_id"]]), fill_value=0).to_numpy()


def cells(initial: pd.DataFrame, sales: pd.DataFrame, stores: pd.DataFrame, plan: pd.DataFrame,
          arm_log: pd.DataFrame, season: str = constants.GAME_SEASON) -> pd.DataFrame:
    """Everything the ladder reads per (option, physical store): initial units, share and its rank, 28 /
    14-day sales, plan rank, the arm's units, the Veli flag."""
    m = store_table(stores)
    i = initial.assign(option_id=initial["option_id"].astype(str), store_id=initial["store_id"].astype(str))
    i = i[i["store_id"].isin(set(m.loc[m["physical"], "store_id"])) & (i["units"] > 0)].reset_index(drop=True)
    i = i.merge(m[["store_id", "name", "veli"]].rename(columns={"name": "store_name"}), on="store_id")
    g = i.groupby("option_id")["units"]
    i["total"], i["store_count"] = g.transform("sum"), g.transform("size")
    i["share_rank"] = g.rank(method="min", ascending=False).astype(np.int64)
    i["sales_28"] = _window_sales(i, sales, OVERFLOW_DAYS)
    i["sales_14"] = _window_sales(i, sales, SELLOUT_DAYS)
    ps = plan_rank(plan, stores, season).rename(columns={"rank": "plan_rank"})
    i = i.merge(ps, on=["store_id", "category"], how="left")
    i["plan_rank"] = i["plan_rank"].fillna(0).astype(np.int64)
    k = arm_log.assign(option_id=arm_log["option_id"].astype(str), store_id=arm_log["store_id"].astype(str))
    k = k.groupby(["option_id", "store_id"], as_index=False)["units"].sum().rename(columns={"units": "arm_units"})
    i = i.merge(k, on=["option_id", "store_id"], how="left")
    i["arm_units"] = i["arm_units"].fillna(0).astype(np.int64)
    return i


_COLUMNS = ["option_id", "name", "category", "overflow_store_id", "overflow_store", "sellout_store_id",
            "sellout_store", "overflow_initial_units", "overflow_sales_28", "sellout_initial_units", "sellout_sales_14",
            "overflow_plan_rank", "arm_overflow_units", "arm_sellout_units", "sitting", "sellout_ratio",
            "overflow_share", "sellout_share", "total", "store_count"]


def _pairs(h: pd.DataFrame, b: Step) -> pd.DataFrame:
    units = h["units"].to_numpy(dtype=float)
    o = h["veli"] & (h["share_rank"] <= b.share_rank) & (h["sales_28"] <= b.overflow_sales * units + _EPS)
    if b.plan_rank is not None:
        o &= (h["plan_rank"] >= 1) & (h["plan_rank"] <= b.plan_rank)
    so = h["veli"] & (units * h["store_count"] <= h["total"] + _EPS) & (h["sales_14"] >= SELLOUT_SHARE * units - _EPS)
    common = ["option_id", "name", "category", "total", "store_count"]
    own = ["store_id", "store_name", "units", "arm_units"]
    c = h.loc[o, common + own + ["sales_28", "plan_rank"]].merge(
        h.loc[so, ["option_id"] + own + ["sales_14"]], on="option_id", suffixes=("_o", "_s"))
    c = c[(c["store_id_o"] != c["store_id_s"]) & (c["units_s"] < c["units_o"])
          & (c["arm_units_o"] <= b.arm_ratio * c["units_o"] + _EPS) & (c["arm_units_s"] > c["units_s"])]
    c = c.rename(columns={"store_id_o": "overflow_store_id", "store_name_o": "overflow_store",
                          "units_o": "overflow_initial_units", "arm_units_o": "arm_overflow_units",
                          "sales_28": "overflow_sales_28", "plan_rank": "overflow_plan_rank",
                          "store_id_s": "sellout_store_id", "store_name_s": "sellout_store",
                          "units_s": "sellout_initial_units", "arm_units_s": "arm_sellout_units",
                          "sales_14": "sellout_sales_14"})
    c = c.assign(sitting=c["overflow_initial_units"] - c["overflow_sales_28"],
                 sellout_ratio=c["sellout_sales_14"] / c["sellout_initial_units"],
                 overflow_share=c["overflow_initial_units"] / c["total"],
                 sellout_share=c["sellout_initial_units"] / c["total"])
    c = ordering.sort_frame(c, ["sitting", "sellout_ratio", ("option_id", "option_id"),
                                ("overflow_store_id", "store_id"), ("sellout_store_id", "store_id")],
                            ascending=[False, False, True, True, True])
    return c.drop_duplicates("option_id")[_COLUMNS].reset_index(drop=True)


def candidates(initial, sales, stores, plan, arm_log, step: Step, season: str = constants.GAME_SEASON) -> pd.DataFrame:
    """The options that can be the scene on `step` (the best pair per option), ranked."""
    return _pairs(cells(initial, sales, stores, plan, arm_log, season), step)


def steps(initial, sales, stores, plan, arm_log, season: str = constants.GAME_SEASON) -> list[pd.DataFrame]:
    """The candidate table of every step of the `LADDER`."""
    h = cells(initial, sales, stores, plan, arm_log, season)
    return [_pairs(h, b) for b in LADDER]


def _choice(tables: list[pd.DataFrame], force: str | None) -> tuple[int, pd.Series, str | None]:
    """(step index, the scene's row, the alternative option)."""
    chosen = None
    for n, t in enumerate(tables):
        match = t[t["option_id"] == force] if force is not None else t
        if len(match):
            chosen = (n, match.iloc[0])
            break
    if chosen is None:
        who = f"the forced option {force} " if force is not None else ""
        raise StoryNotFound(f"{who}no scene on any step of the ladder (criterion 5 does not drop)")
    alternative = None
    for t in tables:
        other = t[t["option_id"] != chosen[1]["option_id"]]
        if len(other):
            alternative = str(other.iloc[0]["option_id"])
            break
    return chosen[0], chosen[1], alternative


def _story(n: int, r: pd.Series, alternative: str | None) -> Story:
    return Story(option_id=str(r["option_id"]), name=str(r["name"]), overflow_store=str(r["overflow_store"]),
                 sellout_store=str(r["sellout_store"]), overflow_initial_units=int(r["overflow_initial_units"]),
                 overflow_sales_28=int(r["overflow_sales_28"]), sellout_initial_units=int(r["sellout_initial_units"]),
                 sellout_sales_14=int(r["sellout_sales_14"]), overflow_plan_rank=int(r["overflow_plan_rank"]),
                 arm_overflow_units=int(r["arm_overflow_units"]), arm_sellout_units=int(r["arm_sellout_units"]),
                 relaxed=list(LADDER[n].relaxed), alternative=alternative)


def select(initial: pd.DataFrame, sales: pd.DataFrame, stores: pd.DataFrame, plan: pd.DataFrame,
           arm_log: pd.DataFrame, force: str | None = None, season: str = constants.GAME_SEASON) -> Story:
    """The first scene on the first step of the ladder (`force`: that option's first step).

    initial    Lumoda's initial allocation: option_id, name, category, store_id, units, arrival
               (`initial_table`)
    sales      option_id, store_id, date, units (`sales_table`)
    stores     the `store` table (store_id, name, city, type)
    plan       the `store_plan` table (season_code, store_id, category, sales_target)
    arm_log    the best arm's initial allocation: option_id, store_id, units"""
    n, r, alt = _choice(steps(initial, sales, stores, plan, arm_log, season), force)
    return _story(n, r, alt)


# ---------------------------------------------------------------------------
# Thin CLI: reads from cached runs (no engine)
# ---------------------------------------------------------------------------


def run_folder_path(cache: Path, name: str, key: str) -> Path:
    """The naming of `engine._folder` (one to one in the test)."""
    return Path(cache) / f"{name}_{key[:20]}"


def run_folder(cache: Path, name: str, key: str) -> Path:
    """The run's cache folder; `FileNotFoundError` if it has no `meta.json` or the key does not hold."""
    d = run_folder_path(cache, name, key)
    meta = d / "meta.json"
    if not meta.is_file() or json.loads(meta.read_text(encoding="utf-8")).get("key") != key:
        raise FileNotFoundError(f"{name}: no run with that key in the cache ({d})")
    return d


def _table(folder: Path, name: str, columns=None, products=None) -> pd.DataFrame:
    filters = [("product_id", "in", sorted(products))] if products is not None else None
    return pd.read_parquet(folder / f"table_{name}.parquet", columns=columns, filters=filters)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"no {path.name} ({path}): first the grid's share block "
                         "(python -m initial_allocation.game)")
    return json.loads(path.read_text(encoding="utf-8"))


def _run(game: dict, name: str, cache: Path) -> tuple[Path, dict]:
    """The run's cache folder and source record (the key from `output/game.json`; an alias is followed)."""
    e = game["runs"][name]
    base = e.get("same_as", name)
    d = run_folder(cache, base, e["key"])
    return d, {"name": name, "folder": d.name, "key": e["key"], "key_source": "output/game.json",
               "same_as": e.get("same_as")}


def _summary(t: pd.DataFrame, n: int = 10) -> str:
    s = t.head(n)[["option_id", "name", "overflow_store", "overflow_initial_units", "overflow_sales_28",
                   "overflow_plan_rank", "arm_overflow_units", "sellout_store", "sellout_initial_units",
                   "sellout_sales_14", "arm_sellout_units"]]
    return s.to_string(index=False)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m initial_allocation.story", description=__doc__.splitlines()[0])
    p.add_argument("--story", metavar="OPTION", help="force the scene to this option")
    p.add_argument("--candidates", action="store_true", help="print every step's candidates")
    p.add_argument("--output", type=Path, default=constants.OUTPUT)
    p.add_argument("--cache", type=Path, default=constants.OUTPUT / "runs")
    a = p.parse_args(argv)

    game = _read_json(a.output / "game.json")
    choice = _read_json(a.output / "choice.json")
    (d_lum, k_lum), (d_arm, k_arm) = _run(game, "lumoda", a.cache), _run(game, choice["name"], a.cache)
    product = _table(d_lum, "product", ["product_id", "option_id", "model_name", "colour", "category",
                                        "season_code", "line"])
    skus = set(_game_products(product, constants.GAME_SEASON)["product_id"])
    sv = ["type", "destination", "product_id", "units", "arrival_date"]
    initial = initial_table(_table(d_lum, "shipment", sv, skus), product)
    sales = sales_table(_table(d_lum, "sales", ["date", "store_id", "product_id", "units"], skus), product)
    arm = initial_table(_table(d_arm, "shipment", sv, skus), product)[["option_id", "store_id", "units"]]
    stores, plan = _table(d_lum, "store"), _table(d_lum, "store_plan")

    tables = steps(initial, sales, stores, plan, arm)
    n, r, alt = _choice(tables, a.story)
    h = _story(n, r, alt)
    alt_scene = None
    if alt is not None:
        n2, r2, _ = _choice(tables, alt)
        alt_scene = {**asdict(_story(n2, r2, None)), "step": n2}
        del alt_scene["alternative"]
    detail = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}
    content = {
        "season": constants.GAME_SEASON, "line": constants.LINE, "force": a.story,
        "arm": {"arm": choice["arm"], "name": choice["name"]},
        "source": {"lumoda": k_lum, "arm": k_arm},
        "step": n, "scene": asdict(h), "alternative_scene": alt_scene,
        "store_ids": {"overflow": str(r["overflow_store_id"]), "sellout": str(r["sellout_store_id"])},
        "detail": detail, "candidate_counts": [len(t) for t in tables],
        "ladder": [asdict(b) for b in LADDER],
    }
    a.output.mkdir(parents=True, exist_ok=True)
    temp = a.output / "story.json.writing"
    temp.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(a.output / "story.json")

    if a.candidates:
        for i, (b, t) in enumerate(zip(LADDER, tables)):
            print(f"step {i} ({', '.join(b.relaxed) or 'nothing relaxed'}): {len(t)} candidates")
            if len(t):
                print(_summary(t))
    print(f"scene (step {n}, arm {choice['name']}): {h.option_id} {h.name} · overflow {h.overflow_store} "
          f"{h.overflow_initial_units} units, {h.overflow_sales_28} in 28 days, plan rank {h.overflow_plan_rank}, arm "
          f"{h.arm_overflow_units} · sellout {h.sellout_store} {h.sellout_initial_units} units, {h.sellout_sales_14} in "
          f"14 days, arm {h.arm_sellout_units} · relaxed: {', '.join(h.relaxed) or 'none'}")
    print(f"alternative: {alt or 'none'}")


if __name__ == "__main__":
    sys.exit(main())
