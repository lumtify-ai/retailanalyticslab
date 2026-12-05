"""The story scene (spec §0 K14; the first article of the Transfer series): `output/story.json`.

    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python -m broken_sizes.story [--scale SMALL]

This module is on the measurement side (`simulation.RUN_EXCLUDED`): it runs no simulation and builds no
plan. Path 0's `rule` AW24 run and path 0's Lumoda run must be in the cache, the `rule` plan in the plan
cache, and the run measured valid in `game.json` with today's measurement code (otherwise `Missing`, exit 1).
The runs are opened read-only with their keys from `game.json` (nothing in the cache is deleted or written).
Dates and snapshots are those of `metrics` (`metrics._Scope`).

**Candidates** (`candidates`): every receiver pair of the plan (receiving store, option): units received,
donors and their cities, the broken sizes on the decision morning (the sizes with zero stock in the
receiver's decision snapshot) and their decision-day DC snapshot (`dc_stock`), and whether the pair is broken
in the Lumoda run's last Monday snapshot before the markdown day (stocked and at least one size at zero).
Filters (`LEVELS`, loosening in turn; the chosen level is recorded): `full` the receiver in Istanbul (Ali),
at least three donors outside Istanbul (Veli, Anatolia); `two_donors` the same with at least two donors;
`out_of_city` the receiver in any city, at least two donors outside the receiver's city. On every level
also: the decision-day DC stock of every broken size is zero and the receiver enters the markdown broken in
Lumoda. Order: units received largest first, ties by option_id, then the receiver (canonical order). The
first candidate is the scene. In the SMALL world (17 physical stores, a few receivers) every level may be
empty; only there a last level `small_fallback` (at least one donor outside the receiver's city) is tried
(development; the report always prints SMALL as a draft).

**Scene** (`scene`): the option (model name, colour, subcategory, list price), the receiver (name, city),
the donors (name, city, units, sizes), the receiver's size stock and broken sizes on the decision morning
(with the DC stock), the units received (by size), the earliest and latest arrival (days from the
decision), the receiver's sales up to the markdown day `[decision, markdown)` positive units: in the
received SKUs and across the option's sizes, in the rule run and in Lumoda (the same cells), and by the
field measure Σ min(sales from arrival to markdown, received); the receiver pair's sizes in the
before-markdown snapshot in both runs (broken?).

**Per donor** (Ruling R38; `arrival_days`, `lumoda_first_sale`): `arrival_day` from the arm's decision-day
`manual_transfer` row (donor → receiver, this option's SKUs; days from the decision); `lumoda` for every size
given the positive sales units of that donor's cell in the Lumoda run `[decision, exit)`, the day of the
first sale from the decision and that day's unit price: had there been no transfer, would that size have
sold at the donor?

**Scene budget** (`scene_budget`, `budget`): arm − Lumoda, `[decision, exit)` net units and TRY (returns
included), the same cells: `receiver` the SKUs the receiver got, `donors` the SKUs each donor gave, `net` the
two summed. **Carriage** (`route_carriage`, `carriage`): the scene's donor routes × carriage per route, low and
medium cost; whether a route carries other options is not considered (the route is charged wholly to this
scene).

`code`: this file, the case's simulation code digest and the measurement code digest; the report rejects
an old record.
"""

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from initial_allocation import engine

from broken_sizes import constants, game, measures, metrics, ordering, simulation

SEASON = "AW24"
ARM = "rule"
PATH = 0
RECORD_VERSION = 2
ISTANBUL = "Istanbul"
LEVELS = (("full", 3, "istanbul"), ("two_donors", 2, "istanbul"), ("out_of_city", 2, "city"))
SMALL_LEVEL = ("small_fallback", 1, "city")
LIST = 10                       # candidate rows printed


class Missing(RuntimeError):
    """A run, plan or measurement the scene rests on is absent or old (stderr, exit 1)."""


def code_digest() -> str:
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    h.update(simulation.case_code_digest().encode() + b"\0" + game.measure_code().encode())
    return h.hexdigest()


def target(scale: str = "full") -> Path:
    return game.default_setup(scale).output / "story.json"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def read_run(cache: Path, name: str, key: str) -> engine.RunRecord:
    """The cached run's lazy record, read-only (`Missing` if absent or its key differs; nothing is deleted)."""
    folder = engine._folder(Path(cache), name, key)
    m = folder / "meta.json"
    meta = json.loads(m.read_text(encoding="utf-8")) if m.is_file() else {}
    if meta.get("key") != key:
        raise Missing(f"the {name} run is not in the cache or its key differs: {folder}")
    missing = [t for t in meta["tables"] if not (folder / f"table_{t}.parquet").is_file()]
    if missing:
        raise Missing(f"the {name} run's tables are missing: {missing}")
    return engine.RunRecord(folder=folder, meta=meta, logs={})


def inputs(s: game.Setup) -> dict:
    """From game.json the rule AW24 record and path 0's Lumoda; the plan from the cache; both runs (module
    note)."""
    record = json.loads(s.game_path.read_text(encoding="utf-8")) if s.game_path.is_file() else None
    if record is None:
        raise Missing(f"no {s.game_path}: first python -m broken_sizes.game grid and measure")
    name = game.run_name(ARM, SEASON, PATH)
    r = (record.get("runs") or {}).get(name)
    lum = (record.get("lumoda") or {}).get(str(PATH)) or {}
    if not r or r.get("valid") is not True or r.get("measurement") is None:
        raise Missing(f"game.json: {name} is not measured valid")
    if r.get("measure_digest") != game.measure_code():
        raise Missing(f"game.json: {name} was not measured with today's measurement code "
                      "(python -m broken_sizes.game measure)")
    if not lum.get("key") or r.get("lumoda_key") != lum["key"]:
        raise Missing(f"game.json: {name} was not measured against path 0's Lumoda run")
    arm = read_run(s.cache, name, r["key"])
    lumoda = read_run(s.cache, simulation.lumoda_name(PATH), lum["key"])
    p = game.build_plan(ARM, SEASON, PATH, s.scale, lumoda, setup=s, build=False)
    if p is None or p.identity != r.get("plan_identity"):
        raise Missing(f"the {ARM} {SEASON} plan is not in the cache or its identity differs from game.json's")
    if (((arm.meta.get("policies") or {}).get(simulation.MANUAL_TRANSFER) or {}).get("parameters") or {}).get(
            "plan") != p.identity:
        raise Missing(f"the {name} run was not run with this plan")
    return {"record": r, "lumoda_record": lum, "arm": arm, "lumoda": lumoda, "plan": p}


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def _snapshot(s, name: str, day: date, stores: list[str]) -> pd.DataFrame:
    """The season scope's store snapshot on `day`, in the given stores: [store_id, product_id, units]."""
    f = metrics._snapshots(s, name, [day])
    return f[f["store_id"].isin(stores)][["store_id", "product_id", "units"]]


def _sales(s, name: str, cells: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """The positive sales (units) of the `cells` [store_id, product_id] rows in [start, end)."""
    s.register("st_cells", cells[["store_id", "product_id"]].drop_duplicates())
    t = s.df(f"""
        select h.store_id, h.product_id, sum(case when t.units > 0 then t.units else 0 end)::bigint as units
        from st_cells h join {s.t(name, "sales")} t
          on cast(t.store_id as varchar) = h.store_id and cast(t.product_id as varchar) = h.product_id
        where t.date >= ? and t.date < ? group by 1, 2""", pd.Timestamp(start), pd.Timestamp(end))
    return cells[["store_id", "product_id"]].drop_duplicates().merge(
        t, on=["store_id", "product_id"], how="left").fillna({"units": 0}).astype({"units": np.int64})


def _sales_from_arrival(s, name: str, cells: pd.DataFrame, end: date) -> pd.DataFrame:
    """The positive sales of the `cells` [store_id, product_id, arrival] rows in [arrival, end) (the field
    measure)."""
    s.register("st_arrival", cells)
    t = s.df(f"""
        select h.store_id, h.product_id, sum(case when t.units > 0 then t.units else 0 end)::bigint as units
        from st_arrival h join {s.t(name, "sales")} t
          on cast(t.store_id as varchar) = h.store_id and cast(t.product_id as varchar) = h.product_id
        where h.arrival is not null and t.date >= h.arrival and t.date < ? group by 1, 2""", pd.Timestamp(end))
    return cells[["store_id", "product_id"]].merge(t, on=["store_id", "product_id"], how="left").fillna(
        {"units": 0}).astype({"units": np.int64})


def _sales_rows(s, name: str, cells: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """The raw sales of the `cells` [store_id, product_id] rows in [start, end): [store_id, product_id, date,
    units, revenue]."""
    s.register("st_scene", cells[["store_id", "product_id"]].drop_duplicates())
    return s.df(f"""
        select h.store_id, h.product_id, t.date, cast(t.units as bigint) as units, t.revenue
        from st_scene h join {s.t(name, "sales")} t
          on cast(t.store_id as varchar) = h.store_id and cast(t.product_id as varchar) = h.product_id
        where t.date >= ? and t.date < ?
        order by t.date""", pd.Timestamp(start), pd.Timestamp(end))


def arrival_days(manual: pd.DataFrame, receiver: str, skus, decision: date) -> dict[str, int]:
    """Donor → the earliest arrival of its rows to this receiver in these SKUs (days from the decision);
    `manual` the decision day's `manual_transfer` rows [source, destination, product_id, arrival_date]."""
    x = manual[(manual["destination"].astype(str) == receiver) & manual["product_id"].astype(str).isin(list(skus))]
    earliest = x.groupby(x["source"].astype(str))["arrival_date"].min()
    return {str(v): int((pd.Timestamp(t).date() - decision).days) for v, t in earliest.items()}


def lumoda_first_sale(rows: pd.DataFrame, store: str, product_id: str, decision: date) -> dict:
    """The cell's positive sales units, the first sale's day from the decision and that day's unit price (no
    sales: units 0, the other two None)."""
    t = rows[(rows["store_id"] == store) & (rows["product_id"] == product_id) & (rows["units"] > 0)]
    if t.empty:
        return {"units": 0, "first_day": None, "first_price": None}
    first = t["date"].min()
    g = t[t["date"] == first]
    return {"units": int(t["units"].sum()), "first_day": int((pd.Timestamp(first).date() - decision).days),
            "first_price": float(g["revenue"].sum() / g["units"].sum())}


def scene_budget(arm: pd.DataFrame, lumoda: pd.DataFrame, receiver: pd.DataFrame, donor: pd.DataFrame) -> dict:
    """Arm − Lumoda net units and TRY, only the given cells [store_id, product_id] (module note "Scene
    budget")."""
    def gap(cells: pd.DataFrame) -> dict:
        def total(t: pd.DataFrame) -> tuple[int, float]:
            x = t.merge(cells[["store_id", "product_id"]].drop_duplicates(), on=["store_id", "product_id"])
            return int(x["units"].sum()), float(x["revenue"].sum())
        (a, b), (c, d) = total(arm), total(lumoda)
        return {"units": a - c, "try": b - d}

    rc, dn = gap(receiver), gap(donor)
    return {"receiver": rc, "donors": dn, "net": {"units": rc["units"] + dn["units"], "try": rc["try"] + dn["try"]}}


def route_carriage(routes: int) -> dict[str, float]:
    """Route count × carriage per route, low and medium cost."""
    return {p: int(routes) * constants.COST_PACKAGES[p].carriage_route_try for p in ("low", "medium")}


def _sizes(st: pd.DataFrame, sku: pd.DataFrame, store: str, option: str) -> dict[int, int]:
    """The pair's size order → stock (a size without a row in the snapshot 0)."""
    o = sku[sku["option_id"] == option]
    x = st[st["store_id"] == store].set_index("product_id")["units"]
    return {int(r.size_order): int(x.get(r.product_id, 0)) for r in o.sort_values("size_order").itertuples()}


def _broken(sizes: dict[int, int]) -> bool:
    """Stocked and at least one size at zero (the definition of `measures.pair_table`)."""
    h = pd.DataFrame({"store_id": "m", "option_id": "o", "size_order": list(sizes), "stock": list(sizes.values())})
    c = measures.pair_table(h)
    return bool(len(c) and c["broken"].iloc[0])


# ---------------------------------------------------------------------------
# Candidates and scene
# ---------------------------------------------------------------------------


def candidates(g: dict) -> tuple[pd.DataFrame, dict]:
    """All the plan's receiver pairs with the filter flags (module note); and the context (tables, snapshots)."""
    arm, lum, p = g["arm"], g["lumoda"], g["plan"]
    k = metrics._Scope(arm, SEASON)
    h = p.moves.astype({"option_id": str, "product_id": str, "donor": str, "receiver": str})
    stores = arm.table("store", ["store_id", "name", "city", "type"]).astype(str).set_index("store_id")
    product = arm.table("product", ["product_id", "option_id", "model_name", "colour", "subcategory", "size",
                                    "size_order", "list_price"]).astype({"product_id": str, "option_id": str})
    receivers = ordering.sort_values(h["receiver"], "store_id")
    with metrics._sql(arm=arm, lum=lum) as s:
        s.register("sku", k.sku)
        decision_st = _snapshot(s, "arm", k.decision, receivers)
        dc = metrics._dc(s, "arm", [k.decision]).set_index("product_id")["units"]
        before = {"arm": _snapshot(s, "arm", k.snapshot["before_markdown"], receivers),
                  "lumoda": _snapshot(s, "lum", k.snapshot["before_markdown"], receivers)}
        manual = metrics._decision_day_manual(s, "arm", k.decision)
        arrival = metrics._arrivals(h, manual)
        sku_cells = h[["receiver", "option_id"]].drop_duplicates().merge(k.sku[["product_id", "option_id"]],
                                                                         on="option_id")
        sku_cells = sku_cells.rename(columns={"receiver": "store_id"})[["store_id", "product_id"]]
        sales = {name: _sales(s, short, sku_cells, k.decision, k.markdown)
                 for name, short in (("arm", "arm"), ("lumoda", "lum"))}
        field = _sales_from_arrival(s, "arm", arrival[["store_id", "product_id", "arrival"]], k.markdown)
    rows = []
    for (receiver, option), x in h.groupby(["receiver", "option_id"], sort=False):
        st = _sizes(decision_st, k.sku, receiver, option)
        broken_order = [b for b, a in st.items() if a == 0]
        broken_sku = k.sku[(k.sku["option_id"] == option) & k.sku["size_order"].isin(broken_order)]["product_id"]
        donors = x.groupby("donor", sort=False)["units"].sum()
        city = stores.loc[receiver, "city"]
        d_city = [stores.loc[v, "city"] for v in donors.index]
        rows.append({
            "receiver": receiver, "option_id": option, "received": int(x["units"].sum()), "city": city,
            "donors": int(len(donors)), "donors_outside_istanbul": int(sum(c != ISTANBUL for c in d_city)),
            "donors_outside_city": int(sum(c != city for c in d_city)),
            "broken_sizes": len(broken_order), "dc_empty": bool(all(int(dc.get(u, 0)) == 0 for u in broken_sku)),
            "lumoda_broken": _broken(_sizes(before["lumoda"], k.sku, receiver, option)),
        })
    t = pd.DataFrame(rows)
    if len(t):
        t = ordering.sort_frame(t, ["received", ("option_id", "option_id"), ("receiver", "store_id")],
                                ascending=[False, True, True])
    return t.reset_index(drop=True), {"k": k, "h": h, "stores": stores, "product": product,
                                      "decision_st": decision_st, "dc": dc, "before": before, "arrival": arrival,
                                      "sales": sales, "field": field, "manual": manual, "arm": arm, "lumoda": lum}


def apply_filter(t: pd.DataFrame, level: tuple) -> pd.DataFrame:
    """The level's filter (module note)."""
    _, least, place = level
    if t.empty:
        return t
    m = t["dc_empty"] & t["lumoda_broken"]
    m &= (t["city"] == ISTANBUL) & (t["donors_outside_istanbul"] >= least) if place == "istanbul" \
        else (t["donors_outside_city"] >= least)
    return t[m]


def levels(scale: str) -> tuple:
    return LEVELS + ((SMALL_LEVEL,) if scale == "small" else ())


def choose(t: pd.DataFrame, scale: str = "full") -> tuple[str, pd.DataFrame]:
    """The first non-empty level and its candidates; `Missing` if no level has a candidate."""
    for level in levels(scale):
        a = apply_filter(t, level)
        if len(a):
            return level[0], a
    raise Missing(f"no receiver in the {ARM} {SEASON} plan fits the scene's criteria "
                  f"(levels: {[lv[0] for lv in levels(scale)]})")


def _size_names(product: pd.DataFrame, option: str) -> dict[int, str]:
    u = product[product["option_id"] == option]
    return {int(r.size_order): str(r.size) for r in u.itertuples()}


def scene(receiver: str, option: str, b: dict) -> dict:
    """The chosen receiver's scene numbers (module note)."""
    k, h, stores, product = b["k"], b["h"], b["stores"], b["product"]
    x = h[(h["receiver"] == receiver) & (h["option_id"] == option)]
    name = _size_names(product, option)
    u = product[product["option_id"] == option].iloc[0]
    st = _sizes(b["decision_st"], k.sku, receiver, option)
    sku = k.sku[k.sku["option_id"] == option].set_index("size_order")["product_id"]
    broken = [s for s, a in st.items() if a == 0]
    received_sku = ordering.sort_values(x["product_id"], "product_id")
    receiver_h = pd.DataFrame({"store_id": receiver, "product_id": received_sku})
    donor_h = pd.DataFrame({"store_id": x["donor"].to_numpy(), "product_id": x["product_id"].to_numpy()}).drop_duplicates()
    with metrics._sql(arm=b["arm"], lum=b["lumoda"]) as s_:
        arm_s = _sales_rows(s_, "arm", pd.concat([receiver_h, donor_h]), k.decision, k.exit)
        lum_s = _sales_rows(s_, "lum", pd.concat([receiver_h, donor_h]), k.decision, k.exit)
    arrivals = arrival_days(b["manual"], receiver, received_sku, k.decision)
    donors = []
    for v, y in x.groupby("donor", sort=False):
        rows = y.sort_values("size_order")
        donors.append({"store_id": v, "name": stores.loc[v, "name"], "city": stores.loc[v, "city"],
                       "units": int(y["units"].sum()),
                       "sizes": {name[int(r.size_order)]: int(r.units) for r in rows.itertuples()},
                       "arrival_day": arrivals[v],
                       "lumoda": {name[int(r.size_order)]: lumoda_first_sale(lum_s, v, r.product_id, k.decision)
                                  for r in rows.itertuples()}})
    donors.sort(key=lambda r: (-r["units"], ordering.key("store_id", r["store_id"])))
    arr = b["arrival"][(b["arrival"]["store_id"] == receiver) & b["arrival"]["product_id"].isin(received_sku)]
    field = b["field"].merge(arr[["store_id", "product_id", "received"]], on=["store_id", "product_id"])

    def sold(name_: str, skus) -> int:
        t = b["sales"][name_]
        return int(t[(t["store_id"] == receiver) & t["product_id"].isin(skus)]["units"].sum())

    def before(name_: str) -> dict:
        bd = _sizes(b["before"][name_], k.sku, receiver, option)
        return {"sizes": {name[s]: a for s, a in bd.items()}, "broken": _broken(bd),
                "broken_sizes": [name[s] for s, a in bd.items() if a == 0], "stock": int(sum(bd.values()))}

    every = list(sku.to_numpy())
    return {
        "option": {"option_id": option, "model_name": str(u["model_name"]), "colour": str(u["colour"]),
                   "subcategory": str(u["subcategory"]), "list_price": float(u["list_price"])},
        "receiver": {"store_id": receiver, "name": stores.loc[receiver, "name"], "city": stores.loc[receiver, "city"]},
        "donors": donors,
        "decision": {"sizes": {name[s]: a for s, a in st.items()},
                     "size_ratio": dict(zip(name.values(), constants.SIZE_RATIO)),
                     "broken_sizes": [name[s] for s in broken],
                     "broken_dc": {name[s]: int(b["dc"].get(sku[s], 0)) for s in broken}},
        "received": int(x["units"].sum()),
        "received_sizes": {name[int(s)]: int(a) for s, a in x.groupby("size_order")["units"].sum().items()},
        "earliest_arrival_day": min(r["arrival_day"] for r in donors),
        "latest_arrival_day": max(r["arrival_day"] for r in donors),
        "budget": scene_budget(arm_s, lum_s, receiver_h, donor_h),
        "carriage": {"routes": len(donors), **route_carriage(len(donors))},
        "sales_to_markdown": {"rule": {"received_sku": sold("arm", received_sku), "option": sold("arm", every)},
                              "lumoda": {"received_sku": sold("lumoda", received_sku),
                                         "option": sold("lumoda", every)}},
        "field_to_markdown": int(np.minimum(field["units"], field["received"]).sum()),
        "before_markdown": {"rule": before("arm"), "lumoda": before("lumoda")},
        "dates": {"decision": k.decision.isoformat(), "markdown": k.markdown.isoformat(),
                  "before_markdown": k.snapshot["before_markdown"].isoformat()},
        "days_to_markdown": (k.markdown - k.decision).days,
        "days_to_before_markdown": (k.snapshot["before_markdown"] - k.decision).days,
    }


def build(s: game.Setup) -> dict:
    """The content of story.json; the candidates table to stdout."""
    g = inputs(s)
    t, b = candidates(g)
    level, a = choose(t, s.scale)
    receiver, option = a.iloc[0]["receiver"], a.iloc[0]["option_id"]
    print(f"story: {len(t)} receiver pairs; level {level}: {len(a)} candidates (first {min(LIST, len(a))})")
    print(a.head(LIST).to_string(index=False))
    return {"version": RECORD_VERSION, "code": code_digest(), "scale": s.scale, "season": SEASON, "arm": ARM,
            "path": PATH, "run": {"name": g["record"]["name"], "key": g["record"]["key"]},
            "lumoda_key": g["lumoda_record"]["key"], "plan_identity": g["plan"].identity,
            "measure_digest": game.measure_code(), "receiver_pairs": int(len(t)), "level": level,
            "levels": {lv[0]: int(len(apply_filter(t, lv))) for lv in levels(s.scale)},
            "candidates": json.loads(a.head(LIST * 2).to_json(orient="records", force_ascii=False)),
            "scene": scene(receiver, option, b)}


def write(result: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    temp.replace(path)
    return path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="python -m broken_sizes.story", description=__doc__.splitlines()[0])
    p.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    a = p.parse_args(argv)
    s = game.default_setup(a.scale.lower())
    try:
        result = build(s)
    except Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    print(f"written: {write(result, target(s.scale))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
