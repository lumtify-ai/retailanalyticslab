"""The two scenes of the RPT series: the story's choice (spec §6).

`python -m repeat_order.story_select [--story HIT_OPTION:LATE_OPTION] [--candidates]`
prints the two scenes and every number the articles may quote. The scenes are
`EXECUTOR_CHOICE` by default (below); the criteria ladder computes which criteria the
choice misses (`relaxed`) and `--candidates` lists the nearest scenes.

TWO SCENES (season SS25, Collection; story Monday h = 3).

  hit      A domestic-supplier product selling faster than expected. Banu's rule fires on
           the story Monday (the 3rd Monday after launch): chain STR ≥ 55%. A few stores
           have out-of-stock days in those three weeks. The scene of articles 1–5.
  late     A Far East-supplier product; Lumoda's (Banu's rule's) published RPT enters
           the DC shortly before markdown and does not sell in the stores. The scene of
           article 6. Ruling R9: Banu's RPT must have made a loss on that option against
           no RPT (from the game runs, the report computes it; `add_banu_loss`).

Criteria (by flag name; the relaxation order in the "relaxes" column):

  hit        domestic       supplier origin Domestic (short RPT lead time)        (never)
             banu_h         the rule fires at h = 3 (from the tables;
                            `candidate.banu_rule`)                                (never)
             wave3          wave 3                                                1st
             out_of_stock   ≥ 3 stores with ≥ 3 out-of-stock days (three weeks,
                            size mean)                                            2nd
  late       far_east       origin Far East                                       (never)
             banu_rpt       there is a published Lumoda RPT                       (never)
             loss           Banu's RPT made a loss on that option against no RPT  (never; R9)
                            (`banu_d_profit` < 0: the report computes it from the game
                            runs and gives it as data)
             arrival        the RPT entered the DC 7–28 days before markdown      1st
             empty          ≥ 67% of the carrying stores empty in the arrival week 2nd
             in_dc          ≥ 75% of the RPT still in the DC on the exit morning
                            (FIFO)                                                3rd
             banu_h         the RPT was ordered on the 3rd Monday (h = 3) as in the
                            hit                                                   4th

Relaxation (the block-transfer `story_select` pattern): if the strict search has no
candidate, a SINGLE criterion (in the relaxation order), then pairs, triples… The first
set that gives a candidate is chosen; `relaxed` lists the criteria the candidate really
misses. If none gives one, `LookupError` (the funnel is printed). The never-relaxed
ones are the story itself; the season (SS25) and the line (Collection) fix the pool and
are never relaxed.

Order: hit — the number of out-of-stock stores, then sales to initial buy; late — the
distance of the RPT's arrival day from the target (14 days before markdown), then the
empty store share. Ties by option_id (canonical order).

`--story HIT_OPTION:LATE_OPTION` overrides the choice; `relaxed` lists every criterion
those candidates miss (the never-relaxed ones included).

This module does not touch the hidden truth (generator, referee, engine): it uses only
the published v4 tables and the `candidate` / `story` / `source` builders. The true
demand stays in the report (task 10). The plan (`season_plan`) is not published, it
comes from the engine: printed if `summary(..., plan=)` is given. The report reads the
plan from `engine.policy_view(engine.world())` and gives it (Ruling R8); the CLI prints
the plan only with an explicit `--plan` CSV and otherwise says "no plan" (it does not
quietly read the CSV).
"""

import argparse
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import pandas as pd

from . import candidate, ordering, quantity, source, story

SEASON = "SS25"
LINE = "Collection"
STORY_WEEK = 3                     # the story Monday: the 3rd Monday after launch (h)
OUT_OF_STOCK_DAY_THRESHOLD = 3     # a store "with out-of-stock days": ≥ 3 in three weeks (size mean)
OUT_OF_STOCK_STORE_MIN = 3         # hit: stores with out-of-stock days ≥ 3 ("a few")
ARRIVAL_RANGE = (7, 28)            # late: the RPT arrives 7–28 days before markdown
ARRIVAL_TARGET = 14                # the ranking target: two weeks before markdown (the v3 scene)
EMPTY_SHARE_THRESHOLD = 2 / 3      # late: ≥ 67% of the carrying stores empty in the arrival week
IN_DC_SHARE_THRESHOLD = 0.75       # late: ≥ 75% of the RPT in the DC on the exit morning
NO_SALES_DAYS = 28                 # the window the replenishment rule looks at (rule a)
DOMESTIC, FAR_EAST = "Domestic", "Far East"

HIT_CRITERIA = ("domestic", "banu_h", "wave3", "out_of_stock")
HIT_RELAX = ("wave3", "out_of_stock")                                 # relaxation order
LATE_CRITERIA = ("far_east", "banu_rpt", "loss", "arrival", "empty", "in_dc", "banu_h")
LATE_RELAX = ("arrival", "empty", "in_dc", "banu_h")

# The executor's choice (the user gave the authority; presented at the reading gate).
# (hit option_id, late option_id). Hit: task 9 report. Late: with R9 (the loss criterion)
# the first of the ladder, banu_h relaxed (Banu ordered on the 4th Monday); task 10
# correction report.
EXECUTOR_CHOICE = ("MDL0548-NVY", "MDL0579-BLK")


@dataclass
class Story:
    hit_option: str
    hit_supplier: str
    late_option: str
    late_supplier: str
    stores: dict[str, list[str]]           # {"hit": [...], "late": [...]}: store_ids named in the article
    relaxed: dict[str, list[str]]          # {"hit": [...], "late": [...]}: the criteria missed


# ------------------------------------------------------------- features (collector)


def arrival_state(t: dict, cw: pd.DataFrame, rpt: pd.DataFrame) -> pd.DataFrame:
    """The state per (option, carrying store) in the week the RPT arrived.

    rpt: option_id, arrival (the day the RPT entered the DC). Carrying = a physical
    store that received goods in the option's initial allocation. The Monday-morning
    snapshot of the arrival day (the Monday before or on the arrival): stock, `empty`
    (stock = 0); the sales of the 28 days before that Monday (`sales_28`), `no_sales`
    (empty and no sales: replenishment's "no sales in the last four weeks" rule would
    send this store nothing) and the sales from launch to that Monday."""
    o = rpt[["option_id", "arrival"]].dropna().drop_duplicates("option_id").copy()
    o["monday"] = o["arrival"].dt.normalize() - pd.to_timedelta(o["arrival"].dt.dayofweek, unit="D")
    carrying = cw[cw["initial_allocation"] > 0][["option_id", "store_id"]].drop_duplicates()
    carrying = carrying.merge(o[["option_id", "monday"]], on="option_id")
    product = t["product"][["product_id", "option_id"]]
    product = product[product["option_id"].isin(o["option_id"])]
    st = t["stock"].merge(product, on="product_id").merge(o[["option_id", "monday"]], on="option_id")
    st = st[st["date"] == st["monday"]].groupby(["option_id", "store_id"])["units"].sum().rename("stock")
    sa = t["sales"].merge(product, on="product_id").merge(o[["option_id", "monday"]], on="option_id")
    sa = sa[(sa["units"] > 0) & (sa["store_id"].astype(str) != source.ONLINE) & (sa["date"] < sa["monday"])]
    last28 = sa[sa["date"] >= sa["monday"] - pd.Timedelta(days=NO_SALES_DAYS)]
    carrying = carrying.merge(st.reset_index(), on=["option_id", "store_id"], how="left")
    carrying = carrying.merge(last28.groupby(["option_id", "store_id"])["units"].sum().rename("sales_28").reset_index(),
                              on=["option_id", "store_id"], how="left")
    carrying = carrying.merge(sa.groupby(["option_id", "store_id"])["units"].sum().rename("sales_total").reset_index(),
                              on=["option_id", "store_id"], how="left")
    for k in ("stock", "sales_28", "sales_total"):
        carrying[k] = carrying[k].fillna(0).astype(int)
    carrying["empty"] = carrying["stock"] == 0
    carrying["no_sales"] = carrying["empty"] & (carrying["sales_28"] == 0)
    return carrying


def features(t: dict, opt: pd.DataFrame, cw: pd.DataFrame, season: str = SEASON,
             h: int = STORY_WEEK) -> pd.DataFrame:
    """The criteria inputs for the season's Collection options (one row per option).

    The decision-time state (STR, shipped, sold) with `candidate.state_from_tables` on
    the morning of Monday h, from the cut tables; "the rule fires at h" from the same
    definition as `candidate.banu_rule`. The published RPT (Lumoda's) and its fate from
    `story.rpt_orders / rpt_fate`; the store state of the arrival week from
    `arrival_state`."""
    o = opt[(opt["season_code"] == season) & (opt["line"] == LINE)].copy().reset_index(drop=True)
    if o.empty:
        raise ValueError(f"features: no {season} {LINE} option")
    # --- the chain state on the morning of Monday h (the launch day differs per wave)
    parts = []
    for _, g in o.groupby("launch_date"):
        k = pd.Timestamp(g["launch_date"].iloc[0]) + pd.Timedelta(days=7 * h)
        parts.append(candidate.state_from_tables(t, k, g["option_id"]))
    d = pd.concat(parts, ignore_index=True)
    d = d.rename(columns={"str": "str_h", "sold": "sold_h", "shipped": "shipped_h",
                          "dc_units": "dc_h", "store_units": "store_h", "in_stock_store_share": "in_stock_share_h",
                          "broken_store_share": "broken_share_h"})
    o = o.merge(d[["option_id", "str_h", "sold_h", "shipped_h", "dc_h", "store_h",
                   "in_stock_share_h", "broken_share_h", "rpt_count"]], on="option_id", how="left")
    rule = o.assign(h=h, str=o["str_h"], shipped=o["shipped_h"], L=o["repeat_order_weeks"])
    o["banu_h"] = candidate.banu_rule(rule)
    o["sales_to_initial"] = o["sold_h"] / o["initial_buy"].clip(lower=1)
    # --- store out-of-stock days (the first h weeks; stores that received the initial allocation)
    c = cw[(cw["h"] < h) & (cw["initial_allocation"] > 0)]
    cell = c.groupby(["option_id", "store_id", "product_id"]).agg(
        in_stock=("in_stock_days", "sum"), open=("open_days", "sum"))
    m = cell.groupby(["option_id", "store_id"]).mean()
    m["out_of_stock"] = m["open"] - m["in_stock"]
    ms = m.reset_index().groupby("option_id").agg(
        carrying_stores=("store_id", "nunique"),
        out_of_stock_stores=("out_of_stock", lambda s: int((s >= OUT_OF_STOCK_DAY_THRESHOLD).sum())),
        out_of_stock_max=("out_of_stock", "max"))
    o = o.merge(ms, left_on="option_id", right_index=True, how="left")
    for k in ("carrying_stores", "out_of_stock_stores"):
        o[k] = o[k].fillna(0).astype(int)
    # --- Lumoda's published RPT and its fate
    r = story.rpt_orders(t, opt)
    r = r[r["season_code"] == season][["option_id", "units", "rejected", "entered", "order_date", "order_h",
                                       "planned_delivery", "actual_delivery", "arrival_h",
                                       "days_before_markdown"]].rename(columns={
        "units": "rpt", "order_date": "rpt_order", "order_h": "rpt_h",
        "actual_delivery": "rpt_delivery", "planned_delivery": "rpt_planned",
        "arrival_h": "rpt_arrival_h", "days_before_markdown": "rpt_arrival_days", "rejected": "rpt_rejected",
        "entered": "rpt_in"})
    o = o.merge(r, on="option_id", how="left")
    o["banu_rpt"] = o["rpt"].notna()
    fate = story.rpt_fate(t, opt, season)[["option_id", "arrival", "dc_at_exit", "rpt_dc_at_exit",
                                           "rpt_to_exit", "rpt_to_stores_low", "rpt_to_stores_high",
                                           "rpt_to_outlet", "rpt_dc_left", "dc_last"]]
    o = o.merge(fate, on="option_id", how="left")
    o["in_dc_share"] = o["rpt_dc_at_exit"] / o["rpt_in"].where(o["rpt_in"] > 0)
    # --- the store state of the arrival week
    ad = arrival_state(t, cw, o.loc[o["banu_rpt"], ["option_id", "arrival"]])
    ast = ad.groupby("option_id").agg(arrival_carrying=("store_id", "nunique"), arrival_empty=("empty", "sum"),
                                      arrival_no_sales=("no_sales", "sum"))
    o = o.merge(ast, left_on="option_id", right_index=True, how="left")
    o["empty_share"] = o["arrival_empty"] / o["arrival_carrying"].where(o["arrival_carrying"] > 0)
    return o


# ------------------------------------------------------------- pure criteria logic


def hit_flags(f: pd.DataFrame) -> pd.DataFrame:
    """The hit criteria flags (bool, `HIT_CRITERIA` columns; the same index as f)."""
    return pd.DataFrame({
        "domestic": f["origin"] == DOMESTIC,
        "banu_h": f["banu_h"].astype(bool),
        "wave3": f["wave"] == 3,
        "out_of_stock": f["out_of_stock_stores"] >= OUT_OF_STOCK_STORE_MIN,
    }, index=f.index)[list(HIT_CRITERIA)]


def late_flags(f: pd.DataFrame) -> pd.DataFrame:
    """The late criteria flags (bool, `LATE_CRITERIA` columns)."""
    lo, hi = ARRIVAL_RANGE
    return pd.DataFrame({
        "far_east": f["origin"] == FAR_EAST,
        "banu_rpt": f["banu_rpt"].astype(bool),
        "loss": (f["banu_d_profit"] < 0) if "banu_d_profit" in f.columns else pd.Series(False, index=f.index),
        "arrival": f["rpt_arrival_days"].between(lo, hi),
        "empty": f["empty_share"] >= EMPTY_SHARE_THRESHOLD,
        "in_dc": f["in_dc_share"] >= IN_DC_SHARE_THRESHOLD,
        "banu_h": f["banu_h"].astype(bool),
    }, index=f.index)[list(LATE_CRITERIA)].fillna(False).astype(bool)


def add_banu_loss(f: pd.DataFrame, banu_d_profit: pd.Series) -> pd.DataFrame:
    """Adds `banu_d_profit` to the feature table (option_id → the option profit of Banu's
    run − that of the no-RPT run, the same demand; Ruling R9). This module does not see
    the engine: the value comes as data from the report (the game runs' cache) or from a
    `--loss` CSV. A missing option NaN (the criterion does not hold)."""
    return f.assign(banu_d_profit=f["option_id"].astype(str).map(banu_d_profit.astype(float)))


def hit_order(f: pd.DataFrame) -> pd.DataFrame:
    """Hit ranking: many out-of-stock stores, high sales to initial buy, option_id."""
    return ordering.sort_frame(f, ["out_of_stock_stores", "sales_to_initial", ("option_id", "option_id")],
                               ascending=[False, False, True])


def late_order(f: pd.DataFrame) -> pd.DataFrame:
    """Late ranking: arrival day near the target (14 days), high empty store share, option_id."""
    f = f.assign(_far=(f["rpt_arrival_days"] - ARRIVAL_TARGET).abs(), _empty=-f["empty_share"].fillna(0))
    return ordering.sort_frame(f, ["_far", "_empty", ("option_id", "option_id")]).drop(columns=["_far", "_empty"])


def funnel(flags: pd.DataFrame) -> list[tuple[str, int]]:
    """The candidates left when the criteria are applied one after the other in column order."""
    left = pd.Series(True, index=flags.index)
    count = [("pool", int(len(flags)))]
    for c in flags.columns:
        left &= flags[c]
        count.append((c, int(left.sum())))
    return count


def ladder(f: pd.DataFrame, flags: pd.DataFrame, relax: tuple[str, ...], rank) -> tuple[pd.DataFrame, list[str]]:
    """The criteria ladder: the candidates (ranked) of the first relaxation set that gives
    one, and the relaxed criteria.

    Sets: empty (strict), then in `relax` order single, pairs, triples… Every criterion
    that never relaxes is required in every set. `relaxed` are the criteria the chosen
    (first ranked) candidate misses. If no set gives a candidate, LookupError (the
    funnel in the message)."""
    relax = tuple(relax)
    fixed = [c for c in flags.columns if c not in relax]
    for size in range(len(relax) + 1):
        for subset in combinations(relax, size):
            need = fixed + [c for c in relax if c not in subset]
            mask = flags[need].all(axis=1)
            if mask.any():
                cands = rank(f[mask])
                first = cands.index[0]
                return cands, [c for c in flags.columns if not flags.loc[first, c]]
    raise LookupError("no story found; funnel: " + ", ".join(f"{a} {n}" for a, n in funnel(flags)))


def nearest(f: pd.DataFrame, flags: pd.DataFrame, rank, n: int = 8) -> pd.DataFrame:
    """The nearest `n` candidates, starting with the fewest missed criteria (`--candidates`)."""
    d = rank(f).assign(missed=lambda x: (~flags.loc[x.index]).sum(axis=1),
                       relaxed=lambda x: [", ".join(c for c in flags.columns if not flags.loc[i, c])
                                          for i in x.index])
    return d.sort_values("missed", kind="stable").head(n)


def parse_choice(text: str) -> tuple[str, str]:
    """`HIT_OPTION:LATE_OPTION` → (hit, late)."""
    parts = text.split(":")
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"--story must be HIT_OPTION:LATE_OPTION, given: {text!r}")
    return parts[0], parts[1]


def _row(f: pd.DataFrame, option_id: str, which: str) -> pd.Series:
    s = f[f["option_id"] == option_id]
    if s.empty:
        raise LookupError(f"the {which} option is not in the pool: {option_id} (pool: {SEASON} {LINE})")
    return s.iloc[0]


def choose_from_features(f: pd.DataFrame, choice: tuple[str, str] | None = None) -> dict:
    """The pure choice: the two scenes from the feature table.

    With `choice` (hit, late) that pair; `relaxed` is EVERY criterion the candidate
    misses. Otherwise the first of the ladder. Returns: {"hit": row, "late": row,
    "relaxed": {"hit": [...], "late": [...]}, "ladder": {...the first ranked}}."""
    hf, lf = hit_flags(f), late_flags(f)
    result = {"ladder": {"hit": None, "late": None}}
    try:
        hcands, hrel = ladder(f, hf, HIT_RELAX, hit_order)
        result["ladder"]["hit"] = hcands.iloc[0]["option_id"]
    except LookupError:
        if choice is None:
            raise
    try:
        lcands, lrel = ladder(f, lf, LATE_RELAX, late_order)
        result["ladder"]["late"] = lcands.iloc[0]["option_id"]
    except LookupError:
        if choice is None:
            raise
    if choice is None:
        hit, late = hcands.iloc[0], lcands.iloc[0]
        hr, lr = hrel, lrel
    else:
        hit, late = _row(f, choice[0], "hit"), _row(f, choice[1], "late")
        hr = [c for c in hf.columns if not hf.loc[hit.name, c]]
        lr = [c for c in lf.columns if not lf.loc[late.name, c]]
    result.update(hit=hit, late=late, relaxed={"hit": hr, "late": lr})
    if hit["option_id"] == late["option_id"]:
        raise ValueError(f"the hit and the late scene cannot be the same option: {hit['option_id']}")
    return result


# ------------------------------------------------------------- stores and choose


def hit_stores(t: dict, cw: pd.DataFrame, option_id: str, h: int = STORY_WEEK,
               n_sales: int = 4) -> list[str]:
    """The stores named in the hit scene: the `n_sales` best-selling stores by Monday h +
    among the top 15 sellers the one with the most out-of-stock days (if not on the list
    already). In sales order."""
    table = story.store_table(t, cw, option_id, h)
    chosen = list(table["store_id"].head(n_sales))
    top = table.head(15)
    if not top.empty:
        chosen.append(top.sort_values(["out_of_stock_days_mean", "sales"], ascending=[False, False])
                      .iloc[0]["store_id"])
    ordered = dict.fromkeys(table["store_id"])
    return [m for m in ordered if m in set(chosen)]


def late_stores(t: dict, cw: pd.DataFrame, f_row: pd.Series, n: int = 4) -> list[str]:
    """The stores named in the late scene: the `n` stores that were empty in the week
    the RPT arrived and had sold the most since launch (in sales order): "the goods
    arrived, the store where the product sold best is empty"."""
    g = arrival_state(t, cw, pd.DataFrame({"option_id": [f_row["option_id"]], "arrival": [f_row["arrival"]]}))
    g = ordering.sort_frame(g[g["empty"]], ["sales_total", ("store_id", "store_id")], ascending=[False, True])
    return list(g["store_id"].head(n))


def choose(t: dict, opt: pd.DataFrame, cw: pd.DataFrame, force: tuple[str, str] | None = None,
           season: str = SEASON, f: pd.DataFrame | None = None) -> Story:
    """Chooses the scenes. Without `force` (hit, late), `EXECUTOR_CHOICE`.

    Without f it is built from `features`. If the choice is not the ladder's first or
    misses criteria, `relaxed` says so."""
    if f is None:
        f = features(t, opt, cw, season)
    s = choose_from_features(f, force or EXECUTOR_CHOICE)
    hit, late = s["hit"], s["late"]
    return Story(
        hit_option=hit["option_id"], hit_supplier=hit["supplier"],
        late_option=late["option_id"], late_supplier=late["supplier"],
        stores={"hit": hit_stores(t, cw, hit["option_id"]),
                "late": late_stores(t, cw, late)},
        relaxed=s["relaxed"])


# ------------------------------------------------------------- summary (the numbers the articles quote)


def _whole(x) -> int:
    return int(round(float(x)))


def summary(t: dict, opt: pd.DataFrame, cw: pd.DataFrame, f: pd.DataFrame, st: Story,
            plan: pd.Series | None = None, story_week: int = STORY_WEEK) -> dict:
    """Every number of the two scenes the articles may quote (plain Python types).

    plan: option_id → season_plan (optional; not published, comes from the engine)."""
    ids = [st.hit_option, st.late_option]
    panel = source.option_panel(t, opt[opt["option_id"].isin(ids)], cw[cw["option_id"].isin(ids)],
                                (opt.loc[opt["option_id"] == ids[0], "season_code"].iloc[0],))
    product = t["product"][["product_id", "option_id"]]
    stk = t["stock"].merge(product[product["option_id"].isin(ids)], on="product_id")
    last_mon = stk["date"].max()
    shelf_last = stk[stk["date"] == last_mon].groupby("option_id")["units"].sum()

    def common(oid: str) -> dict:
        r = f[f["option_id"] == oid].iloc[0]
        p = panel[panel["option_id"] == oid].set_index("h")
        weekly = [int(p.loc[w, "sales"]) for w in range(story_week) if w in p.index]
        d = {
            "option_id": oid, "model_name": r["model_name"], "colour": r["colour"], "subcategory": r["subcategory"],
            "season_code": r["season_code"], "wave": int(r["wave"]),
            "launch": r["launch_date"].date().isoformat(), "markdown": r["markdown_start"].date().isoformat(),
            "supplier": r["supplier"], "country": r["country"], "origin": r["origin"],
            "repeat_order_weeks": int(r["repeat_order_weeks"]), "moq": int(r["moq_per_option"]),
            "initial_buy": int(r["initial_buy"]),
            "plan": (_whole(plan[oid]) if plan is not None and oid in plan.index else None),
            "story_week": story_week,
            "weekly_sales": weekly,
            "online_sales": int(p.loc[[w for w in range(story_week) if w in p.index], "online_sales"].sum()),
            "sold": _whole(r["sold_h"]), "sold_to_initial": float(r["sales_to_initial"]),
            "shipped": _whole(r["shipped_h"]), "str": float(r["str_h"]),
            "dc_stock": _whole(r["dc_h"]), "store_stock": _whole(r["store_h"]),
            "in_stock_stores": _whole(p.loc[story_week, "in_stock_stores"]) if story_week in p.index else None,
            "carrying_stores": int(r["carrying_stores"]),
            "out_of_stock_stores": int(r["out_of_stock_stores"]), "out_of_stock_max": float(r["out_of_stock_max"]),
            "banu_threshold": quantity.RPT_STR_THRESHOLD, "banu_trigger": bool(r["banu_h"]),
            "rpt": None if pd.isna(r["rpt"]) else {
                "units": int(r["rpt"]), "rejected": int(r["rpt_rejected"]), "entered": int(r["rpt_in"]),
                "order": r["rpt_order"].date().isoformat(), "order_h": float(r["rpt_h"]),
                "planned_delivery": r["rpt_planned"].date().isoformat(),
                "delivery": r["rpt_delivery"].date().isoformat(), "delivery_h": float(r["rpt_arrival_h"]),
                "delay_days": int((r["rpt_delivery"] - r["rpt_planned"]).days),
                "days_before_markdown": int(r["rpt_arrival_days"]),
                "dc_at_exit": int(r["dc_at_exit"]), "rpt_dc_at_exit": int(r["rpt_dc_at_exit"]),
                "in_dc_share": float(r["in_dc_share"]), "to_exit": int(r["rpt_to_exit"]),
                "to_stores_low": int(r["rpt_to_stores_low"]), "to_stores_high": int(r["rpt_to_stores_high"]),
                "to_outlet": int(r["rpt_to_outlet"]), "dc_left": int(r["rpt_dc_left"]),
                "arrival_carrying": int(r["arrival_carrying"]), "arrival_empty": int(r["arrival_empty"]),
                "arrival_no_sales": int(r["arrival_no_sales"]), "empty_share": float(r["empty_share"]),
                "dc_last": int(r["dc_last"]), "shelf_last": int(shelf_last.get(oid, 0)),
                "left_at_end": int(r["dc_last"]) + int(shelf_last.get(oid, 0)),
            },
        }
        if d["rpt"]:
            d["rpt"]["wasted"] = min(d["rpt"]["entered"], d["rpt"]["left_at_end"])
        return d

    def table(oid: str, ids_: list[str]) -> list[dict]:
        m = story.store_table(t, cw, oid, story_week).set_index("store_id").loc[ids_]
        return [{"store_id": i, "name": r["name"], "city": r.get("city"), "type": r["type"],
                 "sales": int(r["sales"]), "in_stock_days_mean": float(r["in_stock_days_mean"]),
                 "out_of_stock_days_mean": float(r["out_of_stock_days_mean"]), "open_days": float(r["open_days"]),
                 "stock": int(r["stock"]), "in_stock_sizes": int(r["in_stock_sizes"]), "sizes": int(r["sizes"])}
                for i, r in m.iterrows()]

    def late_table(oid: str, ids_: list[str]) -> list[dict]:
        r = f[f["option_id"] == oid].iloc[0]
        g = arrival_state(t, cw, pd.DataFrame({"option_id": [oid], "arrival": [r["arrival"]]}))
        g = g.set_index("store_id").loc[ids_].join(t["store"].set_index("store_id")[["name", "city", "type"]])
        return [{"store_id": i, "name": x["name"], "city": x["city"], "type": x["type"], "stock": int(x["stock"]),
                 "sales_28": int(x["sales_28"]), "sales_total": int(x["sales_total"])}
                for i, x in g.iterrows()]

    hit, late = common(st.hit_option), common(st.late_option)
    hit["stores"] = table(st.hit_option, st.stores["hit"])
    late["stores"] = late_table(st.late_option, st.stores["late"])
    return {"hit": hit, "late": late, "relaxed": st.relaxed}


# ------------------------------------------------------------- CLI


NO_PLAN = ("no plan: the plan is not published, it comes from the engine (engine.policy_view); this "
           "command does not read it by itself. For the plan give a --plan CSV (option_id,season_plan); "
           "the articles' plan numbers come from report.py.")


def read_plan(path: Path | None) -> pd.Series | None:
    """The `--plan` CSV (option_id, season_plan) → option_id → season_plan. Without a path
    an explicit warning (stderr) and None: the plan is not published, the CSV is not read
    quietly (it may be stale or incomplete; Ruling R8). A path that does not exist
    raises FileNotFoundError."""
    if path is None:
        print(NO_PLAN, file=sys.stderr)
        return None
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no plan file: {path}")
    return pd.read_csv(path).set_index("option_id")["season_plan"]


def _print(o: dict) -> None:
    for which, title in (("hit", "HIT"), ("late", "LATE")):
        s = o[which]
        print(f"\n=== {title}: {s['option_id']}  {s['model_name']} {s['colour']} ({s['subcategory']}, "
              f"{s['season_code']}, wave {s['wave']})")
        print(f"relaxed: {o['relaxed'][which] or 'none (every criterion held)'}")
        print(f"launch {s['launch']}  markdown {s['markdown']}  supplier {s['supplier']} ({s['country']}, "
              f"{s['origin']})  RPT lead time {s['repeat_order_weeks']} weeks  MOQ {s['moq']}")
        plan = f"plan {s['plan']}" if s["plan"] is not None else "plan -(from the engine; not given)"
        print(f"initial buy {s['initial_buy']}  {plan}")
        print(f"sales to Monday {s['story_week']} {s['sold']} ({s['sold_to_initial']:.3f} of the initial buy; "
              f"weekly {s['weekly_sales']}; online {s['online_sales']})  shipped {s['shipped']}  STR {s['str']:.3f}  "
              f"Banu's rule (threshold {s['banu_threshold']}): {'FIRES' if s['banu_trigger'] else 'does not fire'}")
        print(f"that morning: DC {s['dc_stock']}  store stock {s['store_stock']}  in-stock stores "
              f"{s['in_stock_stores']}/{s['carrying_stores']}  stores with out-of-stock days "
              f"(>= {OUT_OF_STOCK_DAY_THRESHOLD} days) {s['out_of_stock_stores']}  "
              f"most out-of-stock days {s['out_of_stock_max']:.1f}")
        r = s["rpt"]
        if r:
            print(f"Banu's RPT: {r['units']} units (rejected {r['rejected']}, entered {r['entered']}), ordered "
                  f"{r['order']} (h {r['order_h']:.0f}), planned delivery {r['planned_delivery']}, delivered "
                  f"{r['delivery']} (h {r['delivery_h']:.2f}; delay {r['delay_days']} days), "
                  f"{r['days_before_markdown']} days before markdown")
            print(f"  arrival week: {r['arrival_carrying']} carrying stores, {r['arrival_empty']} empty "
                  f"({100 * r['empty_share']:.1f}%), empty and no sales in the last {NO_SALES_DAYS} days "
                  f"{r['arrival_no_sales']}")
            print(f"  fate (FIFO): in the DC at exit {r['rpt_dc_at_exit']} (DC {r['dc_at_exit']}; "
                  f"{100 * r['in_dc_share']:.1f}% of the units entered), left before exit {r['to_exit']} "
                  f"(to stores {r['to_stores_low']}-{r['to_stores_high']}), "
                  f"to the outlet {r['to_outlet']}, left in the DC at the end of the window {r['dc_left']}")
            print(f"  end of the window: DC {r['dc_last']} + shelf {r['shelf_last']} = {r['left_at_end']} units "
                  f"left; unsold RPT (min(entered, left)) {r['wasted']}")
        print("stores:")
        for m in s["stores"]:
            if "sales_28" in m:
                print(f"  {m['store_id']} {m['name']} ({m['city']}, {m['type']}): arrival-week stock {m['stock']}, "
                      f"sales of the last {NO_SALES_DAYS} days {m['sales_28']}, since launch {m['sales_total']}")
            else:
                print(f"  {m['store_id']} {m['name']} ({m['city']}, {m['type']}): sales {m['sales']}, "
                      f"in-stock days {m['in_stock_days_mean']:.1f}/{m['open_days']:.0f} "
                      f"(out of stock {m['out_of_stock_days_mean']:.1f}), stock {m['stock']}, "
                      f"in-stock sizes {m['in_stock_sizes']}/{m['sizes']}")


def main(argv: list[str] | None = None) -> dict:
    a = argparse.ArgumentParser(prog="python -m repeat_order.story_select", description=__doc__.split("\n")[0])
    a.add_argument("--story", metavar="HIT_OPTION:LATE_OPTION", default=None,
                   help=f"overrides the choice (default EXECUTOR_CHOICE {EXECUTOR_CHOICE})")
    a.add_argument("--candidates", action="store_true", help="list the scenes nearest to the criteria ladder")
    a.add_argument("--db", type=Path, default=None, help="the v4 DuckDB file (default: the shared path)")
    a.add_argument("--plan", type=Path, default=None,
                   help="an option_id,season_plan CSV (an explicit path; without it no plan is printed. The plan "
                        "is not published, it comes from the engine: report.py reads it from engine.policy_view)")
    a.add_argument("--loss", type=Path, default=None,
                   help="an option_id,banu_d_profit CSV (the option profit difference of Banu's RPT against no RPT; R9)")
    args = a.parse_args(argv)
    force = parse_choice(args.story) if args.story else None

    t = source.load(args.db, seasons=(SEASON,))
    opt = source.options(t)
    cw = source.cell_week(t, opt, (SEASON,))
    f = features(t, opt, cw)
    plan = read_plan(args.plan)
    if args.loss is not None:
        z = pd.read_csv(args.loss).set_index("option_id")["banu_d_profit"]
        f = add_banu_loss(f, z)
    else:
        print("no loss data: the late 'loss' criterion (R9) counts as not holding; report.py computes it "
              "from the game runs, or give a --loss CSV (option_id,banu_d_profit)", file=sys.stderr)
    hf, lf = hit_flags(f), late_flags(f)
    print(f"ladder funnel (hit): {funnel(hf)}")
    print(f"ladder funnel (late): {funnel(lf)}")
    if args.candidates:
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            cols = ["option_id", "model_name", "colour", "wave", "supplier", "missed", "relaxed"]
            print("\nHIT nearest candidates:")
            print(nearest(f, hf, hit_order)[cols + ["str_h", "sales_to_initial", "out_of_stock_stores", "initial_buy"]]
                  .to_string(index=False))
            print("\nLATE nearest candidates:")
            print(nearest(f, lf, late_order)[cols + ["rpt", "rpt_h", "rpt_arrival_days", "empty_share", "in_dc_share"]]
                  .to_string(index=False))
    st = choose(t, opt, cw, force=force, f=f)
    s = choose_from_features(f, (st.hit_option, st.late_option))
    print(f"\nthe ladder's first: hit {s['ladder']['hit']}, late {s['ladder']['late']}"
          f"  (choice {st.hit_option}, {st.late_option})")
    o = summary(t, opt, cw, f, st, plan=plan)
    _print(o)
    return o


if __name__ == "__main__":
    main()
