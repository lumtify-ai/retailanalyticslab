"""Data analysis without runs: the measurements from the published v4 for the Business intelligence articles
("What are broken sizes", "What is slow-moving stock") and the report's DATA, BROKEN SIZES, SLOW STOCK and
ELIGIBILITY sections (`output/analysis.json`; spec §4, the `analiz.py` list).

    cd cases/broken-sizes
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python analysis.py     # the published v4 (LUMODA_V4_DB) -> output/analysis.json

On the measurement side (outside the package, at the case root; like `report.py`). The source is path 0's
published v4 DuckDB (`source.connect()`, read-only; the data the analyst sees, with the dirty records of
publishing); no run is read, no simulation started, no hidden truth read. No number is put in by hand. The
definitions belong to the broken_sizes package and are not repeated here: broken sizes
`measures.pair_table` / `measures.summary` (K1), the slow-stock class `measures.slow_class` (K2),
eligibility `eligibility.candidates` (K4, K18), the decision input `source.decision_input`.

**Seasons** (`SEASONS`): the test seasons AW24, SS25 and the previous seasons of the same type AW23, SS24
(`PREVIOUS`). The scope in every season: Collection SKUs (without the One Size size set) × physical stores
(Mall, High Street): `source`'s filter.

**Weeks** (`season_block`): the Monday stock snapshots from the season's first launch to the exit `[launch,
exit)`; `week` relative to the markdown week (0 the markdown day's week, −3 three weeks before),
`week_from_launch` relative to the first launch week. Every week: `measures.summary` of the whole scope
(broken sizes and broken pairs, net and gross rate, broken pairs by the narrow definition) and by store type
(`type`). A pair with zero stock enters no denominator (`measures` note).

**Slow-moving stock** (K2, `constants.SLOW_*`): for every Monday `t` the window `[t − 28, t)` positive sales
(return rows do not count; duplicate copies are dropped: `select distinct`, Ruling R1). Time on the shelf =
`t` − the first Monday snapshot with positive stock of the pair (or the cell) (the observed counterpart of the
shelf opening in the published data; the "at least 28 days on the shelf" condition of Lumoda's manual-transfer
rule); under 28 days `new` (neither slow nor non-selling). At option × store level for x ∈ `SLOW_SENSITIVITY`
slow (1 ≤ sales ≤ x) and non-selling (sales 0; independent of x): the pair count, the store stock (`units`)
and the cost value (`cost_value` = Σ units × cost price). A pair's sales are the window total (store, option),
across all sizes (the same as the funnel's last-28-day sales; Ruling R39): a size that sold out in the window
stays in the pair's sales. A pair with zero stock does not appear; units and value from the stocked cells. At
SKU level x = `SLOW_THRESHOLD_SKU`: the cells with positive stock, each with its own sales. The intersection
with broken sizes (`broken_slow`): how the broken and the full (not broken) pairs fall into the
x = `SLOW_THRESHOLD_OPTION` classes (pairs and units). `broken_slow_remaining` counts the same split with the
sales of the stocked sizes only ("the remaining sizes' sales"): because it drops the broken pair's sold-out
size it cannot compare broken with full; it is printed as the size of the measurement trap.

**Reference Monday** (`reference`): the first Monday from markdown − 28 on (inclusive); in the test seasons it
is the decision day (`constants.DECISION`, checked), in the previous seasons the Monday in the same position.
In that snapshot broken sizes by size order (`size_orders`: per size order the number of pairs with zero
stock and its share of the stocked pairs, the missing units; their totals are forced equal to
`measures.summary`) and by store type.

**Eligibility funnel** (`funnel`, test seasons only, the decision moment `source.decision_input`): stocked
pair → broken → none of the missing sizes has DC stock → no open order either (K18) → store eligible (K4).
The first three steps come from a reading of `eligibility.candidates` that does not filter stores (every
store counted eligible: because the reason label's priority puts the store first), the last step from the
real input. Pair and option counts; also the re-measurement of the discovery facts (`discovery`: options,
stocked stores, SKUs and SKUs with DC stock, options with no DC stock at all, median stocked and broken pairs
per option, pairs selling 6+ in the last 28 days).

`code`: the digest of the code that fixes the analysis (this file, the broken_sizes `source`, `measures`,
`eligibility`, `constants`, `ordering`); `data`: the fingerprint of the v4 file. The report rejects an
analysis whose two do not match.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from initial_allocation import engine

from broken_sizes import constants, eligibility, measures, ordering, source

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
TARGET = OUTPUT / "analysis.json"
VERSION = 1
SEASONS = ("AW23", "SS24", "AW24", "SS25")
PREVIOUS = {"AW24": "AW23", "SS25": "SS24"}
REFERENCE_DAYS = 28                   # the reference Monday: the first Monday from markdown − 28 on
SALES_THRESHOLD = 6                   # discovery: pairs selling 6+ units in the last 28 days
CODE_MODULES = ("source", "measures", "eligibility", "constants", "ordering")
SUMMARY_FIELDS = ("stocked_pairs", "broken_pairs", "narrow_broken_pairs", "broken_sizes", "sizes",
                  "missing_units", "ratio_units", "net_rate", "gross_rate", "broken_pair_rate")
SLOW_CLASSES = ("non_selling", "slow", "selling", "new")
_PAIR = [("store_id", "store_id"), ("option_id", "option_id")]


def code_digest() -> str:
    """The digest of the code that fixes the analysis (file name + content, line ends LF)."""
    package = ROOT / "broken_sizes"
    h = hashlib.sha256()
    for p in (Path(__file__).resolve(), *(package / f"{m}.py" for m in CODE_MODULES)):
        h.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------


def _monday(d: date) -> date:
    """d or the last Monday before it."""
    return d - timedelta(days=d.weekday())


def _monday_on_or_after(d: date) -> date:
    return d + timedelta(days=(7 - d.weekday()) % 7)


def season_days(con, season: str) -> dict:
    """The season's first launch, markdown and exit days (`season` table; `source.season_dates`), the
    reference Monday."""
    markdown, exit_ = source.season_dates(con, season)
    launch = pd.Timestamp(con.execute("select min(launch_date) from season where season_code = ?",
                                      [season]).fetchall()[0][0]).date()
    reference = _monday_on_or_after(markdown - timedelta(days=REFERENCE_DAYS))
    if season in constants.DECISION and reference != constants.DECISION[season]:
        raise ValueError(f"{season}: reference Monday {reference}, decision day {constants.DECISION[season]}")
    return {"launch": launch, "markdown": markdown, "exit": exit_, "reference": reference}


def mondays(days: dict) -> list[date]:
    """The Mondays of [first launch, exit)."""
    d = _monday_on_or_after(days["launch"])
    out = []
    while d < days["exit"]:
        out.append(d)
        d += timedelta(days=7)
    return out


def week_number(d: date, days: dict) -> int:
    """The week relative to the markdown week (0 the markdown day's week)."""
    return (_monday(d) - _monday(days["markdown"])).days // 7


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def _prefix(season: str) -> tuple[str, list]:
    marks = ", ".join("?" for _ in constants.PHYSICAL_TYPES)
    sql = f"""with
        sku as (select product_id, option_id, size_order, cost_price from product
                where season_code = ? and line = ? and size_set <> ?),
        st as (select store_id, type from store where type in ({marks}))"""
    return sql, [season, constants.LINE, constants.STANDARD_SIZE_SET, *constants.PHYSICAL_TYPES]


def snapshots(con, season: str, days: list[date]) -> pd.DataFrame:
    """Monday stock snapshots: [date, store_id, type, product_id, option_id, size_order, cost, stock]."""
    pre, par = _prefix(season)
    marks = ", ".join("?" for _ in days)
    df = con.execute(f"""{pre}
        select cast(t.date as date) as date, t.store_id::varchar as store_id, m.type::varchar as type,
               t.product_id::varchar as product_id, s.option_id::varchar as option_id, s.size_order,
               s.cost_price as cost, sum(t.units)::bigint as stock
        from stock t join sku s using (product_id) join st m using (store_id)
        where cast(t.date as date) in ({marks})
        group by all""", [*par, *days]).fetchdf()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df.astype({"size_order": np.int64, "stock": np.int64})


def weekly_sales(con, season: str, start: date, end: date) -> pd.DataFrame:
    """Cell × Monday week positive sales [start, end): [week, store_id, product_id, option_id, units]
    (duplicate copies dropped)."""
    pre, par = _prefix(season)
    df = con.execute(f"""{pre}
        select cast(date_trunc('week', t.date) as date) as week, t.store_id::varchar as store_id,
               t.product_id::varchar as product_id, s.option_id::varchar as option_id, sum(t.units)::bigint as units
        from (select distinct * from sales where date >= ? and date < ? and units > 0) t
        join sku s using (product_id) join st m using (store_id)
        group by all""", [*par, start, end]).fetchdf()
    df["week"] = pd.to_datetime(df["week"]).dt.date
    return df


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _type_summaries(pair: pd.DataFrame, types: pd.DataFrame) -> dict:
    t = pair.merge(types, on="store_id")
    return {x: measures.summary(t[t["type"] == x]) for x in constants.PHYSICAL_TYPES}


def _cells(snap: pd.DataFrame) -> pd.DataFrame:
    return snap[["store_id", "option_id", "size_order", "stock"]]


def size_orders(snap: pd.DataFrame, summ: dict) -> list[dict]:
    """In the stocked pairs per size order: pairs with zero stock (broken), their share of the stocked pairs,
    missing units. The definition is `measures.pair_table`'s; here it is split by size order and forced equal
    to the same snapshot's `measures.summary` (`summ`): pair count = stocked pairs, Σ broken pairs per order =
    broken sizes, Σ missing units per order = missing units (otherwise `ValueError`)."""
    st = (snap.pivot_table(index=["store_id", "option_id"], columns="size_order", values="stock", aggfunc="sum",
                           fill_value=0).reindex(columns=[1, 2, 3, 4, 5], fill_value=0))
    st = st[st.sum(axis=1) > 0]
    n = len(st)
    out = []
    for i, a in enumerate(constants.SIZE_RATIO, start=1):
        k = int((st[i] == 0).sum())
        out.append({"size_order": i, "ratio": int(a), "broken_pairs": k, "share": k / n if n else 0.0,
                    "missing_units": int(np.maximum(0, a - st[i].to_numpy()).sum())})
    if (n, sum(x["broken_pairs"] for x in out), sum(x["missing_units"] for x in out)) != (
            summ["stocked_pairs"], summ["broken_sizes"], summ["missing_units"]):
        raise ValueError("the size-order table does not match measures.summary (stocked pairs, broken sizes, "
                         "missing units)")
    return out


def _slow_row(classes: dict, units: np.ndarray, cost: np.ndarray) -> dict:
    """Class arrays ({name: class}) → counts."""
    out = {}
    for name, s in classes.items():
        out[name] = {c: {"n": int((s == c).sum()), "units": int(units[s == c].sum()),
                         "cost_value": float(cost[s == c].sum())}
                     for c in SLOW_CLASSES}
    return out


def slow_week(snap: pd.DataFrame, sales: pd.DataFrame, first_pair: pd.Series, first_cell: pd.Series, t: date,
              pair: pd.DataFrame) -> dict:
    """The slow and non-selling stock of Monday `t` (module note)."""
    window = sales[(sales["week"] >= t - timedelta(days=constants.SLOW_WINDOW_DAYS)) & (sales["week"] < t)]
    cell_sales = window.groupby(["store_id", "product_id"])["units"].sum()
    pair_sales = window.groupby(["store_id", "option_id"])["units"].sum()
    f = snap[snap["stock"] > 0].copy()
    f["sales"] = cell_sales.reindex(pd.MultiIndex.from_frame(f[["store_id", "product_id"]])).fillna(0).to_numpy()
    f["value"] = f["stock"] * f["cost"]
    # option × store: units and value from the stocked cells, sales across all sizes (R39); the pairs in the
    # Turkish groupby's (store, option) order
    c = f.groupby(["store_id", "option_id"], as_index=False, sort=False).agg(
        stock=("stock", "sum"), value=("value", "sum"), remaining_sales=("sales", "sum"))
    c = ordering.sort_frame(c, _PAIR).reset_index(drop=True)
    pair_ix = pd.MultiIndex.from_frame(c[["store_id", "option_id"]])
    c["sales"] = pair_sales.reindex(pair_ix).fillna(0).to_numpy()
    first = first_pair.reindex(pair_ix).to_numpy()
    shelf = np.array([(t - d).days for d in first], dtype=np.int64)
    classes = {f"x{x}": measures.slow_class(c["sales"].to_numpy(), shelf, threshold=x)
               for x in constants.SLOW_SENSITIVITY}
    pair_ = _slow_row(classes, c["stock"].to_numpy(), c["value"].to_numpy())
    # SKU
    first_c = first_cell.reindex(pd.MultiIndex.from_frame(f[["store_id", "product_id"]])).to_numpy()
    shelf_c = np.array([(t - d).days for d in first_c], dtype=np.int64)
    sku = _slow_row({"x": measures.slow_class(f["sales"].to_numpy(), shelf_c, threshold=constants.SLOW_THRESHOLD_SKU)},
                    f["stock"].to_numpy(), f["value"].to_numpy())["x"]
    # the intersection with broken sizes (x = SLOW_THRESHOLD_OPTION)
    k = c.merge(pair[["store_id", "option_id", "broken"]], on=["store_id", "option_id"], how="left")
    if k["broken"].isna().any():
        raise ValueError("a slow pair is missing from the broken-size table")
    s = classes[f"x{constants.SLOW_THRESHOLD_OPTION}"]
    s_rem = measures.slow_class(c["remaining_sales"].to_numpy(), shelf, threshold=constants.SLOW_THRESHOLD_OPTION)
    brk = k["broken"].to_numpy(dtype=bool)
    cross, cross_rem = {}, {}
    for name, m in (("broken", brk), ("full", ~brk)):
        cross[name] = _slow_row({"x": s[m]}, c["stock"].to_numpy()[m], c["value"].to_numpy()[m])["x"]
        cross_rem[name] = _slow_row({"x": s_rem[m]}, c["stock"].to_numpy()[m], c["value"].to_numpy()[m])["x"]
    return {"pair": pair_, "sku": sku, "broken_slow": cross, "broken_slow_remaining": cross_rem}


def season_block(con, season: str) -> dict:
    """The season's weekly broken-size and slow-stock series, the reference Monday's snapshots (module note)."""
    days = season_days(con, season)
    pts = mondays(days)
    snap = snapshots(con, season, pts)
    sales = weekly_sales(con, season, pts[0] - timedelta(days=constants.SLOW_WINDOW_DAYS), days["exit"])
    positive = snap[snap["stock"] > 0]
    first_cell = positive.groupby(["store_id", "product_id"])["date"].min()
    first_pair = positive.groupby(["store_id", "option_id"])["date"].min()
    types = snap[["store_id", "type"]].drop_duplicates()
    weekly, reference = [], None
    for t in pts:
        f = snap[snap["date"] == t]
        pair = measures.pair_table(_cells(f))
        row = {"date": t.isoformat(), "week": week_number(t, days),
               "week_from_launch": (t - _monday(days["launch"])).days // 7, "all": measures.summary(pair),
               "type": _type_summaries(pair, types), "slow": slow_week(f, sales, first_pair, first_cell, t, pair)}
        weekly.append(row)
        if t == days["reference"]:
            reference = {"date": t.isoformat(), "week": row["week"], "all": row["all"],
                         "type": row["type"], "size_orders": size_orders(f, row["all"])}
    if reference is None:
        raise ValueError(f"{season}: the reference Monday {days['reference']} is not among the season's weeks")
    return {"days": {a: d.isoformat() for a, d in days.items()},
            "days_to_markdown": (days["markdown"] - days["reference"]).days, "weekly": weekly,
            "reference": reference}


def _median(s: pd.Series) -> float | None:
    return float(s.median()) if len(s) else None


FUNNEL_STEPS = ("stocked", "broken", "not_in_dc", "no_open_order", "store_eligible")


def funnel(con, season: str) -> dict:
    """The eligibility funnel of the decision moment and the re-measurement of the discovery facts (module
    note)."""
    g = source.decision_input(con, season)
    pair = measures.pair_table(g.cells)
    summ = measures.summary(pair)
    real = eligibility.candidates(g)
    free = eligibility.candidates(dataclasses.replace(g, stores=g.stores.assign(eligible=True)))
    if len(real) != summ["broken_pairs"] or len(free) != summ["broken_pairs"]:
        raise ValueError(f"{season}: the candidate table does not match the broken-pair count")
    not_in_dc = free[free["reason"] != "in_dc"]
    no_order = free[free["eligible"]]
    store = real[real["eligible"]]
    if not set(zip(store.store_id, store.option_id)) <= set(zip(no_order.store_id, no_order.option_id)):
        raise ValueError(f"{season}: a store-eligible candidate is not among the candidates with no open order")
    broken = pair[pair["broken"]]
    steps = list(zip(FUNNEL_STEPS, (pair, broken, not_in_dc, no_order, store)))
    sku = g.cells.drop_duplicates("product_id")
    dc_opt = sku.groupby("option_id")["dc_stock"].sum()
    last28 = g.sales[(g.sales["date"] >= pd.Timestamp(g.decision - timedelta(days=constants.SLOW_WINDOW_DAYS)))
                     & (g.sales["units"] > 0)]
    last28 = last28.merge(g.cells[["store_id", "product_id", "option_id"]], on=["store_id", "product_id"])
    pair_sales = last28.groupby(["store_id", "option_id"])["units"].sum()
    ps = pair_sales.reindex(pd.MultiIndex.from_frame(pair[["store_id", "option_id"]])).fillna(0)
    stocked_opt = pair.groupby("option_id").size()
    broken_opt = broken.groupby("option_id").size().reindex(stocked_opt.index, fill_value=0)
    return {
        "decision": g.decision.isoformat(), "days_to_markdown": (g.markdown - g.decision).days, "summary": summ,
        "steps": [{"name": name, "pairs": int(len(t)), "options": int(t["option_id"].nunique())} for name, t in steps],
        "reason": {n: int((real["reason"] == n).sum()) for n in eligibility.REASONS},
        "discovery": {"options": int(pair["option_id"].nunique()), "stores": int(pair["store_id"].nunique()),
                      "skus": int(len(sku)), "skus_in_dc": int((sku["dc_stock"] > 0).sum()),
                      "options_without_dc": int((dc_opt == 0).sum()), "options_total": int(len(dc_opt)),
                      "stocked_per_option_median": _median(stocked_opt),
                      "broken_per_option_median": _median(broken_opt),
                      "last28_threshold": SALES_THRESHOLD, "last28_above": int((ps.to_numpy() >= SALES_THRESHOLD).sum()),
                      "physical_stores": int(len(g.stores)), "eligible_stores": int(g.stores["eligible"].sum())},
    }


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build(con) -> dict:
    """The content of analysis.json (`con`: the published v4 or a connection with the same schema)."""
    t0 = time.perf_counter()
    first, last = (pd.Timestamp(x).date() for x in con.execute("select min(date), max(date) from sales").fetchall()[0])
    seasons = {z: season_block(con, z) for z in SEASONS}
    funnels = {z: funnel(con, z) for z in constants.TEST_SEASONS}
    print(f"analysis: {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)
    return {"version": VERSION, "scale": "full", "code": code_digest(), "source": "published",
            "data": engine.data_fingerprint(), "data_days": {"first": first.isoformat(), "last": last.isoformat()},
            "seasons": list(SEASONS), "previous": PREVIOUS, "season": seasons, "funnel": funnels}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else float(x)
    return x


def write(result: dict, path: Path = TARGET) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                    newline="\n")
    temp.replace(path)
    return path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="analysis.py", description=__doc__.splitlines()[0])
    p.parse_args(argv)
    con = source.connect()
    try:
        result = build(con)
    finally:
        con.close()
    print(f"written: {write(result)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
