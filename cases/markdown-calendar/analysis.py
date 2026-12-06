"""Data analysis without runs: the published-data measurements of the report's DATA section
(`output/analysis.json`).

    cd cases\\markdown-calendar
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python analysis.py                  # FULL: published DuckDB → output/analysis.json
    set PYTHONIOENCODING=utf-8 && ..\\..\\.venv\\Scripts\\python analysis.py --scale SMALL    # output/small/analysis.json

The measurement side (outside the package, at the case root; like `report.py`). No number is put in by
hand: all are measured from the tables with SQL (spec §0's exploration facts; the report prints them
again). The source at FULL is the published v4 DuckDB (`source.connect()`; the data the analyst sees,
with the few dirty records of publishing), at SMALL the published form of path 0's Lumoda run (a
temporary DuckDB file, `game.GamePath._connection`; the run must be in the cache, the analysis starts no
simulation). The hidden truth is not read.

**Definition (Ruling R21).** The articles' markdown TRY, outlet discount, stock left at the exit, dead
stock and STR quartiles are `metrics`'s definition: every season's `metrics` block is measured on path 0's
Lumoda run with `metrics.option_table` / `summarise` / `quartiles` (the same function, the same run as
PATH 0's Lumoda; the report checks the equality in its conservation). Path 0's Lumoda is the clean form
of the published v4 (the equivalence test). The option table's `md_markdown` / `outlet_discount` columns
are another definition (the exploration definition: the markdown-period window and the store type; not
used in the articles).

**Seasons** (`analysis_seasons`): the seasons of the `season` table whose launch is after the data's first
day and whose exit + 120 is before the data's last day (FULL: SS23, AW23, SS24, AW24, SS25); the test
seasons go into the report in full, the others into the "five seasons" ranges.

**Option table** (`option_table`; the season's Collection options; per wave the launch L, the season's
markdown I and exit C from the `season` table):

    supply_initial, supply_rpt  delivered (`actual_delivery` given) initial / RPT order units (metrics `supply`)
    sales_full                positive sales, day < I − 28 (before Lumoda's markdown window)
    sales_early               positive sales, I − 28 ≤ day < I (Lumoda's early markdown window)
    sales_before              positive sales, day < I (the markdown-start STR's numerator)
    sales_markdown, revenue_markdown  the markdown period I ≤ day < C: positive units; net revenue (Σ revenue,
                              returns included)
    md_markdown, promotion_markdown  the exploration definition: the markdown period, positive, outside the
                              outlet stores, without / with a promotion Σ discount (NOT metrics
                              `markdown_try`: that is launch → exit, rate > 0, mainline + online lane);
                              `md_markdown_net` with the return rows (spec §0's 43.0 M)
    gross_markdown, list_markdown  the markdown period positive rows' Σ revenue and Σ units × list price
                              (the price share)
    left_store, left_dc       the `stock` and `dc_stock` snapshot of the C − 7 Monday (units; × list, × cost)
    outlet_transfer           the units of `shipment` type `outlet_transfer`
    outlet_sales, outlet_revenue  in the outlet stores C ≤ day < C + 84: positive units, net revenue, Σ
                              discount (the exploration definition; `outlet_discount` the positive rows,
                              `outlet_discount_net` returns included)
    dead_stock                `dc_stock`, min(C + 120, the last day) (units, × cost)
    deepest, first_md         the `price` mainline lane, the weeks before C: the deepest rate, the first
                              week with a rate (weekly: the rate of the week's last day; the "before the
                              markdown" counts do not come from this, below)
    rpt_late_units            RPT delivered ≥ I − 28 (units; an option counts if ≥ 1)

**Blocks** (`analysis.json` `seasons[season]`): `funnel` (the totals), `steps` (the distribution of the
deepest rate: rate → options; `early_marked_down` the options with a daily rate > 0 before I,
`marked_down_before_lumoda` before I − 28: from the `first_md_day` of path 0 Lumoda run's `metrics` option
table, because the published `price` is weekly and AW24's Thursday markdown would have written 30% on the
Monday–Wednesday of the I week too; in the tests given `con` these two counts are absent), `str` (the
markdown-start STR = 100 × sales_before ÷ supply: p10 / p50 / p90; the quartiles with `metrics.quartiles`'s
rule: STR, ties by option_id in canonical order, `ceil(4 · rank ÷ n)`; per quartile the options, the STR
range, the leftover, its share, the markdown-period markdown TRY, the dead stock), `weekly` (Monday weeks
from the week of I − 56 to the exit week: positive sales; `week` relative to the markdown week), `metrics`
(above: the metrics, STR p10/p50/p90, the quartiles, the low half's leftover share).

`code`: the digest of the code that fixes the analysis (this file, `markdown_calendar/source.py`,
`constants.py`, `metrics.py`, `ordering.py`); the report rejects an old analysis.
"""

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from retail_lab_data import glossary as _glossary

from markdown_calendar import constants, game, metrics, ordering, simulation

_G = _glossary.load()
ROOT = Path(__file__).resolve().parent
VERSION = 1
OUTLET_DAYS = 84
DEAD_STOCK_DAYS = 120
EXIT_SNAPSHOT_DAYS = 7
LUMODA_BEFORE_DAYS = 28     # Lumoda's rule starts from markdown − 28 (LumodaMarkdown)
WEEKLY_BEFORE_DAYS = 56     # the weekly curve starts 8 weeks before the markdown (the free window)
INITIAL, REPEAT = (_G.value("siparis", "tip", v) for v in ("ilk", "rpt"))
OUTLET_TRANSFER = _G.value("sevkiyat", "tip", "outlet_akisi")
MAINLINE = _G.value("fiyat", "hat", "normal")


class Missing(RuntimeError):
    """The run the analysis relies on is not in the cache: the analysis starts no simulation (stderr, exit 1)."""


def target(scale: str = "full") -> Path:
    return (game.OUTPUT if scale == "full" else game.OUTPUT / "small") / "analysis.json"


def code_digest() -> str:
    """The digest of the code that fixes the analysis (LF)."""
    h = hashlib.sha256()
    for y in (Path(__file__).resolve(),
              *(simulation.PACKAGE_ROOT / f"{m}.py" for m in ("source", "constants", "metrics", "ordering"))):
        h.update(y.name.encode() + b"\0" + y.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def _u(season: str) -> str:
    """The season's Collection SKUs and option days (DATE)."""
    s = season.replace("'", "")
    return f"""
    u as (
      select u.product_id::varchar as product_id, u.option_id::varchar as option_id, u.wave,
             u.list_price as list_price, u.cost_price as cost_price, u.category::varchar as category,
             u.subcategory::varchar as subcategory,
             cast(z.launch_date as date) as L, cast(z.markdown_start as date) as I,
             cast(z.exit_date as date) as C
      from product u join season z on z.season_code::varchar = u.season_code::varchar and z.wave = u.wave
      where u.line::varchar = '{constants.LINE}' and u.season_code::varchar = '{s}'
    )"""


def data_bounds(con) -> tuple[pd.Timestamp, pd.Timestamp]:
    a, b = con.execute("select min(date), max(date) from sales").fetchone()
    return pd.Timestamp(a).normalize(), pd.Timestamp(b).normalize()


def analysis_seasons(con) -> list[str]:
    """The seasons whose launch is inside the data and whose exit + 120 is before the last day (in exit order)."""
    start, last = data_bounds(con)
    z = con.execute("select season_code::varchar as s, min(launch_date) as l, max(exit_date) as c "
                    "from season group by 1").df()
    z = z[(pd.to_datetime(z["l"]) >= start) & (pd.to_datetime(z["c"]) + np.timedelta64(DEAD_STOCK_DAYS, "D") <= last)]
    return list(z.sort_values("c")["s"])


def option_table(con, season: str) -> pd.DataFrame:
    """The components per Collection option of the season (module note); options in canonical id order."""
    _, last = data_bounds(con)
    last_s = last.date().isoformat()
    sql = f"""
    with {_u(season)},
    sal as (
      select u.option_id, s.date::date as t, s.units, s.revenue, s.discount_amount, s.promotion_id,
             m.type::varchar as mtype, u.list_price, u.I, u.C
      from sales s join u on s.product_id::varchar = u.product_id
      join store m on m.store_id::varchar = s.store_id::varchar
    ),
    sa as (
      select option_id,
        sum(case when units > 0 and t < I - interval 28 day then units else 0 end) as sales_full,
        sum(case when units > 0 and t >= I - interval 28 day and t < I then units else 0 end) as sales_early,
        sum(case when units > 0 and t < I then units else 0 end) as sales_before,
        sum(case when units > 0 and t >= I and t < C then units else 0 end) as sales_markdown,
        sum(case when t >= I and t < C then revenue else 0 end) as revenue_markdown,
        sum(case when units > 0 and t >= I and t < C and mtype <> 'Outlet' and promotion_id is null
                 then discount_amount else 0 end) as md_markdown,
        sum(case when t >= I and t < C and mtype <> 'Outlet' and promotion_id is null
                 then discount_amount else 0 end) as md_markdown_net,
        sum(case when units > 0 and t >= I and t < C and mtype <> 'Outlet' and promotion_id is not null
                 then discount_amount else 0 end) as promotion_markdown,
        sum(case when units > 0 and t >= I and t < C then revenue else 0 end) as gross_markdown,
        sum(case when units > 0 and t >= I and t < C then units * list_price else 0 end) as list_markdown,
        sum(case when units > 0 and mtype = 'Outlet' and t >= C and t < C + interval {OUTLET_DAYS} day
                 then units else 0 end) as outlet_sales,
        sum(case when mtype = 'Outlet' and t >= C and t < C + interval {OUTLET_DAYS} day
                 then revenue else 0 end) as outlet_revenue,
        sum(case when units > 0 and mtype = 'Outlet' and t >= C and t < C + interval {OUTLET_DAYS} day
                 then revenue else 0 end) as outlet_gross,
        sum(case when units > 0 and mtype = 'Outlet' and t >= C and t < C + interval {OUTLET_DAYS} day
                 then units * list_price else 0 end) as outlet_list,
        sum(case when units > 0 and mtype = 'Outlet' and t >= C and t < C + interval {OUTLET_DAYS} day
                 then discount_amount else 0 end) as outlet_discount,
        sum(case when mtype = 'Outlet' and t >= C and t < C + interval {OUTLET_DAYS} day
                 then discount_amount else 0 end) as outlet_discount_net
      from sal group by 1
    ),
    su as (
      select u.option_id,
        sum(case when s.type::varchar = '{INITIAL}' then s.units else 0 end) as supply_initial,
        sum(case when s.type::varchar = '{REPEAT}' then s.units else 0 end) as supply_rpt,
        sum(s.units * u.cost_price) as supply_cost,
        sum(case when s.type::varchar = '{REPEAT}' and cast(s.actual_delivery as date) >= u.I - interval 28 day
                 then s.units else 0 end) as rpt_late_units
      from purchase_order s join u on s.product_id::varchar = u.product_id
      where s.type::varchar in ('{INITIAL}', '{REPEAT}') and s.actual_delivery is not null group by 1
    ),
    ls as (
      select u.option_id, sum(k.units) as left_store, sum(k.units * u.list_price) as left_store_list,
             sum(k.units * u.cost_price) as left_store_cost
      from stock k join u on k.product_id::varchar = u.product_id
      where k.date::date = u.C - interval {EXIT_SNAPSHOT_DAYS} day group by 1
    ),
    ld as (
      select u.option_id, sum(k.units) as left_dc, sum(k.units * u.list_price) as left_dc_list,
             sum(k.units * u.cost_price) as left_dc_cost
      from dc_stock k join u on k.product_id::varchar = u.product_id
      where k.date::date = u.C - interval {EXIT_SNAPSHOT_DAYS} day group by 1
    ),
    de as (
      select u.option_id, sum(k.units) as dead_stock, sum(k.units * u.cost_price) as dead_stock_cost
      from dc_stock k join u on k.product_id::varchar = u.product_id
      where k.date::date = least(u.C + interval {DEAD_STOCK_DAYS} day, date '{last_s}') group by 1
    ),
    ot as (
      select u.option_id, sum(v.units) as outlet_transfer
      from shipment v join u on v.product_id::varchar = u.product_id
      where v.type::varchar = '{OUTLET_TRANSFER}' group by 1
    ),
    pr as (
      select f.option_id::varchar as option_id, max(f.markdown_rate) as deepest,
             min(case when f.markdown_rate > 0 then f.week_start::date end) as first_md
      from price f join (select distinct option_id, C from u) o on f.option_id::varchar = o.option_id
      where f.price_lane::varchar = '{MAINLINE}' and f.week_start::date < o.C group by 1
    ),
    op as (select option_id, any_value(wave) as wave, any_value(list_price) as list_price,
                  any_value(category) as category, any_value(subcategory) as subcategory,
                  any_value(L) as L, any_value(I) as I, any_value(C) as C from u group by 1)
    select * from op left join su using (option_id) left join sa using (option_id)
      left join ls using (option_id) left join ld using (option_id) left join de using (option_id)
      left join ot using (option_id) left join pr using (option_id)
    order by {ordering.sql("option_id", "option_id")}
    """
    t = con.execute(sql).df()
    number = [c for c in t.columns if c not in ("option_id", "category", "subcategory", "L", "I", "C",
                                                 "first_md", "deepest")]
    t[number] = t[number].fillna(0).astype(float)
    t["deepest"] = t["deepest"].fillna(0.0).astype(float)
    for c in ("L", "I", "C", "first_md"):
        t[c] = pd.to_datetime(t[c])
    t["supply"] = t["supply_initial"] + t["supply_rpt"]
    return t


def weekly(con, season: str) -> pd.DataFrame:
    """The season's Collection weekly positive sales from the week of I − 56 to the exit week (week relative
    to the markdown week)."""
    sql = f"""
    with {_u(season)}
    select date_trunc('week', s.date::date) as week_start, sum(s.units) as units
    from sales s join u on s.product_id::varchar = u.product_id
    where s.units > 0 and s.date::date >= date_trunc('week', u.I - interval {WEEKLY_BEFORE_DAYS} day)
      and s.date::date < u.C
    group by 1 order by 1
    """
    t = con.execute(sql).df()
    I = con.execute(f"with {_u(season)} select min(I) from u").fetchone()[0]
    i0 = pd.Timestamp(I) - np.timedelta64(pd.Timestamp(I).weekday(), "D")
    t["week_start"] = pd.to_datetime(t["week_start"])
    t["week"] = ((t["week_start"] - i0).dt.days // 7).astype(int)
    return t


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _total(t: pd.DataFrame, c: str) -> float:
    return float(t[c].sum())


def funnel(t: pd.DataFrame) -> dict:
    h = {c: _total(t, c) for c in ("supply_initial", "supply_rpt", "supply", "supply_cost", "sales_full",
                                   "sales_early", "sales_before", "sales_markdown", "revenue_markdown", "md_markdown",
                                   "md_markdown_net", "promotion_markdown", "gross_markdown", "list_markdown",
                                   "left_store", "left_dc", "outlet_transfer", "outlet_sales", "outlet_revenue",
                                   "outlet_gross", "outlet_list", "outlet_discount", "outlet_discount_net",
                                   "dead_stock", "dead_stock_cost", "rpt_late_units")}
    h["left"] = h["left_store"] + h["left_dc"]
    h["left_list"] = _total(t, "left_store_list") + _total(t, "left_dc_list")
    h["left_cost"] = _total(t, "left_store_cost") + _total(t, "left_dc_cost")
    h["markdown_price_share"] = h["gross_markdown"] / h["list_markdown"] if h["list_markdown"] else None
    h["outlet_price_share"] = h["outlet_gross"] / h["outlet_list"] if h["outlet_list"] else None
    h["options"] = len(t)
    h["rpt_late_options"] = int((t["rpt_late_units"] > 0).sum())
    h["rpt_options"] = int((t["supply_rpt"] > 0).sum())
    return h


def step_distribution(t: pd.DataFrame) -> dict:
    deepest = t["deepest"].round(4)
    return {"distribution": {f"{x:.2f}": int(n) for x, n in deepest.value_counts().sort_index().items()}}


def early_steps(t: pd.DataFrame) -> dict:
    """From `metrics.option_table`'s daily first markdown day (`first_md_day`, `markdown_day`): the options
    with a rate > 0 before I and before I − 28 (module note `steps`)."""
    first, I = t["first_md_day"].to_numpy(dtype=float), t["markdown_day"].to_numpy(dtype=float)
    known = np.isfinite(first)
    return {"early_marked_down": int((known & (first < I)).sum()),
            "marked_down_before_lumoda": int((known & (first < I - LUMODA_BEFORE_DAYS)).sum())}


def quartile_label(str_: np.ndarray, option_id: np.ndarray) -> np.ndarray:
    """1 the lowest STR, 4 the highest; sorted by STR, ties by option_id in canonical order;
    `ceil(4 · rank ÷ n)` (metrics.quartiles)."""
    order = ordering.sort_frame(pd.DataFrame({"str": str_, "id": option_id}),
                                ["str", ("id", "option_id")]).index.to_numpy()
    rank = np.empty(len(str_), dtype=np.int64)
    rank[order] = np.arange(1, len(str_) + 1)
    return np.ceil(4 * rank / max(len(str_), 1)).astype(np.int64)


def str_block(t: pd.DataFrame) -> dict:
    supply = t["supply"].to_numpy(dtype=float)
    s = np.divide(100.0 * t["sales_before"].to_numpy(dtype=float), supply, out=np.zeros(len(t)), where=supply > 0)
    q = quartile_label(s, t["option_id"].to_numpy())
    left = (t["left_store"] + t["left_dc"]).to_numpy(dtype=float)
    total_left = float(left.sum())
    quartiles = []
    for c in range(1, 5):
        m = q == c
        quartiles.append({"quartile": c, "options": int(m.sum()), "str_low": float(s[m].min()) if m.any() else None,
                          "str_high": float(s[m].max()) if m.any() else None,
                          "str_mean": float(100.0 * t["sales_before"][m].sum() / supply[m].sum()) if supply[m].sum() else None,
                          "left": float(left[m].sum()), "left_share": float(left[m].sum() / total_left)
                          if total_left else None, "md_markdown": float(t["md_markdown"][m].sum()),
                          "md_markdown_net": float(t["md_markdown_net"][m].sum()),
                          "dead_stock": float(t["dead_stock"][m].sum()), "supply": float(supply[m].sum())})
    return {"p10": float(np.percentile(s, 10)), "p50": float(np.percentile(s, 50)), "p90": float(np.percentile(s, 90)),
            "quartiles": quartiles,
            "low_half_left_share": float(left[q <= 2].sum() / total_left) if total_left else None,
            "option_str": {str(o): float(x) for o, x in zip(t["option_id"], s)}}


def season_block(con, season: str) -> dict:
    t = option_table(con, season)
    wk = weekly(con, season)
    day = {c: pd.Timestamp(t[c].min()).date().isoformat() for c in ("L", "I", "C")}
    return {"days": {"first_launch": day["L"], "markdown": day["I"], "exit": day["C"]},
            "funnel": funnel(t), "steps": step_distribution(t), "str": str_block(t),
            "weekly": [{"week": int(r.week), "units": float(r.units)} for r in wk.itertuples()]}


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def _lumoda_prepared(setup: game.Setup):
    return simulation.prepare(simulation.lumoda_name(0), None, 0, setup.scale, parameters={}, rpt_schedule=None,
                              n_days=setup.n_days)


METRIC_FIELDS = ("supply_units", "markdown_try", "markdown_try_online", "outlet_discount_try", "contribution",
                 "total_revenue", "exit_left_units", "exit_left_store_units", "exit_left_dc_units",
                 "exit_left_list_value", "exit_left_cost", "dead_stock_units", "dead_stock_cost", "option_count")


def metrics_block(run, w, season: str) -> dict:
    """Path 0 Lumoda run's `season` metrics with `metrics`'s own functions (PATH 0's definition; Ruling R21):
    the metrics (`METRIC_FIELDS`), the markdown-start STR (p10 / p50 / p90) and its quartiles
    (`metrics.quartiles`: leftover, its share, markdown TRY, dead stock), the low half's leftover share;
    `steps` (`early_steps`; `build` moves it into the season's `steps` block)."""
    t = metrics.option_table(run, w, season)
    o = metrics.summarise(t)
    st = metrics.markdown_start_str(run, w, season, table=t)
    c = metrics.quartiles(run, w, season, st, table=t)
    left = float(c["exit_left_units"].sum())
    quartiles = [{"quartile": int(r.quartile), "options": int(r.option_count), "str_low": float(r.str_low),
                  "str_high": float(r.str_high), "left": float(r.exit_left_units),
                  "left_share": float(r.exit_left_units) / left if left else None,
                  "markdown_try": float(r.markdown_try), "dead_stock": float(r.dead_stock_units),
                  "contribution": float(r.contribution), "supply": float(r.supply_units)} for r in c.itertuples()]
    v = st.to_numpy(dtype=float)
    return {"metrics": {a: float(o[a]) for a in METRIC_FIELDS}, "quartiles": quartiles,
            "str": {"p10": float(np.percentile(v, 10)), "p50": float(np.percentile(v, 50)),
                    "p90": float(np.percentile(v, 90))},
            "low_half_left_share": float(sum(r["left"] for r in quartiles[:2]) / left) if left else None,
            "steps": early_steps(t)}


def build(setup: game.Setup, con=None) -> dict:
    """The content of analysis.json. The published data is the published DuckDB at FULL, at SMALL the
    published form of path 0's Lumoda run; the `metrics` blocks from path 0's Lumoda run (`Missing` if not
    cached; the analysis starts no simulation). With `con` (tests) only that is read and the `metrics`
    block is not built."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="markdown_analysis_") as folder:
        close, P, lumoda_key, source_name = con is None, None, None, "given"
        if con is None:
            h = _lumoda_prepared(setup)
            if not simulation.in_cache(h, setup.cache):
                raise Missing(f"path 0's Lumoda run ({h.name}_{h.key[:20]}) is not in the {setup.cache} cache: "
                              "the analysis starts no simulation; first python -m markdown_calendar.game grid --block path0")
            P = game.GamePath(0, setup)
            con, _ = P._connection(Path(folder))
            lumoda_key = P.lumoda.meta["key"]
            source_name = P.source_name
        try:
            seasons = analysis_seasons(con)
            start, last = data_bounds(con)
            blocks = {s: season_block(con, s) for s in seasons}
        finally:
            if close:
                con.close()
        if P is not None:
            for s in seasons:
                ob = metrics_block(P.lumoda, P.w, s)
                blocks[s]["steps"].update(ob.pop("steps"))
                blocks[s]["metrics"] = ob
    print(f"analysis: {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)
    return {"version": VERSION, "scale": setup.scale, "code": code_digest(), "source": source_name,
            "lumoda_key": lumoda_key, "data": {"first_day": start.date().isoformat(), "last_day": last.date().isoformat()},
            "analysis_seasons": seasons, "seasons": blocks}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else float(x)
    return x


def write(result: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(result), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="analysis.py", description=__doc__.splitlines()[0])
    p.add_argument("--scale", default="FULL", type=str.upper, choices=["FULL", "SMALL"])
    a = p.parse_args(argv)
    setup = game._setup(a.scale)
    setup = game.Setup(scale=setup.scale, output=setup.output, progress=False)
    try:
        result = build(setup)
    except Missing as e:
        print(f"Missing: {e}", file=sys.stderr)
        return 1
    print(f"written: {write(result, target(setup.scale))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
