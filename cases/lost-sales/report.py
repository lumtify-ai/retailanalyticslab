"""EVERY number the lost-sales series publishes is printed here (spec §6.1).

    set PYTHONIOENCODING=utf-8
    ..\\..\\.venv\\Scripts\\python report.py > output\\report.txt

Standing rule: a new number enters an article only after it is added here;
`number_check.py` checks that every number in the articles appears in this output.
Numbers are printed in English (thousands `,`, decimal `.`, `12.3%`, `−3.2%`).

Sections (with these headings, in this order):

    === DATA ===            the rebuild's checks; days by year × channel × day state
    === STORY ===           the owner's choice (R25; another with `--story`), the story
                            day's chain snapshot (two sizes, late order, DC), the top three
                            candidates of each line (supply share, the two SKUs' λ̂); the
                            chosen option's stock-out period, its loss (Simple), the two
                            SKUs' cause that day, the referee's substituted / permanent
                            split (the same set as DECOMPOSITION)
    === MULTIPLIERS ===     weekday (channel), special day, ε̂ promotion and markdown
                            (category)
    === ESTIMATION ===      2025; three estimators × WAPE and bias × level and
                            breakdown; sold-out day `lost_sales` / `lost_sales_plain`
    === DECOMPOSITION ===   2025; estimate · unmet · substituted · permanent; outside
                            the assortment
    === LUMODA ===          Simple; 2023–2025 × channel: lost units, TRY, share of net
                            revenue, gross margin; per line; 2025 final stock-out (Simple
                            and the referee side by side); the operational / final
                            stock-out split by year × channel (Simple) and the 2025 referee
    === CAUSE TREE ===      Simple; cause branch × channel: units and TRY shares

Story choice: by default `STORY_CHOICE` (the owner's choice, the fiction gate, R25);
`--story OPTION_ID,STORE_ID,YYYY-MM-DD` turns it to another candidate, `--story search`
to `story.choice()`'s first candidate. For a choice by hand the report prints whether it
passes the strict search and the criteria it does not meet (`story.check`); if the
option has no `out_of_stock` size in that store on that day, exit code 2.

Inputs: the `prep` outputs (`output/`), the referee cache
(`cases/shared/output/referee/`) and the v4 DuckDB. If one is missing the command to
run is written to stderr, exit code 2.

The report only measures (R15): no estimator is tuned here. The hidden truth (the
referee) enters only the `evaluate` metrics and the STORY's substituted / permanent
split.

Conservation: group-bys silently drop rows with a NaN key (`lost_sales.summary`,
`evaluate`). The total of every breakdown (Σ estimate, Σ unmet, Σ units, TRY, margin)
is compared with the whole's total; if it does not hold, `ConservationError` (the
report stops).

Order: every table prints its rows in the Turkish edition's order (ids and shared labels
through `retail_analytics.order`, the case's labels through `stockout.ordering`), so the
report keeps the Turkish report's line structure; `tests/test_parity.py` compares the
two line by line.
"""

import argparse
import json
import pickle
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from retail_analytics import cause_tree, evaluate, features, lost_sales, order, referee, source
from retail_analytics.multipliers import SPECIAL_DAYS

from stockout import ordering, prep, story

ESTIMATORS = ("naive", "simple", "ml")
NAME = {"naive": "Naive", "simple": "Simple", "ml": "ML"}
YEARS = (2023, 2024, 2025)
MEASURE_YEAR = 2025
CHANNELS = ordering.CHANNELS                       # ("store", "online")
PREP_COMMAND = "cd cases/lost-sales && ..\\..\\.venv\\Scripts\\python -m stockout.prep"
REFEREE_COMMAND = "cd cases/shared && ..\\..\\.venv\\Scripts\\python -m retail_analytics.referee"
REFEREE_FILES = (referee.UNMET_FILE, referee.SUBSTITUTE_FILE, "meta.json")
UNMET = referee.UNMET_FILE.removesuffix(".parquet")    # the referee's unmet-demand table
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
LEVELS = {"store × option × week": ["store_id", "option_id", "week"],
          "chain × week": ["week"], "total": []}
# The story product: the owner's choice, the fiction gate (R25); the store is Ankara 4,
# Veli's region (R27). `--story` overrides it; `--story search` uses story.choice()'s
# first candidate.
STORY_CHOICE = ("MDL0047-IND", "S022", "2023-12-17")   # the store moved to Veli's region (R27)
_TOLERANCE = 1e-9          # conservation: relative
_GB = 1024 ** 3


# ---------------------------------------------------------------------
# Format
# ---------------------------------------------------------------------

def _none(x) -> bool:
    return x is None or (isinstance(x, (float, np.floating)) and np.isnan(x))


def s(x, decimals: int = 0) -> str:
    """An English number: 1,234,567 · 0.55 · −3.2."""
    if _none(x):
        return "—"
    return f"{float(x):,.{decimals}f}".replace("-", "−")


def pct(x, decimals: int = 1) -> str:
    """A percentage: 0.123 → 12.3%; negative → −3.2%."""
    if _none(x):
        return "—"
    return ("−" if x < 0 else "") + s(abs(100 * x), decimals) + "%"


def spct(x, decimals: int = 1) -> str:
    """A signed percentage (bias): +2.7% · −3.2%."""
    if _none(x):
        return "—"
    return ("+" if x > 0 else "") + pct(x, decimals)


def mn(x, decimals: int = 1) -> str:
    """Millions: 3,456,789 → 3.5 million."""
    return "—" if _none(x) else f"{s(x / 1e6, decimals)} million"


def d_(date_) -> str:
    return pd.Timestamp(date_).strftime("%Y-%m-%d") if date_ is not None and pd.notna(date_) else "—"


def heading(name: str, note: str = "") -> None:
    print()
    print(f"=== {name} ===")
    if note:
        print(note)


def sub(text: str) -> None:
    print()
    print(f"--- {text} ---")


# ---------------------------------------------------------------------
# Conservation
# ---------------------------------------------------------------------

class ConservationError(AssertionError):
    """A breakdown's total does not match the whole's total (rows were dropped)."""


def conservation(name: str, part: float, whole: float) -> None:
    """Raises if `part` (the breakdowns' total) is not equal to `whole` within 1e-9 relative."""
    part, whole = float(part), float(whole)
    if not abs(part - whole) <= _TOLERANCE * max(1.0, abs(whole)):
        raise ConservationError(f"conservation does not hold: {name}: breakdowns total {part!r}, "
                                f"whole {whole!r} (difference {part - whole!r})")


# ---------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------

def missing_inputs(output: Path, referee_dir: Path) -> list[str]:
    """Missing input files and the commands that build them (empty: all present)."""
    message = []
    missing = [d for d in prep.FILES.values() if not (output / d).exists()]
    if missing:
        message.append(f"{', '.join(missing)} not in {output}. Run first: {PREP_COMMAND}")
    missing = [d for d in REFEREE_FILES if not (referee_dir / d).exists()]
    if missing:
        message.append(f"{', '.join(missing)} not in {referee_dir}. Run first: {REFEREE_COMMAND}")
    return message


def source_mismatch(output: Path, db: Path | None) -> str | None:
    """An explanation if `output/source.json` (prep's v4 fingerprint) does not match the
    report's DB."""
    path = output / "source.json"
    db = Path(db) if db is not None else source.DEFAULT_PATH
    if not path.exists():
        return f"{path} does not exist: unknown which v4 file the outputs were built from. First: {PREP_COMMAND}"
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return f"{path} cannot be read. First: {PREP_COMMAND}"
    trace = prep._fingerprint(db)
    if old != trace:
        return (f"output/ was built from another v4 file: source.json {old}, the report's DB {trace}. "
                f"Either report with the same --db or rebuild the outputs: {PREP_COMMAND}")
    return None


def _parquet(path: Path) -> str:
    """A parquet read expression inside DuckDB."""
    return "read_parquet('" + Path(path).resolve().as_posix().replace("'", "''") + "')"


def _year_range(year: int) -> list[tuple]:
    return [("date", ">=", pd.Timestamp(f"{year}-01-01")),
            ("date", "<=", pd.Timestamp(f"{year}-12-31"))]


# ---------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------

def _weekly_conservation(con, sales: str) -> tuple[int, int]:
    """S(Mon) + arrivals − departures − net sales (Mon..Sun) = S(Mon + 7) holding / all cell-weeks."""
    return con.execute(f"""
        with
        s as (select store_id::varchar m, product_id::varchar u, date::date p, units from stock),
        v as (select destination::varchar m, product_id::varchar u,
                     date_trunc('week', arrival_date::date)::date p, sum(units) n
              from shipment where arrival_date is not null group by 1, 2, 3),
        c as (select source::varchar m, product_id::varchar u,
                     date_trunc('week', date::date)::date p, sum(units) n
              from shipment group by 1, 2, 3),
        a as (select store_id::varchar m, product_id::varchar u,
                     date_trunc('week', date::date)::date p, sum(units) n
              from {sales} group by 1, 2, 3)
        select count(*) filter (where b.units = s.units + coalesce(v.n, 0) - coalesce(c.n, 0)
                                              - coalesce(a.n, 0)),
               count(*)
        from s join s b on b.m = s.m and b.u = s.u and b.p = s.p + 7
        left join v on v.m = s.m and v.u = s.u and v.p = s.p
        left join c on c.m = s.m and c.u = s.u and c.p = s.p
        left join a on a.m = s.m and a.u = s.u and a.p = s.p
    """).fetchall()[0]


def _in_stock_days_match(con, daily: Path) -> pd.DataFrame:
    """In cell-weeks with all 7 days eligible: the number of `day_state <> out_of_stock`
    days = the next Monday's `in_stock_days`."""
    return con.execute(f"""
        with h as (
            select store_id m, product_id u, date_trunc('week', date::date)::date p,
                   count(*) filter (where day_state <> 'out_of_stock') sg
            from {_parquet(daily)} where store_id <> 'ONL'
            group by 1, 2, 3 having count(*) = 7)
        select year(h.p) as year, count(*) filter (where h.sg = s.in_stock_days) as matched,
               count(*) as total
        from h join stock s on s.store_id::varchar = h.m and s.product_id::varchar = h.u
                          and s.date::date = h.p + 7
        group by 1 order by 1
    """).fetchdf()


def _dc_chain(con) -> tuple[int, int]:
    """On days without a delivery: dc_stock(d+1) = dc_stock(d) + arrivals − departures − online net sales."""
    sales = source.clean_sales(con)
    return con.execute(f"""
        with
        ds as (select product_id::varchar u, date::date d, units from dc_stock),
        delivery as (select distinct product_id::varchar u, actual_delivery::date d
                     from purchase_order where actual_delivery is not null),
        arrival as (select product_id::varchar u, arrival_date::date d, sum(units) n
                    from shipment where destination::varchar = 'DC' and arrival_date is not null
                    group by 1, 2),
        departure as (select product_id::varchar u, date::date d, sum(units) n
                      from shipment where source::varchar = 'DC' group by 1, 2),
        onl as (select product_id::varchar u, date::date d, sum(units) n
                from {sales} where store_id::varchar = 'ONL' group by 1, 2)
        select count(*) filter (where b.units = a.units + coalesce(v.n, 0) - coalesce(c.n, 0)
                                              - coalesce(o.n, 0)),
               count(*)
        from ds a
        join ds b on b.u = a.u and b.d = a.d + 1
        left join arrival v on v.u = a.u and v.d = a.d
        left join departure c on c.u = a.u and c.d = a.d
        left join onl o on o.u = a.u and o.d = a.d
        where not exists (select 1 from delivery t where t.u = a.u and t.d = a.d)
    """).fetchall()[0]


def data_section(con, output: Path) -> None:
    heading("DATA", "The rebuild's checks (spec §3) and the eligible cell-day counts.")
    daily = output / "daily.parquet"

    sub("Weekly stock conservation (stores, every cell-week)")
    print("  S(Mon) + Σ arrivals − Σ departures − Σ net sales (Mon..Sun) = S(next Mon);"
          " every cell-week with a next-Monday snapshot")
    for name, table in (("clean_sales (duplicate rows removed)", source.clean_sales(con)),
                        ("raw sales (duplicate rows included)", "sales")):
        matched, total = _weekly_conservation(con, table)
        print(f"  {name}: {s(matched)} / {s(total)} = {pct(matched / total if total else np.nan, 4)}"
              f"; {s(total - matched)} cell-weeks do not hold")

    sub("The daily state against in_stock_days (stores)")
    print("  cell-weeks with all 7 days eligible: days with `day_state` ≠ out_of_stock = the next Monday's in_stock_days")
    m = _in_stock_days_match(con, daily)
    for r in m.itertuples():
        print(f"  {r.year}: {s(r.matched)} / {s(r.total)} = {pct(r.matched / r.total, 4)}")
    if len(m):
        u, t = int(m["matched"].sum()), int(m["total"].sum())
        print(f"  total: {s(u)} / {s(t)} = {pct(u / t, 4)}; {s(t - u)} do not hold")

    sub("Online: the DC chain (days without a delivery)")
    print("  dc_stock(d+1) = dc_stock(d) + Σ arrivals(DC) − Σ departures(DC) − online net sales(d);"
          " SKU-days with a supplier delivery excluded (the wrong unit count is not published)")
    matched, total = _dc_chain(con)
    print(f"  {s(matched)} / {s(total)} SKU-days = {pct(matched / total if total else np.nan, 4)}"
          f"; {s(total - matched)} do not hold")

    sub("Eligible cell-day counts (year × channel × day state)")
    print("  out_of_stock: stock before sales ≤ 0 · sold_out: stock > 0 and gross sales ≥ stock · in_stock: the rest")
    count = con.execute(f"""
        select year(date) as year,
               case when store_id = 'ONL' then 'online' else 'store' end as channel,
               day_state, count(*) as n
        from {_parquet(daily)} group by 1, 2, 3
    """).fetchdf()
    table = count.pivot_table(index=["year", "channel"], columns="day_state", values="n",
                              aggfunc="sum", fill_value=0)
    for d in ("in_stock", "sold_out", "out_of_stock"):
        if d not in table.columns:
            table[d] = 0
    print(f"  {'year':>4s} {'channel':7s} {'in_stock':>12s} {'sold_out':>10s} {'out_of_stock':>12s}"
          f" {'total':>12s} {'stock-out share':>15s} {'oos share':>9s}")

    def row(label_year, label_channel, r):
        top = r["in_stock"] + r["sold_out"] + r["out_of_stock"]
        print(f"  {label_year:>4} {label_channel:7s} {s(r['in_stock']):>12s} {s(r['sold_out']):>10s}"
              f" {s(r['out_of_stock']):>12s} {s(top):>12s}"
              f" {pct((r['sold_out'] + r['out_of_stock']) / top if top else np.nan):>15s}"
              f" {pct(r['out_of_stock'] / top if top else np.nan):>9s}")

    for year in sorted(table.index.get_level_values(0).unique()):
        for channel in CHANNELS:
            if (year, channel) in table.index:
                row(year, channel, table.loc[(year, channel)])
        row(year, "total", table.loc[year].sum())
    everything = table.sum()
    row("all", "", everything)

    sub("Row counts")
    n_daily = pq.ParquetFile(daily).metadata.num_rows
    conservation("DATA day counts total = daily rows",
                 everything["in_stock"] + everything["sold_out"] + everything["out_of_stock"], n_daily)
    print(f"  daily.parquet: {s(n_daily)} eligible cell-days (in-stock included)")
    stocked_out = int(everything["sold_out"] + everything["out_of_stock"])
    for name in ESTIMATORS:
        n = pq.ParquetFile(output / prep.FILES[name]).metadata.num_rows
        conservation(f"DATA lost_sales_{name} rows = out_of_stock + sold_out", n, stocked_out)
        print(f"  lost_sales_{name}.parquet: {s(n)} rows (= out_of_stock + sold_out)")


# ---------------------------------------------------------------------
# STORY
# ---------------------------------------------------------------------

def _delay(planned, actual) -> str:
    if planned is None or actual is None:
        return "—"
    return s((pd.Timestamp(actual) - pd.Timestamp(planned)).days)


def _day_no(date_) -> np.ndarray:
    """Date(s) -> days since 1970 (int64)."""
    return pd.to_datetime(pd.Series(date_)).to_numpy().astype("datetime64[D]").astype(np.int64)


def _run(stocked_out: set, store: str, day: pd.Timestamp) -> int:
    """The number of consecutive stock-out days ending on `day` (that day included);
    `stocked_out` = {(store, day number)}."""
    g = int(_day_no([day])[0])
    n = 0
    while (store, g - n) in stocked_out:
        n += 1
    return n


def _print_choice(con, chosen: dict, candidate: pd.DataFrame, relaxed) -> pd.DataFrame:
    product = con.execute("select product_id::varchar as product_id, size, size_order, model_name, "
                          "colour, line, gender, season_code, category, subcategory, list_price, "
                          "cost_price from product where option_id = ? order by size_order",
                          [chosen["option_id"]]).fetchdf()
    store = con.execute("select store_id::varchar as store_id, name, city, type from store"
                        ).fetchdf().set_index("store_id")
    u = product.set_index("product_id")
    first = product.iloc[0]
    m = store.loc[chosen["store_id"]]
    print(f"  option {chosen['option_id']}: {first['model_name']} — {first['colour']} ({first['gender']}, "
          f"{first['line']}, {first['season_code']}, {first['category']} / {first['subcategory']})")
    print(f"    list price {s(first['list_price'], 2)} TRY, cost {s(first['cost_price'], 2)} TRY; "
          f"sizes: {', '.join(product['size'].astype(str))} ({len(product)} SKUs)")
    print(f"  Ali's size {chosen['product_id_ali']} ({u.loc[chosen['product_id_ali'], 'size']}), "
          f"Veli's size {chosen['product_id_veli']} ({u.loc[chosen['product_id_veli'], 'size']})")
    print(f"  store {chosen['store_id']} ({m['name']}, {m['city']}, {m['type']}); day {d_(chosen['date'])}")
    print(f"  DC arrival {d_(chosen['dc_arrival'])} (the night before); order planned delivery "
          f"{d_(chosen['planned_delivery'])}, actual {d_(chosen['actual_delivery'])} "
          f"({_delay(chosen['planned_delivery'], chosen['actual_delivery'])} days late)")
    if "planned_delivery_veli" in chosen:
        print(f"    Veli's SKU: planned {d_(chosen['planned_delivery_veli'])}, actual "
              f"{d_(chosen['actual_delivery_veli'])} "
              f"({_delay(chosen['planned_delivery_veli'], chosen['actual_delivery_veli'])} days late)")
    print(f"  stock-out period (R23): {d_(chosen['period_start'])} .. {d_(chosen['date'] - timedelta(days=1))}"
          f" = {s(chosen['period_days'])} days (from the day after one of the two SKUs was last in stock"
          f" at the DC to the day before the story day)")
    if chosen.get("manual"):
        print(f"  {chosen.get('label', 'chosen by hand (--story)')}; strict search: "
              + (f"criteria not met: {', '.join(chosen['relaxed'])}" if chosen["relaxed"]
                 else "passes (every criterion holds)"))
    print(f"  search: {len(candidate)} candidates (option × store × day); relaxed: "
          f"{', '.join(relaxed) if relaxed else 'none (every criterion held)'}")
    return product


def _chain_stockout(con, output: Path, chosen: dict) -> None:
    day = pd.Timestamp(chosen["date"])
    start = pd.Timestamp(chosen["period_start"])
    df = con.execute(f"""
        select store_id as m, date as d, count(*) as n,
               count(*) filter (where day_state = 'out_of_stock') as oos
        from {_parquet(output / 'daily.parquet')}
        where option_id = ? and date <= ? group by 1, 2
    """, [chosen["option_id"], day.to_pydatetime()]).fetchdf()
    df["d"] = pd.to_datetime(df["d"])
    physical = df[df["m"] != "ONL"]
    period = physical[(physical["d"] >= start) & (physical["d"] < day)]
    print("  stock-out = at least one size of the option `out_of_stock` (the day opened with an empty shelf);"
          " fully = every eligible size `out_of_stock`")
    print(f"  in the period ({s(chosen['period_days'])} days, physical stores): stores carrying the option "
          f"{s(period['m'].nunique())}; stores with a stock-out day {s(period.loc[period['oos'] > 0, 'm'].nunique())}"
          f"; stock-out store-days {s((period['oos'] > 0).sum())}, fully empty store-days "
          f"{s((period['oos'] == period['n']).sum())}, empty SKU-days {s(period['oos'].sum())}")
    on_day = physical[physical["d"] == day]
    stocked_out = set(zip(physical.loc[physical["oos"] > 0, "m"],
                          _day_no(physical.loc[physical["oos"] > 0, "d"]).tolist()))
    runs = pd.Series({m: _run(stocked_out, m, day) for m in on_day.loc[on_day["oos"] > 0, "m"]},
                     dtype="int64")
    print(f"  story day: of the {s(len(on_day))} stores carrying the option, {s((on_day['oos'] > 0).sum())}"
          f" had a stock-out, {s((on_day['oos'] == on_day['n']).sum())} were fully empty")
    if len(runs):
        print(f"    days out of stock so far (that day included, consecutive): median {s(runs.median(), 1)}, "
              f"longest {s(runs.max())}, shortest {s(runs.min())} days; in the chosen store "
              f"{s(runs.get(chosen['store_id'], 0))} days")
    onl = df[(df["m"] == "ONL") & (df["d"] == day)]
    if len(onl):
        print(f"    online: {s(onl['oos'].iloc[0])} / {s(onl['n'].iloc[0])} sizes empty")
    two = con.execute(f"""
        select date as d, count(*) filter (where day_state = 'out_of_stock') as oos
        from {_parquet(output / 'daily.parquet')}
        where store_id = ? and product_id in (?, ?) and date <= ? group by 1
    """, [chosen["store_id"], chosen["product_id_ali"], chosen["product_id_veli"],
          day.to_pydatetime()]).fetchdf()
    two["d"] = pd.to_datetime(two["d"])
    need = 1 if chosen["product_id_ali"] == chosen["product_id_veli"] else 2
    both = {(chosen["store_id"], d) for d in _day_no(two.loc[two["oos"] >= need, "d"]).tolist()}
    print(f"    in the chosen store Ali's and Veli's sizes have been empty together for "
          f"{s(_run(both, chosen['store_id'], day))} days (that day included, consecutive)")


def _story_day(con, output: Path, chosen: dict) -> None:
    """The story day's chain snapshot: carrying stores, the two sizes' state, the late order, the DC."""
    day = pd.Timestamp(chosen["date"])
    ali, veli = chosen["product_id_ali"], chosen["product_id_veli"]
    df = con.execute(f"""
        select store_id as m, product_id as u, day_state
        from {_parquet(output / 'daily.parquet')}
        where option_id = ? and date = ? and store_id <> 'ONL'
    """, [chosen["option_id"], day.to_pydatetime()]).fetchdf()
    oos = df[df["day_state"] == "out_of_stock"]
    a_carry, v_carry = set(df.loc[df["u"] == ali, "m"]), set(df.loc[df["u"] == veli, "m"])
    a_oos, v_oos = set(oos.loc[oos["u"] == ali, "m"]), set(oos.loc[oos["u"] == veli, "m"])
    print(f"  physical stores carrying the option: {s(df['m'].nunique())}; Ali's size ({ali}) "
          f"eligible in {s(len(a_carry))} stores, empty in {s(len(a_oos))} of them; Veli's size ({veli}) "
          f"eligible in {s(len(v_carry))} stores, empty in {s(len(v_oos))} of them; both empty in "
          f"{s(len(a_oos & v_oos))} stores")
    before = pd.Timestamp(chosen["date"] - timedelta(days=1))
    orders = con.execute(f"""
        select product_id::varchar as product_id, order_id::varchar as order_id, type::varchar as type,
               units, order_date, planned_delivery, actual_delivery
        from purchase_order where product_id::varchar in (?, ?) and actual_delivery::date = ?::date
        order by {order.sql('product_id', 'product_id::varchar')}, order_id
    """, [ali, veli, before.to_pydatetime()]).fetchdf()
    if orders.empty:
        print(f"  no order delivered to these two SKUs on {d_(before)}")
    for r in orders.itertuples():
        print(f"  order {r.order_id} ({r.type}, {r.product_id}): {s(r.units)} units, placed "
              f"{d_(r.order_date)}, planned delivery {d_(r.planned_delivery)}, actual "
              f"{d_(r.actual_delivery)}, {_delay(r.planned_delivery, r.actual_delivery)} days late")
    dc = con.execute("""
        select product_id::varchar as product_id, date::date as date, units from dc_stock
        where product_id::varchar in (?, ?) and date::date in (?::date, ?::date)
    """, [ali, veli, before.to_pydatetime(), day.to_pydatetime()]).fetchdf()
    dc["date"] = pd.to_datetime(dc["date"])
    for who, sku in (("Ali", ali), ("Veli", veli)):
        d = dc[dc["product_id"] == sku].set_index("date")["units"]
        print(f"  central warehouse, {who} {sku}: morning of {d_(before)} {s(d.get(before, 0))}, "
              f"morning of {d_(day)} {s(d.get(day, 0))} units (the morning snapshot, before the day's movements)")

    _restock(con, output, chosen)


def _restock(con, output: Path, chosen: dict) -> None:
    """R28: in the chosen store, the first in-stock opening (`stock_before_sales > 0`) of the
    option and of the two SKUs after the story day, and the first arrival (shipment) there."""
    day = pd.Timestamp(chosen["date"])
    ali, veli = chosen["product_id_ali"], chosen["product_id_veli"]
    opening = con.execute(f"""
        select product_id as u, min(date) as d
        from {_parquet(output / 'daily.parquet')}
        where option_id = ? and store_id = ? and date > ? and stock_before_sales > 0
        group by 1
    """, [chosen["option_id"], chosen["store_id"], day.to_pydatetime()]).fetchdf()
    opening["d"] = pd.to_datetime(opening["d"])
    arrival = con.execute(f"""
        select s.product_id::varchar as u, s.arrival_date::date as d, s.type::varchar as type,
               s.source::varchar as source, s.units
        from shipment s join product u on u.product_id = s.product_id
        where u.option_id::varchar = ? and s.destination::varchar = ? and s.arrival_date::date > ?::date
        order by s.arrival_date, {order.sql('product_id', 's.product_id::varchar')}
    """, [chosen["option_id"], chosen["store_id"], day.to_pydatetime()]).fetchdf()
    arrival["d"] = pd.to_datetime(arrival["d"])

    def gap(d) -> str:
        return "—" if d is None or pd.isna(d) else f"{d_(d)} (+{s((pd.Timestamp(d) - day).days)} days)"

    print("  restock (the chosen store, after the story day): first in-stock opening = the first day with"
          " stock before sales > 0; first arrival = the first shipment to arrive at that store")
    print(f"    option (any size): first in-stock opening "
          f"{gap(opening['d'].min() if len(opening) else None)}; first arrival "
          f"{gap(arrival['d'].min() if len(arrival) else None)}")
    for who, sku in (("Ali", ali), ("Veli", veli)):
        a = opening.loc[opening["u"] == sku, "d"]
        v = arrival[arrival["u"] == sku]
        first = v.iloc[0] if len(v) else None
        print(f"    {who} {sku}: first in-stock opening {gap(a.iloc[0] if len(a) else None)}; first arrival "
              f"{gap(first['d'] if first is not None else None)}"
              + (f" ({first['type']}, {first['source']} → {chosen['store_id']}, {s(first['units'])} units)"
                 if first is not None else ""))


def _story_loss(con, output: Path, unmet: pd.DataFrame, chosen: dict, product: pd.DataFrame) -> None:
    day = pd.Timestamp(chosen["date"])
    start = pd.Timestamp(chosen["period_start"])
    k = pd.read_parquet(output / prep.FILES["simple"],
                        filters=[("option_id", "in", [chosen["option_id"]])])
    period = k[(k["date"] >= start) & (k["date"] < day)]
    total = float(period["lost_sales"].sum())
    conservation("STORY period loss = story period_loss", total, chosen["period_loss"])
    z = lost_sales.summary(period, [], con)
    print(f"  period loss (Simple, all of the option's sizes, every store and online): "
          f"{s(total)} units ({s(total, 1)}), {s(z['lost_value'].sum())} TRY (at ticket price), "
          f"gross margin {s(z['lost_margin'].sum())} TRY")
    kc = lost_sales.summary(period, ["channel"], con)
    conservation("STORY period loss channel total", kc["lost_units"].sum(), total)
    for r in kc.itertuples():
        print(f"    {r.channel}: {s(r.lost_units)} units, {s(r.lost_value)} TRY")
    kb = lost_sales.summary(period, ["cause"], con)
    conservation("STORY period loss branch total", kb["lost_units"].sum(), total)
    print("    branch: " + ("; ".join(f"{r.cause} {s(r.lost_units)} units ({pct(r.lost_units / total)})"
                                    for r in kb.itertuples() if r.lost_units > 0) or "—"))
    on_day = k[k["date"] == day]
    print(f"  story day chain loss (Simple): {s(on_day['lost_sales'].sum(), 1)} units")
    print("  the two SKUs that day (the chosen store):")
    for who, sku in (("Ali", chosen["product_id_ali"]), ("Veli", chosen["product_id_veli"])):
        r = k[(k["date"] == day) & (k["store_id"].astype(str) == chosen["store_id"])
              & (k["product_id"].astype(str) == sku)]
        if r.empty:
            print(f"    {who} {sku}: not in the loss table")
            continue
        r = r.iloc[0]
        print(f"    {who} {sku}: state {r['day_state']}, stock before sales {s(r['stock_before_sales'])}, "
              f"λ̂ {s(r['estimated_demand'], 2)}, loss {s(r['lost_sales'], 2)} units; cause {r['cause']} "
              f"(opportunity {d_(r['opportunity'])})")

    sub("Story: the referee's substituted / permanent split (hidden truth)")
    print("  unmet = demand − own sales; substituted + permanent loss = unmet")
    print("  the same definition as DECOMPOSITION: the period's loss-table rows (out_of_stock + sold_out) matched with the referee")
    skus = set(product["product_id"].astype(str))
    h = unmet[unmet["product_id"].astype(str).isin(skus)].reset_index(drop=True)
    hd = h[(h["date"] >= start) & (h["date"] < day)]
    dec = evaluate.decomposition(evaluate.match(period, h))
    conservation("STORY decomposition estimate = period loss", dec["estimate"], total)
    un, su, pl = dec["unmet_demand"], dec["substituted"], dec["permanent_loss"]
    conservation("STORY referee substituted + permanent = unmet", su + pl, un)
    print(f"  the option in the period (every store and online, cell-days in the loss table): "
          f"unmet {s(un)}, substituted {s(su)} ({pct(su / un if un else np.nan)}), permanent "
          f"{s(pl)} ({pct(pl / un if un else np.nan)}); Simple estimate ÷ unmet = "
          f"{s(total / un if un else np.nan, 2)}")
    outside = int(hd["unmet_demand"].sum()) - un
    print(f"  outside the loss table (in-stock day or ineligible cell-day): {s(outside)} units"
          f"; the referee's total in the period {s(int(hd['unmet_demand'].sum()))}")
    for who, sku in (("Ali", chosen["product_id_ali"]), ("Veli", chosen["product_id_veli"])):
        r = h[(h["date"] == day) & (h["store_id"].astype(str) == chosen["store_id"])
              & (h["product_id"].astype(str) == sku)]
        if r.empty:
            print(f"    {who} {sku} that day: no unmet demand")
        else:
            r = r.iloc[0]
            print(f"    {who} {sku} that day: demand {s(r['demand'])}, unmet {s(r['unmet_demand'])}"
                  f" = substituted {s(r['substituted'])} + permanent {s(r['permanent_loss'])}")


def _line_table(output: Path, candidate: pd.DataFrame, chosen: dict, product: pd.DataFrame) -> None:
    """The top three options of each line + the supply share of the period loss and the two
    SKUs' λ̂ that day.

    If the chosen story is a row of the table that row is marked; if not (a choice by
    hand) it is added as a separate row."""
    table = story.by_line(candidate)
    options = sorted(set(table["option_id"].astype(str)) | {chosen["option_id"]})
    k = pd.read_parquet(output / prep.FILES["simple"],
                        columns=["date", "store_id", "product_id", "option_id", "lost_sales", "cause",
                                 "estimated_demand"],
                        filters=[("option_id", "in", options)])
    for c in ("store_id", "product_id", "option_id", "cause"):
        k[c] = k[c].astype(str)
    print("  supply share: the part of the period loss (Simple) whose cause is `supply` · λ̂: the estimated"
          " demand (Simple) of Ali's / Veli's SKU in that store that day")
    print(f"  {'line':10s} {'option':12s} {'model':24s} {'colour':10s} {'store':6s} {'day':10s}"
          f" {'planned':10s} {'actual':11s} {'period':>6s} {'period loss':>11s}"
          f" {'cumulative':>10s} {'supply share':>12s} {'λ̂ Ali':>7s} {'λ̂ Veli':>7s}")

    def row(line, option, model, colour, store, date_, planned, actual, period_start,
            period_days, period_loss, cumulative, ali, veli, note=""):
        o = k[k["option_id"] == str(option)]
        date_, period_start = pd.Timestamp(date_), pd.Timestamp(period_start)
        d = o[(o["date"] >= period_start) & (o["date"] < date_)]
        top = d["lost_sales"].sum()
        share = d.loc[d["cause"] == "supply", "lost_sales"].sum() / top if top > 0 else np.nan
        on_day = o[(o["date"] == date_) & (o["store_id"] == str(store))].set_index("product_id")
        lam = [on_day["estimated_demand"].get(str(u), np.nan) for u in (ali, veli)]
        print(f"  {str(line):10s} {str(option):12s} {str(model)[:24]:24s}"
              f" {str(colour)[:10]:10s} {str(store):6s} {d_(date_):10s}"
              f" {d_(planned):10s} {d_(actual):11s}"
              f" {s(period_days):>6s} {s(period_loss):>11s} {s(cumulative):>10s}"
              f" {pct(share):>12s} {s(lam[0], 2):>7s} {s(lam[1], 2):>7s}{note}")

    in_table = False
    for r in table.itertuples():
        this = (str(r.option_id), str(r.store_id), pd.Timestamp(r.date)) == (
            chosen["option_id"], chosen["store_id"], pd.Timestamp(chosen["date"]))
        in_table |= this
        row(r.line, r.option_id, r.model_name, r.colour, r.store_id, r.date,
            r.planned_delivery_ali, r.actual_delivery_ali, r.period_start, r.period_days,
            r.period_loss, r.cumulative_loss, r.product_id_ali, r.product_id_veli,
            "  ← story" if this else "")
    if table.empty:
        print("  (no candidates)")
    if not in_table:
        first = product.iloc[0]
        same = chosen["option_id"] in set(table["option_id"].astype(str))
        print(f"  story row: {chosen.get('label', 'chosen')}"
              + (f"; the table's {chosen['option_id']} row is the search's top candidate for this option"
                 if same else "") + ":")
        row(first["line"], chosen["option_id"], first["model_name"], first["colour"], chosen["store_id"],
            chosen["date"], chosen["planned_delivery"], chosen["actual_delivery"],
            chosen["period_start"], chosen["period_days"], chosen["period_loss"], np.nan,
            chosen["product_id_ali"], chosen["product_id_veli"], "  ← story")


def story_section(con, output: Path, unmet: pd.DataFrame, db=None, story_=None,
                  label: str = "chosen by hand (--story)") -> None:
    """With `story_` = (option_id, store_id, date) that is the choice (R24, R25); without it `choice()`."""
    heading("STORY", "Article 1's product (`story`; the owner chooses at the fiction gate).")
    try:
        chosen, candidate, relaxed = story.choice_and_candidates(output, db, story_)
    except LookupError as e:
        if story_ is not None:
            raise
        print(f"  no story candidate: {e}")
        return

    if story_ is not None:
        chosen["label"] = label
    sub("Chosen (story.choice)" if story_ is None else f"Chosen ({label})")
    product = _print_choice(con, chosen, candidate, relaxed)

    sub("Top 3 options of each line (period loss descending; each option's top row)")
    _line_table(output, candidate, chosen, product)

    sub("Story day (chain)")
    _story_day(con, output, chosen)
    sub("The chosen option's stock-out (chain)")
    _chain_stockout(con, output, chosen)
    sub("The chosen option's loss (Simple) and the two SKUs' cause")
    _story_loss(con, output, unmet, chosen, product)


# ---------------------------------------------------------------------
# MULTIPLIERS
# ---------------------------------------------------------------------

def multipliers_section(output: Path) -> None:
    heading("MULTIPLIERS", "Simple's day profile; learnt from the in-stock days of 2023–2024 "
                           "(multipliers.pkl).")
    with open(output / prep.FILES["multipliers"], "rb") as f:
        c = pickle.load(f)
    timing = output / "timing.json"
    if timing.exists():
        n = json.loads(timing.read_text(encoding="utf-8")).get("steps", {}).get("multipliers", {})
        if "row_count" in n:
            print(f"  in-stock cell-days learnt from: {s(n['row_count'])}")

    sub("Weekday (per channel; the seven days average 1)")
    print(f"  {'channel':7s} " + " ".join(f"{g:>6s}" for g in WEEKDAYS)
          + "  weekend ÷ weekdays (Sat–Sun average ÷ Mon–Fri average)")
    for channel in ordering.channels({k for k, _ in c.weekday}):
        v = [c.weekday.get((channel, g), np.nan) for g in range(7)]
        ratio = np.mean(v[5:]) / np.mean(v[:5]) if np.isfinite(v).all() else np.nan
        print(f"  {channel:7s} " + " ".join(f"{s(x, 3):>6s}" for x in v) + f"  {s(ratio, 2)}")

    sub("Special-day multipliers (against the same option's neighbours ±7 and ±14 days away; price effect removed)")
    note = {"black_friday": "Black Friday itself", "black_friday_after": "the other Black Friday days",
            "holiday": "public holiday", "markdown_start_week": "the first 7 days of the season's markdown"}
    for name in SPECIAL_DAYS:
        print(f"  {name:20s} {s(c.special_day.get(name, np.nan), 3):>6s}  ({note.get(name, name)})")

    sub("Price elasticity ε̂ (per category): from promotions and from markdowns, side by side")
    print("  sales ∝ (1 − rate)^(−ε̂). Promotion: exogenous, difference-in-differences (Simple uses it)."
          " Markdown: endogenous (slow sellers get the discount), report only; biased.")
    print(f"  {'category':20s} {'ε̂ promotion':>11s} {'ε̂ markdown':>11s} {'gap':>6s}"
          f"  sales × at 30% off (promotion / markdown)")
    keys = order.sort("category", (set(c.promotion_elasticity) | set(c.markdown_elasticity)) - {"*"})
    for cat in keys + (["*"] if "*" in c.promotion_elasticity or "*" in c.markdown_elasticity else []):
        ep = c.promotion_elasticity.get(cat, np.nan)
        em = c.markdown_elasticity.get(cat, np.nan)
        label = "all (*)" if cat == "*" else cat
        print(f"  {label:20s} {s(ep, 2):>11s} {s(em, 2):>11s} {s(ep - em, 2):>6s}"
              f"  {s(0.7 ** -ep, 2)} / {s(0.7 ** -em, 2)}")


# ---------------------------------------------------------------------
# ESTIMATION and DECOMPOSITION (2025, against the referee)
# ---------------------------------------------------------------------

def _loss_2025(output: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(output / prep.FILES[name],
                           columns=["date", "store_id", "product_id", "option_id", "day_state",
                                    "lost_sales", "lost_sales_plain"],
                           filters=_year_range(MEASURE_YEAR)).reset_index(drop=True)


def measure(con, output: Path, unmet25: pd.DataFrame) -> dict:
    """For each estimator: level metrics, breakdowns, sold-out days and the decomposition
    (conservation checked)."""
    out = {}
    for name in ESTIMATORS:
        e = evaluate.match(_loss_2025(output, name), unmet25)
        t_top = float(e["lost_sales"].to_numpy(np.float64).sum())
        g_top = float(e["unmet_demand"].to_numpy(np.int64).sum())

        levels = {}
        for label, columns in LEVELS.items():
            o = evaluate.metrics(e, columns, "lost_sales", con)
            conservation(f"{name} {label} Σestimate", o["estimate"], t_top)
            conservation(f"{name} {label} Σunmet", o["unmet_demand"], g_top)
            levels[label] = o

        br = evaluate.breakdowns(e, con)       # the whole of 2025 together (duration runs are not cut)
        for b in evaluate.BREAKDOWNS:
            part = br[br["breakdown"] == b]
            conservation(f"{name} breakdown {b} Σestimate", part["estimate"].sum(), t_top)
            conservation(f"{name} breakdown {b} Σunmet", part["unmet_demand"].sum(), g_top)

        so = e[(e["day_state"] == "sold_out").to_numpy()]
        sold_out = {}
        for estimate in ("lost_sales", "lost_sales_plain"):
            tt = float(so[estimate].to_numpy(np.float64).sum())
            for label, columns in (("cell-day", ["date", "store_id", "product_id"]),
                                   ("store × option × week", LEVELS["store × option × week"]),
                                   ("total", [])):
                o = evaluate.metrics(so, columns, estimate, con)
                if len(so):
                    conservation(f"{name} sold_out {estimate} {label} Σestimate", o["estimate"], tt)
                sold_out[(estimate, label)] = o

        dec = evaluate.decomposition(e)
        conservation(f"{name} decomposition Σunmet", dec["unmet_demand"], g_top)
        conservation(f"{name} decomposition substituted + permanent",
                     dec["substituted"] + dec["permanent_loss"], dec["unmet_demand"])
        out[name] = {"levels": levels, "breakdowns": br, "sold_out": sold_out, "decomposition": dec,
                     "row_count": len(e), "sold_out_rows": len(so)}
        del e, so
    return out


def _metric_cell(o: dict) -> str:
    return f"{pct(o['wape']):>7s} {spct(o['bias']):>8s}"


def estimation_section(measured: dict) -> None:
    heading("ESTIMATION", f"{MEASURE_YEAR}; the estimate (loss table) ↔ the referee's unmet demand.")
    print("  WAPE = Σ|t − g| ÷ Σg · bias = Σ(t − g) ÷ Σg (+: overestimate); t and g are first summed to the "
          "level, then the difference is taken")
    print("  t = `lost_sales` (the spec's main measure; on a sold-out day the Poisson conditional excess E[D | D ≥ s] − s);"
          " g = the referee's unmet demand, a cell-day not in the referee 0")
    print("  Note (R15): the report only measures; the estimators are not tuned to the referee.")
    b = measured["simple"]
    print(f"  loss-table rows in {MEASURE_YEAR} (out_of_stock + sold_out): {s(b['row_count'])}; "
          f"sold_out {s(b['sold_out_rows'])}")

    sub("Levels")
    print(f"  {'level':26s} {'groups':>10s} {'Σg':>11s} | "
          + " | ".join(f"{NAME[a]:>6s} {'WAPE':>7s} {'bias':>8s} {'Σt':>11s}" for a in ESTIMATORS))
    for label in LEVELS:
        o0 = measured["simple"]["levels"][label]
        print(f"  {label:26s} {s(o0['groups']):>10s} {s(o0['unmet_demand']):>11s} | "
              + " | ".join(f"{'':6s} {_metric_cell(measured[a]['levels'][label])} "
                           f"{s(measured[a]['levels'][label]['estimate']):>11s}" for a in ESTIMATORS))

    sub("Breakdowns (at store × option × week level)")
    print("  day_state: the row's own state · line: the product's line · duration: the (store, SKU)'s run of"
          " consecutive stock-out days, short ≤ 3 days, long > 3")
    print("  hit: a seasonal option whose in-season STR (net sales ÷ delivered order units) is in the top"
          " tenth; other: the rest (continuity included) · channel: online (ONL) / store")
    print(f"  {'breakdown':10s} {'value':12s} {'Σg':>11s} | "
          + " | ".join(f"{NAME[a]:>6s} {'WAPE':>7s} {'bias':>8s} {'Σt':>11s}" for a in ESTIMATORS))
    table = {a: measured[a]["breakdowns"].set_index(["breakdown", "value"]) for a in ESTIMATORS}
    for k in evaluate.BREAKDOWNS:
        values = ordering.breakdown_values(k, set().union(*(table[a].loc[k].index for a in ESTIMATORS
                                                             if k in table[a].index.get_level_values(0))))
        for d in values:
            g = table["simple"].loc[(k, d), "unmet_demand"] if (k, d) in table["simple"].index else np.nan
            cells = []
            for a in ESTIMATORS:
                if (k, d) in table[a].index:
                    r = table[a].loc[(k, d)]
                    cells.append(f"{'':6s} {_metric_cell(r)} {s(r['estimate']):>11s}")
                else:
                    cells.append(f"{'':6s} {'—':>7s} {'—':>8s} {'—':>11s}")
            print(f"  {k:10s} {d[:12]:12s} {s(g):>11s} | " + " | ".join(cells))

    sub("Sold-out days: lost_sales (Poisson conditional) and lost_sales_plain (max(0, λ̂ − s)), against the referee")
    print("  lost_sales = E[D | D ≥ s] − s, D ~ Poisson(λ̂) (the main measure) · lost_sales_plain = max(0, λ̂ − s)"
          " (for comparison); s = stock before sales")
    print(f"  {'level':26s} {'measure':16s} {'Σg':>9s} | "
          + " | ".join(f"{NAME[a]:>6s} {'WAPE':>7s} {'bias':>8s} {'Σt':>9s}" for a in ESTIMATORS))
    for label in ("cell-day", "store × option × week", "total"):
        for estimate in ("lost_sales", "lost_sales_plain"):
            o0 = measured["simple"]["sold_out"][(estimate, label)]
            print(f"  {label:26s} {estimate:16s} {s(o0['unmet_demand']):>9s} | "
                  + " | ".join(f"{'':6s} {_metric_cell(measured[a]['sold_out'][(estimate, label)])} "
                               f"{s(measured[a]['sold_out'][(estimate, label)]['estimate']):>9s}"
                               for a in ESTIMATORS))


def decomposition_section(output: Path, unmet25: pd.DataFrame, measured: dict) -> None:
    heading("DECOMPOSITION", f"{MEASURE_YEAR}; the cell-days in the loss table (out_of_stock + sold_out), "
                             "matched with the referee.")
    print("  Σ unmet (referee) = Σ substituted + Σ permanent loss; a substitute sale shows in `sales` as an "
          "ordinary sale")
    print("  Σ estimate = Σ lost_sales (the spec's main measure); Σ lost_sales_plain for comparison (max(0, λ̂ − s)"
          " on a sold-out day); R15: the report only measures")
    print(f"  {'estimator':9s} {'Σ estimate':>11s} {'Σ plain':>11s} {'Σ unmet':>12s}"
          f" {'Σ substit.':>10s} {'Σ perman.':>10s} {'subst. sh.':>10s} {'perm. share':>11s}"
          f" {'est.÷unmet':>12s} {'est.÷perman.':>13s}")
    for a in ESTIMATORS:
        r = measured[a]["decomposition"]
        un = r["unmet_demand"]
        print(f"  {NAME[a]:9s} {s(r['estimate']):>11s} {s(r.get('lost_sales_plain', np.nan)):>11s} {s(un):>12s}"
              f" {s(r['substituted']):>10s} {s(r['permanent_loss']):>10s}"
              f" {pct(r['substituted'] / un if un else np.nan):>10s}"
              f" {pct(r['permanent_loss'] / un if un else np.nan):>11s}"
              f" {s(r['estimate'] / un if un else np.nan, 3):>12s}"
              f" {s(r['estimate'] / r['permanent_loss'] if r['permanent_loss'] else np.nan, 3):>13s}")

    sub("Outside the assortment: where the referee's unmet demand fell outside the estimate's coverage")
    eligible = pd.read_parquet(output / "daily.parquet", columns=["date", "store_id", "product_id"],
                               filters=_year_range(MEASURE_YEAR))
    keys = pd.read_parquet(output / prep.FILES["simple"],
                           columns=["date", "store_id", "product_id"], filters=_year_range(MEASURE_YEAR))
    c = evaluate.outside_assortment(unmet25, eligible, keys)
    del eligible, keys
    inside = c["total_units"] - c["outside_units"] - c["in_stock_units"]
    conservation("DECOMPOSITION outside assortment: inside = unmet in the loss table", inside,
                 measured["simple"]["decomposition"]["unmet_demand"])
    top = c["total_units"]
    print(f"  the referee's {MEASURE_YEAR} unmet demand: {s(top)} units ({s(c['total_rows'])} cell-days)")
    print(f"    on ineligible cell-days (outside the assortment, closed store, before launch, exited product"
          f" and the window's last days): {s(c['outside_units'])} units ({pct(c['outside_share'], 2)}),"
          f" {s(c['outside_rows'])} cell-days")
    # in stores, the days after the last full week: no next-Monday snapshot (the full-week rule)
    last_day = pd.Timestamp(pq.read_table(output / "daily.parquet", columns=["date", "store_id"],
                                          filters=[("store_id", "!=", "ONL")])
                            .column("date").to_pandas().max())
    tail = unmet25[(unmet25["date"] > last_day).to_numpy()
                   & (unmet25["store_id"].astype(str) != "ONL").to_numpy()]
    if len(tail):
        start_t = last_day + timedelta(days=1)
        print(f"      of which {s(tail['unmet_demand'].sum())} units in the window's last "
              f"{s((pd.Timestamp(f'{MEASURE_YEAR}-12-31') - last_day).days)} days ({d_(start_t)} .. "
              f"{MEASURE_YEAR}-12-31, stores; {s(len(tail))} cell-days): no next-Monday snapshot,"
              f" the full-week rule; the remaining {s(c['outside_units'] - tail['unmet_demand'].sum())} units"
              f" ({pct((c['outside_units'] - tail['unmet_demand'].sum()) / top if top else np.nan, 2)})"
              f" outside the assortment, closed store, before launch or exited product")
    print(f"    on eligible but in-stock days (not in the loss table): {s(c['in_stock_units'])} units "
          f"({pct(c['in_stock_share'], 2)}), {s(c['in_stock_rows'])} cell-days")
    print(f"    on the cell-days in the loss table (Σ unmet above): {s(inside)} units "
          f"({pct(inside / top if top else np.nan, 2)})")


# ---------------------------------------------------------------------
# LUMODA and CAUSE TREE (Simple, the whole window)
# ---------------------------------------------------------------------

def simple_full(con, output: Path) -> pd.DataFrame:
    """The Simple loss table (the whole window) + `discount_rate`, `channel` (so that the
    summary computes them once)."""
    kb = pd.read_parquet(output / prep.FILES["simple"],
                         columns=["date", "store_id", "product_id", "lost_sales", "cause"])
    return features.add(con, kb, ["discount_rate", "channel"])


def _checked_summary(kb: pd.DataFrame, level: list[str], con, chain: pd.DataFrame, name: str):
    o = lost_sales.summary(kb, level, con)
    for c in ("lost_units", "lost_value", "lost_margin"):
        conservation(f"{name} {'×'.join(level)} {c}", o[c].sum(), chain[c].iloc[0])
    return o


def lumoda_section(con, kb: pd.DataFrame, output: Path, unmet25: pd.DataFrame
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (the chain summary, `kb` + a `kind` column: operational / final stock-out)
    (the CAUSE TREE uses them)."""
    heading("LUMODA", "Lumoda's stock-driven loss with the Simple estimator (the spec's choice), "
                      "2023–2025.")
    print("  lost TRY = Σ loss × that day's ticket price (list × (1 − rate)); gross margin = Σ loss ×"
          " (ticket − cost)")
    print("  net revenue = Σ sales.revenue (clean_sales, returns included), the same year × channel; net sales"
          " units from the same source")
    chain = lost_sales.summary(kb, [], con)
    conservation("LUMODA chain units", chain["lost_units"].iloc[0], kb["lost_sales"].to_numpy(np.float64).sum())
    yc = _checked_summary(kb, ["year", "channel"], con, chain, "LUMODA")
    sales = source.clean_sales(con)
    revenue = con.execute(f"""
        select year(date) as year,
               case when store_id::varchar = 'ONL' then 'online' else 'store' end as channel,
               sum(revenue)::double as revenue, sum(units)::bigint as units
        from {sales} where date::date between date '{YEARS[0]}-01-01' and date '{YEARS[-1]}-12-31'
        group by 1, 2
    """).fetchdf()
    yc["channel"] = yc["channel"].astype(str)
    # the outer merge sorts the keys as text; the Turkish order is (year, store, online)
    t = ordering.by_year_channel(yc.merge(revenue, on=["year", "channel"], how="outer").fillna(0))
    print(f"  {'year':>5s} {'channel':7s} {'lost units':>11s} {'lost TRY':>15s} {'net revenue TRY':>16s}"
          f" {'lost÷rev.':>10s} {'gross margin TRY':>16s} {'net sales units':>15s} {'lost÷sales':>11s}")

    def row(year, channel, r):
        print(f"  {year:>5} {channel:7s} {s(r['lost_units']):>11s} {s(r['lost_value']):>15s}"
              f" {s(r['revenue']):>16s} {pct(r['lost_value'] / r['revenue'] if r['revenue'] else np.nan, 2):>10s}"
              f" {s(r['lost_margin']):>16s} {s(r['units']):>15s}"
              f" {pct(r['lost_units'] / r['units'] if r['units'] else np.nan, 2):>11s}")

    cols = ["lost_units", "lost_value", "lost_margin", "revenue", "units"]
    for year in YEARS:
        part = t[t["year"] == year]
        for channel in CHANNELS:
            r = part[part["channel"] == channel]
            row(year, channel, r[cols].sum())
        row(year, "total", part[cols].sum())
    for channel in CHANNELS:
        row("all", channel, t.loc[t["channel"] == channel, cols].sum())
    row("all", "total", t[cols].sum())
    print(f"  (millions: 2023–2025 loss {mn(chain['lost_units'].iloc[0], 2)} units, "
          f"{mn(chain['lost_value'].iloc[0])} TRY, gross margin {mn(chain['lost_margin'].iloc[0])} TRY; "
          + "; ".join(f"{year}: {mn(t.loc[t['year'] == year, 'lost_value'].sum())} TRY" for year in YEARS)
          + ")")
    _line_breakdown(con, kb, chain)
    final_total = _final_stockout(con, output, unmet25)
    kt = _operational_final(con, output, kb, chain, t, unmet25, final_total)
    return chain, kt


def _line_breakdown(con, kb: pd.DataFrame, chain: pd.DataFrame) -> None:
    sub("Per line (Simple): loss and net revenue")
    print("  line: the product's line (Collection seasonal, Basic / NOS continuity, Outlet); loss share ="
          " the line's lost TRY ÷ all lost TRY; lost÷revenue = against the same line's net revenue")
    lk = _checked_summary(kb, ["year", "line"], con, chain, "LUMODA line")
    lk["line"] = lk["line"].astype(str)
    sales = source.clean_sales(con)
    # ordered by (year, line) so that the per-line sums over years run in year order (the
    # Turkish query had no ORDER BY; its rows came in DuckDB's group order)
    revenue = con.execute(f"""
        select year(s.date) as year, u.line::varchar as line, sum(s.revenue)::double as revenue
        from {sales} s join product u on u.product_id = s.product_id
        where s.date::date between date '{YEARS[0]}-01-01' and date '{YEARS[-1]}-12-31'
        group by 1, 2 order by 1, 2
    """).fetchdf()
    for period, years in ((str(MEASURE_YEAR), (MEASURE_YEAR,)), ("2023–2025", YEARS)):
        k = lk[lk["year"].isin(years)].groupby("line")[["lost_units", "lost_value"]].sum()
        c = revenue[revenue["year"].isin(years)].groupby("line")["revenue"].sum()
        t = k.join(c, how="outer").fillna(0.0)
        top_tl = t["lost_value"].sum()
        print(f"  {period}:")
        print(f"    {'line':11s} {'lost units':>11s} {'lost TRY':>15s} {'loss share':>10s}"
              f" {'net revenue TRY':>16s} {'lost÷rev.':>10s}")
        ordered = ordering.lines(t.index, story.LINES)
        for h, r in list(t.loc[ordered].iterrows()) + [("total", t.sum())]:
            print(f"    {h:11s} {s(r['lost_units']):>11s} {s(r['lost_value']):>15s}"
                  f" {pct(r['lost_value'] / top_tl if top_tl else np.nan):>10s} {s(r['revenue']):>16s}"
                  f" {pct(r['lost_value'] / r['revenue'] if r['revenue'] else np.nan, 2):>10s}")


def _final_stockout(con, output: Path, unmet25: pd.DataFrame) -> tuple[float, int]:
    sub(f"Final stock-out ({MEASURE_YEAR}, per line): Simple's loss and the referee's unmet demand side by side")
    print("  final stock-out: the cell's (store × SKU) last in-stock opening day in the window (day_state ≠ out_of_stock;"
          " with a loss row it sold out that day) and the days AFTER it; the goods ran out and did not come"
          " back before the cell's eligible window closed (or the end of 2025); cells never opened in stock"
          " in the window are a final stock-out too (R26)")
    print("  other: the same cell was restocked later · both are the loss table's 2025 cell-days"
          " (out_of_stock + sold_out), matched with the referee (the same set as DECOMPOSITION)")
    e = evaluate.match(_loss_2025(output, "simple"), unmet25)[
        ["date", "store_id", "product_id", "lost_sales", "unmet_demand"]]
    con.register("_final_stockout", e)
    try:
        df = con.execute(f"""
            with last as (
                select store_id as m, product_id as u,
                       max(date) filter (where day_state <> 'out_of_stock') as last
                from {_parquet(output / 'daily.parquet')} group by 1, 2)
            select u.line::varchar as line,
                   case when last.last is null then 'never' when e.date >= last.last then 'final'
                        else 'other' end as kind,
                   sum(e.lost_sales) as lost, sum(e.unmet_demand)::bigint as unmet
            from _final_stockout e
            join last on last.m = e.store_id::varchar and last.u = e.product_id::varchar
            join product u on u.product_id::varchar = e.product_id::varchar
            group by 1, 2
        """).fetchdf()
    finally:
        con.unregister("_final_stockout")
    conservation("LUMODA final stock-out Σloss", df["lost"].sum(), e["lost_sales"].to_numpy(np.float64).sum())
    conservation("LUMODA final stock-out Σunmet", df["unmet"].sum(),
                 e["unmet_demand"].to_numpy(np.int64).sum())
    table = df.pivot_table(index="line", columns="kind", values=["lost", "unmet"], aggfunc="sum",
                           fill_value=0)
    for measure_ in ("lost", "unmet"):
        for kind in ("final", "other", "never"):
            if (measure_, kind) not in table.columns:
                table[(measure_, kind)] = 0
    print(f"    {'line':11s} | {'Simple final':>12s} {'other':>10s} {'final sh.':>9s} |"
          f" {'referee final':>13s} {'other':>10s} {'final sh.':>9s}")
    ordered = ordering.lines(table.index, story.LINES)
    for h, r in list(table.loc[ordered].iterrows()) + [("total", table.sum())]:
        kf, ko = r[("lost", "final")] + r[("lost", "never")], r[("lost", "other")]
        hf, ho = r[("unmet", "final")] + r[("unmet", "never")], r[("unmet", "other")]
        print(f"    {h:11s} | {s(kf):>12s} {s(ko):>10s} {pct(kf / (kf + ko) if kf + ko else np.nan):>9s} |"
              f" {s(hf):>13s} {s(ho):>10s} {pct(hf / (hf + ho) if hf + ho else np.nan):>9s}")
    never = table.sum()
    if never[("lost", "never")] or never[("unmet", "never")]:
        print(f"    (within the final stock-out, cells never opened in stock in the window: Simple "
              f"{s(never[('lost', 'never')])}, referee {s(never[('unmet', 'never')])})")
    return (float(never[("lost", "final")] + never[("lost", "never")]),
            int(never[("unmet", "final")] + never[("unmet", "never")]))


_ABSENT = np.iinfo(np.int64).max      # the cell is not in the daily table (should not happen)
_NEVER = np.iinfo(np.int64).min       # the cell never opened in stock in the window


def _last_stocked_days(con, output: Path) -> pd.DataFrame:
    """Per cell (store × SKU), the last in-stock opening day in the window
    (`day_state ≠ out_of_stock`; NaT if none)."""
    return con.execute(f"""
        select store_id as m, product_id as u, max(date) filter (where day_state <> 'out_of_stock') as last
        from {_parquet(output / 'daily.parquet')} group by 1, 2
    """).fetchdf()


def _is_final_stockout(df: pd.DataFrame, last: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per row: (is it a final stock-out, has the cell never opened in stock).

    Final stock-out: the day is the cell's last in-stock opening day or later (if that
    day is `sold_out` the cell was never restocked; an in-stock day has no loss row); a
    cell never opened in stock in the window is a final stock-out too (R26: never
    restocked inside the window)."""
    mk, mu = df["store_id"].cat.codes.to_numpy(), pd.Index(df["store_id"].cat.categories.astype(str))
    uk, uu = df["product_id"].cat.codes.to_numpy(), pd.Index(df["product_id"].cat.categories.astype(str))
    mi, ui = mu.get_indexer(last["m"].astype(str)), uu.get_indexer(last["u"].astype(str))
    ok = (mi >= 0) & (ui >= 0)
    days = np.where(last["last"].notna(), _day_no(last["last"].fillna(pd.Timestamp("1970-01-01"))), _NEVER)
    grid = np.full((len(mu), len(uu)), _ABSENT, dtype=np.int64)
    grid[mi[ok], ui[ok]] = days[ok]
    row = grid[mk, uk]
    if (row == _ABSENT).any():
        raise ConservationError(f"final stock-out: {int((row == _ABSENT).sum())} rows' cell is not in the daily table")
    never = row == _NEVER
    return (_day_no(df["date"]) >= row) | never, never


def _with_kind(df: pd.DataFrame, last: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """A shallow copy of `df` + `kind` (operational / final_stockout) and the never-in-stock mask."""
    final, never = _is_final_stockout(df, last)
    out = df.copy(deep=False)
    out["kind"] = pd.Categorical.from_codes(final.astype(np.int8),
                                            categories=["operational", "final_stockout"])
    return out, never


def _operational_final(con, output: Path, kb: pd.DataFrame, chain: pd.DataFrame, t: pd.DataFrame,
                       unmet25: pd.DataFrame, line_total: tuple[float, int]) -> pd.DataFrame:
    sub("The loss split in two: operational and final stock-out (Simple; year × channel)")
    print("  operational: the cell was restocked later in the window (a temporary stock-out) ·"
          " final stock-out: the cell's last in-stock opening day (it sold out that day) and after (potential loss)")
    print("  cells never opened in stock in the window are on the final stock-out side (R26); ÷ revenue: against"
          " the same year × channel's net revenue")
    print("  2025's final stock-out also holds cells that will be restocked after the window (2025-12-31):"
          " the data ends there")
    last = _last_stocked_days(con, output)
    kt, never = _with_kind(kb, last)
    o = _checked_summary(kt, ["year", "kind", "channel"], con, chain, "LUMODA operational/final")
    o["kind"], o["channel"] = o["kind"].astype(str), o["channel"].astype(str)
    revenue = t.set_index(["year", "channel"])["revenue"]
    for (year, channel), r in t.set_index(["year", "channel"]).iterrows():
        p = o[(o["year"] == year) & (o["channel"] == channel)]
        conservation(f"LUMODA split {year} {channel} units = year table", p["lost_units"].sum(), r["lost_units"])
        conservation(f"LUMODA split {year} {channel} TRY = year table", p["lost_value"].sum(), r["lost_value"])

    def line(label_year, label_channel, p, c):
        op, fn = p[p["kind"] == "operational"], p[p["kind"] == "final_stockout"]
        ou, ot = op["lost_units"].sum(), op["lost_value"].sum()
        fu, ft = fn["lost_units"].sum(), fn["lost_value"].sum()
        print(f"  {label_year:>5} {label_channel:7s} {s(ou):>11s} {s(ot):>15s} {pct(ot / c if c else np.nan, 2):>8s}"
              f" | {s(fu):>13s} {s(ft):>15s} {pct(ft / c if c else np.nan, 2):>8s}")

    def table(data, year_labels):
        print(f"  {'year':>5s} {'channel':7s} {'oper. units':>11s} {'oper. TRY':>15s} {'÷ rev.':>8s}"
              f" | {'final units':>13s} {'final TRY':>15s} {'÷ rev.':>8s}")
        for label, years in year_labels:
            pa = data[data["year"].isin(years)]
            ca = revenue[revenue.index.get_level_values(0).isin(years)]
            for channel in CHANNELS:
                line(label, channel, pa[pa["channel"] == channel],
                     ca[ca.index.get_level_values(1) == channel].sum())
            line(label, "total", pa, ca.sum())

    table(o, [(y_, (y_,)) for y_ in YEARS] + [("all", YEARS)])
    print(f"  (within the final stock-out, 2023–2025, cells never opened in stock in the window: "
          f"{s(kb.loc[never, 'lost_sales'].to_numpy(np.float64).sum())} units)")

    sub(f"The same split on the referee's side ({MEASURE_YEAR}, unmet demand; the loss table's cell-days)")
    print("  unmet units and TRY at ticket price (the same price rule as Simple's); Simple on the same set"
          " side by side")
    e = evaluate.match(_loss_2025(output, "simple"), unmet25)
    et, _ = _with_kind(e, last)
    h = et[["date", "store_id", "product_id", "kind"]].copy(deep=False)
    h["lost_sales"] = et["unmet_demand"].to_numpy(np.float64)
    hz = lost_sales.summary(h, [], con)
    conservation("LUMODA referee split Σ", hz["lost_units"].iloc[0],
                 e["unmet_demand"].to_numpy(np.int64).sum())
    ho = _checked_summary(h, ["kind", "channel"], con, hz, "LUMODA referee split")
    ho["kind"], ho["channel"] = ho["kind"].astype(str), ho["channel"].astype(str)
    ho["year"] = MEASURE_YEAR
    print("  referee (unmet):")
    table(ho, [(MEASURE_YEAR, (MEASURE_YEAR,))])
    print("  Simple (estimate):")
    table(o, [(MEASURE_YEAR, (MEASURE_YEAR,))])
    # cross-check: the per-line final stock-out table (the DuckDB path) must give the same totals
    conservation("LUMODA final stock-out Simple 2025 = line table",
                 o.loc[(o["year"] == MEASURE_YEAR) & (o["kind"] == "final_stockout"), "lost_units"].sum(),
                 line_total[0])
    conservation("LUMODA final stock-out referee 2025 = line table",
                 ho.loc[ho["kind"] == "final_stockout", "lost_units"].sum(), line_total[1])
    return kt


def _tree_by_kind(con, kt: pd.DataFrame, chain: pd.DataFrame, ak: pd.DataFrame) -> None:
    """R28: branch × (operational / final stock-out), Simple; 2025 and 2023–2025."""
    sub("Branch × operational / final stock-out (Simple)")
    print("  operational: the cell was restocked later in the window · final stock-out: the last in-stock"
          " opening day and after, cells never opened in stock (the split in LUMODA)")
    print("  share: of the period's whole lost TRY · final stock-out share (within the branch): of the branch's units")
    o = _checked_summary(kt, ["year", "cause", "kind"], con, chain, "CAUSE TREE branch × kind")
    o["cause"], o["kind"] = o["cause"].astype(str), o["kind"].astype(str)
    for period, years in (("2025", (MEASURE_YEAR,)), ("2023–2025", YEARS)):
        p = o[o["year"].isin(years)]
        ref = ak[ak["year"].isin(years)].groupby("cause")[["lost_units", "lost_value"]].sum()
        top_tl = p["lost_value"].sum()
        print(f"  {period}:")
        print(f"    {'branch':11s} {'oper. units':>11s} {'oper. TRY':>15s} {'share':>6s} | {'final units':>13s}"
              f" {'final TRY':>15s} {'share':>6s} | {'final sh. (br.)':>15s}")
        rows = []
        for d in cause_tree.BRANCHES:
            q = p[p["cause"] == d]
            op, fn = q[q["kind"] == "operational"], q[q["kind"] == "final_stockout"]
            vals = (op["lost_units"].sum(), op["lost_value"].sum(), fn["lost_units"].sum(), fn["lost_value"].sum())
            r = ref.reindex([d], fill_value=0.0).iloc[0]
            conservation(f"CAUSE TREE branch × kind {period} {d} units", vals[0] + vals[2], r["lost_units"])
            conservation(f"CAUSE TREE branch × kind {period} {d} TRY", vals[1] + vals[3], r["lost_value"])
            rows.append((d, *vals))
        total = ("total", *(sum(r[i] for r in rows) for i in range(1, 5)))
        for d, ou, ot, fu, ft in rows + [total]:
            note = "  not in this data" if d in ("logistics", "store") else ""
            print(f"    {d:11s} {s(ou):>11s} {s(ot):>15s} {pct(ot / top_tl if top_tl else np.nan):>6s} |"
                  f" {s(fu):>13s} {s(ft):>15s} {pct(ft / top_tl if top_tl else np.nan):>6s} |"
                  f" {pct(fu / (ou + fu) if ou + fu else np.nan):>15s}{note}")


def cause_tree_section(con, kb: pd.DataFrame, chain: pd.DataFrame) -> None:
    """If `kb` carries a `kind` column (lumoda_section), branch × operational / final
    stock-out is printed too."""
    heading("CAUSE TREE", "The cause branches of Simple's loss (cause_tree.assign_causes): every lost "
                          "cell-day in one branch.")
    print("  order: logistics → store → allocation → supply → planning; if the opportunity is before the"
          " window, unknown (separate)")
    print("  allocation: at the opportunity (the last Monday that covers the transit time) the DC held the goods ·"
          " supply: planned delivery before the opportunity, actual after · planning: the rest")
    print("  online the opportunity is the same day and the DC is online's stock: the allocation branch is empty online")
    ak = _checked_summary(kb, ["year", "cause", "channel"], con, chain, "CAUSE TREE")
    ak["cause"] = ak["cause"].astype(str)
    ak["channel"] = ak["channel"].astype(str)
    known_branches = [d for d in cause_tree.BRANCHES if d != "unknown"]
    empty_branch = {"logistics": "not in this data (fixed transit time, no delays)",
                    "store": "not in this data (no shelf / stockroom split)"}

    for period, years in (("2023–2025", YEARS), (str(MEASURE_YEAR), (MEASURE_YEAR,))):
        part = ak[ak["year"].isin(years)]
        for channel in CHANNELS + ("total",):
            p = part if channel == "total" else part[part["channel"] == channel]
            br = p.groupby("cause")[["lost_units", "lost_value"]].sum()
            br = br.reindex(list(cause_tree.BRANCHES), fill_value=0.0)
            top_a, top_t = br["lost_units"].sum(), br["lost_value"].sum()
            conservation(f"CAUSE TREE {period} {channel} branch total units", top_a, p["lost_units"].sum())
            known_a = top_a - br.loc["unknown", "lost_units"]
            known_t = top_t - br.loc["unknown", "lost_value"]
            sub(f"Tree {period}, {channel}: {s(top_a)} units, {s(top_t)} TRY")
            print(f"  {'branch':11s} {'units':>11s} {'unit share':>10s} {'TRY':>15s} {'TRY share':>9s}"
                  f"   (share: of the total without unknown)")
            for d in known_branches:
                a, tl = br.loc[d, "lost_units"], br.loc[d, "lost_value"]
                note = f"  {empty_branch[d]}" if d in empty_branch else ""
                print(f"  {d:11s} {s(a):>11s} {pct(a / known_a if known_a else np.nan):>10s} {s(tl):>15s}"
                      f" {pct(tl / known_t if known_t else np.nan):>9s}{note}")
            a, tl = br.loc["unknown", "lost_units"], br.loc["unknown", "lost_value"]
            print(f"  {'unknown':11s} {s(a):>11s} {pct(a / top_a if top_a else np.nan, 2):>10s}"
                  f" {s(tl):>15s} {pct(tl / top_t if top_t else np.nan, 2):>9s}"
                  f"   (separate; share of the whole total; opportunity before 2023-01-01, no DC record)")
    if "kind" in kb.columns:
        _tree_by_kind(con, kb, chain, ak)


# ---------------------------------------------------------------------
# Flow
# ---------------------------------------------------------------------

def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python report.py", description=__doc__.split("\n")[0])
    p.add_argument("--output", type=Path, default=prep.DEFAULT_OUTPUT,
                   help=f"prep outputs (default {prep.DEFAULT_OUTPUT})")
    p.add_argument("--db", type=Path, default=None,
                   help=f"v4 DuckDB file (default {source.DEFAULT_PATH})")
    p.add_argument("--referee", type=Path, default=referee.REFEREE_DIR,
                   help=f"referee cache (default {referee.REFEREE_DIR})")
    p.add_argument("--story", type=_story_arg, default=None, metavar="OPTION,STORE,YYYY-MM-DD",
                   help=f"story choice (default the owner's choice {','.join(STORY_CHOICE)}; "
                        "'search': story.choice's first candidate); if it is not a candidate of "
                        "the strict search, the criteria it does not meet are printed")
    return p.parse_args(argv)


def _story_arg(text: str) -> tuple[str, str, pd.Timestamp] | str:
    if text.strip() == "search":
        return "search"
    parts = [x.strip() for x in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("format: OPTION_ID,STORE_ID,YYYY-MM-DD")
    try:
        day = pd.Timestamp(parts[2])
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"cannot read the date: {parts[2]}") from e
    return parts[0], parts[1], day


def main(argv: list[str] | None = None) -> int:
    a = _parse(argv)
    missing = missing_inputs(Path(a.output), Path(a.referee))
    if missing:
        for m in missing:
            print(m, file=sys.stderr)
        return 2
    try:
        con = source.connect(a.db)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    mismatch = source_mismatch(Path(a.output), a.db)
    if mismatch:
        con.close()
        print(mismatch, file=sys.stderr)
        return 2
    start = time.perf_counter()
    try:
        unmet = referee.read(a.referee)[UNMET]
        data_section(con, a.output)
        try:
            if a.story is None:
                story_section(con, a.output, unmet, a.db, _story_arg(",".join(STORY_CHOICE)),
                              "the owner's choice, the fiction gate (R25)")
            elif a.story == "search":
                story_section(con, a.output, unmet, a.db, None)
            else:
                story_section(con, a.output, unmet, a.db, a.story)
        except LookupError as e:          # a choice by hand: unknown id or no out_of_stock size that day
            print(f"--story invalid: {e}", file=sys.stderr)
            return 2
        multipliers_section(a.output)
        unmet25 = unmet[(unmet["date"].dt.year == MEASURE_YEAR).to_numpy()].reset_index(drop=True)
        measured = measure(con, a.output, unmet25)
        estimation_section(measured)
        decomposition_section(a.output, unmet25, measured)
        del unmet, measured
        kb = simple_full(con, a.output)
        chain, kt = lumoda_section(con, kb, a.output, unmet25)
        cause_tree_section(con, kt, chain)
    finally:
        con.close()
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", info.rss)
    print(f"report: {time.perf_counter() - start:.0f} s, peak memory {peak / _GB:.2f} GB",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
