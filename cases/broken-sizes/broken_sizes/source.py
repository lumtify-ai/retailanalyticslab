"""The decision input from tables in the published v4 form (the broken-size transfer's decision moment).

Rule: this is a decision module; it touches neither the hidden truth (`perakende_veri`, the `hidden_*`
tables) nor the measurement side (`referee`, `simulation`, `metrics`, `game`, `initial_allocation.engine`).
It reads only the published tables by name, so `decision_input` takes any DuckDB connection: on path 0
the published English v4 file, on path p > 0 a temporary DuckDB built from that path's Lumoda run with
the same table names.

**Decision moment.** One decision day per season (`constants.DECISION`, a Monday). The observed event
tables (`sales`, `stock`, `purchase_order`, `store_event`) are cut to before the decision day; the Monday
stock snapshot (`stock`, `dc_stock`) is the decision day itself and is included, that day's sales are not.

**Cell.** Physical store (`constants.PHYSICAL_TYPES`) × the season's Collection SKUs (the `One Size` size
set excluded); a cell without a stock row has stock 0. The ghost rows of the `stock` table (a single
Monday snapshot of a SKU not in the store's range) are not filtered: if one falls on the decision
snapshot it is taken as it is.

**Open order** (for the sizes replenishment can close at the decision moment, spec §0 R18): units ordered
before the decision, not delivered by the decision day (`actual_delivery` empty or `>= decision`: a
delivery after the decision is not known at the decision moment, the order is open) and with a planned
delivery before the markdown day.

**Order.** Every `order by` on an id sorts it canonically (`retail_analytics.order.sql`): the Turkish
edition sorts the ids as text, and the cells' row order reaches the forecast's sums and the plan.
"""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
from retail_analytics import order
from retail_analytics import source as shared

from broken_sizes import constants

DATABASE = shared.DEFAULT_PATH
# The store events that make a store ineligible (glossary values.tsv, `store_event`)
CLOSURE, REFURBISHMENT = "closure", "refurbishment"


def connect(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """A read-only connection to the English v4 DuckDB file (the shared `source.connect`;
    `LUMODA_V4_DB` or the default)."""
    return shared.connect(path)


@dataclass(frozen=True, eq=False)
class DecisionInput:
    """A test season's decision-day input (open information only).

    `cells` [store_id, product_id, option_id, size_order, stock, dc_stock, open_orders, list_price,
    cost_price]; `sales` [store_id, product_id, date, units, revenue] raw (return rows with negative units,
    duplicate copies dropped, `date < decision`); `in_stock` [store_id, product_id, date, in_stock_days]
    (Monday snapshots `<= decision`); `stores` [store_id, name, city, region, type, eligible]; `options`
    [option_id, subcategory, category, wave, launch_date, list_price, cost_price]. `dc_stock` and
    `open_orders` are at SKU level (the DC is not split by store); every store row repeats the same value,
    so their totals multiply by the number of stores.

    `calendar` [date, is_holiday] and `promotions` [promotion_id, type, start_date, end_date,
    scope_category, scope_line, scope_region, discount_rate] are open plan information (public holidays and
    the promotion calendar are known in advance): not cut after the decision day. `promotions` is every
    row of the published `promotion` table (Black Friday, category, second item; Ruling R33), with its
    scope columns; mapping the scope to a (store, option) pair is `forecast.promotion_rates`."""
    season: str
    decision: date
    markdown: date
    exit: date
    cells: pd.DataFrame
    sales: pd.DataFrame
    in_stock: pd.DataFrame
    stores: pd.DataFrame
    options: pd.DataFrame
    calendar: pd.DataFrame
    promotions: pd.DataFrame


def season_dates(con: duckdb.DuckDBPyConnection, season: str) -> tuple[date, date]:
    """(markdown start, exit date) from the published `season` table; the season's waves carry the same two
    dates, else (or if none) `ValueError`."""
    rows = con.execute(
        "select distinct markdown_start, exit_date from season where season_code = ?", [season]).fetchall()
    if len(rows) != 1:
        raise ValueError(f"season {season!r}: no single (markdown, exit) pair in the published `season` table: {rows}")
    markdown, exit_ = rows[0]
    return pd.Timestamp(markdown).date(), pd.Timestamp(exit_).date()


# The SKUs and physical stores in scope; every query takes them as `with` (parameters: season, line, size
# set; store types). No temporary view is written to the connection; it stays read-only.
_SKU = """
    sku as (
        select product_id, option_id, size_order, list_price, cost_price
        from product where season_code = ? and line = ? and size_set <> ?)"""
_STORE = """
    st as (
        select store_id, name, city, region, type from store where type in ({types}))"""


def _prefix(types: tuple[str, ...]) -> tuple[str, list]:
    """The `with sku, st` prefix and its parameters."""
    marks = ", ".join("?" for _ in types)
    sql = "with" + _SKU + "," + _STORE.format(types=marks)
    return sql, [None, constants.LINE, constants.STANDARD_SIZE_SET, *types]


def _check_tables(con: duckdb.DuckDBPyConnection, tables: tuple[str, ...]) -> None:
    """A clear `ValueError` for a published table missing from the connection (e.g. path p's temporary
    DuckDB built incompletely)."""
    present = {r[0] for r in con.execute("select table_name from information_schema.tables").fetchall()}
    missing = [t for t in tables if t not in present]
    if missing:
        raise ValueError(f"the connection has no published table for the decision input: {missing}")


def decision_input(con: duckdb.DuckDBPyConnection, season: str) -> DecisionInput:
    """The decision-day input of `season`. The decision day from `constants.DECISION`; a season outside the
    test seasons `ValueError`, and `ValueError` if the connection has no `calendar` or `promotion` table."""
    if season not in constants.DECISION:
        raise ValueError(f"not a test season: {season!r} (valid: {constants.TEST_SEASONS})")
    _check_tables(con, ("calendar", "promotion"))
    decision = constants.DECISION[season]
    markdown, exit_ = season_dates(con, season)
    prefix, par = _prefix(constants.PHYSICAL_TYPES)
    par[0] = season

    def query(body: str, *args) -> pd.DataFrame:
        return con.execute(f"{prefix} {body}", [*par, *args]).fetchdf()

    cells = query(f"""
        , snap as (select store_id, product_id, sum(units) as units from stock where date = ? group by 1, 2),
        dc as (select product_id, sum(units) as units from dc_stock where date = ? group by 1),
        open_po as (
            select product_id, sum(units) as units from purchase_order
            where order_date < ? and (actual_delivery is null or actual_delivery >= ?)
              and planned_delivery < ?
            group by 1)
        select m.store_id, s.product_id, s.option_id, s.size_order,
               coalesce(f.units, 0)::bigint as stock, coalesce(d.units, 0)::bigint as dc_stock,
               coalesce(a.units, 0)::bigint as open_orders, s.list_price, s.cost_price
        from st m cross join sku s
        left join snap f on f.store_id = m.store_id and f.product_id = s.product_id
        left join dc d on d.product_id = s.product_id
        left join open_po a on a.product_id = s.product_id
        order by {order.sql("store_id", "m.store_id")}, {order.sql("option_id", "s.option_id")}, s.size_order""",
        decision, decision, decision, decision, markdown)

    sales = query(f"""
        select t.store_id, t.product_id, t.date, t.units, t.revenue
        from (select distinct * from sales where date < ?) t
        join sku s using (product_id) join st m using (store_id)
        order by t.date, {order.sql("store_id", "t.store_id")}, {order.sql("product_id", "t.product_id")}""",
        decision)

    in_stock = query(f"""
        select t.store_id, t.product_id, t.date, t.in_stock_days
        from stock t join sku s using (product_id) join st m using (store_id)
        where t.date <= ?
        order by t.date, {order.sql("store_id", "t.store_id")}, {order.sql("product_id", "t.product_id")}""",
        decision)

    stores = query(f"""
        select m.store_id, m.name, m.city, m.region, m.type,
               coalesce(
                   (x.opening_date is null or x.opening_date <= ?)
                   and (x.closing_date is null or x.closing_date > ?)
                   and not exists (select 1 from store_event o
                                   where o.store_id = m.store_id and o.event = '{CLOSURE}'
                                     and o.decision_date <= ?)
                   and not exists (select 1 from store_event o
                                   where o.store_id = m.store_id and o.event = '{REFURBISHMENT}'
                                     and o.decision_date <= ? and o.event_date <= ?
                                     and (o.event_end_date is null or o.event_end_date > ?)),
                   false) as eligible
        from st m join store x using (store_id)
        order by {order.sql("store_id", "m.store_id")}""", decision, decision, decision, decision, decision, decision)

    options = query(f"""
        select u.option_id, any_value(u.subcategory) as subcategory, any_value(u.category) as category,
               any_value(u.wave) as wave, min(u.launch_date) as launch_date,
               any_value(s.list_price) as list_price, any_value(s.cost_price) as cost_price
        from product u join sku s using (product_id)
        group by u.option_id
        order by {order.sql("option_id", "u.option_id")}""")

    calendar = con.execute("select date, is_holiday from calendar order by date").fetchdf()
    promotions = con.execute(f"""
        select promotion_id, type, start_date, end_date, coalesce(scope_category, '') as scope_category,
               coalesce(scope_line, '') as scope_line, coalesce(scope_region, '') as scope_region, discount_rate
        from promotion order by start_date, {order.sql("promotion_id", "promotion_id")}""").fetchdf()

    return DecisionInput(season=season, decision=decision, markdown=markdown, exit=exit_, cells=cells,
                         sales=sales, in_stock=in_stock, stores=stores, options=options, calendar=calendar,
                         promotions=promotions)
