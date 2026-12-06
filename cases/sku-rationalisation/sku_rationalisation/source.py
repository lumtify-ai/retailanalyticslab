"""The decision-moment data door (spec §3, §4): the arms read only through this module, only the data
before `t`.

    t = decision_day(con, "AW24")            # the day the season's first initial order was placed
    candidates(con, "AW24")                  # the season's Collection options + planned units
    history(con, t)                          # the Collection options launched before t (+ prices)
    stockout_events(con, t)                  # Collection option × store × day state
    group_states(con, t)                     # the same for every line (the demand-transfer peer set)
    daily_sales(con, t)                      # option × store × day gross sales (the demand-transfer input)

**The decision-moment rule.** `history`, `stockout_events`, `group_states` and `daily_sales` see no sale,
stock snapshot or shipment arrival on or after `t`: neither its value nor its existence
(`tests/test_decision_moment.py` corrupts them and the output stays exactly the same). The door does this
on a cursor (`con.cursor()`) by creating temporary views named `sales`, `stock`, `shipment` and
`purchase_order` that show the rows before `t`; the shared library's `clean_sales` and `stock.daily_store`
read these views under the same names (their own rules do not change). Nothing temporary is written to the
caller's connection. Open seasons are seen as they stood at `t`. If `t` is a Monday the snapshot of `t`'s
morning is outside too: `daily_store` needs the next Monday's snapshot for a week, so the last week before
`t` (t−7 .. t−1) is not in the day states. A shipment arriving after `t` looks "not yet arrived" (empty
arrival).

**The one exception: `candidates`.** The `plan_units` of the played season's options (Lumoda's initial
order units, `purchase_order` type `initial`) are read whatever the record date: even if the record day is
after `t` the units are the plan itself and are known at the decision moment (spec §4). `candidates` never
touches the sales and stock tables. `decision_day` looks at `purchase_order` for the same reason (it is the
definition of the day).

**A closed season.** `closed` means the option's exit date is strictly before `t` (a season whose exit is
exactly `t` is counted open, with caution; the same as `prepare.closed_seasons`). Outlet transfers keep
bringing sales after the exit; `history` counts every sale before `t`, `days_t` is the number of days from
launch to `min(t, exit)` (the Collection sales window).

**The option-level day state** (`stockout_events`): the shared library's SKU cell-day state reduced to
option × store × day: `in_stock` if any size is `in_stock`, else `sold_out` if any is `sold_out`, else
`out_of_stock` (whether the option is on the shelves in that store). Only Collection options
(`group_states`: every line, with a `line` column; the SKU computation and its time are the same: ~1–2
min) and only stores (no `ONL`; online's stock is a separate job of the DC). The window is the
`HISTORY_DAYS` days before `t` (a year: one turn of the seasons); `days=` changes it.

Rows come in canonical order (`ordering`): sorted by option id, or by (day, store, option), in the
Turkish edition's order.

A decision module: it imports neither `perakende_veri` nor the measurement modules and does not touch the
hidden truth (`lam`, `truth`, `hidden_*`, `SUBSTITUTION_SHARE`).
"""

from datetime import date

import duckdb
import pandas as pd
from retail_analytics import source as shared_source
from retail_analytics import stock

from sku_rationalisation import constants, ordering

HISTORY_DAYS = 365
_RANK = {"in_stock": 0, "sold_out": 1, "out_of_stock": 2}
_NAME = {v: k for k, v in _RANK.items()}
_OPTION = ordering.sql("option_id", "option_id")


def _season(season: str) -> str:
    if season not in constants.GAME_SEASONS:
        raise ValueError(f"the season must be one of {constants.GAME_SEASONS}: {season!r}")
    return season


def _day(t) -> date:
    return pd.Timestamp(t).date()


def _gate(con: duckdb.DuckDBPyConnection, t: date) -> duckdb.DuckDBPyConnection:
    """A cursor showing the rows before `t`: temporary views named `sales`, `stock`, `shipment` and
    `purchase_order` (the temporary catalogue is searched first); a shipment arriving on or after `t` has an
    empty arrival."""
    c = con.cursor()
    main = f'"{c.execute("select current_database()").fetchone()[0]}".main'   # so a temp view does not see itself
    c.execute(f"create or replace temp view sales as select * from {main}.sales where date < date '{t}'")
    c.execute(f"create or replace temp view stock as select * from {main}.stock where date < date '{t}'")
    c.execute(f"""create or replace temp view shipment as
                  select * replace (case when arrival_date < date '{t}' then arrival_date end as arrival_date)
                  from {main}.shipment where date < date '{t}'""")
    c.execute(f"create or replace temp view purchase_order as select * from {main}.purchase_order "
              f"where order_date < date '{t}'")
    return c


# ---------------------------------------------------------------------------
# The decision moment and the candidates
# ---------------------------------------------------------------------------


def decision_day(con: duckdb.DuckDBPyConnection, season: str) -> date:
    """The earliest initial order day of the season's Collection options (AW24 2024-01-15, SS25
    2024-07-08)."""
    _season(season)
    d = con.execute("""
        select min(o.order_date)::date
        from purchase_order o join product p on p.product_id = o.product_id
        where o.type = 'initial' and p.line = 'Collection' and p.season_code = ?""", [season]).fetchone()[0]
    if d is None:
        raise ValueError(f"{season}: no Collection initial order")
    return d


def candidates(con: duckdb.DuckDBPyConnection, season: str) -> pd.DataFrame:
    """The season's Collection options: `option_id, subcategory, price_segment, category, cost_price,
    list_price, plan_units` (sorted by `option_id`). `plan_units` = the initial order units of the option's
    SKUs; the record day may be after the decision moment (module note: the one exception)."""
    _season(season)
    return con.execute(f"""
        with o as (
            select option_id::varchar as option_id, any_value(subcategory) as subcategory,
                   any_value(price_segment) as price_segment, any_value(category) as category,
                   any_value(cost_price) as cost_price, any_value(list_price) as list_price
            from product where line = 'Collection' and season_code = ? group by 1),
        p as (
            select option_id::varchar as option_id, sum(units)::bigint as plan_units
            from purchase_order where type = 'initial' group by 1)
        select o.*, coalesce(p.plan_units, 0)::bigint as plan_units
        from o left join p using (option_id) order by {_OPTION}""", [season]).df()


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------


def history(con: duckdb.DuckDBPyConnection, t) -> pd.DataFrame:
    """The Collection options launched before `t`: `option_id, season_code, subcategory, price_segment,
    cost_price, list_price, plan_units, sales_units_t, revenue_t, days_t, closed`. Sales through
    `clean_sales`, only `date < t` (net units, returns included; revenue the sum of `revenue`; ONL
    included). `plan_units` from the initial orders placed before `t` (NA if none: seasons ordered before
    the window, such as AW22; only the tail of their sales is visible, the consumers filter them). The
    price and class columns from the product card (the `model`'s margin and demand ratio). Order: launch,
    `option_id`."""
    t = _day(t)
    c = _gate(con, t)
    try:
        sales = shared_source.clean_sales(c)
        return c.execute(f"""
            with o as (
                select option_id::varchar as option_id, any_value(season_code) as season_code,
                       any_value(subcategory) as subcategory, any_value(price_segment) as price_segment,
                       any_value(cost_price) as cost_price, any_value(list_price) as list_price,
                       min(launch_date)::date as launch, max(exit_date)::date as exit
                from product where line = 'Collection' group by 1
                having min(launch_date)::date < date '{t}'),
            p as (select option_id::varchar as option_id, sum(units)::bigint as plan_units
                  from purchase_order where type = 'initial' group by 1),
            s as (select p.option_id::varchar as option_id, sum(a.units)::bigint as sales_units_t,
                         sum(a.revenue) as revenue_t
                  from {sales} a join product p on p.product_id::varchar = a.product_id::varchar group by 1)
            select o.option_id, o.season_code, o.subcategory, o.price_segment, o.cost_price,
                   o.list_price, p.plan_units::bigint as plan_units,
                   coalesce(s.sales_units_t, 0)::bigint as sales_units_t,
                   coalesce(s.revenue_t, 0.0) as revenue_t,
                   date_diff('day', o.launch, least(date '{t}', o.exit))::int as days_t,
                   (o.exit < date '{t}') as closed
            from o left join p using (option_id) left join s using (option_id)
            order by o.launch, {ordering.sql('option_id', 'o.option_id')}""").df().astype({"plan_units": "Int64"})
    finally:
        c.close()


# ---------------------------------------------------------------------------
# Stock-out events
# ---------------------------------------------------------------------------


def stockout_events(con: duckdb.DuckDBPyConnection, t, days: int = HISTORY_DAYS) -> pd.DataFrame:
    """Collection option × store × day state in the `days` days before `t` (module note):
    `store_id, option_id, subcategory, price_segment, day, day_state`. Eligible cell-days by the
    `stock.daily_store` rule; order `day, store_id, option_id`."""
    d = _day_states(con, t, days, collection_only=True)
    return d[["store_id", "option_id", "subcategory", "price_segment", "day", "day_state"]]


def group_states(con: duckdb.DuckDBPyConnection, t, days: int = HISTORY_DAYS) -> pd.DataFrame:
    """`stockout_events` for every line (Collection of every season, Basic, NOS, Outlet):
    `store_id, option_id, line, subcategory, price_segment, day, day_state`. This is the demand-transfer
    peer set: every option of the same (store, subcategory, price segment) group can take sales by
    substitution (spec §3); without knowing which was in stock that day the peers' change in sales cannot
    be told apart from A's. The same door (strictly `< t`), the same eligible cell-day rule; order
    `day, store_id, option_id`."""
    return _day_states(con, t, days, collection_only=False)


def _day_states(con: duckdb.DuckDBPyConnection, t, days: int, collection_only: bool) -> pd.DataFrame:
    t = _day(t)
    start = t - pd.Timedelta(days=days)
    c = _gate(con, t)
    try:
        g = stock.daily_store(c, start, t - pd.Timedelta(days=1))
        condition = "where line = 'Collection'" if collection_only else ""
        opt = c.execute(f"""
            select option_id::varchar as option_id, any_value(line) as line,
                   any_value(subcategory) as subcategory, any_value(price_segment) as price_segment
            from product {condition} group by 1""").df().set_index("option_id")
    finally:
        c.close()
    g = g[g["option_id"].astype(str).isin(opt.index)]
    code = g["day_state"].astype(str).map(_RANK).astype("int8")
    e = pd.DataFrame({"store_id": g["store_id"].astype(str).to_numpy(),
                      "option_id": g["option_id"].astype(str).to_numpy(),
                      "day": g["date"].to_numpy(), "code": code.to_numpy()})
    e["_s"] = ordering.rank("store_id", e["store_id"])
    e["_o"] = ordering.rank("option_id", e["option_id"])
    d = e.groupby(["day", "_s", "_o"], sort=True, as_index=False).agg(
        store_id=("store_id", "first"), option_id=("option_id", "first"), code=("code", "min"))
    d["day_state"] = d["code"].map(_NAME)
    d = d.join(opt[["line", "subcategory", "price_segment"]], on="option_id")
    columns = ["store_id", "option_id", "line", "subcategory", "price_segment", "day", "day_state"]
    return d[columns].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Daily sales (the demand-transfer input)
# ---------------------------------------------------------------------------


def daily_sales(con: duckdb.DuckDBPyConnection, t, days: int = HISTORY_DAYS) -> pd.DataFrame:
    """Store × option × day gross sales units in the `days` days before `t`: `store_id, option_id,
    subcategory, price_segment, day, units`. Every line (Basic, NOS and Outlet take substitute sales too;
    spec §3), only stores (no `ONL`), `clean_sales` (a duplicated row counts once), only positive rows (a
    return arrives late and shows the day of the return, not the demand of the day it was sold). Order
    `day, store_id, option_id`."""
    t = _day(t)
    start = t - pd.Timedelta(days=days)
    c = _gate(con, t)
    try:
        sales = shared_source.clean_sales(c)
        d = c.execute(f"""
            select * from (
                select a.store_id::varchar as store_id, p.option_id::varchar as option_id,
                       any_value(p.subcategory) as subcategory, any_value(p.price_segment) as price_segment,
                       a.date::date as day, sum(a.units)::bigint as units
                from {sales} a join product p on p.product_id::varchar = a.product_id::varchar
                where a.units > 0 and a.store_id::varchar <> 'ONL' and a.date >= date '{start}'
                group by a.store_id::varchar, p.option_id::varchar, a.date::date)
            order by day, {ordering.sql('store_id', 'store_id')}, {_OPTION}""").df()
    finally:
        c.close()
    d["day"] = pd.to_datetime(d["day"])
    return d.astype({"units": "int64"})
