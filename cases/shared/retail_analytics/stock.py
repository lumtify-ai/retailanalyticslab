"""Rebuilds daily store stock from the Monday snapshot.

The `stock` table holds only the Monday-morning snapshot. The engine's daily order:
the Monday snapshot is taken before the day's movements; then arrivals
(`shipment.arrival_date = d`) and departures (`shipment.date = d`, source store) are
processed; then sales; customer returns go back to the shelf last (negative `sales`
rows). So the stock a cell (store × SKU) has for sale at the start of a day is:

    stock_before_sales(d) = S(mon) + Σ arrivals(mon..d) − Σ departures(mon..d)
                            − Σ net_sales(mon..d−1)

Each week is anchored to its own Monday snapshot; the error does not accumulate from
week to week. In a one-sided transfer (a departure with an empty `arrival_date`) stock
can go negative; every `stock_before_sales <= 0` counts as `out_of_stock`.

    out_of_stock  stock_before_sales <= 0
    sold_out      stock_before_sales > 0 and gross_sales >= stock_before_sales
                  (ran out during the day)
    in_stock      the rest

`gross_sales` is the sum of the day's positive sales rows, `net_sales` includes
returns. Sales are read through `source.clean_sales` (a duplicated row counts once).
`ONL` is not in this function (online: `daily_online`).

Eligible cell-days (only these are returned):

    a. the cell has a `stock` row on that Monday and on the next Monday (a full week;
       in the last days of the window, if the next snapshot is missing, that week
       drops);
    b. the cell is in `source.assortment_cells`;
    c. the store is open that day: `opening_date <= d`, `closing_date` empty or
       `> d`, outside a refurbishment `[event_date, event_end_date)`;
    d. `d >= product.launch_date`;
    e. the cell was not unstocked for the whole window: every Monday snapshot 0, no
       arrival and no sale (728 cells in the real v4). A product never replenished
       is an assortment decision, not a stock-out. This rule looks at the whole
       table, independent of `start` and `end`.

Memory: the result is ~22 M cell-days per year (2025); ids `category` (int32 codes),
numbers `int32`, `date` `datetime64[ns]` (8 bytes). About 26 bytes per row; the
whole three-year window (67.7 M rows) ~1.8 GB, 2025 alone 0.58 GB (measured). To
avoid pulling ids as plain text the SQL produces codes and the categories are read
separately.

Ids and their codes follow the canonical order (`order`): the rows come sorted by
date, store and SKU in the Turkish edition's order, so every number downstream equals
the Turkish edition's.
"""

from datetime import date

import duckdb
import pandas as pd

from retail_analytics import order, source

STATES = ["in_stock", "sold_out", "out_of_stock"]


def _day(g) -> date:
    return pd.Timestamp(g).date()


def _categories(con: duckdb.DuckDBPyConnection) -> tuple[list[str], list[str], list[str]]:
    """(store, product, option) category universe: the whole dimension tables, in
    canonical order. The integer codes the SQL produces index these lists, so the
    store and online tables keep their category type in `pd.concat`."""
    stores = [r[0] for r in con.execute(
        f"select store_id::varchar from store order by {order.sql('store_id', 'store_id::varchar')}"
    ).fetchall()]
    products = [r[0] for r in con.execute(
        "select product_id::varchar from product "
        f"order by {order.sql('product_id', 'product_id::varchar')}").fetchall()]
    options = [r[0] for r in con.execute(
        f"select o from (select distinct option_id::varchar as o from product) "
        f"order by {order.sql('option_id', 'o')}").fetchall()]
    return stores, products, options


def _code_tables() -> str:
    """SQL CTEs: canonical codes of stores (`sc`), products (`pc`) and options (`oc`)."""
    return f"""
        sc as (select store_id::varchar as m,
                      row_number() over (order by {order.sql('store_id', 'store_id::varchar')}) - 1
                          as code
               from store),
        pc as (select product_id::varchar as u, option_id::varchar as o,
                      row_number() over (order by {order.sql('product_id', 'product_id::varchar')})
                          - 1 as code,
                      launch_date::date as launch, exit_date::date as exit
               from product),
        oc as (select o, row_number() over (order by {order.sql('option_id', 'o')}) - 1 as code
               from (select distinct option_id::varchar as o from product))"""


def _table(raw: dict, categories: tuple[list[str], list[str], list[str]]) -> pd.DataFrame:
    """Daily table from the SQL's code columns."""
    stores, products, options = categories
    return pd.DataFrame({
        "date": raw["day"].astype("int64").astype("datetime64[D]").astype("datetime64[ns]"),
        "store_id": pd.Categorical.from_codes(raw["store"], categories=stores),
        "product_id": pd.Categorical.from_codes(raw["product"], categories=products),
        "option_id": pd.Categorical.from_codes(raw["option"], categories=options),
        "stock_before_sales": raw["stock_before_sales"].astype("int32"),
        "gross_sales": raw["gross_sales"].astype("int32"),
        "net_sales": raw["net_sales"].astype("int32"),
        "day_state": pd.Categorical.from_codes(raw["day_state"], categories=STATES),
    })


def daily_store(con: duckdb.DuckDBPyConnection, start: date, end: date) -> pd.DataFrame:
    """Daily table of the eligible store cell-days in [start, end].

    Columns: date, store_id, product_id, option_id, stock_before_sales, gross_sales,
    net_sales, day_state. Order: date, store_id, product_id (canonical)."""
    start, end = _day(start), _day(end)
    sales = source.clean_sales(con)
    assortment = source.assortment_cells(con)

    categories = _categories(con)

    raw = con.execute(f"""
        with
        {_code_tables()},
        mondays as (select unnest(generate_series(date_trunc('week', date '{start}'),
                                                  date_trunc('week', date '{end}'),
                                                  interval 7 day))::date as p),
        -- never stocked: every snapshot 0, no arrival, no sale
        never as (
            select store_id::varchar as m, product_id::varchar as u
            from stock group by 1, 2 having max(units) <= 0
            except select destination::varchar, product_id::varchar from shipment
                   where arrival_date is not null
            except select store_id::varchar, product_id::varchar from {sales}),
        cell as (
            select store_id::varchar as m, product_id::varchar as u from {assortment}
            where store_id::varchar <> 'ONL'
            except select m, u from never),
        -- full week: a snapshot on that Monday and on the next Monday
        week as (
            select h.m, h.u, a.date::date as p, a.units as s
            from stock a
            join cell h on h.m = a.store_id::varchar and h.u = a.product_id::varchar
            where a.date::date in (select p from mondays)
              and exists (select 1 from stock b
                          where b.store_id = a.store_id and b.product_id = a.product_id
                            and b.date::date = a.date::date + 7)),
        arrival as (
            select destination::varchar as m, product_id::varchar as u,
                   arrival_date::date as g, sum(units) as n
            from shipment where arrival_date is not null and destination::varchar <> 'DC'
            group by 1, 2, 3),
        departure as (
            select source::varchar as m, product_id::varchar as u, date::date as g,
                   sum(units) as n
            from shipment where source::varchar <> 'DC'
            group by 1, 2, 3),
        sold as (
            select store_id::varchar as m, product_id::varchar as u, date::date as g,
                   sum(units) as net, sum(units) filter (where units > 0) as gross
            from {sales} group by 1, 2, 3),
        refurbishment as (
            select store_id::varchar as m, event_date::date as start,
                   coalesce(event_end_date::date, date '9999-12-31') as finish
            from store_event where event::varchar = 'refurbishment'),
        grid as (
            select h.m, h.u, h.p, h.s, k::int as k, h.p + k::int as d
            from week h, range(7) t(k)
            where h.p + k::int <= date '{end}'),
        build as (
            select i.m, i.u, i.p, i.k, i.d,
                   i.s + sum(coalesce(v.n, 0)) over w - sum(coalesce(c.n, 0)) over w
                       - (sum(coalesce(a.net, 0)) over w - coalesce(a.net, 0))
                       as stock_before_sales,
                   coalesce(a.gross, 0) as gross_sales,
                   coalesce(a.net, 0) as net_sales
            from grid i
            left join arrival v on v.m = i.m and v.u = i.u and v.g = i.d
            left join departure c on c.m = i.m and c.u = i.u and c.g = i.d
            left join sold a on a.m = i.m and a.u = i.u and a.g = i.d
            window w as (partition by i.m, i.u, i.p order by i.k
                         rows between unbounded preceding and current row))
        select (build.d - date '1970-01-01')::int as day,
               sc.code as store, pc.code as product, oc.code as option,
               build.stock_before_sales::int as stock_before_sales,
               build.gross_sales::int as gross_sales,
               build.net_sales::int as net_sales,
               case when build.stock_before_sales <= 0 then 2
                    when build.gross_sales >= build.stock_before_sales then 1
                    else 0 end::tinyint as day_state
        from build
        join sc on sc.m = build.m
        join pc on pc.u = build.u
        join oc on oc.o = pc.o
        join store st on st.store_id::varchar = build.m
        where build.d between date '{start}' and date '{end}'
          and st.opening_date::date <= build.d
          and (st.closing_date is null or st.closing_date::date > build.d)
          and build.d >= pc.launch
          and not exists (select 1 from refurbishment r
                          where r.m = build.m and build.d >= r.start and build.d < r.finish)
        order by build.d, sc.code, pc.code
    """).fetchnumpy()

    return _table(raw, categories)


def daily_online(con: duckdb.DuckDBPyConnection, start: date, end: date) -> pd.DataFrame:
    """Daily table of the eligible online (`ONL`) SKU-days in [start, end].

    Online sells from the central warehouse (DC). The engine's daily order: first
    the day's DC movements (supplier deliveries, arrivals at the DC, departures from
    the DC; replenishment included), then online sales, and online returns go back
    to the DC last. `dc_stock(d)` is the morning snapshot taken BEFORE each day's
    movements. So the stock for sale is rebuilt backwards from the next morning's
    snapshot:

        stock_before_sales(d) = dc_stock(d+1) + net_sales_ONL(d)

    On delivery days the DC chain (`dc_stock(d+1) = dc_stock(d) + arrivals −
    departures − net_sales`) does not hold: the difference is the unpublished
    defective quantity (defective goods do not enter the DC). The d+1 formula
    captures this correctly by itself.

    On the last day (the last date of `dc_stock`, 2025-12-31 in v4, the end of the
    window) there is no d+1 snapshot; the forward build is used:

        stock_before_sales(d) = dc_stock(d) + Σ purchase_order.units (actual_delivery = d)
                                + Σ arrivals(destination DC, d) − Σ departures(source DC, d)

    The forward build does not know the defective quantity on a delivery day (not
    published); it can overstate that day's `stock_before_sales` by at most the
    defective quantity. This applies to the last day only. Days after the last date
    of `dc_stock` are not returned (nothing to build on).

    A SKU-day without a `dc_stock` row counts as DC stock 0 (a SKU outside its
    eligible window is not returned anyway). The state rule is the store rule:
    `stock_before_sales <= 0` out_of_stock; `gross_sales >= stock_before_sales`
    sold_out; otherwise in_stock.

    Eligible day: `launch_date <= d < exit_date` (to the end of the window if exit is
    empty). Sales are read through `source.clean_sales`. Columns and order as in
    `daily_store` (`store_id` always `ONL`); the category universe is the same too,
    so the two tables keep their category type in `pd.concat`."""
    start, end = _day(start), _day(end)
    sales = source.clean_sales(con)
    categories = _categories(con)

    raw = con.execute(f"""
        with
        {_code_tables()},
        onl as (select code from sc where m = 'ONL'),
        lastday as (select max(date::date) as g from dc_stock),
        days as (select unnest(generate_series(date '{start}', date '{end}',
                                               interval 1 day))::date as d),
        dc as (select product_id::varchar as u, date::date as g, units from dc_stock),
        sold as (
            select product_id::varchar as u, date::date as g,
                   sum(units) as net, sum(units) filter (where units > 0) as gross
            from {sales} where store_id::varchar = 'ONL' group by 1, 2),
        delivered as (
            select product_id::varchar as u, actual_delivery::date as g, sum(units) as n
            from purchase_order where actual_delivery is not null group by 1, 2),
        arrival as (
            select product_id::varchar as u, arrival_date::date as g, sum(units) as n
            from shipment where destination::varchar = 'DC' and arrival_date is not null
            group by 1, 2),
        departure as (
            select product_id::varchar as u, date::date as g, sum(units) as n
            from shipment where source::varchar = 'DC' group by 1, 2),
        build as (
            select g.d, pc.code as product, pc.o,
                   coalesce(a.net, 0) as net, coalesce(a.gross, 0) as gross,
                   case when g.d < lastday.g
                        then coalesce(dn.units, 0) + coalesce(a.net, 0)
                        else coalesce(db.units, 0) + coalesce(t.n, 0)
                             + coalesce(v.n, 0) - coalesce(c.n, 0) end as stock_before_sales
            from days g
            cross join lastday
            join pc on pc.launch <= g.d and (pc.exit is null or g.d < pc.exit)
            left join dc dn on dn.u = pc.u and dn.g = g.d + 1
            left join dc db on db.u = pc.u and db.g = g.d
            left join sold a on a.u = pc.u and a.g = g.d
            left join delivered t on t.u = pc.u and t.g = g.d
            left join arrival v on v.u = pc.u and v.g = g.d
            left join departure c on c.u = pc.u and c.g = g.d
            where g.d <= lastday.g)
        select (build.d - date '1970-01-01')::int as day,
               onl.code as store, build.product as product, oc.code as option,
               build.stock_before_sales::int as stock_before_sales,
               build.gross::int as gross_sales,
               build.net::int as net_sales,
               case when build.stock_before_sales <= 0 then 2
                    when build.gross >= build.stock_before_sales then 1 else 0 end::tinyint
                   as day_state
        from build cross join onl
        join oc on oc.o = build.o
        order by build.d, build.product
    """).fetchnumpy()

    return _table(raw, categories)
