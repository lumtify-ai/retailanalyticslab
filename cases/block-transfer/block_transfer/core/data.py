"""Connection to the v4 data, the decision date and the universe (spec §3.1).

The connection and the dirty-record filters live in the shared library
(`retail_analytics.source`); this module does the case's three jobs:

    connect        read-only connection to the published v4 file
    decision_date  the season's last stock snapshot before markdown whose forward
                   window is filled
    views          the `bt_*` temporary views: universe + clean sales + stock without
                   phantom stock

The views PUT NO DATE LIMIT: rows, arrivals and snapshots after the decision date
are visible too. The decision boundary is each query's own job (task 4).
"""
from datetime import date
from pathlib import Path

import duckdb
from retail_analytics import source


def connect(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Read-only connection to the v4 DuckDB file (default path if none; a clear error if missing)."""
    return source.connect(path)


def decision_date(con: duckdb.DuckDBPyConnection, season_code: str = "AW25",
                  measure_weeks: int = 8) -> date:
    """The decision date: among the `stock` snapshot dates

    - with `calendar.season_code = season_code`,
    - before the season's `markdown_start` (the three waves share one markdown
      start; being before any of them is enough and the earliest is taken),
    - whose date plus `measure_weeks` weeks still fits within the data's last
      snapshot (`max(stock.date)`),

    the latest date. `ValueError` if there is none."""
    result = con.execute(
        """
        with snapshots as (select distinct date from stock),
        boundary as (select min(markdown_start) as markdown from season where season_code = ?),
        last as (select max(date) as last_snapshot from stock)
        select max(f.date)
        from snapshots f
        join calendar k on k.date = f.date and k.season_code = ?
        cross join boundary cross join last
        where f.date < boundary.markdown
          and f.date + to_weeks(?::integer) <= last.last_snapshot
        """,
        [season_code, season_code, measure_weeks],
    ).fetchone()[0]
    if result is None:
        raise ValueError(
            f"no decision date for {season_code}: no stock snapshot before markdown with a "
            f"filled {measure_weeks}-week forward window."
        )
    return result.date() if hasattr(result, "date") else result


def views(con: duckdb.DuckDBPyConnection, decision: date) -> None:
    """Builds the `bt_store`, `bt_stock`, `bt_sales`, `bt_shipment` temporary views.

    bt_store     physical stores (not ONL), open on `decision` (opened, not closed)
                 and not being refurbished; columns `store_id`, `type`
    bt_stock     `stock` ∩ assortment cells (phantom stock drops) ∩ `bt_store`
    bt_sales     sales without duplicates ∩ `bt_store`
    bt_shipment  `date` = arrival date, `store_id` = destination; in transit
                 (empty arrival date) drops; only shipments to `bt_store`
    """
    day = f"timestamp '{decision.isoformat()}'"   # a view definition takes no parameters; typed date, safe
    assortment = source.assortment_cells(con)
    clean_sales = source.clean_sales(con)
    con.execute(
        f"""
        create or replace temp view bt_store as
        select m.store_id, m.type from store m
        where m.store_id <> 'ONL'
          and m.opening_date <= {day}
          and (m.closing_date is null or m.closing_date > {day})
          and not exists (select 1 from store_event o
                          where o.store_id = m.store_id and o.event = 'refurbishment'
                            and o.event_date <= {day}
                            and (o.event_end_date is null or {day} < o.event_end_date))
        """
    )
    con.execute(
        f"""
        create or replace temp view bt_stock as
        select s.date, s.store_id, s.product_id, s.units
        from stock s
        join {assortment} c on c.store_id = s.store_id and c.product_id = s.product_id
        join bt_store m on m.store_id = s.store_id
        """
    )
    con.execute(
        f"""
        create or replace temp view bt_sales as
        select s.date, s.store_id, s.product_id, s.units
        from {clean_sales} s
        join bt_store m on m.store_id = s.store_id
        """
    )
    con.execute(
        """
        create or replace temp view bt_shipment as
        select v.arrival_date as date, v.destination as store_id, v.product_id, v.units, v.type
        from shipment v
        join bt_store m on m.store_id = v.destination
        where v.arrival_date is not null
        """
    )
