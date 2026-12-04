"""Core metrics. All of them read the `bt_*` views (universe, sales without
duplicates, stock without phantom stock; see `data.views`). The views put no date
limit: the decision boundary is written out in each query, so no row, arrival or
snapshot after the decision date changes an output.
"""
from datetime import date, timedelta

import duckdb
import pandas as pd

from .parameters import Parameters


def rates(con: duckdb.DuckDBPyConnection, decision: date, window_weeks: int) -> pd.DataFrame:
    """Mean net sales of the in-stock weeks (option level). A week without stock does
    not dilute the mean; returns (negative units) are netted. Window
    `[decision − window_weeks, decision)`: the decision day and after are outside."""
    start = decision - timedelta(weeks=window_weeks)
    return con.execute(
        """
        with stocked as (
            select st.date as week, st.store_id, u.option_id
            from bt_stock st join product u using (product_id)
            where st.date >= ? and st.date < ?
            group by 1, 2, 3
            having sum(st.units) > 0
        ),
        weekly_sales as (
            select date_trunc('week', s.date) as week, s.store_id, u.option_id,
                   sum(s.units) as units
            from bt_sales s join product u using (product_id)
            where s.date >= ? and s.date < ?
            group by 1, 2, 3
        )
        select k.store_id, k.option_id,
               coalesce(sum(hs.units), 0)::double / count(*) as rate
        from stocked k
        left join weekly_sales hs
          on hs.week = k.week and hs.store_id = k.store_id and hs.option_id = k.option_id
        group by 1, 2
        """,
        [start, decision, start, decision],
    ).df()


def stock_snapshot(con, decision: date) -> pd.DataFrame:
    """The snapshot on the decision date (`date = decision`), option level, stock > 0."""
    return con.execute(
        """
        select st.store_id, u.option_id, sum(st.units) as units
        from bt_stock st join product u using (product_id)
        where st.date = ?
        group by 1, 2
        having sum(st.units) > 0
        """,
        [decision],
    ).df()


def broken(con, decision: date) -> pd.DataFrame:
    """Total stock > 0 while at least one of the core sizes (size order 2-4) is zero."""
    return con.execute(
        """
        select st.store_id, u.option_id
        from bt_stock st join product u using (product_id)
        where st.date = ?
        group by 1, 2
        having sum(st.units) > 0
           and count(*) filter (where st.units = 0 and u.size_order in (2, 3, 4)) > 0
        """,
        [decision],
    ).df()


def covers(con, decision: date, p: Parameters) -> pd.DataFrame:
    stock = stock_snapshot(con, decision)
    rate = rates(con, decision, p.rate_window_weeks)
    df = stock.merge(rate, on=["store_id", "option_id"], how="left")
    df["rate"] = df["rate"].fillna(0.0)
    df["cover"] = df.apply(
        lambda s: s.units / s.rate if s.rate > 0 else p.large_cover, axis=1
    )
    return df


def sell_through(con, decision: date) -> pd.DataFrame:
    """Cumulative sales/shipped ratio: shipped = shipments arriving `≤ decision`,
    sales `< decision`. The Monday stock snapshot is taken before that day's sales;
    the decision day's sales are not known at the decision (ruling R6). An arrival on
    the decision day is goods in known to arrive (as in cooling, ruling R7). STR is
    a report and article number only; it does not enter the solver."""
    return con.execute(
        """
        with shipped as (
            select sv.store_id, u.option_id, sum(sv.units) as shipped_units
            from bt_shipment sv join product u using (product_id)
            where sv.date <= ?
            group by 1, 2
        ),
        net_sales as (
            select s.store_id, u.option_id, sum(s.units) as sold_units
            from bt_sales s join product u using (product_id)
            where s.date < ?
            group by 1, 2
        )
        select shipped.store_id, shipped.option_id,
               coalesce(net_sales.sold_units, 0)::double / shipped.shipped_units as sell_through
        from shipped
        left join net_sales using (store_id, option_id)
        where shipped.shipped_units > 0
        """,
        [decision, decision],
    ).df()
