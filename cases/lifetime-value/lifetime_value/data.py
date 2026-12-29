"""The newcomer table (published data only).

Every customer's days are counted from the first identified purchase: day 0 is the first basket, days 1 to 364 are the **remaining
value**. Contribution = revenue − units × cost price; a return is written as a minus. `table(con, window, n)` makes what is known by
the evening of day n the features and days n+1 to 364 the outcome.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import ordering
from .constants import CORE, DATA, DISCOUNT_THRESHOLD, HORIZON

#: What is known on the evening of the first day.
BASKET = ("online", "store", "age", "gender", "pieces", "products", "amount", "contribution", "discount_share", "dearest", "category",
          "line", "segment")
#: With n > 0, the behaviour up to that day.
BEHAVIOUR = ("visits_n", "sales_n", "contribution_n", "last_n")
OUTCOME = ("remaining", "remaining_revenue", "remaining_visits")


def connect(root: Path = DATA, core: Path = CORE) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'; SET threads=6; SET preserve_insertion_order=false")
    for t in ("receipt", "receipt_line", "customer"):
        con.execute(f"CREATE VIEW {t} AS SELECT * FROM '{(Path(root) / t).as_posix()}.parquet'")
    con.execute(f"CREATE VIEW product AS SELECT * FROM '{(Path(core) / 'product').as_posix()}.parquet'")
    build_tables(con)
    return con


def build_tables(con) -> None:
    """`newcomers` (customer, first day), `first_basket` and `movement` (customer × day × sale or return; the day is counted from the
    first purchase)."""
    con.execute("""CREATE TABLE r AS SELECT CAST(substr(receipt_id, 2) AS INTEGER) AS rid, CAST(substr(customer_id, 2) AS INTEGER) AS no,
        CAST(date AS DATE) AS t, receipt_type = 'return' AS is_return, channel = 'online' AS online, store_id FROM receipt
        WHERE customer_id IS NOT NULL""")
    con.execute("""CREATE TABLE newcomers AS SELECT m.no, first_day, age, gender FROM (SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no,
            CAST(signup_date AS DATE) AS signup, age_group AS age, gender FROM customer) m
        JOIN (SELECT no, MIN(t) AS first_day FROM r WHERE NOT is_return GROUP BY 1) i ON i.no = m.no AND i.first_day = m.signup""")
    con.execute("""CREATE TABLE lines AS SELECT r.no, r.rid, date_diff('day', y.first_day, r.t) AS day_no, r.is_return, r.online, r.store_id,
            s.product_id, s.units, s.revenue::DOUBLE AS amount, s.discount_amount::DOUBLE AS discount,
            (s.revenue - s.units * u.cost_price)::DOUBLE AS contribution, u.category, u.line, u.price_segment AS segment
        FROM r JOIN newcomers y USING (no) JOIN (SELECT CAST(substr(receipt_id, 2) AS INTEGER) AS rid, product_id, units, revenue,
            discount_amount FROM receipt_line) s USING (rid) JOIN product u USING (product_id)""")
    con.execute("""CREATE TABLE movement AS SELECT no, day_no, is_return, ROUND(SUM(amount), 2) AS amount, ROUND(SUM(contribution), 2) AS contribution
        FROM lines GROUP BY 1, 2, 3""")
    con.execute("CREATE TABLE first_lines AS SELECT * FROM lines WHERE day_no = 0 AND NOT is_return")
    con.execute("DROP TABLE lines")
    # of two parts of a basket that are equally large, the one whose Turkish label sorts later names the basket (`ordering`)
    dominant = lambda k: f"""(SELECT no, arg_max({k}, (x, {ordering.sql(k, k)})) AS {k} FROM (SELECT no, {k}, ROUND(SUM(amount), 2) AS x
        FROM first_lines GROUP BY 1, 2) GROUP BY 1)"""
    con.execute(f"""CREATE TABLE first_basket AS SELECT * FROM (SELECT no, MAX(online::INTEGER) AS online,
            arg_min(store_id, ({ordering.sql('store', 'store_id')})) AS store, SUM(units)::INTEGER AS pieces,
            COUNT(DISTINCT product_id)::INTEGER AS products, ROUND(SUM(amount), 2) AS amount, ROUND(SUM(contribution), 2) AS contribution,
            SUM(discount) / NULLIF(SUM(discount) + SUM(amount), 0) AS discount_share, MAX(amount / units) AS dearest FROM first_lines GROUP BY 1)
        JOIN {dominant('category')} USING (no) JOIN {dominant('line')} USING (no) JOIN {dominant('segment')} USING (no)""")


def table(con, window: tuple[str, str], n: int = 0, horizon: int = HORIZON) -> pd.DataFrame:
    """One row for every customer who arrived in the window, in the order of `no`."""
    a, b = window
    d = con.execute(f"""SELECT y.no, y.first_day, date_trunc('week', y.first_day) AS week, y.age, y.gender, i.* EXCLUDE (no),
            COALESCE(h.visits_n, 0) AS visits_n, i.amount + COALESCE(h.sales_n, 0) AS sales_n,
            i.contribution + COALESCE(h.contribution_n, 0) AS contribution_n, COALESCE(h.last_n, 0) AS last_n,
            COALESCE(h.remaining, 0) AS remaining, COALESCE(h.remaining_revenue, 0) AS remaining_revenue,
            COALESCE(h.remaining_visits, 0) AS remaining_visits
        FROM newcomers y JOIN first_basket i USING (no) LEFT JOIN (SELECT no,
            COUNT(*) FILTER (day_no > 0 AND day_no <= {n} AND NOT is_return) AS visits_n,
            SUM(amount) FILTER ((day_no > 0 OR is_return) AND day_no <= {n}) AS sales_n,
            SUM(contribution) FILTER ((day_no > 0 OR is_return) AND day_no <= {n}) AS contribution_n,
            MAX(day_no) FILTER (day_no <= {n} AND NOT is_return) AS last_n,
            SUM(contribution) FILTER (day_no > {n} AND day_no <= {horizon}) AS remaining,
            SUM(amount) FILTER (day_no > {n} AND day_no <= {horizon}) AS remaining_revenue,
            COUNT(*) FILTER (day_no > {n} AND day_no <= {horizon} AND NOT is_return) AS remaining_visits FROM movement GROUP BY 1) h USING (no)
        WHERE y.first_day BETWEEN DATE '{a}' AND DATE '{b}' ORDER BY y.no""").df()
    money = ["sales_n", "contribution_n", "remaining", "remaining_revenue"]
    d[money] = d[money].round(2)                              # so that the order of addition does not move the last digit
    d["discount_share"] = d.discount_share.fillna(0).round(9)
    d["discounted"] = d.discount_share > DISCOUNT_THRESHOLD
    d["absent"] = (d.remaining_visits == 0).astype(np.int8)
    return d
