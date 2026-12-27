"""The customer table: one row per customer on the decision day T (published CRM tables only).

The features look back `HISTORY` days from T; what comes after T is read in two outcome columns only (`later_visits`, `later_net`).
A visit = customer × day: two receipts on the same day are one visit.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .constants import DATA, HISTORY

#: The columns the methods may see. The id and the outcome columns are not among them.
FEATURES = ("visits", "silence", "sales", "returns", "return_count", "return_days", "units", "online", "visits90", "visits180",
            "sales180", "first_last", "since_first", "tenure")


def connect(root: Path = DATA) -> duckdb.DuckDBPyConnection:
    """An in-memory connection; the tables `visit` (customer × day of sales) and `refund` (customer × day of returns) are built."""
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'; SET threads=6")
    root = Path(root).as_posix()
    con.execute(f"CREATE VIEW receipt AS SELECT * FROM '{root}/receipt.parquet'")
    con.execute(f"CREATE VIEW customer AS SELECT * FROM '{root}/customer.parquet'")
    build_tables(con)
    return con


def build_tables(con) -> None:
    con.execute("""CREATE TABLE visit AS SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no, CAST(date AS DATE) t,
        SUM(revenue)::DOUBLE revenue, SUM(units)::INTEGER units, MAX((channel = 'online')::INTEGER) online
        FROM receipt WHERE receipt_type = 'sale' AND customer_id IS NOT NULL GROUP BY 1, 2""")
    con.execute("""CREATE TABLE refund AS SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no, CAST(date AS DATE) t,
        -SUM(revenue)::DOUBLE revenue FROM receipt WHERE receipt_type = 'return' AND customer_id IS NOT NULL GROUP BY 1, 2""")


def table(con, T: str, horizon: int, history: int = HISTORY) -> pd.DataFrame:
    """Every customer with at least one sales receipt in the history, in the order of `no`."""
    d = con.execute(f"""
        WITH z AS (SELECT no, COUNT(*) visits, MAX(t) last_t, MIN(t) first_t, SUM(revenue) sales, SUM(units) units, AVG(online) online,
                     SUM((t > DATE '{T}' - 90)::INTEGER) visits90, SUM((t > DATE '{T}' - 180)::INTEGER) visits180,
                     SUM(CASE WHEN t > DATE '{T}' - 180 THEN revenue ELSE 0 END) sales180
                   FROM visit WHERE t <= DATE '{T}' AND t > DATE '{T}' - {history} GROUP BY 1),
        i AS (SELECT no, COUNT(*) return_count, SUM(revenue) returned, MAX(t) last_return FROM refund
              WHERE t <= DATE '{T}' AND t > DATE '{T}' - {history} GROUP BY 1),
        s AS (SELECT no, COUNT(*) n, SUM(revenue) h FROM visit WHERE t > DATE '{T}' AND t <= DATE '{T}' + {horizon} GROUP BY 1),
        si AS (SELECT no, SUM(revenue) h FROM refund WHERE t > DATE '{T}' AND t <= DATE '{T}' + {horizon} GROUP BY 1),
        m AS (SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no, CAST(signup_date AS DATE) signup FROM customer)
        SELECT z.no, z.visits, date_diff('day', last_t, DATE '{T}') silence, sales, COALESCE(returned, 0) "returns",
               COALESCE(return_count, 0) return_count, COALESCE(date_diff('day', last_return, DATE '{T}'), 999) return_days, units, online,
               visits90, visits180, sales180, date_diff('day', first_t, last_t) first_last, date_diff('day', first_t, DATE '{T}') since_first,
               date_diff('day', signup, DATE '{T}') tenure,
               COALESCE(s.n, 0) later_visits, COALESCE(s.h, 0) - COALESCE(si.h, 0) later_net
        FROM z LEFT JOIN i USING (no) LEFT JOIN s USING (no) LEFT JOIN si USING (no) JOIN m USING (no) ORDER BY z.no""").df()
    d["net"] = d.sales - d.returns
    d["absent"] = (d.later_visits == 0).astype(np.int8)
    return d


def median_gap(con, T: str, history: int = HISTORY) -> float:
    """The chain's median gap between two consecutive visits (in the history before T)."""
    return float(con.execute(f"""SELECT MEDIAN(a) FROM (SELECT date_diff('day', LAG(t) OVER (PARTITION BY no ORDER BY t), t) a
        FROM visit WHERE t <= DATE '{T}' AND t > DATE '{T}' - {history}) WHERE a IS NOT NULL""").fetchone()[0])
