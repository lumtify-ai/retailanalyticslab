"""What is read from the published data: the product master, the daily list record, the stock by size. The methods' knowledge comes
from here.

Every read goes through one DuckDB connection with a single thread: with its own threads DuckDB adds up rows in an order that
changes from run to run, and the last digit of a sum of money would change with it.
"""

from __future__ import annotations

from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from . import constants as c
from .constants import CATEGORY, DAY0, SEARCH


@lru_cache(1)
def connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads=1")
    return con


def sql(query: str) -> pd.DataFrame:
    return connection().execute(query).df()


def table(layer, name: str) -> str:
    """A published table as DuckDB reads it."""
    return f"'{(layer / f'{name}.parquet').as_posix()}'"


def day(date: str) -> int:
    return int((np.datetime64(date) - np.datetime64(DAY0)).astype(int))


def date(d: int) -> str:
    return str(np.datetime64(DAY0) + np.timedelta64(int(d), "D"))


def products(option_id: np.ndarray) -> pd.DataFrame:
    """The master data of the options, in the order of `option_id`."""
    u = sql(f"""SELECT option_id, any_value(name) "name", any_value(colour) colour, any_value(gender) gender, any_value(category) category,
            any_value(subcategory) subcategory, any_value(line) line, any_value(season_code) season, any_value(fabric) fabric, any_value(fit) fit,
            any_value(pattern) pattern, any_value(detail) detail, any_value(colour_code) colour_code, any_value(price_segment) segment,
            any_value(list_price) price, any_value(model_code) model, COUNT(*) size_count
        FROM {table(c.CORE, 'product')} GROUP BY 1""").set_index("option_id")
    return u.loc[option_id].reset_index()


def list_record(start: str, end: str) -> pd.DataFrame:
    """The record of the category and search lists in [start, end]. A product sold without being in a list falls into the record as
    position 1 of its search list: it is the row whose impressions do not equal the list's, `listed` = False."""
    d = sql(f"""SELECT date_diff('day', DATE '{DAY0}', CAST(date AS DATE)) "day", list_name, position::INTEGER "position", option_id, impressions,
            clicks, purchases
        FROM {table(c.CRM, 'online_list_daily')}
        WHERE (list_name LIKE '{CATEGORY}:%' OR list_name LIKE '{SEARCH}:%') AND CAST(date AS DATE) BETWEEN DATE '{start}' AND DATE '{end}'""")
    d["list_name"] = d.list_name.astype(str)
    v = d.groupby(["day", "list_name"]).impressions.agg(lambda x: x.mode().iloc[0]).rename("v").reset_index()
    d = d.merge(v, on=["day", "list_name"])
    d["listed"] = d.impressions == d.v
    return d.drop(columns="v")


def sizes_in_stock(option_id: np.ndarray, days: int) -> np.ndarray:
    """[day, option] the share of sizes in the warehouse in the morning (0–1)."""
    x = sql(f"""WITH u AS (SELECT product_id, option_id, COUNT(*) OVER (PARTITION BY option_id) n FROM {table(c.CORE, 'product')})
        SELECT date_diff('day', DATE '{DAY0}', CAST(date AS DATE)) "day", option_id, SUM((units > 0)::INTEGER) / any_value(n) in_stock
        FROM {table(c.CORE, 'dc_stock')} JOIN u USING (product_id) GROUP BY ALL""")
    out = np.zeros((days, len(option_id)))
    i = pd.Index(option_id).get_indexer(x.option_id)
    m = (x.day >= 0) & (x.day < days) & (i >= 0)
    out[x.day[m], i[m]] = x.in_stock[m]
    return out
