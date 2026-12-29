"""The referee: reads the hidden record (the one the Customer Churn case extracts). Only `analysis` calls it; the methods do not
see it."""

from __future__ import annotations

from datetime import date

import pandas as pd

from . import constants
from .constants import DAY0

HIDDEN = ("archetype", "visit_rate", "churn_p", "card_probability")


def day(t: str) -> int:
    return (date.fromisoformat(t) - date.fromisoformat(DAY0)).days


def attach(con, root=None) -> None:
    root = constants.REFEREE if root is None else root
    con.execute(f"CREATE VIEW r_customer AS SELECT * FROM '{(root / 'customer.parquet').as_posix()}' WHERE no > 0")
    con.execute(f"CREATE VIEW r_receipt AS SELECT * FROM '{(root / 'receipt.parquet').as_posix()}'")


def verify(con) -> dict:
    """The hidden record's identified receipts equal the published ones at the level of (customer, day, channel, type); if not, it
    stops."""
    difference = con.execute(f"""
        WITH y AS (SELECT no, date_diff('day', DATE '{DAY0}', t) AS day, online::INTEGER AS channel, is_return::INTEGER AS type, COUNT(*) AS n
                   FROM r GROUP BY ALL),
        h AS (SELECT no, day, channel::INTEGER AS channel, type::INTEGER AS type, COUNT(*) AS n FROM r_receipt
              WHERE card AND day BETWEEN {day('2023-01-01')} AND {day('2025-12-31')} GROUP BY ALL)
        SELECT COUNT(*) FROM y FULL JOIN h USING (no, day, channel, type) WHERE y.n IS DISTINCT FROM h.n""").fetchone()[0]
    n = con.execute("SELECT COUNT(*) FROM r").fetchone()[0]
    if difference:
        raise RuntimeError(f"the hidden record does not match the published one: {difference} differences")
    return {"receipts": n, "difference": difference}


def add(con, d: pd.DataFrame) -> pd.DataFrame:
    h = con.execute(f"SELECT no, {', '.join(HIDDEN)} FROM r_customer").df()
    return d.merge(h, on="no", how="left", validate="1:1")


def visibility(con, window: tuple[str, str]) -> dict:
    """How many of those who look new had come without a card before; how many of the sales visits of the next 364 days are on
    record. By the channel of the first purchase."""
    a, b = window
    d = con.execute(f"""SELECT channel, COUNT(*) AS n, AVG((before > 0)::INTEGER) AS before, SUM(recorded) / SUM(everything) AS visible FROM (
          SELECT y.no, ANY_VALUE(i.online) AS channel, COUNT(*) FILTER (h.day < y.d0) AS before,
                 COUNT(DISTINCT h.day) FILTER (h.day > y.d0 AND h.day <= y.d0 + 364) AS everything,
                 COUNT(DISTINCT h.day) FILTER (h.card AND h.day > y.d0 AND h.day <= y.d0 + 364) AS recorded
          FROM (SELECT no, date_diff('day', DATE '{DAY0}', first_day) AS d0 FROM newcomers WHERE first_day BETWEEN DATE '{a}' AND DATE '{b}') y
          JOIN first_basket i USING (no) JOIN r_receipt h ON h.no = y.no AND h.type = 0 GROUP BY 1) GROUP BY 1 ORDER BY 1""").df()
    return {("online" if r.channel else "store"): {"n": int(r.n), "before": float(r.before), "visible": float(r.visible)} for r in d.itertuples()}
