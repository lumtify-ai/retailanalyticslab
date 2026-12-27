"""The referee: reads the hidden record. Only the measuring modules (`analysis`, `reasons`) call it; the methods do not see it."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .constants import DAY0, REFEREE


def day(t: str) -> int:
    return (date.fromisoformat(t) - date.fromisoformat(DAY0)).days


def attach(con, root=None) -> None:
    root = REFEREE if root is None else root
    con.execute(f"CREATE VIEW r_customer AS SELECT * FROM '{(root / 'customer.parquet').as_posix()}' WHERE no > 0")
    con.execute(f"CREATE VIEW r_receipt AS SELECT * FROM '{(root / 'receipt.parquet').as_posix()}'")
    con.execute(f"CREATE VIEW r_empty AS SELECT * FROM '{(root / 'empty_visit.parquet').as_posix()}'")


def verify(con) -> dict:
    """The hidden record's identified receipts equal the published ones at the level of (customer, day, channel, type); if not, it stops."""
    difference = con.execute(f"""
        WITH y AS (SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no, date_diff('day', DATE '{DAY0}', CAST(date AS DATE)) AS day,
                     (channel = 'online')::INTEGER AS channel, (receipt_type = 'return')::INTEGER AS type, COUNT(*) AS n
                   FROM receipt WHERE customer_id IS NOT NULL GROUP BY ALL),
        h AS (SELECT no, day, channel::INTEGER AS channel, type::INTEGER AS type, COUNT(*) AS n FROM r_receipt
              WHERE card AND day BETWEEN {day('2023-01-01')} AND {day('2025-12-31')} GROUP BY ALL)
        SELECT COUNT(*) FROM y FULL JOIN h USING (no, day, channel, type) WHERE y.n IS DISTINCT FROM h.n""").fetchone()[0]
    n = con.execute("SELECT (SELECT COUNT(*) FROM receipt WHERE customer_id IS NOT NULL), (SELECT COUNT(*) FROM customer), "
                    "(SELECT COUNT(*) FROM r_customer)").fetchone()
    if difference or n[1] != n[2]:
        raise RuntimeError(f"the hidden record does not match the published one: {difference} differences, customers {n[1]} / {n[2]}")
    return {"receipts": n[0], "customers": n[1], "differences": difference}


def add(con, d: pd.DataFrame, T: str, horizon: int) -> pd.DataFrame:
    """`churned` (churn day ≤ T), `will_churn` (T < churn ≤ T + horizon), `came_without_card` (a sales receipt with no card in the
    horizon), `informed` (the probability of not coming, with the hidden information)."""
    g = day(T)
    h = con.execute(f"""SELECT m.no, churn_day, card_probability, visit_rate, churn_p, home_closed, COALESCE(k.n, 0) no_card
        FROM r_customer m LEFT JOIN (SELECT no, COUNT(*) n FROM r_receipt WHERE NOT card AND type = 0 AND no > 0
             AND day > {g} AND day <= {g + horizon} GROUP BY 1) k USING (no) ORDER BY m.no""").df().set_index("no").loc[d.no]
    d = d.copy()
    cd = h.churn_day.to_numpy()
    d["churned"] = (cd >= 0) & (cd <= g)
    d["will_churn"] = (cd > g) & (cd <= g + horizon)
    d["came_without_card"] = h.no_card.to_numpy() > 0
    d["informed"] = np.where(d.churned, 1.0, absence(h.churn_p.to_numpy(float), h.visit_rate.to_numpy(float),
                                                     d.online.to_numpy(float), h.card_probability.to_numpy(float), horizon))
    return d


def absence(churn_p, rate, online, card, horizon) -> np.ndarray:
    """The generator's rule: at the start of each month the customer leaves with churn_p, and in a month survived makes rate/12 visits;
    the share seen with an identity is online + with a card."""
    months = round(horizon / 30.4)
    h = rate / 12 * (online + (1 - online) * card)
    p, alive = np.zeros_like(h), np.ones_like(h)
    for m in range(months):
        p += alive * churn_p * np.exp(-h * m)
        alive = alive * (1 - churn_p)
    return p + alive * np.exp(-h * months)
