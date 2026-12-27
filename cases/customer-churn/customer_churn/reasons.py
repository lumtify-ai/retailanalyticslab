"""Why they leave: the returns fallacy and the stores that closed. The referee's columns are there for comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .referee import day

#: The groups of a closure, in the order the Turkish edition prints them (its names sort this way).
GROUPS = ("same_city", "closed", "other_cities")
HELD = (("visits", ["zg"]), ("visits, channel", ["zg", "kg"]), ("visits, channel, last_visit", ["zg", "kg", "sg"]))


def returns(d: pd.DataFrame) -> dict:
    """The share not coming among those who returned something and those who did not: raw, by number of visits, and the gap with
    things held fixed (weight = the distribution of those who returned)."""
    d = d.assign(returner=d.return_count > 0, zg=d.visits.clip(upper=8), sg=(d.silence // 60).clip(upper=5),
                 kg=np.select([d.online == 0, d.online == 1], [0, 2], 1), churner=d.churned | d.will_churn)
    o = {"raw": {}, "group": [], "held": {}}
    for s in ("absent", "churner"):
        o["raw"][s] = {str(bool(k)): float(v) for k, v in d.groupby("returner")[s].mean().items()}
    o["raw"]["people"] = {str(bool(k)): int(v) for k, v in d.groupby("returner").size().items()}
    o["raw"]["visits"] = {str(bool(k)): float(v) for k, v in d.groupby("returner").visits.mean().items()}
    for z, g in d.groupby("zg"):
        row = {"visits": int(z)}
        for f, h in g.groupby("returner"):
            row |= {f"people_{int(f)}": len(h), f"absent_{int(f)}": float(h.absent.mean()), f"churner_{int(f)}": float(h.churner.mean())}
        o["group"].append(row)
    for name, columns in HELD:
        o["held"][name] = {s: held_gap(d, columns, "returner", s) for s in ("absent", "churner")}
    return o


def held_gap(d: pd.DataFrame, columns, arm: str, outcome: str) -> float:
    g = d.groupby([*columns, arm])[outcome].agg(["mean", "size"]).unstack(arm)
    g = g.dropna()
    w = g["size"][True]
    return float(((g["mean"][True] - g["mean"][False]) * w).sum() / w.sum())


def closure(con, store: str, event: str, cities: dict) -> list[dict]:
    """Customers whose most visited store in the 365 days before the closure was `store`, those in the same city and the rest: the
    365 days after."""
    g = day(event)
    same = [m for m, s in cities.items() if s == cities[store] and m not in (store, "ONL")]
    d = con.execute(f"""
        WITH f AS (SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no, store_id, COUNT(*) n, MAX(CAST(date AS DATE)) last_t FROM receipt
                   WHERE receipt_type = 'sale' AND customer_id IS NOT NULL AND channel = 'store'
                     AND CAST(date AS DATE) < DATE '{event}' AND CAST(date AS DATE) >= DATE '{event}' - 365 GROUP BY 1, 2),
        e AS (SELECT no, ARG_MAX(store_id, (n, last_t, store_id)) home FROM f GROUP BY 1),
        g AS (SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no, MAX((channel = 'online')::INTEGER) onl, MAX((channel = 'store')::INTEGER) sto
              FROM receipt WHERE receipt_type = 'sale' AND customer_id IS NOT NULL
                AND CAST(date AS DATE) >= DATE '{event}' AND CAST(date AS DATE) < DATE '{event}' + 365 GROUP BY 1)
        , p AS (SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no, MAX((channel = 'online')::INTEGER) onl FROM receipt
              WHERE receipt_type = 'sale' AND customer_id IS NOT NULL
                AND CAST(date AS DATE) < DATE '{event}' AND CAST(date AS DATE) >= DATE '{event}' - 365 GROUP BY 1)
        SELECT e.no, home, COALESCE(g.onl, 0) online, COALESCE(p.onl, 0) online_before, COALESCE(sto, 0) store, (churn_day >= 0 AND churn_day < {g}) churned_before,
               (churn_day >= {g} AND churn_day < {g + 365}) churned
        FROM e LEFT JOIN g USING (no) LEFT JOIN p USING (no) JOIN r_customer USING (no)""").df()
    d["group"] = np.where(d.home == store, "closed", np.where(d.home.isin(same), "same_city", "other_cities"))
    d["absent"] = (d.online == 0) & (d.store == 0)
    d["stayed_absent"] = d.absent & ~d.churned_before & ~d.churned
    d["churner"] = d.churned_before | d.churned
    by = dict(tuple(d.groupby("group")))
    return [{"group": k, "people": len(v), "churners_among_absentees": float(v.churner[v.absent].mean()),
             **{s: float(v[s].mean()) for s in ("absent", "online_before", "online", "store", "churned_before", "churned", "churner", "stayed_absent")}}
            for k, v in ((k, by[k]) for k in GROUPS if k in by)]
