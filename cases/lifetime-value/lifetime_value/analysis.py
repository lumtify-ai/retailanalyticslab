"""Every measurement → `output/analysis.json`.

    ..\\..\\.venv\\Scripts\\python -m lifetime_value.analysis

Needs the published English CRM tables and the hidden record the Customer Churn case extracts (`python -m customer_churn.referee_build`).
The English edition makes no full run (CLAUDE.md, "Source of truth"); the parity tests run this module on the SMALL world.
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from . import constants, data, methods, ordering, pareto, referee
from .constants import COSTS, GIFTS, HORIZON, LEARNING, MEASUREMENT, QUARTERS, SEGMENTS, TWO_YEARS, WAITS

MILLION = 1e6
CELLS = [(s, i) for s in SEGMENTS for i in (False, True)]


def name(s, i) -> str:
    return f"{s}|{'discounted' if i else 'full'}"


def summary(d: pd.DataFrame) -> dict:
    return {"n": len(d), "basket": d.amount.mean(), "basket_contribution": d.contribution.mean(), "remaining": d.remaining.mean(),
            "median": d.remaining.median(), "absent": d.absent.mean(), "visits": d.remaining_visits.mean()}


def listed(y: np.ndarray, s: np.ndarray, absent: np.ndarray) -> dict:
    return {"n": int(s.sum()), "total_mtry": y[s].sum() / MILLION, "per_person": y[s].mean(), "share": y[s].sum() / y.sum(), "absent": absent[s].mean()}


def value(con) -> dict:
    """Those who arrived in 2023: the first basket, 12 months, 24 months; the spread; the flow by slices of 73 days."""
    d = data.table(con, TWO_YEARS)
    i = data.table(con, TWO_YEARS, horizon=729)
    assert (d.no == i.no).all()
    y1, y2 = d.contribution + d.remaining, d.contribution + i.remaining
    ordered = np.sort(y2.to_numpy())[::-1]
    share = {str(p): ordered[:int(p / 100 * len(ordered))].sum() / ordered.sum() for p in (1, 10, 20, 50)}
    c = con.execute(f"""SELECT day_no // 73 AS q, SUM(contribution) AS k, COUNT(DISTINCT no) FILTER (NOT is_return) AS n FROM movement JOIN newcomers USING (no)
        WHERE first_day BETWEEN DATE '{TWO_YEARS[0]}' AND DATE '{TWO_YEARS[1]}' AND day_no BETWEEN 1 AND 729 GROUP BY 1 ORDER BY 1""").df()
    returns = con.execute(f"""SELECT SUM(amount) FILTER (NOT is_return) AS gross, -SUM(amount) FILTER (is_return) AS returned FROM movement JOIN newcomers USING (no)
        WHERE first_day BETWEEN DATE '{TWO_YEARS[0]}' AND DATE '{TWO_YEARS[1]}' AND day_no <= 729""").fetchone()
    return {"n": len(d), "basket_revenue": d.amount.mean(), "basket": d.contribution.mean(), "year1": y1.mean(), "year2": y2.mean(),
            "revenue24": (d.amount + i.remaining_revenue).mean(), "gross24": returns[0] / len(d), "returns24": returns[1] / len(d), "median24": y2.median(),
            "percentiles": {str(p): float(np.percentile(y2, p)) for p in (10, 25, 50, 75, 90, 99)},
            "below_mean": (y2 < y2.mean()).mean(), "share": share, "absent12": d.absent.mean(), "absent24": i.absent.mean(),
            "slices": [{"q": int(r.q), "contribution": r.k / len(d), "coming": r.n / len(d)} for r in c.itertuples()]}


def fallacy(d: pd.DataFrame) -> dict:
    """The rank correlation of a signal: with the first basket inside the target, and outside it."""
    whole = d.contribution + d.remaining
    return {k: {"inside": spearmanr(d[k], whole)[0], "outside": spearmanr(d[k], d.remaining)[0]} for k in ("amount", "contribution", "pieces", "dearest")}


def weekly(f: np.ndarray, week: pd.Series) -> float:
    """The 95% half-width of the total difference (million TRY): the weeks are independent clusters, the head count of a week is fixed."""
    e = f - f.mean()
    h = pd.Series(e).groupby(week.to_numpy()).sum()
    return 1.96 * np.sqrt((h ** 2).sum() * len(h) / (len(h) - 1)) / MILLION


def without_returns(con, d: pd.DataFrame, s: dict) -> dict:
    """Sensitivity: with the returns of the first basket taken out of the remaining value (a return line tied to a line bought on the
    first day does not count as a minus)."""
    k = con.execute(f"""SELECT r.no, SUM(s.revenue - s.units * u.cost_price)::DOUBLE AS first_returns FROM receipt_line s
        JOIN r ON r.rid = CAST(substr(s.receipt_id, 2) AS INTEGER) AND r.is_return
        JOIN newcomers y USING (no) JOIN product u USING (product_id) JOIN receipt_line o ON o.receipt_line_id = s.original_receipt_line_id
        JOIN r g ON g.rid = CAST(substr(o.receipt_id, 2) AS INTEGER) AND g.t = y.first_day WHERE date_diff('day', y.first_day, r.t) <= {HORIZON} GROUP BY 1""").df()
    i = d[["no"]].merge(k, how="left", on="no").first_returns.fillna(0).to_numpy()
    y = d.remaining.to_numpy() - i
    big_bag = ((d.pieces >= 5) & (d.segment != "premium")).to_numpy()
    single = ((d.pieces == 1) & (d.segment == "premium") & ~d.discounted).to_numpy()
    return {"returns_per_person": i.mean(), "list": {m: y[s[m]].sum() / MILLION for m in ("basket", "dearest", "table")}, "big_bag": y[big_bag].mean(),
            "single": y[single].mean(), "correlation": {m: spearmanr(d[m], y)[0] for m in ("amount", "pieces")}}


def lists(con, d: pd.DataFrame, learning: pd.DataFrame) -> tuple[dict, dict]:
    p = methods.scores(learning, d)
    y, g = d.remaining.to_numpy(), d.absent.to_numpy()
    h, hl = referee.add(con, d), referee.add(con, learning)
    p["hidden"] = methods.tree(hl, h, [*data.BASKET, *referee.HIDDEN])
    p["knowing"] = y
    s = {k: methods.pick(v, d.week) for k, v in p.items()}
    out = {"all": {"n": len(d), "total_mtry": y.sum() / MILLION, "per_person": y.mean(), "absent": g.mean()},
           "chosen": {k: listed(y, v, g) for k, v in s.items()}, "correlation": {k: spearmanr(v, y)[0] for k, v in p.items()}}
    gap = lambda a, b: y * (s[a].astype(float) - s[b])
    out["difference"] = {}
    for a, b in (("table", "basket"), ("dearest", "basket"), ("table", "dearest"), ("tree", "table"), ("hidden", "tree"), ("table", "premium")):
        f = gap(a, b)
        out["difference"][f"{a} − {b}"] = {"mtry": f.sum() / MILLION, "half_width": weekly(f, d.week), "pct": 100 * f.sum() / y[s[b]].sum(),
                                          "shared": (s[a] & s[b]).sum() / s[a].sum()}
    month = d.first_day.dt.month
    out["month"] = {str(m): {k: y[s[k] & (month == m)].sum() / MILLION for k in ("basket", "dearest", "table", "tree")} for m in sorted(month.unique())}
    out["who_is_listed"] = {k: {"premium": (d.segment[s[k]] == "premium").mean(), "discounted": d.discounted[s[k]].mean(), "pieces": d.pieces[s[k]].mean(),
                                "basket": d.amount[s[k]].mean()} for k in ("basket", "dearest", "table")}
    out["without_returns"] = without_returns(con, d, s)
    return out, s


def quarters(con) -> dict:
    out = {}
    for k, (a, b) in QUARTERS.items():
        end = date.fromisoformat(a) - timedelta(days=HORIZON + 1)      # the arrivals whose outcome closed before a
        learning, d = data.table(con, ("2023-01-01", str(end))), data.table(con, (a, b))
        p, y = methods.scores(learning, d), d.remaining.to_numpy()
        out[k] = {"n": len(d), "learning": len(learning), "per_person": y.mean(),
                  **{m: y[methods.pick(p[m], d.week)].sum() / MILLION for m in ("basket", "dearest", "table", "tree")}}
    return out


def cells(con, d: pd.DataFrame, learning: pd.DataFrame) -> dict:
    out = {"measurement": {name(s, i): summary(d[(d.segment == s) & (d.discounted == i)]) for s, i in CELLS},
           "learning": {name(s, i): summary(learning[(learning.segment == s) & (learning.discounted == i)]) for s, i in CELLS}}
    out["pieces"] = {str(k): summary(d[d.pieces.clip(upper=5) == k]) for k in range(1, 6)}
    out["premium_full_pieces"] = {str(k): summary(d[(d.segment == "premium") & ~d.discounted & (d.pieces.clip(upper=3) == k)]) for k in (1, 2, 3)}
    out["channel"] = {("online" if k else "store"): summary(d[d.online == k]) for k in (0, 1)}
    out["scene"] = {"big_bag": summary(d[(d.pieces >= 5) & (d.segment != "premium")]),
                    "single": summary(d[(d.pieces == 1) & (d.segment == "premium") & ~d.discounted])}
    h = referee.add(con, d)
    out["types"] = {name(s, i): h[(h.segment == s) & (h.discounted == i)].archetype.value_counts(normalize=True).to_dict() for s, i in CELLS}
    groups = dict(tuple(h.groupby("archetype")))
    out["type_value"] = {k: summary(groups[k]) for k in ordering.labels("archetype", groups)}
    # arrived on a discount − arrived at full price; raw, and with the hidden type held fixed (with the type mix of the discounted)
    out["discount_gap"] = {}
    for s in SEGMENTS:
        x = h[h.segment == s]
        m = x.pivot_table(index="archetype", columns="discounted", values="remaining", aggfunc=["mean", "size"]).dropna()
        m = m.loc[ordering.labels("archetype", m.index)]              # the sums below run in the Turkish edition's order
        w = m["size"][True] / m["size"][True].sum()
        out["discount_gap"][s] = {"raw": x[x.discounted].remaining.mean() - x[~x.discounted].remaining.mean(),
                                  "type_held": float((w * (m["mean"][True] - m["mean"][False])).sum()),
                                  "type_held_full": float((m["size"][False] / m["size"][False].sum() * (m["mean"][True] - m["mean"][False])).sum()),
                                  "full": x[~x.discounted].remaining.mean()}
    return out


def waiting(con) -> dict:
    out, first = {}, None
    for n in WAITS:
        learning, d = data.table(con, LEARNING, n), data.table(con, MEASUREMENT, n)
        y, g = d.remaining.to_numpy(), d.absent.to_numpy()
        p = methods.scores(learning, d, n) | {"knowing": y}
        if n == 0:
            first = y * methods.pick(p["table"], d.week)
        r = {"per_person": y.mean(), "elapsed_share": 1 - y.sum() / (d.contribution_n.sum() + y.sum()), "total_mtry": y.sum() / MILLION,
             "arms": {k: listed(y, methods.pick(v, d.week), g) for k, v in p.items()}, "correlation": {k: spearmanr(v, y)[0] for k, v in p.items()}}
        if n:
            came = d.visits_n > 0
            r["difference"] = {m: weekly(y * methods.pick(p[m], d.week) - first, d.week) for m in ("table_came", "tree")}
            r |= {"came_share": came.mean(), "came": summary(d[came]), "not_yet": summary(d[~came]),
                  "cells": {f"{name(s, i)}|{'came' if k else 'absent'}": summary(d[(d.segment == s) & (d.discounted == i) & (came == k)])
                            for s, i in CELLS for k in (True, False)}}
        out[str(n)] = r
    return out


def demo(con) -> list[dict]:
    """First basket × channel × the state on day 90. The arrivals of the measurement period."""
    a, b = data.table(con, MEASUREMENT, 0), data.table(con, MEASUREMENT, 90)
    assert (a.no == b.no).all()
    out = []
    for s, i in CELLS:
        for o in (0, 1):
            m = (a.segment == s) & (a.discounted == i) & (a.online == o)
            for status, x, k in (("new", a, m), ("came", b, m & (b.visits_n > 0)), ("absent", b, m & (b.visits_n == 0))):
                v = x[k]
                out.append({"basket": name(s, i), "channel": "online" if o else "store", "status": status, "n": len(v), "share": len(v) / len(a),
                            "remaining": v.remaining.mean(), "median": v.remaining.median(), "absent": v.absent.mean(),
                            "top_fifth": (v.remaining > (a if status == "new" else b).remaining.quantile(0.8)).mean()})
    return out


def second_year(con) -> dict:
    """The arrivals of the first half of 2023: the first 365 days are known (days 0 to 364), days 365 to 729 are asked."""
    d = data.table(con, LEARNING, HORIZON, 729)
    y, k1 = d.remaining.to_numpy(), d.contribution_n.to_numpy()
    month = pareto.MONTH
    x, last, span = d.visits_n.to_numpy(float), d.last_n.to_numpy(float) / month, np.full(len(d), 365 / month)
    par = pareto.learn(x, last, span)
    visits = pareto.expected_visits(par, x, last, span, 365 / month)
    chain = k1.sum() / (x + 1).sum()                                      # contribution per visit, the chain's
    per_visit = (k1 + 3 * chain) / (x + 1 + 3)                            # the mean of a customer with few visits leans on the chain's
    years = con.execute("""WITH a AS (SELECT no, year(t) AS y, COUNT(DISTINCT t) AS z FROM r WHERE NOT is_return GROUP BY 1, 2)
        SELECT a.y, COUNT(*) AS n, AVG((b.no IS NOT NULL)::INTEGER) AS retention FROM a LEFT JOIN a b ON b.no = a.no AND b.y = a.y + 1
        WHERE a.y IN (2023, 2024) GROUP BY 1 ORDER BY 1""").df()
    k = con.execute("""SELECT SUM(s.revenue - s.units * u.cost_price)::DOUBLE / (SELECT COUNT(DISTINCT no) FROM r WHERE NOT is_return AND year(t) = 2024)
        FROM receipt_line s JOIN receipt USING (receipt_id) JOIN product u USING (product_id)
        WHERE customer_id IS NOT NULL AND year(CAST(date AS DATE)) = 2024""").fetchone()[0]
    # the retention share used in the test: two halves that close before the decision day (mid 2024): of everyone who came in the
    # first half of 2023, those who came back in the next 365 days
    retention = con.execute("""WITH a AS (SELECT DISTINCT no FROM r WHERE NOT is_return AND t BETWEEN DATE '2023-01-01' AND DATE '2023-06-30')
        SELECT AVG((no IN (SELECT no FROM r WHERE NOT is_return AND t BETWEEN DATE '2023-07-01' AND DATE '2024-06-29'))::INTEGER) FROM a""").fetchone()[0]
    later = k1 - d.contribution.to_numpy()                                # the first year, less the first basket
    # retained_less_basket is not an arm of the race: it was added after the first run to show why `retained` overshoots
    forecasts = {"same": k1, "retained": k1 * retention, "classic": visits * per_visit, "retained_less_basket": later * retention}
    tenth = len(y) // 10
    out = {"n": len(d), "year1": k1.mean(), "year2": y.mean(), "visits1": (x + 1).mean(), "visits2": d.remaining_visits.mean(), "came2": 1 - d.absent.mean(),
           "par": np.exp(par).tolist(), "expected_visits": visits.mean(), "retention": retention, "year1_less_basket": later.mean(),
           "forecasts": {m: {"per_person": v.mean(), "deviation": 100 * (v.sum() / y.sum() - 1), "correlation": spearmanr(v, y)[0],
                             "top_tenth_share": y[np.argsort(-v, kind="stable")[:tenth]].sum() / y.sum()} for m, v in (forecasts | {"knowing": y}).items()}}
    q = pd.qcut(k1, 10, labels=False)
    out["deciles"] = [{"q": int(j) + 1, "year1": k1[q == j].mean(), "year1_less_basket": later[q == j].mean(), "year2": y[q == j].mean(),
                       "classic": forecasts["classic"][q == j].mean()} for j in range(10)]
    t24 = years.set_index("y").retention
    # is the newcomer really lost more often: the same two definitions, new and old apart
    p = con.execute("""WITH a AS (SELECT DISTINCT no FROM r WHERE NOT is_return AND t BETWEEN DATE '2023-01-01' AND DATE '2023-06-30'),
        b AS (SELECT DISTINCT no FROM r WHERE NOT is_return AND t BETWEEN DATE '2023-07-01' AND DATE '2024-06-29'), c AS (SELECT DISTINCT no FROM r WHERE NOT is_return AND year(t) = 2023),
        e AS (SELECT DISTINCT no FROM r WHERE NOT is_return AND year(t) = 2024),
            i AS (SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no, CAST(signup_date AS DATE) AS signup FROM customer)
        SELECT AVG((b.no IS NOT NULL)::INTEGER) FILTER (h AND signup >= DATE '2023-01-01'), AVG((b.no IS NOT NULL)::INTEGER) FILTER (h AND signup < DATE '2023-01-01'),
            AVG((e.no IS NOT NULL)::INTEGER) FILTER (signup >= DATE '2023-01-01'), AVG((e.no IS NOT NULL)::INTEGER) FILTER (signup < DATE '2023-01-01')
        FROM (SELECT c.no, a.no IS NOT NULL AS h FROM c LEFT JOIN a USING (no)) x JOIN i USING (no) LEFT JOIN b ON b.no = x.no LEFT JOIN e ON e.no = x.no""").fetchone()
    # the same product, with the other definition of retention
    out["calendar"] = {"share": t24[2023], "retained": k1.mean() * t24[2023], "less_basket": later.mean() * t24[2023]}
    out["new_and_old"] = dict(zip(("retention_new", "retention_old", "calendar_new", "calendar_old"), p))
    out["formula"] = {"annual_contribution": k, "retention23": t24[2023], "loss23": 1 - t24[2023], "value": k / (1 - t24[2023]), "years": 1 / (1 - t24[2023])}
    # the share that stays as tenure grows: those who signed up in the second half of the warm-up, by calendar year
    e = con.execute("""WITH m AS (SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no FROM customer WHERE CAST(signup_date AS DATE) BETWEEN DATE '2022-07-04' AND DATE '2022-12-31'),
        a AS (SELECT no, MAX((year(t) = 2023)::INTEGER) AS a, MAX((year(t) = 2024)::INTEGER) AS b, MAX((year(t) = 2025)::INTEGER) AS c FROM r JOIN m USING (no) WHERE NOT is_return GROUP BY 1)
        SELECT SUM(a), SUM(a * b), SUM(b), SUM(b * c) FROM a""").fetchone()
    # in how many years the formula's money comes: the arrivals of the data's first month, the window closest to three full years
    u = con.execute("""SELECT COUNT(DISTINCT no), SUM(contribution), SUM(contribution) FILTER (day_no < 730), SUM(contribution) FILTER (day_no < 365) FROM movement JOIN newcomers USING (no)
        WHERE first_day BETWEEN DATE '2023-01-01' AND DATE '2023-01-31' AND day_no < 1065""").fetchone()
    out["three_years"] = {"n": int(u[0]), "days": 1065, "total": u[1] / u[0], "year2": u[2] / u[0], "year1": u[3] / u[0]}
    out["tenure"] = {"n": int(e[0]), "second": e[1] / e[0], "third": e[3] / e[2]}
    return out


def cost(con, d: pd.DataFrame, learning: pd.DataFrame) -> dict:
    """If c TRY is paid per customer (the contribution of 365 days, first basket included, − c). One cost: for everyone if the mean
    exceeds c; by basket: for a cell if the cell exceeds c."""
    whole, whole_l = (d.contribution + d.remaining).to_numpy(), learning.assign(remaining=learning.contribution + learning.remaining)
    v, mean = methods.cell_value(whole_l, d), whole_l.remaining.mean()
    out = {"mean_learning": mean, "mean": whole.mean(),
           "cells": {name(s, i): {"learning": whole_l[(whole_l.segment == s) & (whole_l.discounted == i)].remaining.mean(),
                                  "measurement": whole[(d.segment == s) & (d.discounted == i)].mean()} for s, i in CELLS},
           "cost": {str(c): {"single": (whole - c).sum() / MILLION if mean > c else 0.0, "by_basket": (whole - c)[v > c].sum() / MILLION,
                             "acquired": (v > c).mean()} for c in COSTS}}
    a, b = TWO_YEARS
    h = con.execute(f"""SELECT segment, COALESCE(discount_share, 0) > 0.05 AS i, day_no // 30 AS month_no, SUM(h.contribution) AS k FROM movement h
        JOIN newcomers USING (no) JOIN first_basket USING (no)
        WHERE first_day BETWEEN DATE '{a}' AND DATE '{b}' AND day_no < 720 GROUP BY ALL""").df()
    n = con.execute(f"""SELECT segment, COALESCE(discount_share, 0) > 0.05 AS i, COUNT(*) AS n FROM first_basket JOIN newcomers USING (no)
        WHERE first_day BETWEEN DATE '{a}' AND DATE '{b}' GROUP BY ALL""").df()
    out["cumulative"] = {}
    payback = lambda x: {str(c): (int(x.index[x >= c][0]) + 1 if (x >= c).any() else None) for c in COSTS}
    for s, i in CELLS:
        x = h[(h.segment == s) & (h.i == i)].set_index("month_no").k.sort_index().cumsum() / n[(n.segment == s) & (n.i == i)].n.iloc[0]
        out["cumulative"][name(s, i)] = {"month": {str(m): float(x[m - 1]) for m in (1, 3, 6, 12, 18, 24)}, "payback": payback(x)}
    x = h.groupby("month_no").k.sum().sort_index().cumsum() / n.n.sum()
    out["cumulative"]["all"] = {"month": {str(m): float(x[m - 1]) for m in (1, 3, 6, 12, 18, 24)}, "payback": payback(x)}
    return out


def experiment(d: pd.DataFrame, s: np.ndarray) -> dict:
    """The draw: a gift for some of those on the list, none for the rest. 80% power, 5% error. Two equal groups."""
    y = d.remaining.to_numpy()[s]
    z = (norm.ppf(0.975) + norm.ppf(0.8)) ** 2
    per_week = s.sum() / (d.first_day.nunique() / 7)                      # the first and the last week may be half weeks
    group = lambda f: 2 * z * y.var() / f ** 2
    return {"mean": y.mean(), "deviation": y.std(), "weeks": per_week, "day_count": int(d.first_day.nunique()),
            "effect": {str(p): {"in_try": y.mean() * p / 100, "group": group(y.mean() * p / 100), "weeks": 2 * group(y.mean() * p / 100) / per_week}
                       for p in (2, 5, 10, 20)},
            "gift": {str(g): {"required_pct": 100 * g / y.mean(), "for_everyone": 100 * g / d.remaining.mean(), "group": group(g),
                              "weeks": 2 * group(g) / per_week} for g in GIFTS}}


def rounded(x):
    """The last digits of a parallel sum move from run to run; the file should stay the same."""
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return float(f"{x:.9g}") if isinstance(x, (float, np.floating)) else x


def main() -> None:
    t0 = time.time()
    say = lambda s: print(f"{time.time() - t0:6.0f} s  {s}", flush=True)
    con = data.connect()
    referee.attach(con)
    A = {"referee": referee.verify(con)}
    say("the referee matches exactly")
    learning, d = data.table(con, LEARNING), data.table(con, MEASUREMENT)
    A["windows"] = {"learning": len(learning), "measurement": len(d), "weeks": d.first_day.nunique() / 7, "learning_mean": learning.remaining.mean()}
    A["value"] = value(con); say("value")
    A["fallacy"] = fallacy(d)
    A["list"], s = lists(con, d, learning); say("lists")
    A["quarters"] = quarters(con); say("quarters")
    A["verdict"] = bool(all(v["table"] > v["basket"] for v in A["quarters"].values()) and all(v["table"] > v["basket"] for v in A["list"]["month"].values()))
    A["cells"] = cells(con, d, learning); say("cells")
    A["waiting"] = waiting(con); say("waiting")
    A["second_year"] = second_year(con); say("second year")
    A["cost"] = cost(con, d, learning)
    A["experiment"] = experiment(d, s["table"])
    A["visibility"] = referee.visibility(con, MEASUREMENT); say("visibility")
    A["demo"] = demo(con); say("demo")
    constants.OUTPUT.mkdir(parents=True, exist_ok=True)
    (constants.OUTPUT / "analysis.json").write_text(json.dumps(rounded(A), ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
