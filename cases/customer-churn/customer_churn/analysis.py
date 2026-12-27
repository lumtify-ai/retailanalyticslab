"""The whole measurement. The heavy step: `python -m customer_churn.analysis` → `output/analysis.json`; the report reads only that."""

from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import constants, lists, reasons, referee
from .constants import HISTORY, HORIZON, LEARNING, LIST, LISTS, MEASUREMENT, RULE_DAYS, SEED
from .data import connect, median_gap, table
from .methods import METHODS, score

DECISION_DAYS = ("2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30")
SHORT_HORIZON = 180
VOUCHERS = (100, 200, 300)
CONTROL = (1_000, 5_000, 10_000)
CLOSURES = (("S077", "2024-04-01"), ("S006", "2024-07-22"), ("S004", "2023-09-18"))
THRESHOLDS = (60, 90, 120, 180, 270)
STABILITY_LISTS = ("rule_spend", "silence_x", "rhythm_x", "classic_x", "logistic_x", "tree_x")
SCENE_STORE = "S077"


def minus(T: str, g: int) -> str:
    return str(date.fromisoformat(T) - timedelta(days=g))


def overall(d: pd.DataFrame) -> dict:
    g = d.absent == 1
    return {"customers": len(d), "absentees": int(g.sum()), "net": float(d.net.sum()), "absentees_net": float(d.net[g].sum()),
            "single": int((d.visits == 1).sum()), "single_absentees": int((g & (d.visits == 1)).sum()),
            "top10_share": float(d.net.nlargest(len(d) // 10).sum() / d.net.sum()),
            "spread": {s: [float(x) for x in d[s].quantile([.1, .9])] for s in ("net", "tree", "classic")},
            "r_churned": int(d.churned.sum()), "r_absent_churned": int((g & d.churned).sum()),
            "r_absent_will_churn": int((g & d.will_churn).sum()), "r_absent_stayed": int((g & ~d.churned & ~d.will_churn).sum()),
            "r_absent_stayed_no_card": int((g & ~d.churned & ~d.will_churn & d.came_without_card).sum()),
            "r_came_will_churn": int((~g & d.will_churn).sum())}


def rule(d: pd.DataFrame) -> dict:
    o = {"threshold": [], "comeback": []}
    for x in THRESHOLDS:
        e = d.silence >= x
        o["threshold"].append({"days": x, "labelled": int(e.sum()), "false_alarm": float(1 - d.absent[e].mean()),
                               "caught": float(d.absent[e].sum() / d.absent.sum()), "r_churned": float(d.churned[e].mean()),
                               "came_back_net": float(d.later_net[e].sum())})
    for low, high in ((0, 30), (30, 60), (60, 90), (90, 120), (120, 150), (150, 180), (180, 210), (210, 240), (240, 270)):
        s = d[(d.silence >= low) & (d.silence < high)]
        row = {"low": low, "high": high}
        for name, a, u in (("single", 1, 1), ("few", 2, 4), ("several", 5, 9), ("many", 10, 999)):
            v = s[(s.visits >= a) & (s.visits <= u)]
            row |= {name: float(1 - v.absent.mean()) if len(v) else None, f"{name}_people": len(v),
                    f"{name}_churned": float(v.churned.mean()) if len(v) else None}
        o["comeback"].append(row)
    return o


def method(d: pd.DataFrame) -> dict:
    o = {}
    b = (d.visits >= 5).to_numpy()
    n = len(d) // 10
    for y in (*METHODS, "informed"):
        p, g = d[y].to_numpy(float), d.absent.to_numpy()
        i = np.argsort(-p, kind="stable")[:n]
        o[y] = {"auc": float(roc_auc_score(g, p)), "auc5": float(roc_auc_score(g[b], p[b])), "top10": float(g[i].mean()),
                "auc_churned": float(roc_auc_score(d.churned, p)) if y != "informed" else None}
        if y in ("classic", "logistic", "tree"):
            q = pd.qcut(p, 10, labels=False, duplicates="drop")
            o[y]["calibration"] = [[float(p[q == k].mean()), float(g[q == k].mean())] for k in range(q.max() + 1)]
    return o


def list_(d: pd.DataFrame) -> dict:
    o = {}
    for n in LISTS:
        o[str(n)] = {name: lists.measure(d, lists.pick(d, name, n)) for name in lists.LIST_NAME}
    r = np.random.default_rng(SEED).choice(len(d), LIST, replace=False)
    o["random"] = lists.measure(d, np.sort(r))
    o["knowing_today"] = float((d.net * d.churned).nlargest(LIST).sum())
    a, b = (set(lists.pick(d, k, LIST)) for k in ("silence_x", "tree_x"))
    c = set(lists.pick(d, "rule_spend", LIST))
    o["shared"] = {"silence_x, tree_x": len(a & b), "rule_spend, silence_x": len(a & c)}
    return o


def margin_rate(con, T: str) -> float:
    """(Net sales − purchase cost) ÷ net sales over the last 365 days; from the core sales, the whole chain."""
    k = constants.CORE.as_posix()
    c, m = con.execute(f"""SELECT SUM(s.revenue), SUM(s.units * u.cost_price) FROM '{k}/sales.parquet' s JOIN '{k}/product.parquet' u
        USING (product_id) WHERE CAST(s.date AS DATE) <= DATE '{T}' AND CAST(s.date AS DATE) > DATE '{T}' - 365""").fetchone()
    return float((c - m) / c)


def scene(con, d: pd.DataFrame) -> dict:
    """Ece's list (180+ days) and the two customers Pars picks from it. The rule of choice: both have been silent for 190–200 days.
    The frequent one: 12+ visits in the history, did not come afterwards and has left according to the referee. The rare one: 2
    visits 160–175 days apart, came afterwards (chosen knowing the outcome; the come-back share of the same profile is in `*_profile`).
    In each, the one with the median spend among those who meet the condition."""
    e = d[d.silence >= RULE_DAYS]
    s = e[(e.silence >= 190) & (e.silence <= 200)]
    a = s[(s.visits >= 12) & (s.absent == 1) & s.churned]
    b = s[(s.visits == 2) & (s.first_last.between(160, 175)) & (s.absent == 0)]
    o = {"labelled": len(e), "frequent_candidates": len(a), "rare_candidates": len(b)}
    for name, k in (("frequent", s[s.visits >= 12]), ("rare", s[(s.visits == 2) & s.first_last.between(160, 175)])):
        o[f"{name}_profile"] = {"people": len(k), "came_back": float(1 - k.absent.mean())}
    for name, k in (("frequent", a), ("rare", b)):
        m = k.sort_values(["net", "no"]).iloc[(len(k) - 1) // 2]
        days = [str(x[0]) for x in con.execute(f"""SELECT t FROM visit WHERE no = {int(m.no)} AND t > DATE '{MEASUREMENT}' - 365
            AND t <= DATE '{MEASUREMENT}' ORDER BY t""").fetchall()]
        later = [str(x[0]) for x in con.execute(f"""SELECT t FROM visit WHERE no = {int(m.no)} AND t > DATE '{MEASUREMENT}'
            AND t <= DATE '{MEASUREMENT}' + 365 ORDER BY t""").fetchall()]
        o[name] = {"no": int(m.no), "visits": int(m.visits), "silence": int(m.silence), "first_last": int(m.first_last),
                   "net": float(m.net), "visit_days": days, "later_days": later, "classic": float(m.classic), "tree": float(m.tree)}
    # Kars on the list: most of the store visits in the history were in the store that closed
    home = con.execute(f"""SELECT CAST(substr(customer_id, 2) AS INTEGER) AS no, store_id, COUNT(*) n, MAX(date) last_t FROM receipt
        WHERE receipt_type = 'sale' AND channel = 'store' AND customer_id IS NOT NULL AND CAST(date AS DATE) <= DATE '{MEASUREMENT}'
        AND CAST(date AS DATE) > DATE '{MEASUREMENT}' - 365 GROUP BY 1, 2""").df()
    home = home.sort_values(["no", "n", "last_t"]).drop_duplicates("no", keep="last")
    kars = home.no[home.store_id == SCENE_STORE]
    k = d[d.no.isin(kars)]
    o["kars"] = {"came": len(k), "on_list": int((k.silence >= RULE_DAYS).sum()), "absentees_later": int(k.absent.sum()),
                 "on_list_churned": int(k.churned[k.silence >= RULE_DAYS].sum())}
    return o


def prepare(con, T: str, learning: str, horizon: int):
    learn = table(con, learning, horizon)
    d = table(con, T, horizon)
    p, info = score(learn, d, median_gap(con, T), horizon, seed=0)
    d = pd.concat([d, p.drop(columns="silence")], axis=1)
    return referee.add(con, d, T, horizon), info


def stability(con) -> list[dict]:
    """The methods and the lists on five decision days (a horizon of 180 days). Heavy; written to `output/stability.json`."""
    o = []
    for T in DECISION_DAYS:
        e, _ = prepare(con, T, minus(T, SHORT_HORIZON), SHORT_HORIZON)
        o.append({"decision_day": T, "customers": len(e), "absent": float(e.absent.mean()),
                  "auc": {y: float(roc_auc_score(e.absent, e[y])) for y in METHODS},
                  "list": {name: lists.measure(e, lists.pick(e, name, LIST))["absentees_net"] for name in STABILITY_LISTS}})
        print(T, flush=True)
    return o


def write(name: str, o) -> None:
    (constants.OUTPUT / name).write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")


def read(name: str):
    return json.loads((constants.OUTPUT / name).read_text(encoding="utf-8"))


def main(steps: list[str]) -> None:
    """The steps: `score` (output/measured.parquet, info.json), `stability` (stability.json), `measure` (analysis.json; reads the others)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()
    con = connect(constants.DATA)
    referee.attach(con, constants.REFEREE)
    verification = referee.verify(con)
    print("the referee equals the published record", verification, flush=True)
    if "score" in steps:
        d, info = prepare(con, MEASUREMENT, LEARNING, HORIZON)
        d.to_parquet(constants.OUTPUT / "measured.parquet", index=False)
        write("info.json", info)
    if "stability" in steps:
        write("stability.json", stability(con))
    if "measure" in steps:
        write("analysis.json", measure_all(con, pd.read_parquet(constants.OUTPUT / "measured.parquet"), verification))
    print(f"done {time.perf_counter() - t0:.0f} s", flush=True)


def measure_all(con, d: pd.DataFrame, verification: dict) -> dict:
    o = {"verification": verification}
    n = con.execute("""SELECT COUNT(*), AVG((customer_id IS NOT NULL)::INTEGER) FROM receipt WHERE receipt_type = 'sale' AND channel = 'store'""").fetchone()
    o["data"] = {"store_receipts": n[0], "identified_share": float(n[1]), "visits": con.execute("SELECT COUNT(*) FROM visit").fetchone()[0],
                 "median_gap": median_gap(con, MEASUREMENT)}
    o["info"], o["overall"], o["rule"], o["method"], o["list"] = read("info.json"), overall(d), rule(d), method(d), list_(d)
    k = margin_rate(con, MEASUREMENT)
    o["margin"] = k
    o["break_even"] = {name: {str(c): lists.break_even(v["absentees"], v["came_back"], v["came_back_mean"], k, c) for c in VOUCHERS}
                       for name, v in o["list"][str(LIST)].items()}
    s = d.iloc[lists.pick(d, "silence_x", LIST)]
    o["control"] = [lists.control(s.absent, g, 1_000, SEED) for g in CONTROL]
    o["returns"] = reasons.returns(d)
    city = dict(con.execute(f"SELECT store_id, city FROM '{constants.CORE.as_posix()}/store.parquet'").fetchall())
    o["closure"] = {m: {"city": city[m], "group": reasons.closure(con, m, t, city)} for m, t in CLOSURES}
    o["scene"] = scene(con, d)
    o["stability"] = read("stability.json")
    return o


if __name__ == "__main__":
    main(sys.argv[1:] or ["score", "stability", "measure"])
