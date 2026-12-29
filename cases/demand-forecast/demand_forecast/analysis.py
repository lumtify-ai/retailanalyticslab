"""Measures the runs and the forecasts and writes `output/analysis.json`. The referee (the hidden demand) is read here and in the
oracle arms only.

    python -m demand_forecast.analysis [--no-money]
"""

import argparse
import json

import numpy as np
import pandas as pd

from demand_forecast import constants as c
from demand_forecast import data, forecast, game, monthly, ordering, referee

SEASONS = (*c.MEASURED_SEASONS, c.OPEN_SEASON)
LAST_CLOSED = "SS25"            # the last season whose full-price period is in the data: seen from the end of the data
STORY = ("SS24", "Skirt")       # the example of the second article: a skirt of the second summer


def error(f, g) -> dict:
    """Weighted absolute error and the bias of the total (forecast ÷ actual − 1)."""
    f, g = np.asarray(f, float), np.asarray(g, float)
    return {"error": float(np.abs(f - g).sum() / g.sum()), "bias": float(f.sum() / g.sum() - 1)}


def rebuilding(con) -> dict:
    """Every season as it is seen on the decision day a year later: sales, returns, rebuilt demand, the hidden truth."""
    d = {}
    for season, T in [*c.DECISION.items(), ("end", monthly.EVERYTHING)]:
        g = forecast.rebuilt(con, T)
        last = g["season"].unique() if season != "end" else [LAST_CLOSED]
        for s in last:
            if s in d:
                continue
            x = g[g["season"] == s].merge(referee.true_demand()[["option_id", "true_demand", "ticket", "plan"]], on="option_id")
            k = ordering.total(x, "subcategory", ["sales", "returns", "demand", "initial", "true_demand", "ticket", "plan"])
            d[s] = {"decision_day": T, "options": len(x), **{col: float(x[col].sum()) for col in ("sales", "returns", "demand", "initial", "true_demand", "ticket", "plan")},
                    "shelf_share": float((x["shelf_share"] * x["demand"]).sum() / x["demand"].sum()),
                    "error_sales": error(k["sales"], k["true_demand"]), "error_demand": error(k["demand"], k["true_demand"]), "error_plan": error(k["plan"], k["true_demand"]),
                    "option_error_sales": error(x["sales"], x["true_demand"]), "option_error_demand": error(x["demand"], x["true_demand"]),
                    "category": {a: {col: float(v) for col, v in r.items()} for a, r in k.iterrows()}}
    return d


def returns_by_channel(con) -> dict:
    r = con.execute(f"""SELECT CASE WHEN store_id::VARCHAR = '{c.ONLINE}' THEN 'online' ELSE 'store' END, -SUM(CASE WHEN units < 0 THEN units END) / SUM(CASE WHEN units > 0 THEN units END)
                        FROM (SELECT DISTINCT * FROM sales) GROUP BY 1""").fetchall()
    return {a: float(b) for a, b in r}


def example_option(con) -> dict:
    """The example of article 2: among the better-selling half of the skirts of the second summer, the one that was least on the shelves."""
    season, subcategory = STORY
    T = c.DECISION[LAST_CLOSED]
    h = data.window_cells(con, [season], T)
    g = forecast.rebuilt(con, T)
    g = g[(g["season"] == season) & (g["subcategory"] == subcategory)].merge(referee.true_demand()[["option_id", "true_demand"]], on="option_id")
    x = g[g["sales"] >= g["sales"].median()].sort_values("shelf_share").iloc[0]
    e = h[h["option_id"] == x["option_id"]].groupby("age").agg(sales=("sales", "sum"), days=("days", "sum"))
    name = con.execute("SELECT any_value(model_name)::VARCHAR, any_value(colour)::VARCHAR, any_value(subcategory)::VARCHAR FROM product WHERE option_id::VARCHAR = ?", [x["option_id"]]).fetchone()
    return {"option_id": x["option_id"], "name": " / ".join(map(str, name)), **{k: float(x[k]) for k in ("sales", "returns", "demand", "true_demand", "initial", "shelf_share")},
            "weeks": [(int(i), float(r.sales), float(r.days)) for i, r in e.iterrows()]}


def promotion_days(con) -> dict:
    """Month by month, the days with a promotion that covers the whole chain (second item and Black Friday): this year and last year."""
    k = data.promotions(con)
    k = k[k["type"].isin(["second_item", "black_friday"])]
    count = lambda p: sum(((k["start"] <= g) & (k["end"] >= g)).any() for g in pd.date_range(p.start_time, p.end_time.normalize()))
    return {s: {str(a): [int(count(a)), int(count(a - 12))] for a in monthly.months(s)} for s in SEASONS}


def budget_measures(con) -> tuple[dict, dict]:
    d = {}
    total = {}
    for season in SEASONS:
        b = monthly.Budget(con, season)
        g = monthly.actual(con, b)
        s = {**b.steps, "tree": b.tree(), "plan": monthly.plan(con, b)}
        s["target"] = s["stores"] * c.TARGET_GROWTH
        s["growth_known"] = s["stores"] * (g.sum() / s["stores"].sum())
        s["tree_level_known"] = s["tree"] * (g.sum() / s["tree"].sum())
        q = b.growth_daily.groupby(b.growth_daily["date"].dt.to_period("M")).agg(this=("this", "sum"), last=("last", "sum"), n=("this", "size"))
        month = (q["this"] / q["last"] - 1)[q["n"] >= 28]
        d[season] = {"elasticity": b.elasticity, "black_friday": b.black_friday, "growth": b.growth, "measured": b.measured,
                     "monthly_growth": {str(k): float(v) for k, v in month.items()},
                     "needed_growth": float(g.sum() / s["stores"].sum()), "needed_by_kind": monthly.needed_growth_by_kind(con, b),
                     "continuity_share": float(b.stores_by_kind[1] / b.stores_by_kind.sum()), "actual": float(g.sum()), "forecast": {k: float(v.sum()) for k, v in s.items()},
                     "error": {k: error(v, g) for k, v in s.items()},
                     "months": {str(a): {"actual": float(g[i].sum()), **{k: float(v[i].sum()) for k, v in s.items()}} for i, a in enumerate(b.months)},
                     "channel": {("store", "online")[k]: {"actual": float(g[:, k].sum()), **{n: float(v[:, k].sum()) for n, v in s.items()}} for k in (0, 1)}}
        for k, v in {**s, "actual": g}.items():
            total.setdefault(k, []).append(v.ravel())
    G = np.concatenate(total["actual"])
    return d, {k: error(np.concatenate(v), G) for k, v in total.items() if k != "actual"}


def category(con) -> dict:
    a = game.buys()
    d = {"error": {}, "purchases": {k: {s: sum(v.values()) for s, v in x.items()} for k, x in a.items()}, "rows": {}, "bias": {}, "bias_range": {}}
    for s in SEASONS:
        g = referee.category(s)
        b = forecast.learn(con, s)
        d["bias"][s] = {"overall": forecast._bias(b.history), "season": {x: forecast._bias(y) for x, y in b.history.groupby("season")}, "growth": b.growth}
        k = b.history.groupby("subcategory", sort=False)[["demand", "initial"]].apply(forecast._bias)
        k = k.loc[ordering.sort("subcategory", k.index)]
        d["bias_range"][s] = {"lowest": [k.idxmin(), float(k.min())], "highest": [k.idxmax(), float(k.max())]}
        t = {arm: pd.Series(a[arm][s]) / (1 if arm.startswith("last_") else c.BUY_RATIO) for arm in a}
        d["error"][s] = {arm: error(t[arm].reindex(g.index), g) for arm in a}
        l = referee.category(s, "ticket")
        d.setdefault("error_ticket", {})[s] = {arm: error(t[arm].reindex(l.index), l) for arm in a}
        d["rows"][s] = {sub: {"true_demand": float(g[sub]), **{arm: float(t[arm][sub]) for arm in a}} for sub in g.index}
    return d


def digest(v) -> dict:
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "lowest": float(v.min()), "highest": float(v.max()), "positive": int((v > 0).sum()), "n": len(v), "paths": v.tolist()}


def money() -> dict:
    paths = list(c.PATHS)
    L = {y: game.run("lumoda", y) for y in paths}
    subcategories = lambda mask: ordering.sort("subcategory", L[0].loc[mask, "subcategory"].unique())

    def gap(arm, y):
        a, b = game.run(arm, y), L[y]
        r = b[["option_id", "season", "subcategory"]].copy()
        cost = lambda d: d["bought"] * d["cost"]
        left = lambda d: np.maximum(d["bought"] - d["sold"], 0) * d["cost"]
        r["revenue"], r["purchases"], r["leftover"] = a["revenue"] - b["revenue"], cost(a) - cost(b), left(a) - left(b)
        r["net"] = r["revenue"] - r["purchases"]
        r["net_leftover"] = r["net"] + r["leftover"]
        for col in ("initial", "repeat", "sold", "sold_full_price"):
            r[col] = a[col] - b[col]
        return r
    MEASURES = ("net", "net_leftover", "revenue", "purchases", "leftover", "initial", "repeat", "sold", "sold_full_price")
    F = {(k, y): gap(k, y) for k in forecast.ARMS if k != "lumoda" for y in paths}
    d = {"arm": {}, "demo": {}, "baseline": {}, "pairs": {}}
    closed = list(c.MEASURED_SEASONS)
    for s in SEASONS:
        x = [L[y][L[y]["season"] == s] for y in paths]
        d["baseline"][s] = {"revenue": float(np.median([q["revenue"].sum() for q in x])), "purchases": float(np.median([(q["bought"] * q["cost"]).sum() for q in x])),
                            **{col: float(np.median([q[col].sum() for q in x])) for col in ("initial", "repeat", "sold", "sold_full_price", "bought")}}
    for k in forecast.ARMS[1:]:
        t = {}
        for name, chosen in {"closed": closed, **{s: [s] for s in SEASONS}}.items():
            t[name] = {col: digest([F[k, y].loc[F[k, y]["season"].isin(chosen), col].sum() for y in paths]) for col in MEASURES}
        # Substitution: when a seasonal product runs short, some of its customers move to a continuity product; the effect that
        # falls outside the measured seasons
        t["continuity"] = {col: digest([F[k, y].loc[F[k, y]["season"] == c.CONTINUITY, col].sum() for y in paths]) for col in ("net", "revenue", "sold")}
        # The whole chain, without AW25, which is cut before the season ends (its whole buy is counted, its sales are half done)
        t["whole_chain"] = {col: digest([F[k, y].loc[F[k, y]["season"] != c.OPEN_SEASON, col].sum() for y in paths]) for col in ("net", "net_leftover")}
        d["arm"][k] = t
        d["demo"][k] = {sub: {col: digest([F[k, y].loc[F[k, y]["season"].isin(closed) & (F[k, y]["subcategory"] == sub), col].sum() for y in paths])["median"] for col in MEASURES}
                        for sub in subcategories(L[0]["season"].isin(closed))}
        d.setdefault("demo_season", {})[k] = {s: {sub: {col: digest([F[k, y].loc[(F[k, y]["season"] == s) & (F[k, y]["subcategory"] == sub), col].sum() for y in paths])["median"] for col in MEASURES}
                                                  for sub in subcategories(L[0]["season"] == s)} for s in SEASONS}
    d["baseline_category"] = {s: {sub: {col: float(np.median([L[y].loc[(L[y]["season"] == s) & (L[y]["subcategory"] == sub), col].sum() for y in paths])) for col in ("initial", "repeat", "sold", "sold_full_price", "revenue")}
                                  for sub in subcategories(L[0]["season"] == s)} for s in SEASONS}
    n = lambda k, y, col="net", s=closed: F[k, y].loc[F[k, y]["season"].isin(s), col].sum()
    for a, b in (("bias", "x110"), ("bias", "bias_category"), ("oracle", "bias"), ("oracle", "oracle_total"), ("oracle", "rebuilt"), ("rebuilt", "last_growth"), ("x120", "x110"),
                 ("x130", "x120"), ("x150", "x130"), ("x120", "bias"), ("x130", "oracle"), ("oracle_x120", "x120"), ("oracle_x120", "oracle"), ("oracle_x120", "x130"),
                 ("oracle", "x130"), ("oracle", "x120"), ("x150", "x120")):
        d["pairs"][f"{a}-{b}"] = {col: digest([n(a, y, col) - n(b, y, col) for y in paths]) for col in ("net", "net_leftover")}
    b = lambda k, y, col: F[k, y].loc[F[k, y]["season"] != c.OPEN_SEASON, col].sum()
    for x1, x2 in (("bias", "x110"), ("x120", "x110"), ("x130", "x110"), ("x150", "x130"), ("oracle", "bias"), ("oracle_x120", "x130")):
        d.setdefault("pairs_whole", {})[f"{x1}-{x2}"] = {col: digest([b(x1, y, col) - b(x2, y, col) for y in paths]) for col in ("net", "net_leftover")}
    # Does the total of the three seasons come from a single category?
    d["concentration"] = {k: sorted(((a, v["net"]) for a, v in d["demo"][k].items()), key=lambda t: -abs(t[1]))[:5] for k in ("bias", "rebuilt", "last_sales", "x110", "x130")}
    return d


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-money", action="store_true", help="the forecast measures only, without looking at the runs")
    a = p.parse_args(argv)
    con = data.connect()
    place = game.OUTPUT / "analysis.json"
    d = json.loads(place.read_text(encoding="utf-8")) if place.exists() else {}
    write = lambda: place.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if a.no_money or "category" not in d:
        d |= {"rebuilding": rebuilding(con), "returns": returns_by_channel(con), "example": example_option(con), "promotion_days": promotion_days(con)}
        write()
        d["budget"], d["budget_total"] = budget_measures(con)
        write()
        d["category"] = category(con)
        write()
    if not a.no_money:
        d["money"] = money()
        write()


if __name__ == "__main__":
    main()
