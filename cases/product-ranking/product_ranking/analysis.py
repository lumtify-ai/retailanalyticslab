"""The measure: from the runs to `output/analysis.json`. A click is an expected click (the hidden interest, Lumoda's list traffic);
there is no claim about sales.

    python -m product_ranking.analysis
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

from . import constants as c
from . import data, ordering, runs
from .constants import ARMS, BASELINE, CATEGORY, COLLECTION, END, HEADLINE, HISTORY_START, NEW_IN, SEARCH, START, STREAMS
from .engine import CATEGORY_KIND, SEARCH_KIND, hidden_curve, verify
from .position import LENGTH, raw_curve

HALF_YEARS = [("1", "2024-01-01", "2024-06-30"), ("2", "2024-07-01", "2024-12-31"), ("3", "2025-01-01", "2025-06-30"), ("4", "2025-07-01", "2025-12-31")]
AGES = [(0, 2), (3, 6), (7, 13), (14, 27)]
NEW_PERIOD = 28
PAIRS = [("corrected", "rate"), ("corrected", "clicks"), ("exploration", "corrected"), ("tree", "corrected"), ("reserved", "lumoda"),
         ("corrected_sized", "corrected"), ("corrected_sized", "lumoda"), ("lumoda_sized", "lumoda"), ("clicks", "lumoda"),
         ("corrected", "reserved"), ("oracle", "corrected"), ("zip", "lumoda"), ("zip", "corrected"), ("multiplied", "zip"),
         ("zip", "zip_clicks"), ("zip_sized", "zip"), ("zip_sized", "multiplied"), ("zip_sized", "lumoda"),
         ("lumoda", "random")]
TOP = {"5": 0, "10": 1, "24": 2}


def summary(x) -> dict:
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "lowest": float(x.min()), "highest": float(x.max()), "positive": int((x > 0).sum()), "n": len(x)}


def load(arm: str, stream: int) -> dict:
    with np.load(runs.folder() / f"{arm}_{stream}.npz") as z:
        return {k: z[k] for k in z.files}


def clicks_per_100(s: dict, column: str, days=slice(None), lists=slice(None)) -> float:
    """Expected clicks per 100 list views."""
    w = s["weight"][days][:, lists]
    return float(100 * (s[column][days][:, lists] * w).sum() / w.sum())


def relative(a, b) -> dict:
    return summary(100 * (np.asarray(a) / np.asarray(b) - 1))


def eligible(h: dict, d: int) -> np.ndarray:
    world = h["world"]
    return world.in_stock[d] & (world.launch <= d) & (d <= world.exit) & world.online


def position_measures(h: dict, arm: str) -> dict:
    """Stream 0: the eligible product-days that do not fit into the 48 positions of the category list (they do not depend on the
    method), the days a product in its first 28 days stayed outside, the products that change in the first 5 per day, the median
    position of a new product."""
    s = load(arm, 0)["positions"]
    world, a = h["world"], data.day(START)
    cat = s[:, world.list_kind[s[1]] == CATEGORY_KIND]
    d, l, r, op = cat
    listed = pd.Series(1, index=pd.MultiIndex.from_arrays([d, op])).groupby(level=0).size()
    total = {x: int(eligible(h, x).sum()) for x in listed.index}
    line, launch = h["products"].line.to_numpy(), world.launch
    new = (line[op] == COLLECTION) & (d - launch[op] < NEW_PERIOD) & (launch[op] >= a)
    new_eligible = {x: eligible(h, x) & (line == COLLECTION) & (x - launch < NEW_PERIOD) & (launch >= a) for x in total}
    n_new = int(sum(m.sum() for m in new_eligible.values()))
    top5 = pd.DataFrame({"d": d, "l": l, "op": op})[r <= 5]
    yesterday = top5.assign(d=top5.d + 1)
    same = len(top5.merge(yesterday, on=["d", "l", "op"]))
    return {"unlisted_days": int(sum(total.values()) - listed.sum()), "eligible_days": int(sum(total.values())),
            "unlisted_pct": float(100 * (1 - listed.sum() / sum(total.values()))),
            "new_eligible_days": n_new, "new_unlisted_pct": float(100 * (1 - new.sum() / n_new)),
            "top5_changes": float(5 * (1 - same / len(top5[top5.d > a]))),
            "new_median_position": {f"{x}-{y}": float(np.median(r[new & (d - launch[op] >= x) & (d - launch[op] <= y)])) for x, y in AGES}}


def new_mask(h: dict) -> np.ndarray:
    """[day, option] the age of a Collection product launched in the measurement window; −1 otherwise."""
    a, b = data.day(START), data.day(END)
    launch = h["world"].launch
    age = np.arange(a, b + 1)[:, None] - launch[None, :]
    return np.where((h["products"].line.to_numpy() == COLLECTION) & (launch >= a) & (age >= 0), age, -1)


def list_kinds(h: dict) -> dict:
    """With the two lists that are not measured: how clicks spread over the kinds of list, and the place of the scene's product on
    `new in` in its first two weeks."""
    f = data.table(c.CRM, "online_list_daily")
    v = data.sql(f"SELECT split_part(list_name, ':', 1) kind, SUM(clicks)::DOUBLE t FROM {f} WHERE date BETWEEN '{START}' AND '{END}' GROUP BY 1")
    v = v.set_index("kind").loc[[k for k in ordering.KINDS if k in set(v.kind)]].reset_index()
    world = h["world"]
    l0 = int(world.launch[np.flatnonzero(world.option_id == SCENE)[0]])
    e = data.sql(f"""SELECT SUM(clicks)::DOUBLE t, MEDIAN(position) s FROM {f} WHERE list_name = '{NEW_IN}' AND option_id = '{SCENE}'
            AND date BETWEEN '{data.date(l0)}' AND '{data.date(l0 + 13)}'""").iloc[0]
    return {"share": {r.kind: float(100 * r.t / v.t.sum()) for r in v.itertuples()}, "scene_clicks": float(e.t), "scene_position": float(e.s)}


def experiment(h: dict) -> dict:
    """The sums of a live experiment: how many sessions per arm, how many days on a site split evenly in two (80% power, 5% error)."""
    events, lines = data.table(c.CRM, "online_event"), data.table(c.CRM, "receipt_line")
    v = data.sql(f"""SELECT COUNT(DISTINCT session_id) "sessions", SUM((event_type = 'order')::INTEGER) "orders",
            SUM((event_type = 'list_view')::INTEGER) "list_views", SUM((event_type = 'click')::INTEGER) "clicks",
            COUNT(DISTINCT CAST(event_time AS DATE)) "days" FROM {events}""").iloc[0]
    p = float(v.orders / v.sessions)
    out = {k: float(v[k]) for k in v.index} | {"order_rate": p, "sessions_per_day": float(v.sessions / v.days)}
    # Revenue per session (net of returns): the basket moves too, so the same relative difference takes longer.
    b = data.sql(f"""WITH o AS (SELECT DISTINCT receipt_id FROM {events} WHERE event_type = 'order'),
            x AS (SELECT s.receipt_id, s.receipt_line_id, s.revenue FROM {lines} s JOIN o USING (receipt_id)),
            i AS (SELECT original_receipt_line_id receipt_line_id, SUM(revenue) returned FROM {lines} WHERE original_receipt_line_id IS NOT NULL GROUP BY 1),
            n AS (SELECT receipt_id, SUM(x.revenue + COALESCE(i.returned, 0)) net FROM x LEFT JOIN i USING (receipt_line_id) GROUP BY 1)
            SELECT AVG(net) "mean", AVG(net * net) "square", AVG((net <= 0.005)::INTEGER) "empty" FROM n""").iloc[0]
    out["basket_mean"], out["fully_returned"] = float(b["mean"]), float(b["empty"])
    out["revenue_factor"] = float((b["square"] / (p * b["mean"] ** 2) - 1) / ((1 - p) / p))
    for f in (1, 2, 5, 10):
        n = 2 * (1.96 + 0.8416) ** 2 * p * (1 - p) / (p * f / 100) ** 2
        out[f"difference_{f}"] = {"sessions_per_arm": float(n), "days": float(2 * n / out["sessions_per_day"]),
                                  "revenue_days": float(2 * n * out["revenue_factor"] / out["sessions_per_day"])}
    return out


def top_sales(s: dict, top: str, days=slice(None), lists=slice(None)) -> float:
    """The safeguard: what per cent of the units sold online that day were of a product in the first `top` positions of its category list."""
    x = s["sales_by_position"][days][:, lists]
    return float(100 * x[..., TOP[top]].sum() / x[..., 3].sum())


def clicks_and_sales(h: dict) -> dict:
    """In the published record (the measurement window): how far the most clicked and the best selling agree; purchases per 100 clicks
    by product line."""
    k = data.list_record(START, END)
    k = k[k.listed].copy()
    k["effective"] = k.impressions * h["curve"][k.position.to_numpy() - 1]
    k = k.merge(h["products"][["option_id", "line", "name"]], on="option_id")
    by_line = k.groupby("line")[["clicks", "purchases"]].sum()
    sales = k.groupby("option_id").agg(s=("purchases", "sum"), n=("day", "nunique"))
    o = k[k.list_name.str.startswith(CATEGORY)].groupby(["list_name", "option_id"], sort=False).agg(
        t=("clicks", "sum"), e=("effective", "sum"), n=("day", "nunique")).reset_index()
    o = ordering.arrange(o, ["list_name", "option_id"]).reset_index(drop=True)
    o = o[o.n >= 28]
    o["rate"], o["interest"] = o.option_id.map(sales.s / sales.n), o.t / o.e
    agreement, shared = {}, {}
    for l in ordering.lists(o.list_name):
        x = o[o.list_name == l]
        if len(x) >= 30:
            agreement[l] = {"n": len(x), "agreement": float(x.rate.corr(x.interest, method="spearman"))}
            shared[l] = len(set(x.nlargest(10, "rate").option_id) & set(x.nlargest(10, "interest").option_id))
    t = k.groupby("option_id")[["clicks", "purchases"]].sum()
    t = t[t.clicks >= 1000]
    r = 100 * t.purchases / t.clicks
    return {"purchases_per_100_clicks": {l: float(100 * v.purchases / v.clicks) for l, v in by_line.iterrows()},
            "overall": float(100 * by_line.purchases.sum() / by_line.clicks.sum()),
            "agreement": agreement, "top10_shared": shared,
            "purchase_spread": {q: float(np.percentile(r, int(q))) for q in ("10", "50", "90")}, "products": int(len(r))}


def two_lists(h: dict) -> dict:
    """The record of the learning year: the same product on the same day in both a category list and a search list; if it stands at
    the same position, is it clicked equally in the two?"""
    k = h["record"][h["record"].listed]
    take = ["day", "option_id", "position", "clicks", "impressions"]
    m = k[k.list_name.str.startswith(CATEGORY)][take].merge(k[k.list_name.str.startswith(SEARCH)][take], on=["day", "option_id"],
                                                             suffixes=("_category", "_search"))
    e = m[m.position_category == m.position_search]
    # the same product-days with equal weight: a difference in impressions must not disturb the mix of products
    yc, ys = e.clicks_category / e.impressions_category, e.clicks_search / e.impressions_search
    return {"product_days": int(len(m)), "same_position": int(len(e)), "category": float(100 * yc.mean()), "search": float(100 * ys.mean()),
            "search_over_category": float(ys.mean() / yc.mean()), "search_higher_pct": float(100 * (m.position_search < m.position_category).mean())}


SCENE = "MDL0560-BUR"
SCENE_ARMS = ["lumoda", "clicks", "corrected", "zip", "multiplied", "reserved", "oracle"]


def scene(h: dict) -> dict:
    """The story's skirt, its first 28 days: its place and clicks in the two lists from the published record; its place in the other
    arms from stream 0."""
    world = h["world"]
    o = int(np.flatnonzero(world.option_id == SCENE)[0])
    l0 = int(world.launch[o])
    cat, sea = world.lists[world.category_list[o]], world.lists[world.search_list[o]]
    k = data.list_record(data.date(l0 - 28), data.date(l0 + 28))
    k = k[k.listed].copy()
    k["effective"] = k.impressions * h["curve"][k.position.to_numpy() - 1]
    m = h["products"].set_index("option_id")
    label = lambda i: f"{m['name'][i]} ({m['colour'][i]})"
    by_day = []
    for d in range(l0, l0 + 28):
        r = {"day": d - l0 + 1, "sizes": float(100 * h["in_stock"][d, o]), "online_sales": int(world.sales[d, o])}
        for name, l in ((CATEGORY, cat), (SEARCH, sea)):
            x = k[(k.day == d) & (k.list_name == l)]
            y = x[x.option_id == SCENE]
            r[name] = {"length": len(x)} | ({"position": int(y.position.iloc[0]), "clicks": int(y.clicks.iloc[0]),
                                             "impressions": int(y.impressions.iloc[0]), "purchases": int(y.purchases.iloc[0])} if len(y) else {})
        by_day.append(r)
    first = k[(k.list_name == cat) & (k.day >= l0) & (k.day < l0 + 14)]
    top = first.groupby("option_id", sort=False).agg(position=("position", "median"), clicks=("clicks", "sum"), effective=("effective", "sum"),
                                                     impressions=("impressions", "sum"), purchases=("purchases", "sum"), days=("day", "nunique"))
    top = top.loc[ordering.options(top.index)]
    top["interest"] = top.clicks / top.effective
    top["interest_rank"] = top.interest.rank(ascending=False).astype(int)
    top["online_sales"] = [int(world.sales[l0:l0 + 14, np.flatnonzero(world.option_id == x)[0]].sum()) for x in top.index]     # from every list
    top["name"] = [label(x) for x in top.index]
    trousers = str(top[top.position <= 10].clicks.idxmin())     # standing at the top and clicked least: the black trousers
    arms, day14 = {}, {}
    for arm in SCENE_ARMS:
        s = load(arm, 0)["positions"]
        x = s[:, (s[3] == o) & (s[1] == world.category_list[o]) & (s[0] >= l0) & (s[0] < l0 + 28)]
        where = dict(zip((x[0] - l0 + 1).tolist(), x[2].tolist()))
        arms[arm] = [where.get(g) for g in range(1, 29)]
        if arm in ("lumoda", "corrected", "zip"):               # the top of the list two weeks after the launch
            x = s[:, (s[1] == world.category_list[o]) & (s[0] == l0 + 13)]
            day14[arm] = [label(i) + (" *" if i == trousers else "") for i in world.option_id[x[3][np.argsort(x[2])]]]
    return {"product": label(SCENE), "category": cat, "search": sea, "by_day": by_day, "arm_positions": arms, "list_day14": day14,
            "trousers": top.loc[trousers].to_dict(),
            "list_mean_interest": float(first.clicks.sum() / first.effective.sum()),
            "first_fortnight": top.sort_values("position").head(8).reset_index().to_dict("records") + top[top.index == SCENE].reset_index().to_dict("records")}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    h = runs.prepare(check=False)
    world, a = h["world"], data.day(START)
    out = {} if os.environ.get("LUMODA_PR_TRIAL") else {"check": verify(world, data.list_record(HISTORY_START, END), data.day(END))}
    hidden = hidden_curve(LENGTH)
    out["curve"] = {"raw": raw_curve(h["record"]).tolist(), "corrected": h["curve"].tolist(), "hidden": hidden.tolist(),
                    "max_deviation_pct": float(100 * np.abs(h["curve"] / hidden - 1).max())}
    kind = world.list_kind
    days = {name: slice(data.day(x) - a, data.day(y) - a + 1) for name, x, y in HALF_YEARS}
    age = new_mask(h)
    measured = [l for l in world.lists if l.startswith((CATEGORY + ":", SEARCH + ":"))]
    categories = [l for l in world.lists if l.startswith(CATEGORY + ":")]
    raw: dict = {}
    for arm in ARMS:
        r = {"clicks_per_100": [], "g5": [], "g10": [], "g24": [], "sized": [], "new": [], "realised": [], "half_year": {y: [] for y in days},
             "half_year_top10": {y: [] for y in days}, "kind": {CATEGORY: [], SEARCH: []}, "list": {l: [] for l in measured},
             "list10": {l: [] for l in categories}, "list_sized": {l: [] for l in categories}, "age": {f"{x}-{y}": [] for x, y in AGES}}
        for i in range(STREAMS):
            s = load(arm, i)
            r["clicks_per_100"].append(clicks_per_100(s, "expected"))
            r["sized"].append(clicks_per_100(s, "sized"))
            for top in TOP:
                r["g" + top].append(top_sales(s, top))
            v = s["weight"].sum()
            r["new"].append(float(100 * s["option_clicks"][(age >= 0) & (age < NEW_PERIOD)].sum() / v))
            r["realised"].append(float(100 * s["realised"].sum() / v))
            for y, g in days.items():
                r["half_year"][y].append(clicks_per_100(s, "expected", g))
                r["half_year_top10"][y].append(top_sales(s, "10", g))
            for name, t in ((CATEGORY, CATEGORY_KIND), (SEARCH, SEARCH_KIND)):
                r["kind"][name].append(clicks_per_100(s, "expected", slice(None), np.flatnonzero(kind == t)))
            for l in r["list"]:
                r["list"][l].append(clicks_per_100(s, "expected", slice(None), [world.lists.index(l)]))
            for l in r["list10"]:
                i0 = [world.lists.index(l)]
                r["list10"][l].append(top_sales(s, "10", slice(None), i0))
                r["list_sized"][l].append(clicks_per_100(s, "sized", slice(None), i0))
            for x, y in AGES:
                r["age"][f"{x}-{y}"].append(float(s["option_clicks"][(age >= x) & (age <= y)].sum()))
        r["position"] = position_measures(h, arm)
        raw[arm] = r
        print(f"{arm:20s} {np.median(r['clicks_per_100']):6.2f}  sold in the first 10 {np.median(r['g10']):.1f}%  sized {np.median(r['sized']):6.2f}  "
              f"new {np.median(r['new']):.2f}", flush=True)
    L, K = raw[BASELINE], raw["oracle"]
    out["arm"] = {}
    for arm, r in raw.items():
        out["arm"][arm] = {
            "clicks_per_100": summary(r["clicks_per_100"]), "realised": summary(r["realised"]), "difference": relative(r["clicks_per_100"], L["clicks_per_100"]),
            "sized": summary(r["sized"]), "sized_difference": relative(r["sized"], L["sized"]),
            "unsized": summary(np.array(r["clicks_per_100"]) - np.array(r["sized"])),
            "top_sales": {top: summary(r["g" + top]) for top in TOP},
            "new": summary(r["new"]), "new_difference": relative(r["new"], L["new"]),
            "other": summary(np.array(r["clicks_per_100"]) - r["new"]),
            "other_difference": relative(np.array(r["clicks_per_100"]) - r["new"], np.array(L["clicks_per_100"]) - L["new"]),
            "ceiling_share": summary(100 * (np.array(r["clicks_per_100"]) - L["clicks_per_100"]) / (np.array(K["clicks_per_100"]) - L["clicks_per_100"])),
            "half_year": {y: relative(v, L["half_year"][y]) for y, v in r["half_year"].items()},
            "half_year_top10": {y: summary(v) for y, v in r["half_year_top10"].items()},
            "kind": {t: relative(v, L["kind"][t]) for t, v in r["kind"].items()},
            "list": {l: {"clicks_per_100": summary(v), "difference": relative(v, L["list"][l])} | (
                {"top10": summary(r["list10"][l]), "sized": summary(r["list_sized"][l])} if l in r["list10"] else {}) for l, v in r["list"].items()},
            "age_vs_oracle": {y: summary(100 * np.array(v) / np.array(K["age"][y])) for y, v in r["age"].items()},
            "age_vs_lumoda": {y: relative(v, L["age"][y]) for y, v in r["age"].items()},
            "position": r["position"]}
    out["pairs"] = {f"{x} − {y}": {"clicks_per_100": relative(raw[x]["clicks_per_100"], raw[y]["clicks_per_100"]),
                                   "sized": relative(raw[x]["sized"], raw[y]["sized"]), "new": relative(raw[x]["new"], raw[y]["new"])} for x, y in PAIRS}
    m = out["arm"][HEADLINE]
    out["verdict"] = bool(m["difference"]["positive"] == STREAMS and all(v["positive"] == STREAMS for v in m["half_year"].values()))
    s = load(BASELINE, 0)
    out["traffic"] = {"views_per_day": float(s["weight"].sum() / len(s["weight"])), "days": int(len(s["weight"]))}
    out["experiment"] = experiment(h)
    out["clicks_and_sales"] = clicks_and_sales(h)
    out["scene"] = scene(h)
    out["two_lists"] = two_lists(h)
    out["list_kinds"] = list_kinds(h)
    rec = h["record"]
    out["top_click_share"] = {str(n): float(100 * rec[rec.list_name.str.startswith(CATEGORY) & (rec.position <= n)].clicks.sum()
                                            / rec[rec.list_name.str.startswith(CATEGORY)].clicks.sum()) for n in (5, 10, 24)}
    c.OUTPUT.mkdir(parents=True, exist_ok=True)
    (c.OUTPUT / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
