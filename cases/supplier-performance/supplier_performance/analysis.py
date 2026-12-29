"""Every measure → output/analysis.json. The runs must be in the cache (`game run`); a missing one is run.

    python -m supplier_performance.analysis
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from supplier_performance import capacity, data, engine, game, ordering, selection
from supplier_performance import constants as c
from supplier_performance.scorecard import bridges, raw_price, score

FIRST_K = (5, 10, 20, 40)


def _agreement(a, b) -> float:
    return float(spearmanr(a, b, nan_policy="omit")[0])


def scorecard_section(con, b: selection.Info, w) -> dict:
    t = data.deliveries(con)
    g = w.hidden_suppliers.set_index("supplier_id")
    k = b.scorecard.copy()
    k["name"] = b.suppliers["name"].to_numpy()
    k["origin"] = b.suppliers["origin"].to_numpy()
    k["score"] = score(b.scorecard, b.models, b.suppliers)
    in_order = t.assign(rate=t["defective"] / t["units"])
    far, expected = (b.suppliers["origin"] == "Far East").to_numpy(), g["expected_delay_days"].reindex(b.suppliers["supplier_id"]).to_numpy()
    learning = {}
    for n in FIRST_K:
        e = in_order.groupby("supplier_id").head(n).groupby("supplier_id")[["rate", "deviation"]].mean().reindex(b.suppliers["supplier_id"])
        learning[n] = {"deviation_far": _agreement(e["deviation"].to_numpy()[far], expected[far]), "defective": _agreement(e["rate"], g["defect_rate"]),
                       "deviation": _agreement(e["deviation"], g["expected_delay_days"]),
                       "enough": int((t.groupby("supplier_id").size() >= n).sum())}
    origins = t.merge(b.suppliers[["supplier_id", "origin"]], on="supplier_id")
    initial = origins[origins["type"] == "initial"]
    origin_only = b.suppliers["origin"].map(origins.groupby("origin")["deviation"].mean()).to_numpy()
    overflow = t["defective"] > t["sample_size"]
    example = t[overflow].assign(o=lambda d: d["defective"] / d["sample_size"]).sort_values("units").iloc[-1]
    return {
        "deliveries": len(t), "units": int(t["units"].sum()), "defective": int(t["defective"].sum()), "defect_rate": float(t["defective"].sum() / t["units"].sum()),
        "overflow_share": float(overflow.mean()),
        "overflow_example": {a: int(example[a]) for a in ("units", "sample_size", "defective")},
        "agreement": {"defective": _agreement(k["defect_rate"], g["defect_rate"]), "wrong": _agreement(k["wrong_rate"], g["defect_rate"]),
                      "deviation": _agreement(k["deviation"], g["expected_delay_days"]), "origin_only": _agreement(origin_only, expected),
                      "deviation_far": _agreement(k["deviation"].to_numpy()[far], expected[far])},
        "learning": learning,
        "origin": {m: {"deliveries": len(d), "deviation": float(d["deviation"].mean()), "max": int(d["deviation"].max()), "defective": float(d["defective"].sum() / d["units"].sum())}
                   for m, d in ordering.groups(origins, ["origin"])},
        "initial_order": {m: {"n": len(d), "past_launch": float((d["deviation"] > c.DELIVERY_LEAD).mean())} for m, d in ordering.groups(initial, ["origin"])},
        "rows": k.reset_index().to_dict("records"),
    }


def price_section(b: selection.Info, w) -> dict:
    g, m = w.hidden_suppliers, b.models
    raw = raw_price(m, b.suppliers)
    truth = g["cost_multiplier"].to_numpy()
    name = b.suppliers["name"].to_numpy()
    subcategories = ordering.sort("subcategory", m["subcategory"].unique())
    x = b.price.multiplier(subcategories)
    n = m.groupby(["subcategory", "supplier_id"]).size().unstack(fill_value=0).reindex(index=subcategories, columns=b.suppliers["supplier_id"], fill_value=0)
    by_subcategory = {a: [{"name": name[s], "model": int(n.iloc[i, s]), "multiplier": float(x[i, s])} for s in np.argsort(x[i]) if n.iloc[i, s] > 0]
                      for i, a in enumerate(subcategories)}
    return {
        "model": len(m), "noise": b.price.noise, "specialism": b.price.specialist_discount, "specialism_truth": engine.SPECIALIST_COST_MULTIPLIER,
        "agreement": {"raw": _agreement(raw, truth), "like_for_like": _agreement(b.price.index, truth)},
        "bridges": [[name[list(b.suppliers["supplier_id"]).index(t)] for t in k] for k in bridges(m)],
        "single_supplier": [a for a in subcategories if (n.loc[a] >= c.MIN_MODELS).sum() == 1],
        "rows": [{"name": name[s], "origin": b.suppliers["origin"][s], "raw": float(raw[s]), "like_for_like": float(b.price.index[s]), "error": float(b.price.error[s]),
                  "model": int(b.price.model_count[s]), "truth": float(truth[s] / truth.mean()),
                  "main_subcategory": n.columns.size and n.iloc[:, s].idxmax(), "base": float(m.loc[m["supplier_id"] == b.suppliers["supplier_id"][s], "cost"].mean())}
                 for s in range(len(name))],
        "by_subcategory": by_subcategory,
    }


def speed_section(con, b: selection.Info) -> dict:
    r = b.repeat.assign(repeat_cost=lambda d: d["repeat"] * d["cost"], initial_value=lambda d: d["initial"] * d["cost"])
    r["gain"] = r["extra_units"] * r["extra_price"] - r["repeat_cost"]
    cells = [{"origin": m, "wave": int(d), "options": len(x), "with_repeat": int((x["repeat"] > 0).sum()), "repeat_units": int(x["repeat"].sum()), "extra_units": float(x["extra_units"].sum()),
              "repeat_cost": float(x["repeat_cost"].sum()), "gain": float(x["gain"].sum()), "initial_value": float(x["initial_value"].sum()),
              "ratio": float(x["gain"].sum() / x["initial_value"].sum())} for (m, d), x in ordering.groups(r, ["origin", "wave"])]
    data.clean_sales(con)
    late = con.execute(f"""
        WITH o AS (SELECT option_id::VARCHAR option_id, any_value(launch_date)::DATE l, any_value(supplier_id)::VARCHAR t FROM product
                   WHERE season_code::VARCHAR IN ({data._closed_seasons(c.DECISION_DATE)}) GROUP BY 1),
        p AS (SELECT option_id::VARCHAR option_id, any_value(actual_delivery)::DATE g, SUM(units) units FROM purchase_order WHERE type::VARCHAR = 'initial' GROUP BY 1),
        s AS (SELECT u.option_id::VARCHAR option_id, SUM(CASE WHEN x.date < o.l + 28 THEN x.units ELSE 0 END) a28, SUM(x.units) a
              FROM clean_sales x JOIN product u USING (product_id) JOIN o ON o.option_id = u.option_id::VARCHAR GROUP BY 1)
        SELECT date_diff('day', o.l, p.g) late, s.a28 / p.units p28, s.a / p.units all_
        FROM o JOIN p USING (option_id) JOIN s USING (option_id) JOIN supplier t ON t.supplier_id::VARCHAR = o.t WHERE t.origin::VARCHAR = 'Far East'""").df()
    summary = {name: {"n": len(x), "p28": float(x["p28"].median()), "all": float(x["all_"].median())}
               for name, x in (("on_time", late[late["late"] <= 0]), ("late", late[late["late"] > 0]))}
    return {"seasons": sorted(r["season"].unique()), "cells": cells, "late_arrivals": summary, "per_day": data.cost_of_markdown(con),
            "repeat_order_weeks": {m: (int(x["repeat_order_weeks"].min()), int(x["repeat_order_weeks"].max())) for m, x in ordering.groups(b.suppliers, ["origin"])}}


class Measure:
    def __init__(self, w):
        op = w.options
        self.w, self.decision = w, engine.decision_options(w)
        self.season, self.subcategory = op["season_code"].to_numpy(), op["subcategory"].to_numpy()
        self.measured = self.decision & np.isin(self.season, c.MEASURED_SEASONS)
        self.origin = w.suppliers["origin"].to_numpy()

    def total(self, d: pd.DataFrame, i: np.ndarray) -> dict:
        x, a = d[i], d["cost"][i]
        return {"revenue": float(x["revenue"].sum()), "purchases": float((x["bought"] * a).sum()), "net": float((x["revenue"] - x["bought"] * a).sum()),
                "defective_try": float((x["defective"] * a).sum()), "bought": int(x["bought"].sum()), "repeat": int(x["bought_repeat"].sum()),
                "repeat_try": float((x["bought_repeat"] * a).sum()), "sold": int(x["sold"].sum()),
                "leftover_try": float(((x["bought"] - x["defective"] - x["sold"]) * a).sum()), "net_with_leftover": float((x["revenue"] - (x["defective"] + x["sold"]) * a).sum()),
                "far_repeat": int(x["bought_repeat"][self.origin[x["supplier"]] == "Far East"].sum()),
                "late": int((x["initial_delivery"] > x["launch"]).sum()), "far": int((self.origin[x["supplier"]] == "Far East").sum())}

    def gap(self, arm: str, i: np.ndarray) -> dict:
        """Path by path the arm − Lumoda, the median and the number of paths with a plus sign."""
        s = [(self.total(game.run(arm, y), i), self.total(game.run("lumoda", y), i)) for y in c.PATHS]
        o = {}
        for a in s[0][0]:
            f = [x[a] - l[a] for x, l in s]
            o[a] = {"paths": f, "median": float(np.median(f)), "plus": int(sum(v > 0 for v in f)), "level": float(np.median([x[a] for x, _ in s]))}
        return o


def result_section(o: Measure) -> dict:
    sets = {"measured": o.measured, **{z: o.decision & (o.season == z) for z in (*c.MEASURED_SEASONS, c.OPEN_SEASON)}, "outside_decision": ~o.decision}
    s = {arm: {name: o.gap(arm, i) for name, i in sets.items()} for arm in game.ARMS}
    # Two arms on the same path (the share of the speed term, of the candidate set, of the ban)
    pairs = {}
    for a, b in (("total", "wide"), ("total", "total_narrow"), ("total", "lumoda_no_far_repeat"), ("total", "domestic"), ("oracle_total", "total"),
                 ("wide_no_far_repeat", "wide"), ("total", "wide_no_far_repeat"), ("total_no_far_repeat", "total"), ("total_no_far_repeat", "wide_no_far_repeat"),
                 ("narrow", "score"), ("oracle_total", "oracle_price")):
        f = [s[a]["measured"]["net"]["paths"][y] - s[b]["measured"]["net"]["paths"][y] for y in range(len(c.PATHS))]
        pairs[f"{a}|{b}"] = {"paths": f, "median": float(np.median(f)), "plus": int(sum(v > 0 for v in f)),
                             "seasons": {z: float(np.median(np.subtract(s[a][z]["net"]["paths"], s[b][z]["net"]["paths"]))) for z in (*c.MEASURED_SEASONS, c.OPEN_SEASON)}}
    return {"options": {name: int(i.sum()) for name, i in sets.items()}, "arm": s, "pairs": pairs}


def breakdown(o: Measure, arm: str) -> dict:
    """The change of origin and the subcategory in the measured seasons: the median of the paths."""
    first, k = game.run("lumoda", 0), game.run(arm, 0)
    e, y = o.origin[first["supplier"]], o.origin[k["supplier"]]
    moved = (first["supplier"] != k["supplier"]).to_numpy()
    r = {"changed": int((moved & o.measured).sum()), "changed_decision": int((moved & o.decision).sum()), "origin": {}, "by_subcategory": {}}
    for a in ordering.sort("origin", e):
        for b in ordering.sort("origin", y):
            i = o.measured & (e == a) & (y == b) & moved
            if i.any():
                f = o.gap(arm, i)
                r["origin"][f"{a}>{b}"] = {"n": int(i.sum()), **{x: f[x]["median"] for x in ("revenue", "purchases", "net", "repeat")}}
    for a in ordering.sort("subcategory", o.subcategory):
        f = o.gap(arm, o.measured & (o.subcategory == a))
        r["by_subcategory"][a] = {x: f[x]["median"] for x in ("revenue", "purchases", "net", "repeat")} | {"net_plus": f["net"]["plus"]}
    return r


def assignment_section(o: Measure) -> dict:
    name = o.w.suppliers["name"].to_numpy()
    r = {}
    for arm, (rule, _) in game.ARMS.items():
        t = (o.w.supplier_index if rule is None else game.assignment(rule))
        k = t[o.decision]
        r[arm] = {"changed": float((k != o.w.supplier_index[o.decision]).mean()),
                  "origin": {m: float((o.origin[k] == m).mean()) for m in ordering.sort("origin", o.origin)},
                  "by_subcategory": {a: {name[s]: int(n) for s, n in pd.Series(t[o.decision & (o.subcategory == a)]).value_counts().items()}
                                     for a in ordering.sort("subcategory", o.subcategory)}}
    return r


def scene_mask(o: Measure) -> np.ndarray:
    """The dresses of the story: Ege → Ningbo (`narrow`)."""
    name = o.w.suppliers["name"].to_numpy()
    e, y = name[game.run("lumoda", 0)["supplier"]], name[game.run("narrow", 0)["supplier"]]
    return o.measured & (o.subcategory == "Dress") & (e == "Ege Tekstil") & (y == "Ningbo Hengtai Garment")


def scene(o: Measure, arm: str = "narrow") -> dict:
    """Moves to a cheaper supplier inside one subcategory: the (subcategory, old, new) triples that carry the most options."""
    name = o.w.suppliers["name"].to_numpy()
    e, y = game.run("lumoda", 0)["supplier"].to_numpy(), game.run(arm, 0)["supplier"].to_numpy()
    d = pd.DataFrame({"subcategory": o.subcategory, "e": e, "y": y})[o.measured & (e != y)]
    r = []
    for (a, i, j), g in ordering.groups(d, ["subcategory", "e", "y"]):
        m = np.zeros(len(e), dtype=bool)
        m[g.index] = True
        f = o.gap(arm, m)
        lum = o.total(game.run("lumoda", 0), m)
        unit = [float((game.run(x, 0)["cost"][m] * game.run("lumoda", 0)["bought_initial"][m]).sum() / game.run("lumoda", 0)["bought_initial"][m].sum()) for x in ("lumoda", arm)]
        r.append({"subcategory": a, "old": name[i], "new": name[j], "n": len(g), "lumoda": lum, "unit_old": unit[0], "unit_new": unit[1],
                  "gap": {x: {"median": f[x]["median"], "plus": f[x]["plus"], "level": f[x]["level"]} for x in f}})
    return {"arm": arm, "rows": sorted(r, key=lambda x: -x["n"])}


def example(b: selection.Info, o: Measure, subcategory: str = "Dress") -> dict:
    """The items of the total cost in one subcategory: every candidate, for a product worth TRY 100; speed by wave."""
    opt, _, _ = game.inputs()
    i = int(np.flatnonzero((opt["subcategory"] == subcategory) & (opt["line"] == "Collection"))[0])
    one = opt.iloc[[i]]
    multiplier, defect = b.price.multiplier(one["subcategory"])[0], b.scorecard["defect_rate"].to_numpy()
    narrow, wide = selection.proven(b, one)[0], np.isfinite(selection.arm_cost("wide", b, one)[0])
    speed = {d: selection.speed_table(b, one.assign(wave=d))[0] for d in (1, 2, 3)}
    late = b.late * selection.initial_overrun(b)
    n = b.models[b.models["subcategory"] == subcategory].groupby("supplier_id").size().reindex(b.suppliers["supplier_id"], fill_value=0).to_numpy()
    r = [{"name": b.suppliers["name"][s], "origin": o.origin[s], "model": int(n[s]), "proven": bool(narrow[s]), "like_for_like": float(multiplier[s]),
          "defective": float(multiplier[s] / (1 - defect[s]) - multiplier[s]), "late": float(late[s]), "speed": {d: float(h[s]) for d, h in speed.items()},
          "total": {d: float(multiplier[s] / (1 - defect[s]) + late[s] - h[s]) for d, h in speed.items()}} for s in np.flatnonzero(wide)]
    return {"subcategory": subcategory, "rows": sorted(r, key=lambda x: x["like_for_like"]),
            "wave": {int(d): int(x) for d, x in opt.loc[opt["subcategory"] == subcategory, "wave"].value_counts().items()}}


def candidate_capacity(b: selection.Info, o: Measure) -> dict:
    """How many candidates there are, how much of the choice is unproven in its subcategory, how many supplier-seasons are full."""
    opt, _, demand = game.inputs()
    narrow, wide = selection.proven(b, opt), np.isfinite(selection.arm_cost("wide", b, opt))
    cap, season = o.w.hidden_suppliers["season_capacity_units"].to_numpy(), opt["season_code"].to_numpy()
    outside = lambda a: float((~wide[np.arange(len(a)), a] & (a != o.w.supplier_index[o.decision])).mean())
    r = {"candidates_narrow": float(narrow.sum(1).mean()), "candidates_wide": float(wide.sum(1).mean()), "single_candidate_narrow": float((narrow.sum(1) <= 1).mean()), "arm": {}}
    for arm, (rule, _) in game.ARMS.items():
        a = (o.w.supplier_index if rule is None else game.assignment(rule))[o.decision]
        full = [np.bincount(a[season == z], weights=demand[season == z], minlength=len(cap)) / cap for z in np.unique(season)]
        r["arm"][arm] = {"not_candidate": outside(a), "unproven": float((~narrow[np.arange(len(a)), a]).mean()), "full": int(sum((d > 0.95).sum() for d in full)),
                         "cells": int(sum(len(d) for d in full)), "suppliers": int(len(np.unique(a)))}
    return r


def one_model(o: Measure, arm: str, i: np.ndarray) -> dict:
    """What is left when the model that adds most to the result in its own direction (all its colours) is taken out."""
    model = o.w.options["model_code"].to_numpy()
    net = np.array([((k["revenue"] - k["bought"] * k["cost"]) - (l["revenue"] - l["bought"] * l["cost"])).to_numpy()
                    for k, l in ((game.run(arm, y), game.run("lumoda", y)) for y in c.PATHS)])
    direction = np.sign(np.median(net[:, i].sum(1)))
    contribution = pd.Series(np.median(net, 0)[i] * direction).groupby(model[i]).sum()
    top = contribution.idxmax()
    j = i & (model == top)
    rest = net[:, i & ~j].sum(1)
    n = net[:, i]
    moved = np.abs(n).max(0) > 0
    return {"model": str(top), "subcategory": str(o.subcategory[j][0]), "colours": int(j.sum()), "cost": float(game.run("lumoda", 0)["cost"][j].mean()), "options": int(i.sum()),
            "whole": float(np.median(net[:, i].sum(1))), "share": float(np.median(net[:, j].sum(1))), "rest": float(np.median(rest)), "rest_plus": int((rest > 0).sum()),
            "moved": int(moved.sum()), "better": int((np.median(n, 0) > 0).sum()), "better_paths": [int(x) for x in (n > 0).sum(1)]}


def capacity_section(o: Measure) -> dict:
    """The repeat orders above capacity in the main runs; the result when the repeat order takes room from capacity too."""
    cap = o.w.hidden_suppliers["season_capacity_units"].to_numpy()
    r = {"main": {}, "arm": {}}
    for arm in ("lumoda", "wide_no_far_repeat", "total", "domestic"):
        over, excess, repeat = [], [], []
        for y in c.PATHS:
            x, n, u = game.run(arm, y), 0, 0.0
            for z in c.MEASURED_SEASONS:
                i = o.decision & (o.season == z)
                initial, again = (np.bincount(x["supplier"][i], weights=x[column][i], minlength=len(cap)) for column in ("bought_initial", "bought_repeat"))
                n += int((initial + again > cap).sum())
                u += float(np.maximum(initial + again - np.maximum(cap, initial), 0).sum())
            over.append(n), excess.append(u), repeat.append(float(x["bought_repeat"][o.measured].sum()))
        r["main"][arm] = {"over": float(np.median(over)), "excess": float(np.median(excess)), "repeat": float(np.median(repeat))}
    for arm in capacity.ARMS:
        r["arm"][arm] = {}
        for name, i in (("measured", o.measured), *((z, o.decision & (o.season == z)) for z in (*c.MEASURED_SEASONS, c.OPEN_SEASON))):
            s = [(o.total(capacity.run(arm, y), i), o.total(capacity.run("lumoda", y), i)) for y in c.PATHS]
            r["arm"][arm][name] = {a: {"paths": [x[a] - l[a] for x, l in s], "median": float(np.median([x[a] - l[a] for x, l in s])), "level": float(np.median([x[a] for x, _ in s])),
                                       "plus": int(sum(x[a] > l[a] for x, l in s))} for a in ("purchases", "revenue", "net", "net_with_leftover", "repeat")}
    f = np.subtract(r["arm"]["total_reserved"]["measured"]["net"]["paths"], r["arm"]["wide_no_far_repeat"]["measured"]["net"]["paths"])
    r["reserved_vs_wide"] = {"median": float(np.median(f)), "plus": int((f > 0).sum())}
    reserved, k = capacity.assignment("total_reserved"), o.decision
    r["reserved_assignment"] = {"changed": float((reserved[k] != game.assignment("total")[k]).mean()),
                                "origin": {m: float((o.origin[reserved[k]] == m).mean()) for m in ordering.sort("origin", o.origin)}}
    return r


def own_cost(o: Measure, b: selection.Info) -> dict:
    """The change the rule expects by its own measure, subcategory by subcategory (the two measured seasons, TRY)."""
    opt, product, demand = game.inputs()
    x, new, old = selection.cost(b, opt, True), game.assignment("total")[o.decision], o.w.supplier_index[o.decision]
    r, i = np.arange(len(opt)), np.isin(opt["season_code"], c.MEASURED_SEASONS)
    labels = opt["subcategory"].to_numpy()[i]
    expected = pd.Series((product * demand * (x[r, new] - x[r, old]))[i]).groupby(labels).sum()
    return {a: float(expected[a]) for a in ordering.sort("subcategory", labels)}


def sensitivity(o: Measure, b: selection.Info) -> dict:
    """How much the assignment changes when an assumption changes (runs nothing)."""
    from dataclasses import replace

    w, k = o.w, o.decision
    main_ = game.assignment("total")[k]
    opt, product, demand = game.inputs()
    cap = w.hidden_suppliers["season_capacity_units"].to_numpy()
    r = {}
    for name, x in (("no_delay_cost", replace(b, late=0.0)), ("speed_half", replace(b, speed=b.speed / 2)), ("speed_one_and_half", replace(b, speed=b.speed * 1.5))):
        a = selection.assign(selection.arm_cost("total", x, opt), product * demand, demand, opt["season_code"].to_numpy(), cap, w.supplier_index[k])
        r[name] = {"changed": float((a != main_).mean()), "domestic": float((o.origin[a] == "Domestic").mean())}
    return r


def main() -> None:
    con, b, w = data.connect(), game.info(), engine.lumoda_world()
    o = Measure(w)
    a = {
        "decision_options": int(o.decision.sum()), "paths": len(c.PATHS),
        "orders_total": con.execute("SELECT COUNT(DISTINCT order_id) FROM purchase_order").fetchone()[0],
        "scorecard": scorecard_section(con, b, w), "price": price_section(b, w), "speed": speed_section(con, b), "assignment": assignment_section(o),
        "result": result_section(o), "breakdown": {k: breakdown(o, k) for k in ("raw", "narrow", "wide", "total", "domestic")}, "scene": scene(o),
        "sensitivity": sensitivity(o, b), "example": example(b, o), "candidates": candidate_capacity(b, o),
        "capacity": capacity_section(o), "own_cost": own_cost(o, b),
        "one_model": {"narrow": one_model(o, "narrow", o.measured), "wide": one_model(o, "wide", o.measured), "total": one_model(o, "total", o.measured),
                      "scene": one_model(o, "narrow", scene_mask(o))},
        "demo": {arm: {a: {x: o.gap(arm, o.measured & (o.subcategory == a))[x] for x in ("revenue", "purchases", "net", "repeat")} | {"options": int((o.measured & (o.subcategory == a)).sum())}
                       for a in ordering.sort("subcategory", o.subcategory)} for arm in game.ARMS if arm != "lumoda"},
    }
    game.OUTPUT.mkdir(parents=True, exist_ok=True)
    (game.OUTPUT / "analysis.json").write_text(json.dumps(a, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
