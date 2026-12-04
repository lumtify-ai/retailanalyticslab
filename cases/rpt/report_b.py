"""The report's B sections (the game): CANDIDATE (article 4), QUANTITY (article 5), RESULT
and PATHS (article 6).

`report.py` calls it (`prepare_b`, then the sections); it does not run alone (it rests on
A's data).

The runs are read from `game`'s cache (the same keys as `game.allocation_table` /
`all_arms`: the grid is not run again). `game.py` is in the run code digest (Ruling R3);
the forms of the measurement helpers this report needs are copies here
(`measure_arms`: `game.summary_table` + the option tables; `choice_runs`:
`game.allocation_table` + the runs), game.py does not change.

The metrics come from each run's hidden truth (`metrics`, `Run.truth`); no referee here.
The oracle (Ruling R7): the arm that knows the demand of the `no_rpt` run with the same
seed, "knowing the future demand had no RPT been given"; it thinks at chain level and is
not an upper bound.
"""

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from report import (GAME, ORIGINS, STORY_SEASON, WEEKS, DECISION_H, d_, diff, fifo_checks, heading, metric_checks,
                    mn, product_name, ratio, s, share, sub, try_, y)
from repeat_order import allocation, candidate, engine, game, metrics, paths, quantity, source, story

ARM_NAME = {
    "no_rpt": "No RPT", "current": "Banu", "frr2": "FRR, h=2", "frr3": "FRR, h=3",
    "recommend": "recommend (LightGBM)", "recommend_logistic": "recommend (logistic)", "oracle": "oracle",
}
FEATURE_NAME = {
    "h": "decision week h", "str": "chain STR", "in_stock_store_share": "in-stock store share",
    "broken_store_share": "broken store share", "rate_q1": "adjusted weekly rate ÷ initial buy",
    "d_q1": "d estimate ÷ initial buy", "frr_q1": "FRR estimate ÷ initial buy", "cover": "stock cover (weeks)",
    "weeks_to_markdown": "weeks to markdown", "L": "supplier's RPT lead time",
    "remaining_fp": "full-price demand share left after arrival", "extra_q1": "estimated extra demand ÷ initial buy",
    "moq_ratio": "MOQ ÷ estimated extra demand", "far_east": "Far East supplier",
}


@dataclass
class DataB:
    choice: pd.DataFrame                   # the SS24 allocation choice (season summary per rule)
    best: str
    K: dict                                # (arm, rule) → RunRecord
    choice_runs: dict                      # rule → RunRecord (SS24)
    o: dict = field(default_factory=dict)  # (arm, rule, season) → option table (against no_rpt)
    sz: dict = field(default_factory=dict)  # (arm, rule, season) → season summary
    fate: dict = field(default_factory=dict)  # (arm, rule, season) → FIFO fate (from the run's tables)
    validation: pd.DataFrame | None = None
    paths: dict | None = None
    game_json: dict | None = None
    preparation_from_cache: bool = True

    def cache_state(self) -> dict:
        d = {"lumoda (preparation)": bool(self.preparation_from_cache)}
        d |= {f"{k}|{r}": bool(v.from_cache) for (k, r), v in self.K.items() if (k, r) != ("current", "a")}
        d |= {f"choice {r}": bool(v.from_cache) for r, v in self.choice_runs.items()}
        return d


FIFO_ARMS = [("current", "a"), ("current", "b"), ("current", "c"), ("current", "d"), ("frr3", "b"),
             ("recommend", "b"), ("recommend_logistic", "b"), ("oracle", "b")]


def _text(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    return df


def run_fate(run, opt: pd.DataFrame, season: str) -> pd.DataFrame:
    """A run's RPT fate (`story.rpt_fate`, FIFO), from the run's own tables: the season's
    Collection SKUs; `dc_stock` only Mondays (as the published loader)."""
    c = opt[(opt["season_code"] == season) & (opt["line"] == "Collection")]
    u = _text(run.table("product", ["product_id", "option_id"]))
    u = u[u["option_id"].isin(set(c["option_id"].astype(str)))]
    sku = list(u["product_id"])
    ds = _text(run.table("dc_stock", ["date", "product_id", "units"], products=sku))
    sa = _text(run.table("sales", ["date", "store_id", "product_id", "units"], products=sku))
    t = {
        "product": u,
        "purchase_order": _text(run.table("purchase_order", products=sku)),
        "quality_control": _text(run.table("quality_control")),
        "dc_stock": ds[pd.to_datetime(ds["date"]).dt.dayofweek == 0].reset_index(drop=True),
        "shipment": _text(run.table("shipment", ["date", "arrival_date", "source", "destination", "product_id",
                                                 "units", "type"], products=sku)),
        "sales": sa[sa["store_id"] == source.ONLINE].reset_index(drop=True),
    }
    return story.rpt_fate(t, opt, season)


def choice_runs(H) -> tuple[pd.DataFrame, dict]:
    """A copy of `game.allocation_table` (the same run names and parameters: from the cache), with the runs."""
    rows, runs = [], {}
    for rule in allocation.RULE_NAMES:
        rep = game.allocation_policy(H, rule, (game.CHOICE_SEASON,))
        k = game._run(f"p{H.path}_choice_{rule}", None, replenishment=rep,
                      parameters={"choice": game.CHOICE_SEASON, "rule": rule}, demand_seed=H.demand_seed,
                      cache=H.cache, scale=H.scale)
        sz = metrics.season_summary(metrics.summary(k, game.CHOICE_SEASON))
        runs[rule] = k
        rows.append({"rule": rule, **{c: sz[c] for c in (*game.CHOICE_FIELDS, "substituted")}})
    return pd.DataFrame(rows), runs


def measure_arms(K: dict, season: str, oracle_key) -> tuple[dict, dict]:
    """A copy of `game.summary_table`; also returns the option tables."""
    base = metrics.summary(K[("no_rpt", "a")], season)
    oz = metrics.summary(K[oracle_key], season, base)
    o, sz = {}, {}
    for key, k in K.items():
        tab = oz if key == oracle_key else metrics.summary(k, season, base)
        o[key] = tab
        sz[key] = metrics.season_summary(tab, oz)
    return o, sz


def prepare_b(va) -> DataB:
    H = va.H
    choice, cr = choice_runs(H)
    best = game.best_rule(choice)
    K = game.all_arms(H, best=best, progress=None)
    vb = DataB(choice=choice, best=best, K=K, choice_runs=cr, preparation_from_cache=H.run.from_cache)
    for G in GAME:
        o, sz = measure_arms(K, G, ("oracle", best))
        for (arm, rule) in K:
            vb.o[(arm, rule, G)] = o[(arm, rule)]
            vb.sz[(arm, rule, G)] = sz[(arm, rule)]
        for arm, rule in FIFO_ARMS:
            if (arm, rule) in K:
                vb.fate[(arm, rule, G)] = run_fate(K[(arm, rule)], va.opt, G)
    for rule, k in cr.items():
        vb.fate[("choice", rule, game.CHOICE_SEASON)] = run_fate(k, va.opt, game.CHOICE_SEASON)
    vb.validation = game.validation_rows(H, K[("no_rpt", "a")])
    vb.paths = json.loads(paths.OUTPUT.read_text(encoding="utf-8")) if paths.OUTPUT.exists() else None
    gj = game.OUTPUT / "game.json"
    vb.game_json = json.loads(gj.read_text(encoding="utf-8")) if gj.exists() else None
    return vb


def _log(vb: DataB, arm: str, rule: str) -> pd.DataFrame:
    k = vb.K[(arm, rule)].logs.get("rpt")
    return pd.DataFrame(columns=["day", "option", "option_id", "h", "units"]) if k is None else k


def _origin(va, ids) -> pd.Series:
    return va.opt.set_index("option_id").loc[list(ids), "origin"]


# ---------------------------------------------------------------------------
# CANDIDATE (article 4)
# ---------------------------------------------------------------------------

def candidate_section(va, vb: DataB, checks: list) -> None:
    heading("CANDIDATE (article 4) — Which product is an RPT candidate")
    print("  Row: a Collection option × decision Monday h = 2…6, while it has no RPT yet.")
    print("  Label: 'had max(MOQ, newsvendor) been ordered this Monday, would at least MOQ/2 of the arriving units")
    print("  have sold at full price?' (i) with the true demand (not in the field), (ii) with the demand filled by the")
    print("  decision-time Simple at season end (buildable in the field; what is known on the game season's first launch morning).")
    print("  The models are trained with (ii) on the rows of the seasons closed before the game season; the validation")
    print("  rows come from the no_rpt arm's world (what the arm sees at its decision date), label (i) from that run's demand.")
    lrn = va.lrn
    sub("Training rows and the agreement of the two labels")
    for G in GAME:
        e = va.H.training[G]
        u = candidate.agreement(e)
        m = lrn.models[G]
        print(f"  {G} training ({', '.join(m.seasons)}; {s(len(e))} rows, {s(e['option_id'].nunique())} options): "
              f"positive (ii) {s(u['positive_adjusted'])} ({y(share(u['positive_adjusted'], u['n']))}), positive (i) "
              f"{s(u['positive_true'])} ({y(share(u['positive_true'], u['n']))})")
        print(f"    both positive {s(u['both'])}, only (i) {s(u['only_true'])}, only (ii) {s(u['only_adjusted'])}, "
              f"both negative {s(u['neither'])}; the same result {y(u['agreement'])}, κ {s(u['kappa'], 3)}")
        checks.append((f"{G} model training rows = training table", m.n == len(e) and m.positive == u["positive_adjusted"]))
    for G in GAME:
        e = va.H.training[G]
        sub(f"{G} training positives (ii) by origin × h (rows / positive)")
        _origin_h_table(e, "label_adjusted", va.opt.set_index("option_id")["origin"])

    v_ = vb.validation
    for G in GAME:
        t = v_[v_["season_code"] == G]
        sub(f"{G} validation (no_rpt world; {s(len(t))} rows = {s(t['option_id'].nunique())} options × "
            f"{s(t['h'].nunique())} weeks)")
        print(f"  positive (i) {s(t['label_true'].sum())} ({y(share(t['label_true'].sum(), len(t)))})")
        _origin_h_table(t, "label_true", va.opt.set_index("option_id")["origin"])
        pred = {
            "Banu's rule (STR ≥ 55%, h 3–6)": t["banu"].to_numpy(bool),
            "logistic (p ≥ 0.5)": t["p_logistic"].to_numpy() >= candidate.THRESHOLD,
            "LightGBM (p ≥ 0.5)": t["p_lgbm"].to_numpy() >= candidate.THRESHOLD,
            "perfect (label (i))": t["label_true"].to_numpy(bool),
        }
        print(f"  {'model':31s} {'alarm':>5s} {'TP':>4s} {'FP':>4s} {'FN':>4s} {'prec.':>7s} {'recall':>7s} "
              f"{'false alarm TRY':>16s} {'miss TRY':>15s} | {'first alarm':>11s} {'first-alarm profit':>18s}")
        result = {}
        for name, tt in pred.items():
            r = candidate.evaluate(tt, t, "true")
            result[name] = r
            print(f"  {name:31s} {s(r['tp'] + r['fp']):>5s} {s(r['tp']):>4s} {s(r['fp']):>4s} {s(r['fn']):>4s} "
                  f"{y(r['precision']):>7s} {y(r['recall']):>7s} {s(r['false_alarm_try']):>16s} "
                  f"{s(r['miss_try']):>15s} | {s(r['first_alarm_options']):>11s} {s(r['first_alarm_profit_try']):>18s}")
        pk = result["perfect (label (i))"]["first_alarm_profit_try"]
        print("  first-alarm profit, of the perfect one's: " + "; ".join(
            f"{name.split(' (')[0]} {y(share(r['first_alarm_profit_try'], pk))}" for name, r in result.items()
            if not name.startswith("perfect")))
        print("  (TRY: hindsight profit (i); false alarm = the loss of the rows alarmed with a negative label, miss = "
              "the profit of the positive rows not alarmed; first alarm: order at the option's first alarm, at most one RPT)")
        print("  TRY million: " + "; ".join(
            f"{name.split(' (')[0]} false alarm {mn(r['false_alarm_try'], 1)}, miss {mn(r['miss_try'], 1)}, "
            f"first alarm {mn(r['first_alarm_profit_try'], 1)}" for name, r in result.items()))

    for G in GAME:
        sub(f"Logistic regression coefficients ({G} model, scaled features; largest first)")
        coef = lrn.models[G].coefficients()
        for i, (name, k) in enumerate(coef.items(), start=1):
            print(f"  {i:2d}. {FEATURE_NAME.get(name, name):42s} {s(k, 2):>6s}")
        top = abs(coef.iloc[0])
        st = coef["str"]
        print(f"  chain STR ranks {list(coef.index).index('str') + 1}; |coefficient| relative to the largest "
              f"{s(ratio(abs(st), abs(top), 2, 2), 2)} (|{s(st, 2)}| / |{s(top, 2)}|)")

    sub("The recommend arm with LightGBM and with logistic regression (the same allocation)")
    for G in GAME:
        a = _log(vb, "recommend", vb.best)
        b = _log(vb, "recommend_logistic", vb.best)
        sa = set(a.loc[a["option_id"].map(_season_map(va)) == G, "option_id"])
        sb = set(b.loc[b["option_id"].map(_season_map(va)) == G, "option_id"])
        da = vb.sz[("recommend", vb.best, G)]["d_profit"]
        db = vb.sz[("recommend_logistic", vb.best, G)]["d_profit"]
        print(f"  {G}: LightGBM {s(len(sa))} options, logistic {s(len(sb))} options; common {s(len(sa & sb))}, only "
              f"LightGBM {s(len(sa - sb))}, only logistic {s(len(sb - sa))}; Δprofit LightGBM {try_(da)}, logistic {try_(db)} "
              f"(difference {try_(diff(db, da))})")


def _name(key: str) -> str:
    """"arm|rule" → a readable name: "Banu / b"."""
    arm, rule = key.split("|")
    return f"{ARM_NAME[arm]} / {rule}"


def _season_map(va) -> pd.Series:
    return va.opt.set_index("option_id")["season_code"]


def _origin_h_table(d: pd.DataFrame, label: str, origin: pd.Series) -> None:
    """Rows / positive, origin × h (the origin from the option table)."""
    d = d.assign(_m=d["option_id"].astype(str).map(origin).to_numpy())
    print(f"    {'origin':9s} " + " ".join(f"{'h=' + str(h):>9s}" for h in WEEKS) + f" {'total':>11s}")
    for m in ORIGINS:
        g = d[d["_m"] == m]
        if g.empty:
            continue
        print(f"    {m:9s} " + " ".join(
            f"{s(len(g[g['h'] == h])) + '/' + s(g.loc[g['h'] == h, label].sum()):>9s}" for h in WEEKS)
              + f" {s(len(g)) + '/' + s(g[label].sum()):>11s}")


# ---------------------------------------------------------------------------
# QUANTITY (article 5)
# ---------------------------------------------------------------------------

def _story_row(va, oid: str, h: int) -> pd.Series:
    """The published world's (what Banu saw) morning of Monday h: decision-time x, D
    (the same as the CENSORING layers) + the state from the tables → a
    `candidate.features` row."""
    lrn = va.lrn
    o = va.opt.set_index("option_id").loc[oid]
    G = o["season_code"]
    k = va.layer[G]
    k = k[(k["option_id"] == oid) & (k["h"] == h)]
    decision = pd.Timestamp(k["decision_date"].iloc[0])
    record = k[["option_id", "h", "decision_date", "x", "D", "in_stock_share"]].assign(season_code=G,
                                                                                          wave=int(o["wave"]))
    state = candidate.state_from_tables(va.t, decision, [oid])
    record = record.merge(state, on="option_id")
    return candidate.features(record, lrn.options, lrn.curves[G], lrn.uncertainty[G], lrn.p_md).iloc[0]


def quantity_section(va, vb: DataB, checks: list) -> None:
    heading("QUANTITY (article 5) — How much, when")
    lrn = va.lrn
    opt = lrn.options
    sub("Price, cost, expected markdown-period price (Collection, option mean)")
    for name, seasons in (("AW24 + SS25", GAME), *((G, (G,)) for G in GAME)):
        c = opt[(opt["line"] == "Collection") & opt["season_code"].isin(seasons)]
        p, cc = c["list_price"].astype(float), c["cost_price"].astype(float)
        pm = lrn.p_md.reindex(c["option_id"].astype(str)).to_numpy(float)
        P, C, PM = p.mean(), cc.mean(), float(np.mean(pm))
        print(f"  {name}: list {try_(P)}, cost {try_(C)} (list / cost {s(ratio(P, C), 2)}), expected markdown-period "
              f"price {try_(PM)} (markdown price / list {y(share(PM, P))})")
        print(f"    Cu = list − cost = {s(P)} − {s(C)} ≈ {try_(diff(C, P))}; Co (if sold at markdown) = cost − "
              f"markdown price = {s(C)} − {s(PM)} ≈ {try_(diff(PM, C))}; Co (if never sold) = cost {try_(C)}")
        print(f"    critical ratio (full price vs never sold) Cu / (Cu + cost) = {s(diff(C, P))} / "
              f"({s(diff(C, P))} + {s(C)}) = {y(ratio(diff(C, P), diff(C, P) + round(C)))}")
        print(f"    options with a markdown price above cost {s((pm > cc.to_numpy()).sum())}/{s(len(c))}")
    sub("Estimate uncertainty: log(target / d estimate), from past seasons (target: the demand filled with Simple)")
    for G in GAME:
        b = lrn.uncertainty[G]
        print(f"  {G} ← {', '.join(b.seasons)}: " + "; ".join(
            f"h={h}: μ {s(b.mu[h], 3)}, σ {s(b.sigma[h], 3)} (n={s(b.n[h])})" for h in sorted(b.mu)))

    sub(f"The story's options: Monday {DECISION_H} and Banu's order Monday (the published world's "
        f"morning, what Banu saw)")
    pub = va.rpt_pub.set_index("option_id")
    scenes = [(va.story.hit_option, DECISION_H)]
    lh = int(round(pub.loc[va.story.late_option, "order_h"])) if va.story.late_option in pub.index else DECISION_H
    scenes += [(va.story.late_option, h) for h in sorted({DECISION_H, lh})]
    for oid, hh in scenes:
        r = _story_row(va, oid, hh)
        o = opt.set_index("option_id").loc[oid]
        G = o["season_code"]
        e = lrn.curves[G]
        d = int(o["wave"])
        mu, sg = lrn.uncertainty[G].get(hh)
        nv = quantity.newsvendor(r["D"], hh, int(r["L"]), r["W"], e[("adjusted", "markdown")],
                                 e[("adjusted", "exit")], d, r["ip"], r["p"], r["c"], r["p_md"], mu, sg, int(r["moq"]))
        q_banu = quantity.banu(float(o["initial_buy"]), int(r["moq"]))
        q_frr = quantity.frr(float(r["sold"]), e[("raw", "markdown")].k((d,), hh), float(o["initial_buy"]),
                             int(r["moq"]))
        print(f"  {oid} ({product_name(o['model_name'])} {o['colour']}; {o['origin']}, RPT {s(r['L'])} weeks, MOQ {s(r['moq'])}, "
              f"initial buy {s(o['initial_buy'])}), Monday {hh}; chain STR {y(r['str'])}"
              f"{' (above Banu’s threshold)' if r['str'] >= quantity.RPT_STR_THRESHOLD else ''}:")
        print(f"    gross sales so far x {s(r['x'])}, adjusted demand D {s(r['D'])}; d estimate (launch → markdown) "
              f"{s(r['d_estimate'])}; inventory position {s(r['ip'])} (DC {s(r['dc_units'])} + stores {s(r['store_units'])} "
              f"+ in transit {s(r['in_transit'])} + open orders {s(r['on_order'])})")
        print(f"    list {try_(r['p'])}, cost {try_(r['c'])}, markdown price {try_(r['p_md'])}; μ {s(mu, 3)}, σ {s(sg, 3)}")
        print(f"    expected demand: from today to the RPT's arrival {s(nv['B'])}, full price from arrival to markdown "
              f"{s(nv['x_fp'])}, markdown period (after arrival) {s(nv['x_md'])}")
        print(f"    Banu (half the initial buy) {s(q_banu)} · FRR {s(q_frr)} · newsvendor {s(nv['q'])} (best without the "
              f"MOQ gate {s(nv['q_free'])}; expected full-price sales {s(nv['expected_fp'])}, at markdown "
              f"{s(nv['expected_md'])}, profit {try_(nv['expected_profit'])})")
        checks.append((f"{oid} h={hh}: newsvendor quantity = the candidate feature's q_nv", int(nv["q"]) == int(r["q_nv"])))
        if hh != max(h_ for o_, h_ in scenes if o_ == oid):
            continue
        for arm in ("current", "frr3", "recommend", "recommend_logistic", "oracle"):
            kk = _log(vb, arm, vb.best)
            kk = kk[kk["option_id"] == oid]
            if kk.empty:
                print(f"    {ARM_NAME[arm]} / {vb.best}: no RPT")
                continue
            x = kk.iloc[0]
            extra = f", p {s(x['p'], 2)}" if "p" in kk.columns and pd.notna(x.get("p")) else ""
            if arm == "frr3" and "x" in kk.columns and pd.notna(x.get("x")):
                extra += (f"; sales to the decision morning in the arm's own world x {s(x['x'])} (the table path above, "
                          f"the published world: {s(r['sold'])}; the same formula, another x)")
            print(f"    {ARM_NAME[arm]} / {vb.best}: Monday {s(x['h'])} ({d_(_day(va, x['day']))}) {s(x['units'])} "
                  f"units{extra}")

    sub("When: the arms' RPT decisions by decision week and origin (with the chosen allocation)")
    sm = _season_map(va)
    for arm in ("current", "frr3", "recommend", "recommend_logistic", "oracle"):
        kk = _log(vb, arm, vb.best)
        for G in GAME:
            g = kk[kk["option_id"].map(sm) == G]
            if g.empty:
                print(f"  {ARM_NAME[arm]:22s} {G}: no RPT")
                continue
            mm = _origin(va, g["option_id"]).to_numpy()
            print(f"  {ARM_NAME[arm]:22s} {G}: {s(len(g))} RPTs, {s(g['units'].sum())} units; h: " + ", ".join(
                f"{int(h)}→{s(n)}" for h, n in g["h"].value_counts().sort_index().items()) + "; origin: " + ", ".join(
                f"{m} {s((mm == m).sum())}" for m in ORIGINS if (mm == m).any()))

    sub("By origin: the options with an RPT against the base (no RPT) (the chosen allocation)")
    for G in GAME:
        print(f"  {G}:")
        for arm in ("current", "frr3", "recommend", "oracle"):
            for rule in (("a", vb.best) if arm == "current" else (vb.best,)):
                o = vb.o[(arm, rule, G)]
                rp = o[o["rpt"] > 0]
                parts = []
                for m in ORIGINS:
                    g = rp[rp["origin"] == m]
                    parts.append(f"{m} {s(len(g))} opt / {s(g['rpt'].sum())} units, extra fp {s(g['d_sales_fp'].sum())}, "
                                 f"extra md {s(g['d_sales_md'].sum())}, Δprofit {try_(g['d_profit'].sum())}")
                print(f"    {ARM_NAME[arm] + ' / ' + rule:22s} " + " | ".join(parts))
                print(f"    {'':22s} Δprofit of the RPT options {try_(rp['d_profit'].sum())}; Δprofit of the options "
                      f"without RPT {try_(o.loc[o['rpt'] == 0, 'd_profit'].sum())}; season Δprofit {try_(o['d_profit'].sum())}")


def _day(va, day) -> pd.Timestamp:
    """Engine day → date (calendar: from the world's warm-up start)."""
    return pd.Timestamp(engine.day_dates([int(day)])[0])


# ---------------------------------------------------------------------------
# RESULT (article 6)
# ---------------------------------------------------------------------------

def _fifo_line(fa: pd.DataFrame) -> str:
    g = fa["rpt_in"].sum()
    return (f"entered {s(g)}: in the DC at exit {s(fa['rpt_dc_at_exit'].sum())} ({y(share(fa['rpt_dc_at_exit'].sum(), g))}), "
            f"out before exit {s(fa['rpt_to_exit'].sum())} (to stores {s(fa['rpt_to_stores_low'].sum())}–"
            f"{s(fa['rpt_to_stores_high'].sum())}), to the outlet {s(fa['rpt_to_outlet'].sum())}, in the DC at the end "
            f"of the window {s(fa['rpt_dc_left'].sum())}")


COLUMNS = [("rpt_options", "RPT opt", 0), ("rpt", "RPT units", 0), ("rpt_in", "entered", 0),
           ("rpt_wasted", "wasted (end)", 0), ("rpt_extra_fp", "extra fp", 0), ("rpt_extra_md", "extra md", 0),
           ("recovered", "recovered", 0), ("recovered_permanent", "permanent", 0),
           ("recovered_substituted", "subst.", 0), ("d_profit", "Δ profit TRY", 0),
           ("false_alarm", "false alarm", 0), ("missed", "missed", 0),
           ("to_stores", "to stores", 0), ("in_stock_share_fp", "in-stock sh.", 3)]


def result_section(va, vb: DataB, checks: list) -> None:
    heading("RESULT (article 6) — The RPT arrived, zero sales in the store")
    best = vb.best
    print("  Valuation: revenue (realised sales value; markdown, promotions, outlet included) − cost × units entering the "
          "DC (initial buy + RPT − quality rejection); stock left at the end of the window TRY 0. Base: no RPT (the same "
          "demand seed).")
    print("  Recovered loss = the fall in unmet demand against the base (permanent loss + substitution to other products).")
    print("  Oracle: the arm that knows the demand of the no-RPT run with the same seed (knowing the future demand had no "
          "RPT been given); it also knows the true delivery delay; it thinks at chain level and is not an upper bound.")

    sub(f"The allocation rule's choice (before the game, {game.CHOICE_SEASON}; Banu's RPTs, four rules)")
    a0 = vb.choice.set_index("rule").loc["a", "profit"]
    for r in vb.choice.itertuples(index=False):
        fa = vb.fate[("choice", r.rule, game.CHOICE_SEASON)]
        print(f"  {r.rule}: {game.CHOICE_SEASON} Collection profit {try_(r.profit)} ({mn(r.profit, 1)}; against a "
              f"{try_(diff(a0, r.profit))}), unmet demand {s(r.unmet_demand)} (permanent {s(r.permanent_loss)}), full-price "
              f"sales {s(r.sales_fp)}, at markdown {s(r.sales_md)}, sent to stores (all goods) {s(r.to_stores)}")
        print(f"     RPT {s(r.rpt)} units; {_fifo_line(fa)}; RPT left at the end of the window (wasted) {s(r.rpt_wasted)}")
        checks += fifo_checks(fa, f"choice {r.rule}")
    sp = vb.choice.set_index("rule")["profit"]
    print(f"  b − d: {try_(sp['b'])} − {try_(sp['d'])} = {try_(diff(sp['d'], sp['b']))} "
          f"(of the SS24 Collection profit {y(share(diff(sp['d'], sp['b']), sp['b']), 2)}); b − a {try_(diff(sp['a'], sp['b']))}")
    print(f"  chosen rule: {best} (b in-stock-day rate, c relaunch, d c + 30% hold-back; a today's rule, "
          f"the base); the choice in game.json {vb.game_json['best'] if vb.game_json else '—'}")
    if vb.game_json:
        checks.append(("chosen allocation rule = game.json", vb.game_json["best"] == best))

    late = va.story.late_option
    sub(f"Late ({late}): Banu's RPT with every allocation rule")
    t0 = vb.o[("no_rpt", "a", STORY_SEASON)].set_index("option_id").loc[late]
    for rule in ("a", "b", "c", "d"):
        o = vb.o[("current", rule, STORY_SEASON)].set_index("option_id").loc[late]
        fa = vb.fate[("current", rule, STORY_SEASON)].set_index("option_id")
        fifo = (f"in the DC at exit {s(fa.loc[late, 'rpt_dc_at_exit'])}, out before exit "
                f"{s(fa.loc[late, 'rpt_to_exit'])} (to stores {s(fa.loc[late, 'rpt_to_stores_low'])}–"
                f"{s(fa.loc[late, 'rpt_to_stores_high'])}), to the outlet {s(fa.loc[late, 'rpt_to_outlet'])}"
                if late in fa.index else "no RPT")
        print(f"  {rule}: RPT {s(o['rpt'])} (entered {s(o['rpt_in'])}), arrived {d_(o['rpt_delivery'])}; {fifo}; sales "
              f"fp {s(o['sales_fp'])} md {s(o['sales_md'])}, unmet demand {s(o['unmet_demand'])}, profit {try_(o['profit'])} "
              f"(against no RPT {try_(diff(t0['profit'], o['profit']))})")
    print(f"  No RPT: sales fp {s(t0['sales_fp'])} md {s(t0['sales_md'])}, unmet demand {s(t0['unmet_demand'])}, "
          f"profit {try_(t0['profit'])}")

    for G in GAME:
        sub(f"Arms — {G} (Collection, {s(len(vb.o[('no_rpt', 'a', G)]))} options; base no RPT)")
        _arms_table(vb, G)
        t = vb.sz[("no_rpt", "a", G)]
        print(f"  base (no RPT): profit {try_(t['profit'])} ({mn(t['profit'], 1)}), full-price sales {s(t['sales_fp'])}, "
              f"at markdown {s(t['sales_md'])}, unmet demand {s(t['unmet_demand'])} (permanent {s(t['permanent_loss'])}, "
              f"substituted {s(t['substituted'])}), left at the end of the window {s(t['left_at_end'])}")
        print("  TRY million Δprofit: " + "; ".join(
            f"{ARM_NAME[k]}/{r} {mn(vb.sz[(k, r, G)]['d_profit'], 1)}" for k, r in game.arm_list(best)
            if (k, r) != ("no_rpt", "a")))
        for arm, rule in FIFO_ARMS:
            fa = vb.fate.get((arm, rule, G))
            if fa is None or fa.empty:
                continue
            print(f"  FIFO {ARM_NAME[arm]} / {rule}: {_fifo_line(fa)}")
            checks += fifo_checks(fa, f"{arm}|{rule} {G}")
        oracle = vb.sz[("oracle", best, G)]["d_profit"]
        print("  share of the oracle's Δprofit: " + "; ".join(
            f"{ARM_NAME[k]}/{r} {y(share(vb.sz[(k, r, G)]['d_profit'], oracle))}" for k, r in
            (("current", "a"), ("current", best), ("frr3", best), ("recommend", best), ("recommend_logistic", best))))
        da = vb.sz[("current", "a", G)]["d_profit"]
        db = vb.sz[("current", best, G)]["d_profit"]
        do = vb.sz[("recommend", best, G)]["d_profit"]
        alloc, dec = diff(da, db), diff(db, do)
        print(f"  decomposition: the allocation's part (Banu's RPTs, a → {best}) {try_(alloc)} ({mn(alloc, 1)}); the decision's "
              f"part (Banu / {best} → recommend / {best}) {try_(dec)} ({mn(dec, 1)}); decision / allocation = "
              f"{s(ratio(dec, alloc), 2)}; total (Banu / a → recommend / {best}) {try_(diff(da, do))} ({mn(diff(da, do), 1)})")
        o = vb.o[("recommend", best, G)]
        rs = o.loc[o["rpt"] == 0, "d_profit"]
        print(f"  options without RPT (recommend / {best}): {s(len(rs))} options, Δprofit total {try_(rs.sum())}, largest "
              f"absolute {try_(rs.abs().max())}. In v4 demand depends on the price and there is substitution: an option "
              f"with an RPT changes its neighbours' sales by being available; the profit of the options without RPT is "
              f"not exactly the same across arms")
        for (k_, r_), kk in vb.K.items():
            checks += metric_checks(vb.o[(k_, r_, G)], vb.sz[(k_, r_, G)], f"{k_}|{r_} {G}")
        # Banu's arm (current, a) is the published world: its RPTs are the published RPTs
        pub = va.rpt_pub[va.rpt_pub["season_code"] == G]
        m = vb.o[("current", "a", G)]
        checks.append((f"Banu / a {G}: RPT options and units = published",
                       int((m["rpt"] > 0).sum()) == pub["option_id"].nunique() and int(m["rpt"].sum()) == int(pub["units"].sum())))
        if G in va.fate:
            ya, ka = va.fate[G], vb.fate[("current", "a", G)]
            checks.append((f"Banu / a {G}: the run's FIFO = the published tables' FIFO",
                           all(int(ya[c].sum()) == int(ka[c].sum()) for c in
                               ("rpt_in", "rpt_dc_at_exit", "rpt_to_exit", "rpt_to_outlet", "rpt_dc_left"))))

    for name_, oid_ in (("Hit", va.story.hit_option), ("Late", va.story.late_option)):
        sub(f"{name_} ({oid_}) by arm")
        _option_arms(va, vb, oid_)


def _option_arms(va, vb: DataB, oid: str) -> None:
    best = vb.best
    base = vb.o[("no_rpt", "a", STORY_SEASON)].set_index("option_id").loc[oid, "profit"]
    for arm, rule in (("no_rpt", "a"), ("current", "a"), ("current", best), ("frr3", best), ("recommend", best),
                      ("recommend_logistic", best), ("oracle", "a"), ("oracle", best)):
        o = vb.o[(arm, rule, STORY_SEASON)].set_index("option_id").loc[oid]
        lan = pd.Timestamp(va.opt.set_index("option_id").loc[oid, "launch_date"])
        if o["rpt"] > 0:
            h_ = (pd.Timestamp(o["rpt_order_date"]) - lan).days / 7
            fa = vb.fate.get((arm, rule, STORY_SEASON))
            fifo = ""
            if fa is not None and oid in set(fa["option_id"]):
                a_ = fa.set_index("option_id").loc[oid]
                fifo = (f"; in the DC at exit {s(a_['rpt_dc_at_exit'])}, to the outlet {s(a_['rpt_to_outlet'])}, to stores "
                        f"{s(a_['rpt_to_stores_low'])}–{s(a_['rpt_to_stores_high'])}")
            order = (f"ordered {d_(o['rpt_order_date'])} (Monday {s(h_)}) {s(o['rpt'])} units, arrived "
                     f"{d_(o['rpt_delivery'])} (launch + {s((pd.Timestamp(o['rpt_delivery']) - lan).days / 7, 1)} weeks){fifo}")
        else:
            order = "no RPT"
        print(f"  {ARM_NAME[arm] + ' / ' + rule:22s} {order}; sales fp {s(o['sales_fp'])} md {s(o['sales_md'])}, "
              f"unmet demand {s(o['unmet_demand'])} (in the full-price period {s(o['unmet_demand_fp'])}), left at the end "
              f"of the window {s(o['left_at_end'])}, profit {try_(o['profit'])}" + (f" (against no RPT {try_(diff(base, o['profit']))})"
                                                                                  if "d_profit" in o else ""))


def _arms_table(vb: DataB, G: str) -> None:
    print("  " + f"{'arm / rule':24s}" + "".join(f"{b:>13s}" for _, b, _ in COLUMNS))
    for arm, rule in game.arm_list(vb.best):
        r = vb.sz[(arm, rule, G)]
        cells = []
        for k, _, od in COLUMNS:
            v = r.get(k, np.nan)
            cells.append(f"{y(v, 1) if k == 'in_stock_share_fp' else s(v, od):>13s}")
        print(f"  {ARM_NAME[arm] + ' / ' + rule:24s}" + "".join(cells))
    print("  (wasted (end): left in the DC + on the shelf at the end of the window, at most the RPT entered; false alarm: the "
          "full-price sales of an option with an RPT rose less than MOQ/2 against the base; missed: an option where the "
          "oracle gave an RPT and made a profit and the arm gave none)")


# ---------------------------------------------------------------------------
# PATHS (article 6: was it luck)
# ---------------------------------------------------------------------------

def paths_section(va, vb: DataB, checks: list) -> None:
    heading("PATHS (article 6) — Was it luck: the same world, another customer stream")
    P = vb.paths
    if P is None:
        print("  output/paths.json missing — first: ..\\..\\.venv\\Scripts\\python -m repeat_order.paths")
        checks.append(("paths.json exists", False))
        return
    pl = P["paths"]
    best = P["best"]
    print(f"  {s(len(pl))} paths; demand seed: path 0 the published world, path p > 0 {P['base']} + p "
          f"({', '.join(str(pl[k]['demand_seed']) for k in sorted(pl, key=int) if pl[k]['demand_seed'])}); "
          f"the world and the operations the same, only the customer stream changes")
    print(f"  allocation rule {best} on every path (path 0's {game.CHOICE_SEASON} choice; not chosen again on the paths); on "
          f"every path the learning (curve, uncertainty, candidate model) is redone from that path's realised history")
    for G in GAME:
        n = [pl[k]["learning"][G]["training_rows"] for k in pl]
        p = [pl[k]["learning"][G]["training_positive"] for k in pl]
        sg = [pl[k]["learning"][G]["sigma"]["3"] for k in pl]
        print(f"  {G} training across paths: {s(min(n))}–{s(max(n))} rows, {s(min(p))}–{s(max(p))} positive; "
              f"σ (h=3) {s(min(sg), 3)}–{s(max(sg), 3)}")
    pairs = [("current|a", "Banu / a"), (f"current|{best}", f"Banu / {best}"), (f"frr3|{best}", f"FRR h=3 / {best}"),
             (f"recommend|{best}", f"recommend / {best}"), (f"oracle|{best}", f"oracle / {best}")]
    for G in GAME:
        sub(f"{G}: against no_rpt, {s(len(pl))} paths (min · median · max)")
        for key, name in pairs:
            d = np.array([pl[k]["season"][G][key]["d_profit"] for k in pl])
            kk = np.array([pl[k]["season"][G][key]["recovered"] for k in pl])
            wa = np.array([pl[k]["season"][G][key]["rpt_wasted"] for k in pl])
            fa = np.array([pl[k]["season"][G][key]["false_alarm"] for k in pl])
            print(f"  {name:15s} Δprofit {try_(d.min())} · {try_(np.median(d))} · {try_(d.max())} ({mn(d.min(), 1)} · "
                  f"{mn(np.median(d), 1)} · {mn(d.max(), 1)}; positive {s((d > 0).sum())}/{s(len(d))}); recovered "
                  f"{s(kk.min())} · {s(np.median(kk))} · {s(kk.max())}; wasted RPT {s(wa.min())} · {s(np.median(wa))} · "
                  f"{s(wa.max())}; false alarm {s(fa.min())}–{s(fa.max())}")
        sz = P["summary"][G]
        print("  recommend ahead (Δprofit, paths): " + "; ".join(
            f"against {_name(r.split('|', 1)[1])} {s(v['ahead'])}/{s(v['paths'])}" for r, v in sz.items()
            if r.startswith("recommend_ahead")))
        ps = sorted(pl, key=int)
        print("  Δprofit per path (path " + ", ".join(ps) + "):")
        for key, name in pairs:
            print(f"    {name:15s} " + " · ".join(try_(pl[k]["season"][G][key]["d_profit"]) for k in ps))
        for a_, b_, name in ((f"recommend|{best}", "current|a", f"recommend / {best} − Banu / a"),
                             (f"current|{best}", "current|a", f"allocation only (Banu / {best} − Banu / a)"),
                             (f"recommend|{best}", f"current|{best}", f"decision only (recommend / {best} − Banu / {best})")):
            f_ = np.array([diff(pl[k]["season"][G][b_]["d_profit"], pl[k]["season"][G][a_]["d_profit"]) for k in ps])
            print(f"  {name}: median {try_(np.median(f_))} ({mn(np.median(f_), 1)}), smallest {try_(f_.min())}, positive "
                  f"{s((f_ > 0).sum())}/{s(len(f_))}")
        # path 0 = this report's game runs
        p0 = pl["0"]["season"][G]
        for key in [c for c, _ in pairs] + ["no_rpt|a"]:
            arm, rule = key.split("|")
            checks.append((f"paths.json path 0 {G} {key} = game run",
                           abs(p0[key]["d_profit"] - vb.sz[(arm, rule, G)]["d_profit"]) < 1.0
                           and p0[key]["recovered"] == vb.sz[(arm, rule, G)].get("recovered", 0.0)))
    keys = pl["0"].get("keys")
    if keys is None:
        print("  path 0's record has no run keys (paths.json written before this field); path 0 was checked above "
              "against the game runs by its metrics")
    else:
        for c, a in sorted(keys.items()):
            arm, rule = c.split("|")
            if (arm, rule) in vb.K:
                checks.append((f"paths.json path 0 {c} run key = game run", a == vb.K[(arm, rule)].meta["key"]))
