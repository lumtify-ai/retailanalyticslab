"""Is this product a candidate for RPT? — a weekly, option-level classifier.

ROWS. Collection option × decision Monday h = 2…6 (`decision_records`), while it has
no RPT yet. A row is built from two parts known on the decision morning
`t = launch + 7h`:
    demand  x (gross sales so far) and D (demand adjusted with the decision-time
            Simple), `censoring.decision_summaries` — a pure function of the daily
            table's rows before `t` (Ruling R5; the in-engine path calls the same
            function)
    state   the chain's state that morning (`STATE_COLUMNS`): on the table path
            `state_from_tables` (the published tables cut with
            `source.before_date(t)`); inside the engine the same columns from the
            view (`snapshot.state_from_view`)
The features (`features`) are a pure function of this row and of the option's public
fields (supplier, initial buy, calendar, price).

STATE. The STR has Banu's definition (v4 `LumodaRPT`): gross sales (store + online)
up to yesterday evening ÷ what left the DC for the stores by this morning (initial
allocation, replenishment, outlet transfer from the DC, opening transfer). With this
STR built from the tables Banu's rule reproduces the published RPT orders exactly
(tested). DC and store stock are that morning's Monday snapshot; in transit = EVERY
shipment departed but not arrived by `t` whose destination is not the DC (store-to-
store transfers and outlet transfers included: it counts the chain's inventory
position slightly high; what left the DC is no longer in the DC snapshot anyway); on
order = orders placed before `t` and not delivered by `t`; the in-stock / broken store
shares from that morning's store snapshot (only the stores seen in that morning's
snapshot: a future closure is not read).

FEATURES (spec 3.2; v3's 14): h · chain STR · in-stock and broken store share ·
weekly rate ÷ Q1 (rate from D) · d estimate ÷ Q1 · FRR estimate ÷ Q1 · stock cover
(weeks) · weeks to markdown · RPT lead time · curve left after arrival · estimated
extra demand ÷ Q1 · MOQ ÷ estimated extra demand · origin (Far East).

LABEL (hindsight). "Had max(MOQ, newsvendor) been ordered this Monday, would at least
MOQ/2 of the units arriving a lead time later have sold at full price?" The stock
flow is weekly and chain-level: the demand before arrival uses up the inventory
position at hand, the stock left serves the demand after arrival first, the RPT sells
after that (stock stuck between stores is ignored — makes the label optimistic in
favour of RPT). The label's demand is an argument (`label(…, demand)`: cell-day
`date, option_id, demand`); two versions:
    (i)  true      true demand (in the report from the referee, `metrics.true_daily`;
                   no real chain can know it)
    (ii) adjusted  demand filled with the shared Simple in decision-date mode,
                   decision date = the game season's first launch morning (Ruling R4;
                   `curve.past_demand`) — what a real chain could compute that morning
The models are trained with (ii); their agreement with (i) is reported
(`agreement`).

MODELS. Banu's rule (STR ≥ 55%, h 3–6, in time, no RPT yet) · logistic regression
(scaled, class balanced) · LightGBM (small trees). Training only from the seasons
closed before the game season (`training_rows`; `Models` raises ValueError if it
sees another season).

ORDER. The training rows come in canonical order (`censoring.decision_summaries`):
LightGBM bags rows by position. `evaluate`'s first alarm per option is found in
canonical order too.

This module does not import the hidden truth (referee, generator, engine); the true
demand comes only as the label's argument.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import censoring, curve, ordering, quantity, source

FEATURES = ["h", "str", "in_stock_store_share", "broken_store_share", "rate_q1", "d_q1", "frr_q1",
            "cover", "weeks_to_markdown", "L", "remaining_fp", "extra_q1", "moq_ratio", "far_east"]
THRESHOLD = 0.5
WEEKS = censoring.DECISION_WEEKS
STATE_COLUMNS = ("sold", "shipped", "str", "dc_units", "store_units", "in_transit", "on_order",
                 "in_stock_store_share", "broken_store_share", "rpt_count")
DC = "DC"
FAR_EAST = "Far East"


# ---------------------------------------------------------------------
# State on the decision morning (table path)
# ---------------------------------------------------------------------


def state_from_tables(t: dict, decision_date, options) -> pd.DataFrame:
    """The chain state of the options on decision morning `decision_date` (Monday),
    from the published tables only, cut with `source.before_date(t, decision_date)`.

    t: a dictionary of tables (`source.load` / `clean` form: product, sales, stock,
    dc_stock, shipment, purchase_order). Returns: option_id + `STATE_COLUMNS`; an
    option without data is zero."""
    k = pd.Timestamp(decision_date).normalize()
    ids = pd.Index(pd.unique(pd.Series(list(options), dtype=object).astype(str)), name="option_id")
    u = t["product"][["product_id", "option_id"]].astype(str).drop_duplicates("product_id")
    u = u[u["option_id"].isin(ids)]
    skus = set(u["product_id"])
    mapping = u.set_index("product_id")["option_id"]

    def _sku(df):
        p = df["product_id"]
        return p if p.dtype == object else p.astype(str)

    def _pick(df):
        return df[_sku(df).isin(skus)]

    cut = source.before_date({name: _pick(t[name]) for name in ("sales", "shipment", "stock",
                                                                "dc_stock", "purchase_order")}, k)

    def _opt(df):
        return _sku(df).map(mapping)

    s = cut["sales"]
    s = s[s["units"] > 0]
    sold = s["units"].groupby(_opt(s)).sum()
    sv = cut["shipment"]
    source_ = sv["source"].astype(str)
    destination = sv["destination"].astype(str)
    out = sv[(source_ == DC) & (destination != DC)]
    shipped = out["units"].groupby(_opt(out)).sum()
    way = sv[sv["arrival_date"].isna() & (destination != DC)]
    in_transit = way["units"].groupby(_opt(way)).sum()
    d = cut["dc_stock"]
    d = d[d["date"] == k]
    dc = d["units"].groupby(_opt(d)).sum()
    st = cut["stock"]
    st = st[st["date"] == k]
    st = st.assign(option_id=_opt(st), full=st["units"] > 0, empty=st["units"] == 0)
    store = st.groupby("option_id")["units"].sum()
    # observed: with a categorical id a store missing from the snapshot does not enter
    # the denominator
    mg = st.groupby(["option_id", "store_id"], observed=True)[["full", "empty"]].max()
    in_stock_share = mg["full"].groupby(level=0).mean()
    broken_share = (mg["full"] & mg["empty"]).groupby(level=0).mean()
    po = cut["purchase_order"]
    open_po = po[po["actual_delivery"].isna()]
    on_order = open_po["units"].groupby(open_po["option_id"].astype(str)).sum()
    rpt = po[po["type"] == source.REPEAT]
    rpt_count = rpt.groupby(rpt["option_id"].astype(str))["order_id"].nunique()

    r = pd.DataFrame(index=ids)
    for name, series in (("sold", sold), ("shipped", shipped), ("dc_units", dc), ("store_units", store),
                         ("in_transit", in_transit), ("on_order", on_order),
                         ("in_stock_store_share", in_stock_share),
                         ("broken_store_share", broken_share), ("rpt_count", rpt_count)):
        r[name] = series.reindex(ids).fillna(0).to_numpy(float)
    r["str"] = np.divide(r["sold"], r["shipped"], out=np.zeros(len(r)), where=r["shipped"] > 0)
    r["rpt_count"] = r["rpt_count"].astype(int)
    return r.reset_index()[["option_id", *STATE_COLUMNS]]


def table_state(t: dict):
    """`decision_records`' `find_state`: (decision_date, option ids) → `state_from_tables`."""
    return lambda decision_date, ids: state_from_tables(t, decision_date, ids)


def decision_records(daily: pd.DataFrame, opt: pd.DataFrame, seasons, find_multipliers, find_state,
                     weeks=WEEKS, line: str = "Collection") -> pd.DataFrame:
    """The seasons' `line` options × decision week: x, D (`censoring.decision_summaries`)
    + the decision-morning state (`find_state(decision_date, option ids)` →
    `STATE_COLUMNS`). Every row is built only from what is known before its own
    decision date."""
    summ = censoring.decision_summaries(daily, opt, seasons, weeks, find_multipliers, line)
    parts = []
    for k, g in summ.groupby("decision_date", sort=False):
        d = find_state(k, g["option_id"]).copy()
        d["option_id"] = d["option_id"].astype(str)
        parts.append(g.merge(d[["option_id", *STATE_COLUMNS]], on="option_id", how="left"))
    if not parts:
        return summ.assign(**{c: pd.Series(dtype=float) for c in STATE_COLUMNS})
    return pd.concat(parts, ignore_index=True)


def training_rows(records: pd.DataFrame, game_season: str) -> pd.DataFrame:
    """Training rows: the seasons closed before the game season, while no RPT yet."""
    past = source.past_seasons(game_season)
    return records[records["season_code"].isin(past) & (records["rpt_count"] == 0)].reset_index(drop=True)


# ---------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------


def features(records: pd.DataFrame, opt: pd.DataFrame, curves: dict, uncertainty, p_md) -> pd.DataFrame:
    """Adds the curve-dependent features and the newsvendor quantity to the decision
    rows (`decision_records`). A pure function.

    opt   option_id, season_code, wave, repeat_order_weeks, initial_buy, moq_per_option,
          selling_weeks, list_price, cost_price, origin, launch_date, markdown_start
    curves  {(method, target): Curve} — the game season's curves (the training rows are
          transformed with the same curve too; the curve was learnt from the past only)
    uncertainty  `quantity.Uncertainty`; p_md: option_id → markdown-period price
    """
    o = opt.drop_duplicates("option_id").assign(option_id=lambda x: x["option_id"].astype(str))
    o = o.set_index("option_id")
    e_md, e_exit, e_raw = (curves[("adjusted", "markdown")], curves[("adjusted", "exit")],
                           curves[("raw", "markdown")])
    rows = []
    for r in records.to_dict("records"):
        oid = str(r["option_id"])
        a_ = o.loc[oid]
        wave = int(a_["wave"])
        L = int(a_["repeat_order_weeks"])
        Q1 = max(float(a_["initial_buy"]), 1.0)
        moq = int(a_["moq_per_option"])
        W = float(a_["selling_weeks"])
        p, c, pm = float(a_["list_price"]), float(a_["cost_price"]), float(p_md[oid])
        h = int(r["h"])
        D, x = float(r["D"]), float(r["x"])
        k_md, k_exit, k_raw = e_md.k((wave,), h), e_exit.k((wave,), h), e_raw.k((wave,), h)
        S_md = D / max(k_md, 1e-6)
        S_exit = D / max(k_exit, 1e-6)
        a = h + L
        ip = float(r["dc_units"] + r["store_units"] + r["in_transit"] + r["on_order"])
        B = S_exit * (e_exit.k((wave,), a) - k_exit)
        remaining = 1 - e_md.k((wave,), a)
        extra = max(S_md * remaining - max(ip - B, 0.0), 0.0)
        mu, sg = uncertainty.get(h)
        nv = quantity.newsvendor(D, h, L, W, e_md, e_exit, wave, ip, p, c, pm, mu, sg, moq)
        weekly = D / max(h, 1e-6)
        rows.append({
            **r, "option_id": oid, "season_code": r.get("season_code", a_["season_code"]), "wave": wave,
            "launch_date": a_["launch_date"], "markdown_start": a_["markdown_start"],
            "L": L, "Q1": Q1, "moq": moq, "W": W, "p": p, "c": c, "p_md": pm,
            "rate_q1": weekly / Q1, "d_q1": S_md / Q1, "frr_q1": x / max(k_raw, 1e-6) / Q1,
            "cover": min(ip / max(weekly, 1e-6), 52.0), "weeks_to_markdown": W - h,
            "remaining_fp": remaining, "extra_q1": extra / Q1, "moq_ratio": min(moq / max(extra, 1.0), 10.0),
            "far_east": float(a_["origin"] == FAR_EAST), "ip": ip,
            "q_nv": nv["q"], "q_label": max(moq, nv["q"]), "expected_profit": nv["expected_profit"],
            "d_estimate": S_md,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Label
# ---------------------------------------------------------------------


def weekly(demand: pd.DataFrame, opt: pd.DataFrame) -> pd.DataFrame:
    """From cell-day demand (`date, option_id, demand`) (option_id, h) → full_price (full price:
    days before the markdown start) and total (launch → exit)."""
    o = opt[["option_id", "launch_date", "markdown_start", "exit_date"]].drop_duplicates("option_id")
    o = o.assign(option_id=o["option_id"].astype(str))
    d = pd.DataFrame({"option_id": demand["option_id"].astype(str).to_numpy(),
                      "date": demand["date"].to_numpy("datetime64[ns]"),
                      "demand": demand["demand"].to_numpy(np.float64)}).merge(o, on="option_id")
    d = d[(d["date"] >= d["launch_date"]) & (d["date"] < d["exit_date"])]
    d["h"] = (d["date"] - d["launch_date"]).dt.days // 7
    d["full_price"] = np.where(d["date"] < d["markdown_start"], d["demand"], 0.0)
    return d.groupby(["option_id", "h"])[["full_price", "demand"]].sum().rename(columns={"demand": "total"}).reset_index()


def label_rows(rows: pd.DataFrame, weekly_: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """The hindsight label and profit per row (`label_<suffix>`, `profit_<suffix>`,
    `full_price_<suffix>`). rows: option_id, h, L, ip, q_label, moq, p, c, p_md."""
    table = {str(k): g.set_index("h") for k, g in weekly_.groupby("option_id")}
    label, profit, fp_sales = [], [], []
    for r in rows.itertuples(index=False):
        w = table.get(str(r.option_id))
        h0 = int(round(r.h))
        a = h0 + int(r.L)
        if w is None:
            label.append(False), profit.append(0.0), fp_sales.append(0.0)
            continue
        total, fp = w["total"], w["full_price"]
        B = total[(total.index >= h0) & (total.index < a)].sum()
        Xfp = fp[fp.index >= a].sum()
        Xmd = (total - fp)[(total.index >= a)].sum()
        Q = r.q_label
        C0 = max(r.ip - B, 0.0)
        C1 = max(C0 - Xfp, 0.0)
        s_fp = min(Q, max(Xfp - C0, 0.0))
        s_md = min(Q - s_fp, max(Xmd - C1, 0.0))
        label.append(s_fp >= r.moq / 2)
        profit.append(r.p * s_fp + r.p_md * s_md - r.c * Q)
        fp_sales.append(s_fp)
    return rows.assign(**{f"label_{suffix}": label, f"profit_{suffix}": profit, f"full_price_{suffix}": fp_sales})


def label(rows: pd.DataFrame, demand: pd.DataFrame, opt: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """`label_rows(rows, weekly(demand, opt), suffix)`: the demand is an argument — (i)
    the true demand (`suffix="true"`), (ii) the demand filled with Simple
    (`suffix="adjusted"`)."""
    return label_rows(rows, weekly(demand, opt), suffix)


def label_adjusted(rows: pd.DataFrame, daily: pd.DataFrame, opt: pd.DataFrame, game_season: str,
                   find_multipliers, line: str = "Collection") -> pd.DataFrame:
    """Label (ii), with Ruling R4: demand = the demand filled with the shared Simple in
    decision-date mode, decision date the game season's first launch morning
    (`curve.past_demand(…, t0)`, multipliers `find_multipliers(t0)`). Only for past
    season rows (training): a ValueError if `rows` holds a season that is not past
    (the demand of those rows is not known at t0; the label would quietly come out
    negative)."""
    past = source.past_seasons(game_season)
    outside = sorted(set(rows["season_code"]) - set(past))
    if outside:
        raise ValueError(f"label_adjusted: rows of a season that is not past for {game_season}: {outside}")
    t0 = curve.game_start(opt, game_season)
    demand = curve.past_demand(daily, opt, game_season, find_multipliers(t0), line)
    return label(rows, demand, opt, "adjusted")


def agreement(rows: pd.DataFrame, s1: str = "true", s2: str = "adjusted") -> dict:
    """Row-level agreement of two labels: both / only one / neither, agreement rate, κ."""
    a, b = rows[f"label_{s1}"].to_numpy(bool), rows[f"label_{s2}"].to_numpy(bool)
    n = len(a)
    both, y1, y2, neither = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())
    po = (both + neither) / n if n else np.nan
    pe = (a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())) if n else np.nan
    return {"n": n, "both": both, f"only_{s1}": y1, f"only_{s2}": y2, "neither": neither,
            "agreement": po, "kappa": (po - pe) / (1 - pe) if n and pe < 1 else np.nan,
            f"positive_{s1}": int(a.sum()), f"positive_{s2}": int(b.sum())}


# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------


def banu_rule(rows: pd.DataFrame) -> np.ndarray:
    """Banu's (v4 `LumodaRPT`) trigger: the 3rd–6th Monday after launch, STR ≥ 55%,
    launch + 3 weeks + RPT lead time < markdown start, goods sent to the stores, no
    RPT yet."""
    in_time = (pd.to_datetime(rows["launch_date"])
               + pd.to_timedelta(7 * quantity.RPT_FIRST_WEEK + 7 * rows["L"].astype(int), unit="D")
               < pd.to_datetime(rows["markdown_start"]))
    return ((rows["h"] >= quantity.RPT_FIRST_WEEK) & (rows["h"] <= quantity.RPT_LAST_WEEK)
            & (rows["str"] >= quantity.RPT_STR_THRESHOLD) & in_time & (rows["shipped"] > 0)
            & (rows["rpt_count"] == 0)).to_numpy()


class Models:
    """Logistic and LightGBM, trained with label (ii) on the rows of the seasons closed
    before `game_season` only (a row of another season raises ValueError)."""

    def __init__(self, training: pd.DataFrame, game_season: str, label: str = "label_adjusted"):
        import lightgbm as lgb

        past = source.past_seasons(game_season)
        outside = sorted(set(training["season_code"]) - set(past))
        if outside:
            raise ValueError(f"Models: training holds a season that is not past for {game_season}: {outside}")
        self.seasons = tuple(s for s in past if s in set(training["season_code"]))
        X, y = training[FEATURES].to_numpy(float), training[label].to_numpy(bool)
        self.n, self.positive = len(y), int(y.sum())
        self.logistic = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000)).fit(X, y)
        self.lgbm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=7,
                                       min_child_samples=10, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, is_unbalance=True, random_state=0,
                                       verbose=-1).fit(X, y)

    def probability(self, rows: pd.DataFrame, model: str) -> np.ndarray:
        X = rows[FEATURES].to_numpy(float)
        m = self.logistic if model == "logistic" else self.lgbm
        return m.predict_proba(X)[:, 1]

    def coefficients(self) -> pd.Series:
        lr = self.logistic[-1]
        return pd.Series(lr.coef_[0], index=FEATURES).sort_values(key=np.abs, ascending=False)


def evaluate(prediction: np.ndarray, rows: pd.DataFrame, suffix: str = "true") -> dict:
    """Row-level confusion, precision, recall; TRY costs (`profit_<suffix>`).

    False-alarm cost: the hindsight loss of the rows alarmed with a negative label
    (−profit, those with a positive profit left out). Miss cost: the profit of the
    positive rows not alarmed.
    Option level: the profit had the order been placed at the option's first alarm
    (what the policy does: order at the first alarm, at most one RPT).
    """
    y = rows[f"label_{suffix}"].to_numpy(bool)
    profit = rows[f"profit_{suffix}"].to_numpy(float)
    t = np.asarray(prediction, bool)
    tp, fp, fn, tn = int((t & y).sum()), int((t & ~y).sum()), int((~t & y).sum()), int((~t & ~y).sum())
    first = ordering.sort_frame(rows.assign(_t=t), [("option_id", "option_id"), "h"])
    first = first[first["_t"]].groupby("option_id").head(1)
    return {
        "n": len(y), "positive": int(y.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "false_alarm_try": float(-profit[t & ~y].clip(max=0).sum()),
        "miss_try": float(profit[~t & y].clip(min=0).sum()),
        "first_alarm_options": int(len(first)),
        "first_alarm_profit_try": float(first[f"profit_{suffix}"].sum()),
    }
