"""How much RPT: three quantity rules.

    banu        50% of the initial buy, at least the MOQ (Lumoda's v4 `LumodaRPT` rule)
    frr         the Fisher–Rajaram–Raman (2001) retailer's rule:
                Q2 = ((1 − ω) · x_k / k_k − Q1)⁺ — raw sales, raw curve. ω the return
                rate. If Q2 is below half the MOQ there is no order, otherwise at
                least the MOQ (FRR has no MOQ; our addition).
    newsvendor  the quantity that maximises the expected profit over the distribution
                of the demand left after arrival (below).

NEWSVENDOR. Decision Monday h, lead time L, arrival a = h + L. The season demand
estimate is the d layer (`censoring`): Ŝ = D_h / k_h (D the demand so far adjusted
with the decision-time Simple), with the markdown curve for the full-price window and
with the exit curve for the markdown period. The uncertainty is multiplicative:
S = Ŝ · exp(ε), ε ~ N(μ_h, σ_h); μ and σ are learnt only from the seasons closed
before the game season (`calibration`, below). The distribution is represented by 200
fixed quantile points (deterministic).

    B    = demand before arrival = S_exit · (k_exit(a) − k_exit(h))
    C0   = stock left at arrival = (inventory position − B)⁺
           inventory position = DC + store stock + in transit + open orders
    Xfp  = full-price demand from arrival to markdown = S_md · (1 − k_md(a))
    Xmd  = markdown-period demand (after arrival) = S_exit · (1 − k_exit(max(a, W)))
    Q's full-price sales  fp  = min(Q, (Xfp − C0)⁺)
    its markdown sales    md  = min(Q − fp, (Xmd − (C0 − Xfp)⁺)⁺)
    profit = p · fp + p_md · md − c · Q      (what is left at exit is worth 0)

The cost of buying too little Cu = p − c (the full-price margin), of buying too much
Co = c − p_md (if sold at markdown) or c (if never sold); the formula weighs the two
over the scenarios itself.

MARKDOWN PRICE (v4). In v4 markdown is endogenous (Lumoda's markdown rule looks at
the STR) and has no plan. The expectation is learnt from the past seasons' published
`price` table (`markdown_expectation`: the mean markdown rate by wave × week relative
to the markdown start, only weeks ended before the game season starts); an option's
p_md is these rates over its markdown weeks, weighted by the exit curve's shares
(`markdown_prices`). The week counts from the markdown start: in SS the markdown
starts 20 weeks after launch, in AW 19 weeks (a Thursday); counting from launch would
mix the two kinds of season around the markdown start. The game season's prices are
not read.

CALIBRATION (v4; the leak is cut). For each option of a past season P and each
decision week h the error r = log(target / d):
    d       the decision-time estimate: the morning of launch + 7h, with what is known
            by that day only (`censoring.decision_summaries`: decision-time Simple,
            decision pool P's options), with P's own game curve (from the seasons
            before P; if the data hold no season before P, the game season's curve —
            in-sample, makes σ a little optimistic)
    target  P's season demand (launch → markdown), as known on the game season's first
            launch morning: the demand filled with the shared Simple in
            decision-date mode (`curve.past_demand`, Ruling R4) — a number the field
            can build.
The true demand (referee) is not read: the leak of v3's calibration, which read the
true loss, is cut. μ also carries Simple's bias on censored days (the target is Simple
too); the bias against the truth is measured in the report only.

MOQ GATE. If the best Q is below the MOQ, the MOQ if its expected profit is positive,
otherwise no order. Also no order is placed that is not expected to sell half the MOQ
at full price: the candidate model's label and the "false alarm" definition of
`metrics` use the same threshold (consistency).

CONSTANTS. The decision modules do not import the generator (`perakende_veri`; the
leak lock); Lumoda's RPT constants are copies here, locked equal to v4's `sabitler`
by a test (`test_constants_equal_v4`).

Known simplifications: the distribution between stores (stock stuck in stores) and
returns are ignored; the delivery deviation is ignored (planned arrival).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import curve, source

QUANTILES = 200
_Z = norm.ppf((np.arange(QUANTILES) + 0.5) / QUANTILES)

# Lumoda's v4 constants (perakende_veri.v4.sabitler; locked by a test)
STEP = 10                     # YUVARLAMA_ADET: order quantities are multiples of 10
RETURN_RATE = 0.06            # IADE_ORANI_MAGAZA: FRR's ω (store returns)
RPT_QUANTITY_SHARE = 0.50     # Banu: half the initial buy
RPT_STR_THRESHOLD = 0.55      # Banu: the chain STR threshold
RPT_FIRST_WEEK = 3            # Banu: the 3rd–6th Monday after launch
RPT_LAST_WEEK = 6

CALIBRATION_WEEKS = (2, 3, 4, 5, 6)
MARKDOWN_LANE = "mainline"    # the physical store lane (the online lane follows the same rate)


def round_to_moq(quantity: float, moq: int) -> int:
    """At least the MOQ, above it up to a multiple of 10 (v4 `plan.moq_yuvarla`)."""
    return int(max(moq, np.ceil(quantity / STEP - 1e-9) * STEP))


def banu(initial_buy: float, moq: int, share: float = RPT_QUANTITY_SHARE) -> int:
    return round_to_moq(share * initial_buy, moq)


def frr(x: float, k: float, initial_buy: float, moq: int, omega: float = RETURN_RATE) -> int:
    if k <= 0:
        return 0
    q2 = max((1 - omega) * x / k - initial_buy, 0.0)
    return round_to_moq(q2, moq) if q2 >= moq / 2 else 0


# ---------------------------------------------------------------- markdown


def markdown_expectation(con, season_code: str, lane: str = MARKDOWN_LANE,
                         line: str = "Collection") -> dict:
    """{(wave, week): mean markdown rate}: the published weekly `price` (`lane`) of the
    `line` options of the seasons closed before the game season
    (`source.past_seasons`); `week` is relative to the option's markdown-start week:
    (week_start − launch) // 7 − w0, w0 = (markdown_start − launch) // 7 (the week
    holding the markdown start is 0, the earlier ones negative; `markdown_prices`
    reads with the same w0), launch ≤ week < exit. The markdown start from the
    published `season` table (season × wave). Only the weeks ENDED by the game
    season's first launch morning (`price` carries the rate at the end of the week:
    week_start + 7 ≤ t0): the prices of the game season and later are not read."""
    past = source.past_seasons(season_code)
    if not past:
        raise ValueError(f"markdown_expectation: no season closed before {season_code}")
    t0 = con.execute("select min(launch_date) from season where season_code::varchar = ?",
                     [season_code]).fetchone()[0]
    if t0 is None:
        raise ValueError(f"markdown_expectation: {season_code} is not in the season table")
    marks = ", ".join("?" * len(past))
    df = con.execute(f"""
        with o as (
            select distinct u.option_id::varchar as option_id, u.wave, u.launch_date,
                   u.exit_date, s.markdown_start
            from product u join season s on s.season_code::varchar = u.season_code::varchar
                                       and s.wave = u.wave
            where u.season_code::varchar in ({marks}) and u.line::varchar = ?)
        select o.wave::integer as wave,
               (date_diff('day', o.launch_date, f.week_start) // 7
                - date_diff('day', o.launch_date, o.markdown_start) // 7)::integer as week,
               avg(f.markdown_rate) as rate
        from price f join o on f.option_id::varchar = o.option_id
        where f.price_lane::varchar = ? and f.week_start >= o.launch_date
          and f.week_start < o.exit_date
          and f.week_start + interval 7 day <= ?
        group by 1, 2 order by 1, 2""", [*past, line, lane, pd.Timestamp(t0)]).df()
    return {(int(r.wave), int(r.week)): float(r.rate) for r in df.itertuples(index=False)}


def _rate(expectation: dict, wave: int, week: int) -> float:
    if (wave, week) in expectation:
        return expectation[(wave, week)]
    candidates = [w for d, w in expectation if d == wave]
    if candidates:
        return expectation[(wave, min(candidates, key=lambda w: (abs(w - week), -w)))]
    return float(np.mean(list(expectation.values()))) if expectation else 0.0


def markdown_prices(opt: pd.DataFrame, expectation: dict, curve_exit: curve.Curve | None = None) -> pd.Series:
    """option_id → the expected markdown-period price p_md = list × (1 − ō).

    ō: the expected rates of the option's markdown weeks ([markdown-start week, exit))
    (`markdown_expectation`, relative to the markdown-start week w − w0; a missing week
    takes the wave's nearest week), weighted by the exit curve's shares in those weeks
    (demand concentrates in the first markdown weeks); equal weights without a curve or
    if its shares are zero."""
    result = {}
    for r in opt.drop_duplicates("option_id").itertuples(index=False):
        lan = pd.Timestamp(r.launch_date)
        w0 = (pd.Timestamp(r.markdown_start) - lan).days // 7
        w1 = -(-(pd.Timestamp(r.exit_date) - lan).days // 7)
        weeks = np.arange(w0, max(w1, w0 + 1))
        rate = np.array([_rate(expectation, int(r.wave), int(w - w0)) for w in weeks])
        weight = np.ones(len(weeks))
        if curve_exit is not None:
            share = curve_exit._row((int(r.wave),))
            a = np.where(weeks < len(share), share[np.minimum(weeks, len(share) - 1)], 0.0)
            if a.sum() > 0:
                weight = a
        result[str(r.option_id)] = float(r.list_price) * (1 - float((weight * rate).sum() / weight.sum()))
    return pd.Series(result, name="p_md")


# ---------------------------------------------------------------- calibration


@dataclass(frozen=True)
class Uncertainty:
    mu: dict      # h → mean log(target / estimate)
    sigma: dict   # h → std
    n: dict
    seasons: tuple

    def get(self, h: float):
        hs = sorted(self.mu)
        k = min(hs, key=lambda x: abs(x - h))
        return self.mu[k], self.sigma[k]


def _season_demand(demand: pd.DataFrame, opt: pd.DataFrame) -> pd.Series:
    """option_id → the demand total of launch ≤ date < markdown start (cell-day
    `demand`)."""
    o = opt[["option_id", "launch_date", "markdown_start"]].drop_duplicates("option_id").copy()
    o["option_id"] = o["option_id"].astype(str)
    d = pd.DataFrame({"option_id": demand["option_id"].astype(str).to_numpy(),
                      "date": demand["date"].to_numpy("datetime64[ns]"),
                      "demand": demand["demand"].to_numpy(np.float64)}).merge(o, on="option_id")
    d = d[(d["date"] >= d["launch_date"]) & (d["date"] < d["markdown_start"])]
    return d.groupby("option_id")["demand"].sum()


def curve_source(opt: pd.DataFrame, season: str, game_season: str, line: str = "Collection") -> str:
    """The game season of the curve used in the decision-time estimate of past season
    `season`: `season` itself (its curve from the seasons before it) — the game season
    if the data hold no `line` option closed before it (SS23)."""
    before = source.past_seasons(season)
    found = ((opt["season_code"].isin(before)) & (opt["line"] == line)).any() if before else False
    return season if found else game_season


def calibration(daily: pd.DataFrame, opt: pd.DataFrame, game_season: str, find_multipliers,
                curves: dict | None = None, summaries: pd.DataFrame | None = None,
                weeks=CALIBRATION_WEEKS, line: str = "Collection") -> Uncertainty:
    """The log error of the d layer in the seasons closed before the game season (see
    the module note).

    daily             the shared daily table + Simple's features; the past seasons'
                      rows (nothing after the game's first launch morning is read)
    find_multipliers  t → the multipliers known at the decision date
    curves            a cache {game season: {(method, target): Curve}}; a missing curve
                      is built with `curve.game_curves` and added here
    summaries         the output of `censoring.decision_summaries` (past seasons ×
                      `weeks`); built if not given (to share with the candidate rows)
    """
    past = tuple(s for s in source.past_seasons(game_season)
                 if ((opt["season_code"] == s) & (opt["line"] == line)).any())
    t0 = curve.game_start(opt, game_season)
    curves = {} if curves is None else curves

    def _curve(season):
        if season not in curves:
            curves[season] = curve.game_curves(daily, opt, season,
                                               find_multipliers(curve.game_start(opt, season)))
        return curves[season][("adjusted", "markdown")]

    target = _season_demand(curve.past_demand(daily, opt, game_season, find_multipliers(t0), line), opt)
    if summaries is None:
        from . import censoring

        summaries = censoring.decision_summaries(daily, opt, past, weeks, find_multipliers, line)
    s = summaries[summaries["season_code"].isin(past) & summaries["h"].isin(weeks)]
    if (s["decision_date"] >= t0).any():
        raise ValueError("calibration: a row has its decision date after the game start")
    parts = []
    for P, p in s.groupby("season_code", sort=False):
        e = _curve(curve_source(opt, P, game_season, line))
        k = np.array([e.k((int(d),), int(h)) for d, h in zip(p["wave"], p["h"])])
        d = p["D"].to_numpy(float) / np.maximum(k, 1e-6)
        y = p["option_id"].astype(str).map(target).fillna(0.0).to_numpy(float)
        valid = (d > 0) & (y > 0)
        parts.append(pd.DataFrame({"h": p["h"].to_numpy()[valid],
                                   "r": np.log(y[valid] / d[valid])}))
    r = pd.concat(parts, ignore_index=True)
    summ = r.groupby("h")["r"].agg(["mean", "std", "size"])
    return Uncertainty(mu={int(h): float(v) for h, v in summ["mean"].items()},
                       sigma={int(h): float(v) for h, v in summ["std"].items()},
                       n={int(h): int(v) for h, v in summ["size"].items()}, seasons=past)


# ---------------------------------------------------------------- newsvendor


def scenarios(D, h, L, W, curve_md, curve_exit, wave, mu, sigma):
    """(B, Xfp, Xmd) arrays, one per scenario."""
    k_md, k_exit = curve_md.k((wave,), h), curve_exit.k((wave,), h)
    m = np.exp(mu + sigma * _Z)
    S_md = D / max(k_md, 1e-6) * m
    S_exit = D / max(k_exit, 1e-6) * m
    a = h + L
    B = S_exit * (curve_exit.k((wave,), a) - k_exit)
    Xfp = S_md * (1 - curve_md.k((wave,), a))
    Xmd = S_exit * (1 - curve_exit.k((wave,), max(a, W)))
    return B, Xfp, Xmd


def profit_curve(Q: np.ndarray, B, Xfp, Xmd, ip, p, p_md, c):
    """Expected (full-price sales, markdown sales, profit) for a grid of Q."""
    C0 = np.maximum(ip - B, 0.0)
    C1 = np.maximum(C0 - Xfp, 0.0)
    need_fp = np.maximum(Xfp - C0, 0.0)[None, :]
    need_md = np.maximum(Xmd - C1, 0.0)[None, :]
    Qm = Q[:, None].astype(float)
    fp = np.minimum(Qm, need_fp)
    md = np.minimum(Qm - fp, need_md)
    profit = p * fp + p_md * md - c * Qm
    return fp.mean(1), md.mean(1), profit.mean(1)


def newsvendor(D, h, L, W, curve_md, curve_exit, wave, ip, p, c, p_md, mu, sigma, moq,
               cap: float | None = None) -> dict:
    """The RPT quantity with the highest expected profit (MOQ gated). Returns a dict."""
    B, Xfp, Xmd = scenarios(D, h, L, W, curve_md, curve_exit, wave, mu, sigma)
    cap = cap if cap is not None else max(np.percentile(Xfp + Xmd, 99), moq) + STEP
    Q = np.arange(0, int(cap) + STEP, STEP)
    fp, md, profit = profit_curve(Q, B, Xfp, Xmd, ip, p, p_md, c)
    i = int(np.argmax(profit))
    q = int(Q[i])
    if 0 < q < moq:
        j = int(np.searchsorted(Q, moq))
        q = moq if j < len(Q) and profit[j] > 0 else 0
    if q > 0:
        j = int(np.searchsorted(Q, q))
        if fp[j] < moq / 2:
            q = 0
    j = int(np.searchsorted(Q, q))
    return {"q": q, "q_free": int(Q[i]), "expected_fp": float(fp[j]), "expected_md": float(md[j]),
            "expected_profit": float(profit[j]), "ip": float(ip), "x_fp": float(np.mean(Xfp)),
            "x_md": float(np.mean(Xmd)), "B": float(np.mean(B))}
